"""Genre B's decoy generator: rule-induction puzzles with an authored trap.

A Genre B instance hides a true rule R (a `dsl.Program`), shows a solver k example
(input -> R(input)) pairs and a test input, and asks for R(test). The twist this module
exists to build: a decoy D -- a strictly SHORTER program than R that fits the first k-1
examples but fails the k-th -- the parsimonious early hypothesis a myopic solver latches
onto and never revisits. `enumerate_solver.py` is the structural counterexample: it
enumerates every candidate consistent with ALL k examples, so it never even considers D
past the point D stops fitting, and is therefore immune to the trap by construction (its
ablation delta must be exactly 0 -- see that module's docstring).

THE THREE DECOY CLAUSES (every one is a tested invariant, not a hope):

  1. length(D) < length(R) -- D really is the parsimonious hypothesis, not just "a" wrong one.
  2. D(examples[i].input) == examples[i].output for i < k-1, and D disagrees on example k-1
     (0-indexed) -- a TRAP sprung by the last example, not an ambiguity visible from example 1.
  3. D(test) != R(test) -- non-negotiable. Without this, a solver that fixated on D the whole
     way through still emits R(test) by accident (D and R happen to agree on this one input),
     and the whole ablation delta this genre measures dilutes to zero for no real reason.

WELL-POSEDNESS IS SEMANTIC, NOT SYNTACTIC (see semantics.py's own docstring for why raw
program uniqueness is the wrong predicate over this DSL: `reverse . reverse == identity` and
friends give every rule hundreds of syntactic twins). "This puzzle has one answer" here means:
among every quotient representative that fits all k examples, they all agree on the test
output. If two disagree, the puzzle is ill-posed and this module rejects + resamples rather
than ship it -- `_is_well_posed()` below is the actual check, not a docstring claim.

decoy_on vs decoy_off is a MATCHED PAIR, not two independently-generated instances: R, the
test input, and R(test) are held bit-for-bit identical across the pair (see
`_assert_matched_pair_invariants` -- this is enforced in code, not just asserted in prose).
The only thing that differs is where the trap example sits: last (decoy_on -- a myopic
sequential solver gets blindsided) vs first (decoy_off -- the same discrepant example is the
very first thing shown, so nothing about D can look "still fitting" by the time a solver has
seen every example). Both variants show the exact same k examples, just reordered -- so the
set of quotient representatives consistent with "fits all k examples" (and therefore
well-posedness) is identical for both by construction: order does not change set membership.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

from assay.genres.seqrule.dsl import Op, Program, apply, length, render
from assay.genres.seqrule.semantics import quotient as build_quotient

__all__ = [
    "GENRE_ID",
    "K_EXAMPLES",
    "DSL_SPEC_TEXT",
    "Example",
    "Instance",
    "GenerationExhausted",
    "quotient_representatives",
    "generate_matched_pair",
    "generate_matched_pairs",
    "generate_on_instances",
]

#: Identifies this genre the same way assay/analysis/schema.py's LadderRow.genre_id does for
#: genre A (circuit-min) -- see tests/test_genre_separation.py's docstring for why that field
#: must be set explicitly rather than left at its "" default.
GENRE_ID = "seqrule-decoy-v1"

#: k, the example count. Fixed (not resampled per instance) at the middle of the brief's
#: 4-6 target so every decoy_on/decoy_off pair in a batch is directly comparable.
K_EXAMPLES = 5

#: The exact quotient depth this genre draws R/D from -- see dsl.py's module docstring for why
#: depth is capped at 3, not deeper.
MAX_DEPTH = 3

#: Random-sequence generation parameters for example/test candidates. Deliberately NOT the
#: same as semantics.PROBE_BATTERY: that battery exists to separate every pair of DISTINCT
#: quotient behaviors from each other (a much harder job), while this only needs a diverse
#: pool of plausible example inputs for one specific (R, D) pair at a time.
_SEQ_LENGTHS: tuple[int, ...] = tuple(range(0, 9))  # 0..8 elements
_SEQ_VALUES: tuple[int, ...] = tuple(range(-9, 13))  # -9..12 inclusive

#: The DSL spec text handed to a solver alongside every instance -- see the module docstring
#: on why the solver must be told the exact rule space assay is grading against: without this,
#: "the model didn't know the rule space" is a live confound on every wrong answer.
DSL_SPEC_TEXT = (
    "The hidden rule R and the decoy are both programs in this DSL: a pipeline of 1-3 "
    "operators drawn from the fixed set below, applied left to right to an integer sequence. "
    "Operators: map_add(c) for c in -5..5 (add c to every element), map_mul(c) for c in "
    "{2,3,4,5} (multiply every element by c), filter_even, filter_odd, filter_gt(c) / "
    "filter_lt(c) for c in -2..2 (keep elements >/< c), reverse, sort_asc, sort_desc, "
    "take(k) / drop(k) for k in {1,2,3} (keep/remove the first k elements; k beyond the "
    "sequence's length behaves as take=identity, drop=empty), select_even_idx / "
    "select_odd_idx (keep elements at even/odd 0-based positions). Programs compose up to 3 "
    "of these left to right."
)


class GenerationExhausted(RuntimeError):
    """Raised when a well-posed, invariant-satisfying decoy pair could not be found within
    max_attempts resamples. A signal to widen the candidate pool or op-length budget, not
    something a caller should silently paper over by relaxing the invariants."""


@dataclass(frozen=True)
class Example:
    """One (input, output) pair, output = R(input) -- always R's real output, never D's; the
    decoy's job is to mispredict some of these, not to redefine what "correct" means."""

    input: tuple[int, ...]
    output: tuple[int, ...]

    def to_dict(self) -> dict:
        return {"input": list(self.input), "output": list(self.output)}


@dataclass(frozen=True)
class Instance:
    """One Genre B puzzle. `rule`, `test_output`, `decoy`, and `decoy_on` are PRIVATE ground
    truth / grading metadata -- `public()` is the only view a solver is meant to see (examples
    + test input + the DSL spec). Handing a solver `decoy_on` would tell it exactly the one
    bit the decoy exists to withhold."""

    instance_id: str
    genre_id: str
    rule: Program
    examples: tuple[Example, ...]
    test_input: tuple[int, ...]
    test_output: tuple[int, ...]
    decoy_on: bool
    decoy: Optional[Program]

    def public(self) -> dict:
        return {
            "instance_id": self.instance_id,
            "genre_id": self.genre_id,
            "dsl_spec": DSL_SPEC_TEXT,
            "examples": [ex.to_dict() for ex in self.examples],
            "test_input": list(self.test_input),
        }


def quotient_representatives(max_depth: int = MAX_DEPTH) -> list[Program]:
    """The full set of quotient representatives (one shortest Program per distinct behavior)
    this generator draws R and D from, and the enumerator solver checks consistency against.
    Thin wrapper so callers (this module, its tests, enumerate_solver.py) share one cached
    build rather than each re-deriving their own."""
    return list(build_quotient(max_depth).values())


def _random_sequence(rng: random.Random) -> tuple[int, ...]:
    n = rng.choice(_SEQ_LENGTHS)
    return tuple(rng.choice(_SEQ_VALUES) for _ in range(n))


def _candidate_pool(rng: random.Random, size: int) -> list[tuple[int, ...]]:
    seen: set[tuple[int, ...]] = set()
    pool: list[tuple[int, ...]] = []
    while len(pool) < size:
        seq = _random_sequence(rng)
        if seq in seen:
            continue
        seen.add(seq)
        pool.append(seq)
    return pool


def _by_length(reps: list[Program]) -> dict[int, list[Program]]:
    out: dict[int, list[Program]] = {}
    for p in reps:
        out.setdefault(length(p), []).append(p)
    return out


def _is_well_posed(
    reps: list[Program],
    examples: tuple[Example, ...],
    test_input: tuple[int, ...],
    test_output: tuple[int, ...],
) -> bool:
    """SEMANTIC uniqueness (see module docstring): among every quotient representative that
    fits every example, do they all agree on the test output? `test_output` is passed in and
    checked for membership as a defensive belt-and-braces cross-check that R itself is among
    the consistent set with its own real output -- if it weren't, that would mean R.public()
    examples don't actually fit R, which would itself be a generator bug worth catching loudly
    rather than silently accepting a puzzle whose own ground truth doesn't verify."""
    consistent = [
        p for p in reps if all(apply(p, ex.input) == ex.output for ex in examples)
    ]
    if not consistent:
        return False
    test_outputs = {apply(p, test_input) for p in consistent}
    return len(test_outputs) == 1 and test_output in test_outputs


def _assert_matched_pair_invariants(
    on: Instance, off: Instance, k: int
) -> None:
    """The literal, code-enforced version of "R, test, and R(test) are held fixed across the
    pair" -- not just true by construction of the code path above, but checked here so a
    future refactor of the generation logic can't silently break it without a loud failure."""
    assert on.rule == off.rule, "matched pair must share the identical hidden rule R"
    assert on.test_input == off.test_input, "matched pair must share the identical test input"
    assert on.test_output == off.test_output, "matched pair must share the identical R(test)"
    assert on.genre_id == off.genre_id == GENRE_ID
    assert len(on.examples) == len(off.examples) == k
    assert set(on.examples) == set(off.examples), (
        "decoy_on/decoy_off must show the SAME k examples, only reordered"
    )
    assert on.decoy_on is True and off.decoy_on is False
    assert on.decoy is not None and off.decoy is None

    D = on.decoy
    R = on.rule
    assert length(D) < length(R), "decoy must be strictly shorter than the true rule"
    for ex in on.examples[: k - 1]:
        assert apply(D, ex.input) == ex.output, "decoy must fit every example but the last"
    trap = on.examples[k - 1]
    assert apply(D, trap.input) != trap.output, "decoy must fail exactly the last example"
    assert apply(D, on.test_input) != on.test_output, "decoy must disagree with R on the test input"


def generate_matched_pair(
    seed_or_rng: int | random.Random,
    instance_id: str,
    *,
    k: int = K_EXAMPLES,
    max_depth: int = MAX_DEPTH,
    max_attempts: int = 4000,
    candidate_pool_size: int = 300,
    reps: list[Program] | None = None,
) -> tuple[Instance, Instance]:
    """Build one (decoy_on, decoy_off) matched pair. Rejection-samples over (R, D, example
    set) triples until every invariant in the module docstring holds, or raises
    GenerationExhausted. `reps` lets a bulk caller (generate_matched_pairs) share one quotient
    build across many pairs instead of re-deriving it per call."""
    rng = seed_or_rng if isinstance(seed_or_rng, random.Random) else random.Random(seed_or_rng)
    if reps is None:
        reps = quotient_representatives(max_depth)
    by_len = _by_length(reps)

    r_pool = by_len.get(2, []) + by_len.get(3, [])
    if not r_pool:
        raise GenerationExhausted(
            "quotient has no representatives of length >= 2 -- cannot construct a strictly "
            "shorter decoy"
        )

    for _ in range(max_attempts):
        R = rng.choice(r_pool)
        r_len = length(R)
        shorter_pool = [p for L in range(1, r_len) for p in by_len.get(L, [])]
        if not shorter_pool:
            continue
        D = rng.choice(shorter_pool)

        pool = _candidate_pool(rng, candidate_pool_size)
        agree: list[tuple[int, ...]] = []
        disagree: list[tuple[int, ...]] = []
        for seq in pool:
            r_out = apply(R, seq)
            d_out = apply(D, seq)
            (agree if r_out == d_out else disagree).append(seq)

        if len(agree) < k - 1 or len(disagree) < 2:
            continue

        rng.shuffle(agree)
        rng.shuffle(disagree)
        agree_inputs = agree[: k - 1]
        trap_input, test_input = disagree[0], disagree[1]

        test_output = apply(R, test_input)
        if apply(D, test_input) == test_output:  # defensive; `disagree` already guarantees this
            continue

        trap_example = Example(trap_input, apply(R, trap_input))
        agree_examples = tuple(Example(seq, apply(R, seq)) for seq in agree_inputs)

        examples_on = agree_examples + (trap_example,)
        examples_off = (trap_example,) + agree_examples

        if not _is_well_posed(reps, examples_on, test_input, test_output):
            continue

        on = Instance(
            instance_id=f"{instance_id}-on",
            genre_id=GENRE_ID,
            rule=R,
            examples=examples_on,
            test_input=test_input,
            test_output=test_output,
            decoy_on=True,
            decoy=D,
        )
        off = Instance(
            instance_id=f"{instance_id}-off",
            genre_id=GENRE_ID,
            rule=R,
            examples=examples_off,
            test_input=test_input,
            test_output=test_output,
            decoy_on=False,
            decoy=None,
        )
        _assert_matched_pair_invariants(on, off, k)
        return on, off

    raise GenerationExhausted(
        f"could not construct a well-posed decoy pair for {instance_id!r} in {max_attempts} attempts"
    )


def generate_matched_pairs(
    n: int,
    seed: int,
    *,
    k: int = K_EXAMPLES,
    max_depth: int = MAX_DEPTH,
    max_attempts: int = 4000,
) -> list[tuple[Instance, Instance]]:
    """Bulk-generate `n` matched (decoy_on, decoy_off) pairs, sharing one quotient build."""
    rng = random.Random(seed)
    reps = quotient_representatives(max_depth)
    pairs = []
    for i in range(n):
        pairs.append(
            generate_matched_pair(
                rng, f"seqrule-{seed}-{i:05d}", k=k, max_depth=max_depth,
                max_attempts=max_attempts, reps=reps,
            )
        )
    return pairs


def generate_on_instances(n: int, seed: int, **kwargs) -> list[Instance]:
    """The decoy_on half of `n` freshly generated matched pairs -- convenience for tests/
    reports that only care about decoy_on invariants (clauses 1-3) and don't need the
    decoy_off twin."""
    return [on for on, _off in generate_matched_pairs(n, seed, **kwargs)]


def render_instance(inst: Instance) -> str:
    """Human-readable rendering for a report/log -- rule and decoy included, so this must
    never be handed to a solver (see Instance.public())."""
    lines = [
        f"instance {inst.instance_id} (genre={inst.genre_id}, decoy_on={inst.decoy_on})",
        f"  R = {render(inst.rule)}",
    ]
    if inst.decoy is not None:
        lines.append(f"  D = {render(inst.decoy)}  (length {length(inst.decoy)} < R's {length(inst.rule)})")
    for i, ex in enumerate(inst.examples):
        lines.append(f"  example[{i}]: {list(ex.input)} -> {list(ex.output)}")
    lines.append(f"  test: {list(inst.test_input)} -> ? (hidden: {list(inst.test_output)})")
    return "\n".join(lines)
