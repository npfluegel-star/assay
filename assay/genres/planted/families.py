"""Genre A's plant families: the structured instances circuit-minimization is scored against.

REVISION HISTORY (why this file does NOT contain symmetric_core / mux_tree / xor_of_and,
despite an earlier brief naming exactly those three):

  1. The genre's original premise was "a random Boolean function has no structure" (Shannon:
     almost all n-var functions need ~2^n/n gates and are not compressible by understanding).
     Planting structure fixes that -- but the plant has to be invisible to a solver that only
     sees the truth table, or there is nothing to "solve," just something to recognize.
  2. Three FUNCTION-level plant families were tried first (a symmetric function under a hidden
     permutation; a multiplexer tree; an XOR-of-ANDs with shared subterms). A scout then
     falsified all three BY RUNNING attacks, not by arguing: pairwise swap-invariance testing
     recovers a hidden-symmetric subset in microseconds; Shannon-cofactor ranking recovers a
     mux tree's selector variables; the ANF/Moebius transform is an EXACT, invertible,
     O(n*2^n) map from truth table to XOR-of-AND-monomials. All three "hidden" structures are
     table invariants, extractable without search. The truth table did, in fact, mean what it
     said. Kill condition K8.
  3. The fix moves the misdirection channel from function-level to CIRCUIT-level. Gate count
     is not a function of the truth table alone -- it's a function of the truth table PLUS a
     search over shared subexpressions. Two circuits computing the identical function can
     differ in gate count purely by factoring, and no table-only invariant (ANF, cofactors,
     swap-invariance, BDD size) can see factoring: recovering the exact monomial set of
     f = (a AND b AND c) XOR (a AND b AND d) tells a solver exactly WHAT the function is and
     nothing about WHETHER (a AND b) can be shared across both terms. That is the one channel
     that survives every attack in assay/analysis/plant_recovery.py, and it is exactly why
     exact circuit synthesis is SAT-hard in the first place (assay/exact.py exists because
     this problem does not have a closed-form answer).

The one family here, `shared_subterm`, is deliberately compiled TWICE by two different
paths that must never be confused:
  - the PUBLIC path (`SharedSubtermFamily.sample`) builds the circuit NAIVELY: every AND/XOR
    gate is freshly allocated, with ZERO common-subexpression elimination, even when two
    monomials share an identical sub-product. `B = gate_count(this circuit)` is the published
    bound. This is deliberately NOT the smallest circuit for the function -- it is exactly as
    naive as a solver with no structural insight would also produce from the recovered
    monomials, which is the whole point (see `cse_optimize` below and
    assay/analysis/plant_recovery.py's anf_naive_gate_count for the controlled comparison).
  - the PRIVATE path (`cse_optimize`) is a cheap, dumb, classical common-subexpression pass
    run ONLY at generation time, to PROVE (not hope) that real headroom exists: if it finds a
    strictly smaller circuit C' with margin = B - gate_count(C') >= MIN_MARGIN, the instance
    ships with B published and C' held back, never revealed. If it can't, the instance is
    rejected and resampled -- see `plant()`. This is the Rubik structure one level up: Rubik
    held a 100-move scramble and did not know God's number was 20; we hold C' and do not know
    the true optimum either, only that at least MIN_MARGIN gates of slack exist and where.

Constants 0/1 and NOT-gates are deliberately unused by this family: every literal is a bare
positive input variable. This keeps the family's Boolean-algebra representation identical to
its canonical Zhegalkin/ANF form (no XOR-distribution needed to fold out a negation), so the
"what a naive solver could see" comparison in plant_recovery.py is exact, not approximate.

Reused from keel's execution-grounded verifier contract (same pattern the rest of this repo
already uses, see assay/verify.py's docstring): a single frozen result dataclass instead of
raising out to the caller, and a Protocol-typed registry so the family boundary is a first-
class seam a caller can iterate/ablate over, not an if-chain to refactor later.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from assay.verify import evaluate_bitparallel
from assay.verify import verify as verify_netlist

# ---------------------------------------------------------------------------------------
# the netlist builder: emits pinned-format text, and NEVER deduplicates
# ---------------------------------------------------------------------------------------


class _NetlistBuilder:
    """Emits pinned-format netlist lines (`g<i> = OP a b` / `out = <ref>`). Every call to
    `gate()` allocates a brand-new gate id, even if the op+operands are byte-identical to an
    earlier line -- this builder has no cache, on purpose. The published bound `B` for this
    genre must be the naive, zero-CSE compilation of a family's monomials (see module
    docstring); a builder that deduplicated would silently launder the family's own
    misdirection channel away at construction time, before `cse_optimize` ever got a chance
    to PROVE the resulting margin instead of the family just asserting it.
    """

    def __init__(self, n: int):
        self.n = n
        self.lines: list[str] = []
        self._next_gate = 0

    def gate(self, op: str, *operands: str) -> str:
        gid = f"g{self._next_gate}"
        self._next_gate += 1
        self.lines.append(f"{gid} = {op} {' '.join(operands)}")
        return gid

    def AND(self, a: str, b: str) -> str:
        return self.gate("AND", a, b)

    def XOR(self, a: str, b: str) -> str:
        return self.gate("XOR", a, b)

    def build(self, out_ref: str) -> str:
        return "\n".join([*self.lines, f"out = {out_ref}"]) + "\n"

    @property
    def gate_count(self) -> int:
        return len(self.lines)


def _and_chain(b: _NetlistBuilder, literals: list[str]) -> str:
    """AND-reduce left to right, allocating a fresh gate at every step. Two monomials that
    share a literal PREFIX (e.g. `x0 x1 x2` and `x0 x1 x3`) get two entirely separate gate
    chains here -- the shared `x0 AND x1` sub-product is real (cse_optimize can find and
    collapse it) but this builder does not look for it."""
    ref = literals[0]
    for lit in literals[1:]:
        ref = b.AND(ref, lit)
    return ref


def _xor_chain(b: _NetlistBuilder, terms: list[str]) -> str:
    ref = terms[0]
    for t in terms[1:]:
        ref = b.XOR(ref, t)
    return ref


# ---------------------------------------------------------------------------------------
# Circuit + the family registry seam
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Circuit:
    """A sampled netlist plus enough bookkeeping to grade it. `meta` carries whatever
    ground-truth structure the family used to build it (e.g. which variables form a shared
    base) -- it exists for the generator's OWN tests and for plant_recovery.py's attack
    scoring, and must never be handed to a solver (see PlantedInstance.public() below,
    which is the only thing a solver is meant to see)."""

    n: int
    netlist: str
    family_id: str
    gate_count: int
    meta: dict = field(default_factory=dict)


@runtime_checkable
class Family(Protocol):
    """The family boundary: a plug-compatible sampler + hint. This is the seam MATH-Perturb-
    style ablation runs across (does a win transfer to a different family, or did we just
    measure family memorization?) -- a Protocol + registry from line one, not an if-chain."""

    family_id: str

    def sample(self, n: int, rng: random.Random) -> Circuit: ...

    def hint(self, circuit: Circuit) -> str:
        """The plant_visible channel: a TRUE sentence about the family, never the instance's
        specific structure (no variable indices, no gate ids, no netlist fragments)."""
        ...


_REGISTRY: dict[str, Family] = {}


def register(family: Family) -> Family:
    if family.family_id in _REGISTRY:
        raise ValueError(f"duplicate family_id: {family.family_id!r}")
    _REGISTRY[family.family_id] = family
    return family


def get_family(family_id: str) -> Family:
    return _REGISTRY[family_id]


def all_families() -> tuple[Family, ...]:
    return tuple(_REGISTRY.values())


# ---------------------------------------------------------------------------------------
# gate_count(circuit): independent recount from the netlist text, pinned-format
# ---------------------------------------------------------------------------------------

_GATE_DEF_LINE = re.compile(r"^g[0-9]+ = ")


def gate_count(circuit: Circuit) -> int:
    """Recount gate-definition lines directly from `circuit.netlist` text -- the pinned
    format's own definition of gate_count (every line matching `g<i> = OP ...`, never the
    trailing `out =` line). Independent of whatever a family internally tracked while
    building, so a mismatch between this and `circuit.gate_count` is a real bug, not a
    number trusted twice from the same source."""
    lines = [ln.strip() for ln in circuit.netlist.strip().splitlines() if ln.strip()]
    return sum(1 for ln in lines if _GATE_DEF_LINE.match(ln))


def hint(circuit: Circuit) -> str:
    """Convenience dispatch: look up circuit.family_id in the registry and call its hint()."""
    return get_family(circuit.family_id).hint(circuit)


# ---------------------------------------------------------------------------------------
# the one family: shared_subterm
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SharedSubtermFamily:
    """XOR of AND-monomials over a hidden subset of inputs, where several monomials are
    deliberately built by extending a small pool of shared 2-literal "bases"
    (e.g. both `x0 AND x1 AND x2` and `x0 AND x1 AND x4` extend the same base `x0 AND x1`).
    `sample()` compiles this NAIVELY (see module docstring) -- the base is re-derived from
    scratch, gate-by-gate, every time it is used. The overlap is real (two monomials that
    share a base really do compute a common sub-product) but invisible in the compiled
    netlist's gate IDs, and invisible in the truth table (ANF recovers the monomials, not
    the sharing -- see assay/analysis/plant_recovery.py).

    The difficulty knob is sharing depth (`num_bases`, fewer bases = more reuse concentrated
    per base) x reuse count (`num_monomials`, more monomials = more reuse sites per base).
    Both are randomized per sample so a caller sees the real distribution, not one point.

    Reuse per base is deliberately CAPPED (MAX_REUSE_PER_BASE) and spread round-robin
    across at least 2 bases: measured (see assay/analysis/plant_recovery.py's
    cofactor_recovers_shared_base), a base reused by most or all of the monomials makes
    its two variables so dominant in Shannon-cofactor influence that a cheap variable-
    ranking attack finds them directly (a real, measured leak this class of family
    would otherwise have -- the same failure mode that broke the earlier mux_tree
    family's selector variables, just reached from a different direction: concentration,
    not designed selector-ness). Capping reuse keeps every base a MINORITY contributor
    to total influence while still giving cse_optimize plenty of real sharing to find.
    """

    family_id: str = "shared_subterm"
    MAX_REUSE_PER_BASE = 3

    def sample(self, n: int, rng: random.Random) -> Circuit:
        if n < 4:
            raise ValueError("shared_subterm needs n >= 4")

        m = rng.randint(min(4, n), n)  # size of the participating variable subset
        pool = rng.sample(range(n), m)

        num_bases = rng.randint(2, max(2, min(3, m // 2)))
        bases: list[tuple[int, ...]] = []
        for _ in range(num_bases):
            bases.append(tuple(sorted(rng.sample(pool, 2))))

        # spread reuse round-robin across bases (capped per base) rather than choosing a
        # base uniformly at random per monomial -- uniform-random choice occasionally
        # concentrates almost all reuse on one base by chance, and concentration is
        # exactly what leaks (see class docstring).
        num_monomials = rng.randint(4, min(8, num_bases * self.MAX_REUSE_PER_BASE))
        base_assignment = []
        for i in range(num_monomials):
            base_assignment.append(bases[i % num_bases])
        rng.shuffle(base_assignment)

        monomials: list[tuple[int, ...]] = []
        for base in base_assignment:
            remaining = [v for v in pool if v not in base]
            extra_len = min(rng.choice([0, 1, 1, 2]), len(remaining))
            extra = tuple(rng.sample(remaining, extra_len)) if extra_len else ()
            monomials.append(base + extra)

        b = _NetlistBuilder(n)
        term_refs = []
        for mono in monomials:
            literals = [f"x{i}" for i in mono]
            term_refs.append(_and_chain(b, literals) if len(literals) > 1 else literals[0])
        out_ref = _xor_chain(b, term_refs)

        netlist = b.build(out_ref)
        return Circuit(
            n=n,
            netlist=netlist,
            family_id=self.family_id,
            gate_count=b.gate_count,
            meta={"pool": tuple(pool), "bases": tuple(bases), "monomials": tuple(monomials)},
        )

    def hint(self, circuit: Circuit) -> str:
        return (
            "f is an XOR of AND-monomials (a parity of products) over a subset of its "
            "inputs -- recovering the monomials exactly does not tell you which of their "
            "sub-products can be factored and shared across terms."
        )


shared_subterm = register(SharedSubtermFamily())


def build_parity_negative_fixture(n: int) -> Circuit:
    """A pure XOR-tree over all n inputs: `out = x0 XOR x1 XOR ... XOR x_{n-1}`. NOT part of
    the registry -- exists only as the canonical ZERO-SLACK counter-example. An XOR chain
    over n inputs IS the minimal circuit for parity (n-1 gates, and no smaller circuit
    exists), so this must fail any slack check, proving the check has teeth. See the
    n=4 exact-synthesis slack test in tests/test_planted_families.py."""
    b = _NetlistBuilder(n)
    ref = _xor_chain(b, [f"x{i}" for i in range(n)])
    netlist = b.build(ref)
    return Circuit(n=n, netlist=netlist, family_id="parity_negative_fixture", gate_count=b.gate_count)


# ---------------------------------------------------------------------------------------
# cse_optimize: the classical common-subexpression pass that PROVES the margin
# ---------------------------------------------------------------------------------------


def _parse_gate_defs(netlist: str) -> tuple[list[tuple[str, str, tuple[str, ...]]], str]:
    gate_defs: list[tuple[str, str, tuple[str, ...]]] = []
    out_ref: str | None = None
    for raw in netlist.strip().splitlines():
        line = raw.strip()
        if not line:
            continue
        lhs, rhs = (part.strip() for part in line.split("=", 1))
        if lhs == "out":
            out_ref = rhs.strip()
            continue
        parts = rhs.split()
        gate_defs.append((lhs, parts[0], tuple(parts[1:])))
    if out_ref is None:
        raise ValueError("netlist has no out line")
    return gate_defs, out_ref


def cse_optimize(netlist: str, n: int) -> tuple[str, int]:
    """A cheap, dumb, value-preserving common-subexpression-elimination pass.

    This is NOT a solver: it never searches for a smaller circuit, it only merges gates
    that are EXACTLY, provably identical Boolean functions. Every value used to decide that
    is computed by calling assay.verify.evaluate_bitparallel itself on a truncated prefix of
    the netlist -- never a second, hand-rolled evaluator -- so "what a netlist computes"
    here always means exactly what the real verifier says it means. Constant folding,
    duplicate-subterm elimination, NOT-NOT collapse, absorption, and De Morgan-equivalent
    forms all fall out as special cases of ONE rule: two gates with the same truth-table
    column ARE the same function, so every later reference to the second one can point at
    the first instead.

    Returns (optimized_netlist, gate_count). Dead-code-eliminates anything left unreachable
    from `out` after merging. Never claims minimality -- if nothing merges, the input is
    returned as-is (mapped through the same code path, so callers get one contract either
    way).
    """
    gate_defs, out_ref = _parse_gate_defs(netlist)

    def value_of(ref: str) -> int:
        return evaluate_bitparallel(f"out = {ref}\n", n)

    canonical: dict[int, str] = {value_of("0"): "0", value_of("1"): "1"}
    for i in range(n):
        xi = f"x{i}"
        canonical.setdefault(value_of(xi), xi)

    alias: dict[str, str] = {}
    kept_lines: list[str] = []
    for gid, op, operands in gate_defs:
        sub_operands = tuple(alias.get(o, o) for o in operands)
        line = f"{gid} = {op} {' '.join(sub_operands)}"
        prefix = "\n".join([*kept_lines, line, f"out = {gid}"]) + "\n"
        value = evaluate_bitparallel(prefix, n)
        if value in canonical:
            alias[gid] = canonical[value]
        else:
            canonical[value] = gid
            kept_lines.append(line)

    final_out = alias.get(out_ref, out_ref)

    by_gid: dict[str, str] = {}
    for line in kept_lines:
        gid, rest = (part.strip() for part in line.split("=", 1))
        by_gid[gid] = rest

    needed: set[str] = set()
    stack = [final_out]
    while stack:
        ref = stack.pop()
        if ref in needed or ref not in by_gid:
            continue
        needed.add(ref)
        stack.extend(by_gid[ref].split()[1:])

    final_lines = [line for line in kept_lines if line.split(" = ", 1)[0] in needed]
    optimized = ("\n".join([*final_lines, f"out = {final_out}"]) + "\n") if final_lines else f"out = {final_out}\n"
    return optimized, len(final_lines)


# ---------------------------------------------------------------------------------------
# plant(): the generator contract -- reject and resample until the margin is PROVEN
# ---------------------------------------------------------------------------------------

MIN_MARGIN = 3


@dataclass(frozen=True)
class PlantedInstance:
    """The shipped result of `plant()`. `witness_netlist` (C, defining B) and
    `witness_cse_netlist` (C', proving margin) are PRIVATE -- `public()` is the only view
    a solver is meant to see: n, family_id (used only to look up the hint text), the truth
    table, the published bound B, and the hint. Never the netlists, never the seed."""

    n: int
    family_id: str
    truth_table: int
    bound: int
    hint: str
    margin: int
    witness_netlist: str
    witness_cse_netlist: str

    def public(self) -> dict:
        return {
            "n": self.n,
            "family_id": self.family_id,
            "truth_table": self.truth_table,
            "bound": self.bound,
            "hint": self.hint,
        }


class PlantExhausted(RuntimeError):
    """Raised when `plant()` could not find a margin>=min_margin instance for a family
    within max_attempts resamples. A signal to redesign the family's parameters, not
    something a caller should silently paper over by lowering min_margin."""


def sample_meeting_margin(
    family: Family,
    n: int,
    rng: random.Random,
    min_margin: int = MIN_MARGIN,
    max_attempts: int = 500,
) -> tuple[Circuit, int, str, int, int]:
    """The shared filtering policy behind `plant()`, exposed at the Circuit level (not
    just PlantedInstance) so a caller that needs the private ground truth (e.g.
    assay/analysis/plant_recovery.py's cofactor-vs-ground-truth check) can attack EXACTLY
    the population that actually ships, rather than the raw unfiltered generator -- a
    low-margin reject never ships, so grading an attack against it would be grading
    something a solver never sees.

    Returns (circuit, truth_table, cse_netlist, cse_count, margin) for the first sample
    that: (a) is not a degenerate constant-0/constant-1 function, (b) has a CSE-proven
    margin >= min_margin, and (c) verifies the CSE netlist against the exact truth table.
    Raises PlantExhausted after max_attempts, same contract as plant().
    """
    total_bits = 1 << n
    full_mask = (1 << total_bits) - 1
    for _ in range(max_attempts):
        circuit = family.sample(n, rng)
        truth_table = evaluate_bitparallel(circuit.netlist, n)
        if truth_table in (0, full_mask):
            continue
        cse_netlist, cse_count = cse_optimize(circuit.netlist, n)
        margin = circuit.gate_count - cse_count
        if margin < min_margin:
            continue
        check = verify_netlist(cse_netlist, truth_table, n)
        if not check.correct:
            continue
        return circuit, truth_table, cse_netlist, cse_count, margin
    raise PlantExhausted(
        f"family {family.family_id!r} n={n}: no margin>={min_margin} instance found in {max_attempts} attempts"
    )


def plant(
    family_id: str,
    n: int,
    rng: random.Random,
    min_margin: int = MIN_MARGIN,
    max_attempts: int = 500,
) -> PlantedInstance:
    """Sample from `family_id` until the generation-time CSE pass PROVES margin >=
    min_margin against the *published* naive bound B, or give up after max_attempts.

    Every accepted instance is cross-checked against assay.verify.verify twice: once
    implicitly (the truth table IS whatever the naive circuit C evaluates to, via
    evaluate_bitparallel), and once explicitly by sample_meeting_margin, confirming the
    CSE-optimized C' still matches that exact truth table on all 2^n inputs before it is
    trusted as the proof of margin. If cse_optimize ever produced something wrong, this
    instance is discarded and resampled rather than shipped -- fail closed, not "trust
    the optimizer's own count."

    Also rejects a DEGENERATE truth table (constant 0 or constant 1 across all 2^n rows):
    random XOR-of-monomial sampling can occasionally cancel to a constant (e.g. two
    identical monomials drawn by chance XOR to nothing) -- cse_optimize would correctly
    report a huge margin for that (the trivial 0-gate `out = 0` beats any naive B), but a
    constant function is zero-information for a solver ("guess 0") and not a fair test of
    gate-count minimization skill, so it never ships.
    """
    family = get_family(family_id)
    circuit, truth_table, cse_netlist, cse_count, margin = sample_meeting_margin(
        family, n, rng, min_margin=min_margin, max_attempts=max_attempts
    )
    return PlantedInstance(
        n=n,
        family_id=family_id,
        truth_table=truth_table,
        bound=circuit.gate_count,
        hint=family.hint(circuit),
        margin=margin,
        witness_netlist=circuit.netlist,
        witness_cse_netlist=cse_netlist,
    )


def trivial_dnf_gate_count(n: int, truth_table: int) -> int:
    """Size of the canonical sum-of-products circuit for `truth_table` over n variables --
    NOT a plant, just a same-format comparison point so the shrink a plant's bound B (or its
    margin) represents is visible against the naive fallback every solver always has for
    free. Shares negated-literal wires across terms (the bare minimum any real DNF compiler
    would do) but does not share whole product terms across rows."""
    total_bits = 1 << n
    true_rows = [i for i in range(total_bits) if (truth_table >> i) & 1]
    if not true_rows:
        return 0  # `out = 0`, zero gate-definition lines

    b = _NetlistBuilder(n)
    literal_cache: dict[tuple[int, int], str] = {}

    def literal(var_idx: int, bit: int) -> str:
        key = (var_idx, bit)
        if key not in literal_cache:
            x = f"x{var_idx}"
            literal_cache[key] = x if bit else b.gate("NOT", x)
        return literal_cache[key]

    term_refs = []
    for row in true_rows:
        lits = [literal(j, (row >> j) & 1) for j in range(n)]
        term_refs.append(_and_chain(b, lits) if len(lits) > 1 else lits[0])

    ref = term_refs[0]
    for t in term_refs[1:]:
        ref = b.gate("OR", ref, t)
    return b.gate_count
