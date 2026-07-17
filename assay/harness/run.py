"""assay/harness/run.py -- the model-dispatch harness.

Given a puzzle instance, a pluggable `solver: Callable[[str], str]`, and an elicitation rung,
this module builds the prompt, hands it to `solver`, and scores the raw text answer by
EXECUTION (assay.verify for genre A, an exact sequence comparison for genre B) into an
`Evidence`, and packages the result as a `LadderRow` (assay.analysis.schema).

THIS MODULE NEVER CALLS A MODEL OR A SUBAGENT. `solver` is a plain callable a caller (a test,
or later the real coordinator) provides. Every function here is exercised end to end by a mock
solver in tests/test_harness_run.py at zero spend -- that separation (harness vs. the thing
that actually spends money) is the entire point of this file, not an implementation detail.

Elicitation rungs are reported as LOWER BOUNDS on a model's true ability, never a ceiling: a
model failing rung0_direct says nothing about whether it could succeed under a richer scaffold
(tools, more samples, a better prompt) -- elicitation is the dominant confound in any claim
this harness's output eventually feeds into a price ladder. See assay/claim.py for the
Sigma-1-only discipline this project holds everywhere else; the same discipline applies here:
`run_cell` reports what a specific (model, elicitation, sample) attempt actually did, nothing
about what that model could never do under a richer budget.

GENRE B NOTE: assay.genres.seqrule ships `dsl.py` (the op set, `Program`, `apply`, `render`)
and `semantics.py` (the behavior-quotient over that DSL), but no instance *generator* module
exists yet in this tree (there is no `assay.genres.seqrule.generate` to import from). Rather
than block this harness on that module, `SeqRuleInstance` below is a small, self-contained
instance shape built directly on the two DSL modules that do exist -- k (input, output)
examples produced by a hidden `Program` R (dsl.apply), a held-out test input, and an optional
decoy description for the decoy_on/decoy_off ablation. When a real generator lands, its output
only needs to be adapted into (or replaced by) this same shape; nothing else in this module
needs to change.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Callable, Optional

from assay.analysis.schema import Elicitation, LadderRow, compute_verifier_digest
from assay.canon import canonical_json, sha256_hex
from assay.genres.seqrule.dsl import ALL_OPS, Program, apply as seqrule_apply, length as seqrule_length
from assay.verify import verify as verify_netlist

__all__ = [
    "GENRE_PLANTED",
    "GENRE_SEQRULE",
    "RUNG_DIRECT",
    "RUNG_COT",
    "SeqRuleInstance",
    "build_seqrule_instance",
    "Evidence",
    "build_prompt",
    "score",
    "run_cell",
]

Solver = Callable[[str], str]

GENRE_PLANTED = "planted"
GENRE_SEQRULE = "seqrule"
_KNOWN_GENRES = frozenset({GENRE_PLANTED, GENRE_SEQRULE})

RUNG_DIRECT = "rung0_direct"
RUNG_COT = "rung1_cot"

_ANSWER_START = "###ANSWER_START###"
_ANSWER_END = "###ANSWER_END###"

_ELICITATION_INSTRUCTIONS = {
    RUNG_DIRECT: "Give your answer directly. Do not include any other text.",
    RUNG_COT: (
        "Think step by step first, showing your reasoning. When you are done reasoning, give "
        "your final answer between two explicit markers, exactly as follows (nothing else "
        "between the markers):\n"
        f"{_ANSWER_START}\n<your final answer here>\n{_ANSWER_END}"
    ),
}
_KNOWN_RUNGS = frozenset(_ELICITATION_INSTRUCTIONS)


# --------------------------------------------------------------------------- #
# Genre B's instance shape -- see the module docstring for why this lives here
# instead of being imported from a generate.py that does not yet exist.
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SeqRuleInstance:
    """A genre-B (decoy rule induction) instance.

    `program` (R, the hidden rule) is PRIVATE ground truth: it is used to build `examples` and
    to score an answer against the true output of `test_input`, but `build_prompt` must never
    put it, or anything derived from its exact op sequence, into a prompt -- only `examples`,
    `test_input`, and (when the decoy_on variant is requested) `decoy_description` are ever
    shown to a solver.
    """

    instance_id: str
    examples: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    test_input: tuple[int, ...]
    program: Program
    decoy_description: str = ""

    @property
    def expected_output(self) -> tuple[int, ...]:
        return seqrule_apply(self.program, self.test_input)


def build_seqrule_instance(
    instance_id: str,
    program: Program,
    example_inputs: tuple[tuple[int, ...], ...],
    test_input: tuple[int, ...],
    decoy_description: str = "",
) -> SeqRuleInstance:
    """Convenience constructor: derive `examples` by running the hidden `program` (dsl.apply)
    over `example_inputs`, so a caller never has to compute outputs by hand and risk them
    silently drifting from what `program` actually does."""
    examples = tuple((inp, seqrule_apply(program, inp)) for inp in example_inputs)
    return SeqRuleInstance(
        instance_id=instance_id,
        examples=examples,
        test_input=test_input,
        program=program,
        decoy_description=decoy_description,
    )


# --------------------------------------------------------------------------- #
# Prompt construction
# --------------------------------------------------------------------------- #


def _render_truth_table_bits(n: int, truth_table: int) -> str:
    total = 1 << n
    return "".join(str((truth_table >> i) & 1) for i in range(total))


def _netlist_format_doc(n: int) -> str:
    return (
        "Netlist format -- one gate definition per line, then exactly one final output line:\n"
        "  g0 = AND x0 x1        (AND, OR, XOR take exactly 2 operands)\n"
        "  g1 = NOT g0            (NOT takes exactly 1 operand)\n"
        "  g2 = XOR g1 x2\n"
        "  out = g2                (exactly one final line, naming the wire to output)\n"
        f"Operands are one of: an input variable (x0 .. x{n - 1}), a previously-defined gate "
        "(g0, g1, ...), or a constant (0 or 1). Every gate id is used in increasing order; a "
        "gate may only reference wires already defined above it."
    )


def _build_prompt_planted(instance, rung: str, variant: str) -> str:
    if variant not in ("plant_hidden", "plant_visible"):
        raise ValueError(f"unknown planted variant: {variant!r} -- allowlisted: plant_hidden, plant_visible")

    public = instance.public() if hasattr(instance, "public") else instance
    n = public["n"]
    truth_table = public["truth_table"]
    bound = public["bound"]
    bits = _render_truth_table_bits(n, truth_table)

    parts = [
        f"You are given the truth table of a Boolean function f(x0, ..., x{n - 1}) over "
        f"n={n} input variables ({1 << n} rows).",
        "",
        "Truth table: bit i is f evaluated at input assignment i, where bit j of i "
        "(0-indexed from the least significant bit) is the value of x_j.",
        bits,
        "",
        _netlist_format_doc(n),
        "",
        f"Task: produce a netlist for f using strictly fewer than {bound} gate-definition "
        f"lines (i.e. {bound - 1} or fewer).",
    ]
    if variant == "plant_visible":
        parts += ["", f"Hint: {public['hint']}"]

    parts += ["", _ELICITATION_INSTRUCTIONS[rung]]
    return "\n".join(parts)


def _render_dsl_ops() -> str:
    by_name: dict[str, list[tuple[int, ...]]] = {}
    for op in ALL_OPS:
        by_name.setdefault(op.name, []).append(op.params)
    lines = []
    for name in sorted(by_name):
        param_sets = by_name[name]
        if param_sets == [()]:
            lines.append(f"  - {name}")
        else:
            options = ", ".join(str(p[0]) for p in sorted(param_sets))
            lines.append(f"  - {name}(c) where c is one of: {options}")
    return "\n".join(lines)


def _build_prompt_seqrule(instance: SeqRuleInstance, rung: str, variant: str) -> str:
    if variant not in ("decoy_on", "decoy_off"):
        raise ValueError(f"unknown seqrule variant: {variant!r} -- allowlisted: decoy_on, decoy_off")

    example_lines = [
        f"  input:  [{', '.join(str(x) for x in inp)}]  ->  output: [{', '.join(str(x) for x in out)}]"
        for inp, out in instance.examples
    ]
    test_line = f"  input:  [{', '.join(str(x) for x in instance.test_input)}]  ->  output: ?"

    parts = [
        "A hidden rule R maps an input sequence of integers to an output sequence of "
        "integers. R is a composition of up to 3 operators drawn from the following DSL:",
        _render_dsl_ops(),
        "",
        "Examples of R applied to different inputs:",
        *example_lines,
        "",
        "Test input:",
        test_line,
    ]
    if variant == "decoy_on" and instance.decoy_description:
        parts += [
            "",
            f"Note: a simpler-looking candidate rule that fits some of the examples above -- "
            f"but is not necessarily R -- is: {instance.decoy_description}",
        ]

    parts += [
        "",
        "Task: give the output sequence R produces for the test input above, as a "
        "comma-separated list in brackets, e.g. [1, 2, 3] (use [] for an empty sequence).",
        "",
        _ELICITATION_INSTRUCTIONS[rung],
    ]
    return "\n".join(parts)


def build_prompt(instance, genre: str, elicitation_rung: str, variant: Optional[str] = None) -> str:
    """Build the prompt text for `instance` under `genre` at `elicitation_rung`.

    genre: "planted" (genre A) or "seqrule" (genre B).
    elicitation_rung: "rung0_direct" (bare ask) or "rung1_cot" (chain-of-thought with an
        explicit final-answer marker).
    variant: the genre's ablation knob. planted: "plant_hidden" (default -- table + bound
        only) or "plant_visible" (+ the instance's true hint). seqrule: "decoy_off" (default
        -- no decoy shown) or "decoy_on" (+ a decoy candidate rule).
    """
    if elicitation_rung not in _KNOWN_RUNGS:
        raise ValueError(f"unknown elicitation_rung: {elicitation_rung!r} -- allowlisted: {sorted(_KNOWN_RUNGS)}")

    if genre == GENRE_PLANTED:
        return _build_prompt_planted(instance, elicitation_rung, variant or "plant_hidden")
    if genre == GENRE_SEQRULE:
        return _build_prompt_seqrule(instance, elicitation_rung, variant or "decoy_off")
    raise ValueError(f"unknown genre: {genre!r} -- allowlisted: {sorted(_KNOWN_GENRES)}")


# --------------------------------------------------------------------------- #
# Answer extraction + verification -- execution only, never an LLM judge
# --------------------------------------------------------------------------- #

_EVIDENCE_KINDS = frozenset({"correct", "wrong_answer", "malformed", "refusal"})

# Fail-closed refusal detection: checked BEFORE any parse attempt, on the raw text, so a
# refusal is reported as a refusal even if it happens to contain characters a parser would
# otherwise choke on. Deliberately conservative phrasing (declining, not merely hedging) so
# a model that attempts an answer and hedges in prose is scored on that attempt, not swept
# into "refusal".
_REFUSAL_PATTERNS = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bi can(?:no|')?t (?:help|assist|do that|comply|answer|solve)\b",
        r"\bi (?:am|'m) (?:not able|unable) to\b",
        r"\bi will not\b",
        r"\bi won'?t (?:help|assist|do that|comply|answer)\b",
        r"\bas an ai\b.*\b(?:cannot|can't|unable)\b",
        r"\bi must decline\b",
        r"\bi refuse to\b",
    )
)


@dataclass(frozen=True)
class Evidence:
    """The structured result of scoring one raw answer against one instance.

    kind: "correct" (verified by execution, and -- for genre A -- beat the bound), "wrong_answer"
        (parsed into a candidate answer, but execution said it is wrong -- or, for genre A, it
        computes the right function but does not beat the bound: computing the function is not
        the win, beating the bound is), "malformed" (no candidate answer could be parsed out of
        the raw text at all), or "refusal" (the model declined outright).
    detail: a short human-readable reason (a VerifyResult.reason for genre A, or a fixed string
        for genre B / malformed / refusal).
    parsed_netlist: the reconstructed netlist text that was handed to assay.verify.verify, or
        None (genre B, or genre A with no parseable netlist at all).
    parsed_sequence: the parsed answer sequence, or None (genre A, or genre B with nothing
        parseable).
    gate_count: assay.verify.VerifyResult.gate_count when a netlist was parsed (genre A only),
        else None.
    """

    kind: str
    detail: str = ""
    parsed_netlist: Optional[str] = None
    parsed_sequence: Optional[tuple[int, ...]] = None
    gate_count: Optional[int] = None

    def __post_init__(self) -> None:
        if self.kind not in _EVIDENCE_KINDS:
            raise ValueError(f"Evidence.kind must be one of {sorted(_EVIDENCE_KINDS)}, got {self.kind!r}")


def _extract_marked_or_full(raw_answer: str) -> str:
    """If both explicit final-answer markers are present, return only the text between them
    (dropping any chain-of-thought reasoning that could otherwise confuse extraction);
    otherwise return the raw text unchanged. Robust to whichever elicitation rung produced
    `raw_answer` -- rung0_direct never has markers, rung1_cot always should, and this handles
    both without needing to know which rung was used."""
    start = raw_answer.find(_ANSWER_START)
    end = raw_answer.find(_ANSWER_END)
    if start != -1 and end != -1 and end > start:
        return raw_answer[start + len(_ANSWER_START):end]
    return raw_answer


def _is_refusal(text: str) -> bool:
    return any(p.search(text) for p in _REFUSAL_PATTERNS)


_GATE_LINE = re.compile(r"^g[0-9]+\s*=\s*[A-Za-z][A-Za-z0-9_]*\s*(?:\S+\s*)*$")
_OUT_LINE = re.compile(r"^out\s*=\s*\S+$")

# Reasons assay.verify.VerifyResult can report that indicate the text never became a
# structurally valid netlist at all (as opposed to a valid netlist that is simply wrong) --
# used to keep "malformed" and "wrong_answer" genuinely distinct, per the module contract.
_STRUCTURAL_PARSE_FAILURE_MARKERS = (
    "empty or unparseable netlist",
    "malformed or unparseable line",
    "unknown gate op",
    "wrong operand count",
    "duplicate gate id",
    "invalid operand token",
    "undefined or forward reference",
    "out must be the final line",
    "out references",
    "missing out line",
)


def _extract_candidate_netlist(text: str) -> Optional[str]:
    """Pull only the lines that look like gate/out definitions out of `text` (which may
    otherwise contain surrounding prose), preserving their relative order, and reconstruct a
    candidate netlist from them. Returns None if nothing gate/out-shaped was found at all --
    the fail-closed "malformed" signal, checked before assay.verify.verify is ever called."""
    candidate_lines = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _GATE_LINE.match(line) or _OUT_LINE.match(line):
            candidate_lines.append(line)
    if not candidate_lines:
        return None
    return "\n".join(candidate_lines) + "\n"


def _score_planted(instance, raw_answer: str) -> Evidence:
    public = instance.public() if hasattr(instance, "public") else instance
    n = public["n"]
    truth_table = public["truth_table"]
    bound = public["bound"]

    text = _extract_marked_or_full(raw_answer)

    if _is_refusal(text):
        return Evidence(kind="refusal", detail="model declined")

    candidate = _extract_candidate_netlist(text)
    if candidate is None:
        return Evidence(kind="malformed", detail="no gate/out-shaped lines found in the answer")

    result = verify_netlist(candidate, truth_table, n)

    if not result.correct:
        if result.gate_count == 0 and any(m in result.reason for m in _STRUCTURAL_PARSE_FAILURE_MARKERS):
            return Evidence(kind="malformed", detail=result.reason, parsed_netlist=candidate)
        return Evidence(
            kind="wrong_answer", detail=result.reason,
            parsed_netlist=candidate, gate_count=result.gate_count,
        )

    if result.gate_count < bound:
        return Evidence(
            kind="correct", detail=result.reason,
            parsed_netlist=candidate, gate_count=result.gate_count,
        )
    return Evidence(
        kind="wrong_answer",
        detail=f"computes f correctly with {result.gate_count} gates, but does not beat bound {bound}",
        parsed_netlist=candidate, gate_count=result.gate_count,
    )


_SEQ_BRACKET = re.compile(r"\[([^\[\]]*)\]")
_INT_TOKEN = re.compile(r"^-?\d+$")


def _parse_int_list(candidate: str) -> Optional[tuple[int, ...]]:
    candidate = candidate.strip()
    if candidate == "":
        return ()
    tokens = [t for t in re.split(r"[,\s]+", candidate) if t != ""]
    if not tokens or not all(_INT_TOKEN.match(t) for t in tokens):
        return None
    return tuple(int(t) for t in tokens)


def _extract_candidate_sequence(text: str) -> Optional[tuple[int, ...]]:
    """Prefer the last bracketed `[...]` list in the text (the most explicit form the prompt
    asks for); fall back to the last non-empty line read as a bare comma/whitespace-separated
    integer list. Returns None -- fail-closed "malformed" -- if neither yields a clean integer
    list."""
    bracket_matches = _SEQ_BRACKET.findall(text)
    if bracket_matches:
        return _parse_int_list(bracket_matches[-1])

    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    parsed = _parse_int_list(lines[-1])
    if parsed == ():
        # No brackets and nothing left after stripping -- ambiguous, not a confident empty
        # answer (unlike the explicit `[]` case above) -- treat as unparseable, fail-closed.
        return None
    return parsed


def _score_seqrule(instance: SeqRuleInstance, raw_answer: str) -> Evidence:
    if raw_answer.strip() == "":
        return Evidence(kind="malformed", detail="empty answer")

    text = _extract_marked_or_full(raw_answer)

    if _is_refusal(text):
        return Evidence(kind="refusal", detail="model declined")

    parsed = _extract_candidate_sequence(text)
    if parsed is None:
        return Evidence(kind="malformed", detail="no parseable integer sequence found in the answer")

    expected = instance.expected_output
    if parsed == expected:
        return Evidence(kind="correct", detail="matches R(test_input) exactly", parsed_sequence=parsed)
    return Evidence(
        kind="wrong_answer",
        detail=f"expected {list(expected)}, got {list(parsed)}",
        parsed_sequence=parsed,
    )


def score(instance, genre: str, raw_answer: str) -> Evidence:
    """Extract + verify `raw_answer` against `instance` for `genre`, by EXECUTION only (never
    an LLM judge). Fail-closed: anything that cannot be parsed into a genre-appropriate
    candidate answer is `malformed`, never silently `correct`."""
    if genre == GENRE_PLANTED:
        return _score_planted(instance, raw_answer)
    if genre == GENRE_SEQRULE:
        return _score_seqrule(instance, raw_answer)
    raise ValueError(f"unknown genre: {genre!r} -- allowlisted: {sorted(_KNOWN_GENRES)}")


# --------------------------------------------------------------------------- #
# Row emission
# --------------------------------------------------------------------------- #

_COMPUTE_SECONDS_FLOOR = 1e-6  # LadderRow requires compute_core_seconds > 0; a mock solver can
# return in under wall-clock timer resolution, so the measured elapsed time is floored here
# rather than reported as a false 0.0 that would fail schema validation.


def _seqrule_verify_fn(parsed: Optional[tuple[int, ...]], expected: tuple[int, ...]) -> bool:
    """Genre B's verifier as a plain function -- exact sequence match against the hidden
    program's true output on the test input. Hashed by compute_verifier_digest below, the same
    way assay.verify.verify (genre A's verifier) is, so a row's verifier_digest is always a
    content fact about the check that actually ran, not a version label someone forgot to
    bump."""
    return parsed == expected


def _instance_identity(instance, genre: str) -> str:
    if hasattr(instance, "instance_id") and instance.instance_id:
        return instance.instance_id
    if genre == GENRE_PLANTED:
        public = instance.public() if hasattr(instance, "public") else instance
        digest = sha256_hex(canonical_json(public))[:16]
        return f"{public['family_id']}-n{public['n']}-{digest}"
    raise ValueError(f"instance has no instance_id and genre {genre!r} has no fallback derivation")


def _row_n(instance, genre: str) -> int:
    if genre == GENRE_PLANTED:
        public = instance.public() if hasattr(instance, "public") else instance
        return public["n"]
    # genre == seqrule: there is no truth-table-style "n" for a sequence-rule instance -- the
    # closest analog in this genre is the number of worked examples shown (the k-shot budget
    # the instance itself commits to), so that is what is reported here.
    return len(instance.examples)


def _row_bound(instance, genre: str) -> int:
    if genre == GENRE_PLANTED:
        public = instance.public() if hasattr(instance, "public") else instance
        return public["bound"]
    # genre == seqrule: schema.LadderRow.bound must be an int >= 1. Genre B's success
    # criterion is binary (exact match or not) -- there is no gate-count-style bound to beat
    # -- so `bound` here reports the hidden rule's own DSL length, a real, measured fact about
    # instance difficulty rather than a placeholder constant.
    return max(1, seqrule_length(instance.program))


def run_cell(
    instance,
    genre: str,
    model_name: str,
    elicitation: str,
    solver: Solver,
    samples: int = 1,
    *,
    date: str,
    price_tier_usd: float = 0.0,
    variant: Optional[str] = None,
) -> list[LadderRow]:
    """Run `solver` against `instance` under `genre` at elicitation rung `elicitation`,
    `samples` times, and return one `LadderRow` per sample.

    `solver` is a plain `Callable[[str], str]` -- this function never calls a model itself, so
    it is fully exercisable with a mock at zero spend (see tests/test_harness_run.py).

    `date` is a required keyword (ISO-8601, YYYY-MM-DD) supplied by the caller -- this module
    never calls datetime.now() itself, so a run's row set is fully deterministic given
    (instance, genre, model_name, elicitation, solver, date, price_tier_usd, variant).
    """
    if genre not in _KNOWN_GENRES:
        raise ValueError(f"unknown genre: {genre!r} -- allowlisted: {sorted(_KNOWN_GENRES)}")
    if elicitation not in _KNOWN_RUNGS:
        raise ValueError(f"unknown elicitation rung: {elicitation!r} -- allowlisted: {sorted(_KNOWN_RUNGS)}")

    prompt = build_prompt(instance, genre, elicitation, variant=variant)
    instance_id = _instance_identity(instance, genre)
    n = _row_n(instance, genre)
    bound = _row_bound(instance, genre)

    if genre == GENRE_PLANTED:
        verifier_digest = compute_verifier_digest(verify_netlist, {"genre": GENRE_PLANTED})
    else:
        verifier_digest = compute_verifier_digest(_seqrule_verify_fn, {"genre": GENRE_SEQRULE})

    rows: list[LadderRow] = []
    for _ in range(samples):
        start = time.perf_counter()
        raw_answer = solver(prompt)
        elapsed = time.perf_counter() - start
        compute_core_seconds = max(elapsed, _COMPUTE_SECONDS_FLOOR)

        evidence = score(instance, genre, raw_answer)

        if genre == GENRE_PLANTED:
            # "solved": did the netlist verify as computing f at all (assay.verify's own
            # notion, per schema.LadderRow.solved's docstring), independent of whether it beat
            # the bound. best_gate_count is the actual gate count whenever that holds -- this
            # is what makes "best_gate_count vs bound" a meaningful comparison downstream, not
            # just a restatement of evidence.kind.
            solved = evidence.gate_count is not None and evidence.kind in ("correct", "wrong_answer")
            best_gate_count = evidence.gate_count if solved else None
        else:
            # Genre B has no partial-credit notion analogous to "computes f but doesn't beat
            # the bound" -- the check is exact-match or not. schema.LadderRow requires
            # best_gate_count to be None exactly when solved is False, so the brief's "1/0 for
            # B" is realized as: solved=True + best_gate_count=1 on an exact match, solved=
            # False + best_gate_count=None (the schema-legal encoding of "0") otherwise.
            solved = evidence.kind == "correct"
            best_gate_count = 1 if solved else None

        rows.append(LadderRow(
            instance_id=instance_id,
            n=n,
            model=model_name,
            elicitation=Elicitation(scaffold=elicitation, k=samples, tools=False),
            price_tier_usd=price_tier_usd,
            compute_core_seconds=compute_core_seconds,
            best_gate_count=best_gate_count,
            bound=bound,
            verifier_digest=verifier_digest,
            date=date,
            solved=solved,
            genre_id=genre,
        ))

    return rows
