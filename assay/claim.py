"""The Sigma-1 claim assay emits — and, by omission, everything it refuses to emit.

assay never asserts that no system will ever beat a given circuit on X (a Pi-1 claim: you'd
have to check every attempt over an unbounded, adversarially-searchable space — there is no
proof procedure for that).
Instead it emits a dated, priced, falsifiable claim:

    "no system beat bound B at <= $C, as of date D, under elicitation budget E."

The DEFINING property of everything in this module is negative: no field, method, or
serialization here may carry a hardness assertion. `Claim` only ever holds a bound that was
already met by a witness (the cook_report), a price, a date, and a description of the
elicitation budget that was tried. It says nothing about what could never be beaten.

That property is enforced TWICE, and the two enforcements are not interchangeable:

  1. tests/test_no_hardness_assertion.py's static AST-based scan of the package's *.py source
     (string literals and docstrings only — not identifiers, not comments). This catches
     hardness language a human wrote into a docstring or a hardcoded string literal. It CANNOT
     catch anything that only exists at runtime, because it never imports or runs the code --
     it just reads bytes off disk. This is the SECONDARY guard.
  2. The runtime scan in assay.guard (_scan_value_for_hardness / Claim's construction- and
     serialization-time validation). Every free-text surface a caller can populate --
     elicitation, cook_report, and anything nested inside them, arbitrarily deep, through
     dicts/lists/tuples -- is scanned against BANNED_PHRASES on every Claim() construction
     AND on every to_dict() call (construction alone is not enough: cook_report is a mutable
     dict, so a Claim built clean can still be mutated in place after the fact and the
     serialization-time scan is what catches that). This is the PRIMARY guard, because a
     hardness assertion can enter this module through DATA at runtime, not just through source
     a human wrote -- a static grep structurally cannot see that path.

The banned-phrase list and the recursive scanner themselves live in assay/guard.py, shared by
every module in the package with a free-text output surface -- see that module's docstring for
why the phrases are stored as concatenated tokens rather than literal strings.

Reused from keel (keel/keel/spec.py, keel/keel/verifier.py): small frozen dataclasses,
field(default_factory=...) for containers, and pinning a version constant that downstream
consumers can key their trust on (keel pins nothing analogous today, but the pattern of a
version string traveling with every verdict is lifted from keel's Evidence/Verdict shape).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from assay.guard import BANNED_PHRASES, HardnessAssertionError, _scan_value_for_hardness

__all__ = [
    "VERIFIER_VERSION",
    "HardnessAssertionError",
    "BANNED_PHRASES",
    "Instance",
    "PriceCurve",
    "Claim",
]

# Pinned so a Claim always carries the exact verifier build that produced its bound. Bump this
# any time verify.py's accept/reject semantics change; a Claim's bound is only as good as the
# verifier version that checked it.
VERIFIER_VERSION = "assay-verify/0.1.0"


@dataclass(frozen=True)
class Instance:
    """A random Boolean function on n variables, given as its 2^n-bit truth table.

    Existence of *some* circuit is free by construction (a DNF always exists); this only
    records the function being asked about, not any claim about how hard it is to shrink.
    """

    n: int
    truth_table: int  # bit i of truth_table = f(assignment i), for i in [0, 2^n)


@dataclass(frozen=True)
class PriceCurve:
    """The $ cost at each rung of an elicitation-budget ladder.

    Purely descriptive bookkeeping — e.g. (("gpt-5-mini", 0.40), ("gpt-5", 12.50), ("opus", 40.00)).
    assay does not interpret this as evidence of difficulty; it is just what was spent to reach
    the witness recorded in cook_report, at each rung tried.
    """

    rungs: tuple[tuple[str, float], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Claim:
    """"No system beat bound B at <= $C, as of date D, under elicitation budget E."

    Dated, priced, falsifiable, and degrades gracefully: when someone beats it, the claim is
    just wrong now and gets superseded — nothing here asserted it could never happen.
    """

    instance: Instance
    verifier_version: str
    bound: int  # best gate_count met by a witness verified at verifier_version, i.e. B
    price_curve: PriceCurve
    date: str  # ISO date D the claim was made
    elicitation: str  # free-text description of the budget E that was tried (no verdict implied)
    cook_report: dict[str, Any] = field(default_factory=dict)  # provenance of the witness behind `bound`

    def __post_init__(self) -> None:
        # Construction-time guard. Scans every field, recursively -- not just cook_report and
        # elicitation, everything -- via asdict(), which flattens Instance/PriceCurve into plain
        # dicts/tuples too so nothing nested escapes the walk. Fails closed: raises, does not
        # sanitize. See HardnessAssertionError and _scan_value_for_hardness in assay.guard.
        self._validate_no_hardness_assertion()

    def _validate_no_hardness_assertion(self) -> None:
        _scan_value_for_hardness(asdict(self), path="Claim")

    def to_dict(self) -> dict[str, Any]:
        """Flat, serializable rendering. Covered by tests/test_no_hardness_assertion.py — this
        must never be extended with a field or string that asserts unsolvability.

        Re-validates at serialization time, not just at construction: cook_report is a mutable
        dict, so a Claim built clean can still have its cook_report mutated in place afterward
        (frozen dataclasses only block attribute *reassignment*, not mutation of a mutable
        field's own contents) -- to_dict() is the last line of defense against that, and it is
        the actual output surface, so it is the one that must never leak.
        """
        self._validate_no_hardness_assertion()
        return {
            "instance": {"n": self.instance.n, "truth_table": self.instance.truth_table},
            "verifier_version": self.verifier_version,
            "bound": self.bound,
            "price_curve": list(self.price_curve.rungs),
            "date": self.date,
            "elicitation": self.elicitation,
            "cook_report": self.cook_report,
        }
