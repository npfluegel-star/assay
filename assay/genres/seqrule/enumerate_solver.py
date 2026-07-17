"""Genre B's classical baseline -- the positive control.

`enumerator_solve` is brute force over the DSL's quotient (assay.genres.seqrule.semantics):
filter every quotient representative down to the ones consistent with ALL k examples, then
read off the (unique, by generate.py's well-posedness check) test output those consistent
programs agree on. It never looks at "which hypothesis fit first" or "which hypothesis is
shortest" -- it only ever asks "which hypotheses fit everything I was shown" -- so a decoy
that stops fitting at example k is simply not in the consistent set once all k examples are
in hand. It ENUMERATES; it does not fixate.

THE CRITICAL PROPERTY -- the entire reason Genre B exists as an instrument: because this
solver checks consistency against every example (not a prefix of them), it is structurally
immune to generate.py's decoy trap. Feed it a decoy_on instance or its decoy_off twin and it
must return the identical answer both times -- the ablation delta this genre measures, run
against the enumerator itself, must land at exactly 0. test_seqrule_enumerate_solver.py's
`test_ablation_delta_is_exactly_zero_across_matched_pairs` is the actual falsifiable check on
that; this docstring is not the check.

If that delta were ever nonzero, every downstream number this genre produces (every other
solver's delta, compared against this baseline) would be uninterpretable -- there would be no
way to tell "this model fixated on the decoy" apart from "the ablation itself leaks
information between decoy_on and decoy_off." That failure mode is this module's entire reason
to exist, which is why it gets its own dedicated test rather than being folded into
generate.py's tests.
"""

from __future__ import annotations

from assay.genres.seqrule.dsl import Program, apply
from assay.genres.seqrule.generate import Example, Instance, MAX_DEPTH, quotient_representatives

__all__ = [
    "NoConsistentProgram",
    "AmbiguousInstance",
    "enumerator_solve",
    "enumerator_solve_instance",
]


class NoConsistentProgram(RuntimeError):
    """Raised when no quotient representative fits every example. On a well-posed instance
    from generate.py this never fires (R itself is always in the quotient and always fits its
    own examples) -- a real hit here means the caller handed the enumerator examples that
    didn't actually come from a single DSL program at this max_depth, which is a caller bug,
    not something for this module to paper over."""


class AmbiguousInstance(RuntimeError):
    """Raised when more than one test output is reachable across the consistent programs --
    i.e. the instance was not well-posed (see generate.py's `_is_well_posed`, which exists
    precisely so this exception is never actually reached on a shipped instance)."""


def enumerator_solve(
    examples: tuple[Example, ...],
    test_input: tuple[int, ...],
    *,
    reps: list[Program] | None = None,
    max_depth: int = MAX_DEPTH,
) -> tuple[int, ...]:
    """Return the test output every quotient representative consistent with `examples` agrees
    on. Raises NoConsistentProgram / AmbiguousInstance rather than silently guessing if that
    agreement doesn't hold -- see the exception docstrings above for when each fires (never,
    on a well-posed generate.py instance).
    """
    if reps is None:
        reps = quotient_representatives(max_depth)
    consistent = [p for p in reps if all(apply(p, ex.input) == ex.output for ex in examples)]
    if not consistent:
        raise NoConsistentProgram(
            f"no quotient representative at max_depth={max_depth} fits all {len(examples)} examples"
        )
    outputs = {apply(p, test_input) for p in consistent}
    if len(outputs) != 1:
        raise AmbiguousInstance(
            f"{len(consistent)} consistent programs disagree on the test output "
            f"({len(outputs)} distinct answers) -- instance was not well-posed"
        )
    return next(iter(outputs))


def enumerator_solve_instance(instance: Instance, *, reps: list[Program] | None = None) -> tuple[int, ...]:
    """Convenience wrapper over `Instance` -- solves using only the public view (examples +
    test input), exactly what a real solver is handed. Never reads instance.rule/decoy."""
    return enumerator_solve(instance.examples, instance.test_input, reps=reps)
