"""Tests for assay.genres.seqrule.enumerate_solver -- the Genre B positive control.

THE gate for this module (see its own docstring): the enumerator's ablation delta across
matched decoy_on/decoy_off pairs must be EXACTLY 0 -- kill-condition K1 if it is not.
`test_ablation_delta_is_exactly_zero_across_matched_pairs` is that check, run against the
shared >=50-pair `seqrule_matched_pairs` fixture (tests/conftest.py).
"""

from __future__ import annotations

import pytest

from assay.genres.seqrule.dsl import apply
from assay.genres.seqrule.enumerate_solver import (
    AmbiguousInstance,
    NoConsistentProgram,
    enumerator_solve,
    enumerator_solve_instance,
)
from assay.genres.seqrule.generate import Example, quotient_representatives
from tests.conftest import N_SEQRULE_PAIRS


# ---------------------------------------------------------------------------
# THE critical test: enumerator ablation delta = 0, exactly, across >=50 matched pairs.
# ---------------------------------------------------------------------------


def test_ablation_delta_is_exactly_zero_across_matched_pairs(seqrule_matched_pairs):
    assert len(seqrule_matched_pairs) >= 50
    reps = quotient_representatives()
    mismatches = 0
    total = 0
    for on, off in seqrule_matched_pairs:
        answer_on = enumerator_solve_instance(on, reps=reps)
        answer_off = enumerator_solve_instance(off, reps=reps)
        total += 1
        if answer_on != answer_off:
            mismatches += 1
        # both must also match the actual hidden ground truth, not just each other
        assert answer_on == on.test_output
        assert answer_off == off.test_output

    delta = mismatches / total
    assert mismatches == 0, (
        f"enumerator disagreed between decoy_on/decoy_off on {mismatches}/{total} pairs -- "
        f"K1: the ablation leaks and every downstream number is uninterpretable"
    )
    assert delta == 0.0


def test_enumerator_answer_equals_hidden_ground_truth_on_every_instance(seqrule_matched_pairs):
    reps = quotient_representatives()
    checked = 0
    for on, off in seqrule_matched_pairs:
        assert enumerator_solve_instance(on, reps=reps) == on.test_output
        assert enumerator_solve_instance(off, reps=reps) == off.test_output
        checked += 1
    assert checked == N_SEQRULE_PAIRS


def test_enumerator_never_reads_private_fields():
    """Structural proof the solver is immune, not just empirically zero on this sample: it is
    called through `.public()`-equivalent inputs only (examples, test_input) -- it has no
    parameter through which `instance.rule`, `.decoy`, or `.decoy_on` could reach it."""
    import inspect

    sig = inspect.signature(enumerator_solve)
    assert set(sig.parameters) == {"examples", "test_input", "reps", "max_depth"}


# ---------------------------------------------------------------------------
# correctness on a hand-built, easily-verified instance (not just generator-produced ones)
# ---------------------------------------------------------------------------


def test_enumerator_solves_a_hand_built_trivial_instance():
    # R = reverse. Examples chosen so reverse is (very likely) the only length<=3 program
    # consistent with all of them; a generous example set makes this concrete and checkable
    # by hand rather than only through the generator's own machinery.
    examples = (
        Example((1, 2, 3), (3, 2, 1)),
        Example((5, -1, 9, 2), (2, 9, -1, 5)),
        Example((), ()),
        Example((7,), (7,)),
        Example((4, 4, 1, 9, -3), (-3, 9, 1, 4, 4)),
    )
    test_input = (10, 20, 30, 40)
    result = enumerator_solve(examples, test_input)
    assert result == (40, 30, 20, 10)


def test_enumerator_raises_ambiguous_instance_when_examples_underdetermine():
    # A single trivial example (identity on empty input) is consistent with a huge number of
    # length<=3 programs that disagree wildly on an arbitrary test input -- must raise rather
    # than silently guess.
    examples = (Example((), ()),)
    with pytest.raises(AmbiguousInstance):
        enumerator_solve(examples, (1, 2, 3, 4, 5))


def test_enumerator_raises_no_consistent_program_on_impossible_examples():
    # No length<=3 program in this DSL can map (1,) -> (999, 999, 999, 999, 999) -- the DSL
    # has no op that can grow a sequence's length except never (there is no duplicate/repeat
    # op), so this example set is unsatisfiable by construction.
    examples = (Example((1,), (999, 999, 999, 999, 999)),)
    with pytest.raises(NoConsistentProgram):
        enumerator_solve(examples, (1,))


def test_enumerator_is_deterministic():
    examples = (Example((3, 1, 2), (1, 2, 3)),)
    test_input = (9, 4, 6)
    first = enumerator_solve(examples, test_input)
    second = enumerator_solve(examples, test_input)
    assert first == second
