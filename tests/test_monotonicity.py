import pytest

from assay.analysis.schema import Elicitation, LadderRow, VerifierMismatch
from assay.analysis.monotonicity import (
    find_violations,
    generate_synthetic_ladder,
    violations_per_instance,
)


_V1 = "1" * 64
_V2 = "2" * 64


def _row(instance_id, model, price, gate_count, bound=100, solved=True, verifier_digest=_V1):
    return LadderRow(
        instance_id=instance_id, n=8, model=model,
        elicitation=Elicitation(scaffold="cot", k=1, tools=False),
        price_tier_usd=price, compute_core_seconds=price * 1000.0 + 1.0,
        best_gate_count=gate_count if solved else None,
        bound=bound, verifier_digest=verifier_digest, date="2026-07-16", solved=solved,
    )


# --------------------------------------------------------------------------- #
# find_violations: hand-built cases
# --------------------------------------------------------------------------- #

def test_no_violation_on_strictly_improving_sequence():
    rows = [_row("i0", "m0", 1, 50), _row("i0", "m0", 5, 40), _row("i0", "m0", 25, 30)]
    assert find_violations(rows) == []


def test_no_violation_on_ties():
    rows = [_row("i0", "m0", 1, 50), _row("i0", "m0", 5, 50), _row("i0", "m0", 25, 50)]
    assert find_violations(rows) == []


def test_single_violation_detected():
    rows = [_row("i0", "m0", 1, 50), _row("i0", "m0", 5, 60), _row("i0", "m0", 25, 45)]
    violations = find_violations(rows)
    assert len(violations) == 1
    v = violations[0]
    assert v.instance_id == "i0"
    assert v.price_tier_usd == 5
    assert v.effective_gate_count == 60
    assert v.prior_best == 50


def test_recovers_after_violation_relative_to_running_best_not_immediate_prior():
    # tier1=50 (best=50), tier2=60 (violation vs 50), tier3=55 (still a violation
    # vs running best 50, even though it improved relative to tier2's 60).
    rows = [_row("i0", "m0", 1, 50), _row("i0", "m0", 5, 60), _row("i0", "m0", 25, 55)]
    violations = find_violations(rows)
    assert len(violations) == 2
    assert [v.price_tier_usd for v in violations] == [5, 25]
    assert violations[1].prior_best == 50  # compared against running best, not tier2's 60


def test_unsolved_row_falls_back_to_bound_for_comparison():
    rows = [
        _row("i0", "m0", 1, gate_count=10, bound=100),   # beats bound, effective=10
        _row("i0", "m0", 5, gate_count=None, bound=100, solved=False),  # effective=bound=100 -> violation
    ]
    violations = find_violations(rows)
    assert len(violations) == 1
    assert violations[0].effective_gate_count == 100
    assert violations[0].prior_best == 10


def test_different_instances_and_models_are_independent():
    rows = [
        _row("i0", "m0", 1, 50), _row("i0", "m0", 5, 60),   # violation
        _row("i0", "m1", 1, 50), _row("i0", "m1", 5, 40),   # fine
        _row("i1", "m0", 1, 50), _row("i1", "m0", 5, 40),   # fine
    ]
    violations = find_violations(rows)
    assert len(violations) == 1
    assert violations[0].model == "m0"
    assert violations[0].instance_id == "i0"


def test_verifier_mismatch_raises():
    rows = [
        _row("i0", "m0", 1, 50, verifier_digest=_V1),
        _row("i0", "m0", 5, 60, verifier_digest=_V2),
    ]
    with pytest.raises(VerifierMismatch):
        find_violations(rows)


def test_empty_rows_no_violations():
    assert find_violations([]) == []


# --------------------------------------------------------------------------- #
# violations_per_instance
# --------------------------------------------------------------------------- #

def test_violations_per_instance_counts_and_rate():
    rows = [
        _row("i0", "m0", 1, 50), _row("i0", "m0", 5, 60),   # 1 violation / 1 comparable step
        _row("i0", "m1", 1, 50), _row("i0", "m1", 5, 40),   # 0 / 1
        _row("i1", "m0", 1, 50), _row("i1", "m0", 5, 40),   # 0 / 1
    ]
    result = violations_per_instance(rows)
    assert result["i0"]["violations"] == 1
    assert result["i0"]["comparable_steps"] == 2
    assert result["i0"]["rate"] == pytest.approx(0.5)
    assert result["i1"]["violations"] == 0
    assert result["i1"]["comparable_steps"] == 1
    assert result["i1"]["rate"] == 0.0


# --------------------------------------------------------------------------- #
# THE EVAL: exact recovery of a planted violation rate
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("violation_rate", [0.0, 0.10, 0.25, 0.5])
def test_recovers_planted_violation_rate_exactly(violation_rate):
    rows, truth = generate_synthetic_ladder(
        n_instances=20, n_models=5, price_tiers=[1, 5, 25, 100, 500],
        violation_rate=violation_rate, seed=3,
    )
    violations = find_violations(rows)
    assert len(violations) == truth["n_planted_violations"]

    detected_positions = {
        (
            int(v.instance_id.split("-")[1]),
            int(v.model.split("-")[1]),
            [1, 5, 25, 100, 500].index(v.price_tier_usd),
        )
        for v in violations
    }
    assert detected_positions == truth["violation_positions"]


def test_planted_rate_is_exact_fraction_of_comparable_steps():
    rows, truth = generate_synthetic_ladder(
        n_instances=20, n_models=5, price_tiers=[1, 5, 25, 100], violation_rate=0.1, seed=1,
    )
    n_comparable = 20 * 5 * 3  # (n_tiers - 1) comparable steps per (instance, model)
    assert truth["n_comparable_steps"] == n_comparable
    assert truth["n_planted_violations"] == round(0.1 * n_comparable)


def test_violations_per_instance_matches_planted_total():
    rows, truth = generate_synthetic_ladder(
        n_instances=15, n_models=6, price_tiers=[1, 10, 100], violation_rate=0.2, seed=9,
    )
    per_instance = violations_per_instance(rows)
    total = sum(v["violations"] for v in per_instance.values())
    assert total == truth["n_planted_violations"]
