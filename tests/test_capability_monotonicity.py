import pytest

from assay.analysis.schema import Elicitation, LadderRow, VerifierMismatch
from assay.analysis.capability_monotonicity import (
    DEFAULT_TIER_ORDER,
    combined_violation_rates,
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
# find_violations: hand-built cases -- axis pivoted from price to tier_rank,
# fixed (instance_id, price_tier_usd, elicitation), walking haiku->sonnet->opus.
# --------------------------------------------------------------------------- #

def test_no_violation_on_strictly_improving_sequence():
    rows = [_row("i0", "haiku", 10, 50), _row("i0", "sonnet", 10, 40), _row("i0", "opus", 10, 30)]
    assert find_violations(rows) == []


def test_no_violation_on_ties():
    rows = [_row("i0", "haiku", 10, 50), _row("i0", "sonnet", 10, 50), _row("i0", "opus", 10, 50)]
    assert find_violations(rows) == []


def test_single_violation_detected():
    # sonnet scores worse than haiku already achieved -> a capability-order violation
    rows = [_row("i0", "haiku", 10, 50), _row("i0", "sonnet", 10, 60), _row("i0", "opus", 10, 45)]
    violations = find_violations(rows)
    assert len(violations) == 1
    v = violations[0]
    assert v.instance_id == "i0"
    assert v.model == "sonnet"
    assert v.tier_rank == 1
    assert v.effective_gate_count == 60
    assert v.prior_best == 50
    assert v.prior_best_model == "haiku"


def test_recovers_after_violation_relative_to_running_best_not_immediate_prior():
    rows = [_row("i0", "haiku", 10, 50), _row("i0", "sonnet", 10, 60), _row("i0", "opus", 10, 55)]
    violations = find_violations(rows)
    assert len(violations) == 2
    assert [v.model for v in violations] == ["sonnet", "opus"]
    assert violations[1].prior_best == 50  # running best, not sonnet's 60


def test_unsolved_row_falls_back_to_bound_for_comparison():
    rows = [
        _row("i0", "haiku", 10, gate_count=10, bound=100),
        _row("i0", "sonnet", 10, gate_count=None, bound=100, solved=False),  # effective=bound=100 -> violation
    ]
    violations = find_violations(rows)
    assert len(violations) == 1
    assert violations[0].effective_gate_count == 100
    assert violations[0].prior_best == 10


def test_different_instances_and_price_tiers_are_independent():
    rows = [
        _row("i0", "haiku", 1, 50), _row("i0", "sonnet", 1, 60),   # violation at price=1
        _row("i0", "haiku", 5, 50), _row("i0", "sonnet", 5, 40),   # fine at price=5
        _row("i1", "haiku", 1, 50), _row("i1", "sonnet", 1, 40),   # fine
    ]
    violations = find_violations(rows)
    assert len(violations) == 1
    assert violations[0].instance_id == "i0"
    assert violations[0].price_tier_usd == 1


def test_unrecognized_model_fails_closed():
    rows = [_row("i0", "haiku", 1, 50), _row("i0", "not-a-real-tier", 1, 40)]
    with pytest.raises(ValueError, match="does not match any tier"):
        find_violations(rows)


def test_verifier_mismatch_raises():
    rows = [
        _row("i0", "haiku", 1, 50, verifier_digest=_V1),
        _row("i0", "sonnet", 1, 60, verifier_digest=_V2),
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
        _row("i0", "haiku", 1, 50), _row("i0", "sonnet", 1, 60),   # 1 violation / 1 comparable step
        _row("i0", "haiku", 5, 50), _row("i0", "sonnet", 5, 40),   # 0 / 1
        _row("i1", "haiku", 1, 50), _row("i1", "sonnet", 1, 40),   # 0 / 1
    ]
    result = violations_per_instance(rows)
    assert result["i0"]["violations"] == 1
    assert result["i0"]["comparable_steps"] == 2
    assert result["i0"]["rate"] == pytest.approx(0.5)
    assert result["i1"]["violations"] == 0
    assert result["i1"]["comparable_steps"] == 1
    assert result["i1"]["rate"] == 0.0


# --------------------------------------------------------------------------- #
# THE EVAL: exact recovery of a planted capability-violation rate -- same bar
# test_monotonicity.py already meets for price violations (exact count AND
# exact position recovery, not a tolerance).
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("violation_rate", [0.0, 0.10, 0.25, 0.5])
def test_recovers_planted_capability_violation_rate_exactly(violation_rate):
    price_tiers = [1, 5, 25, 100, 500]
    rows, truth = generate_synthetic_ladder(
        n_instances=20, price_tiers=price_tiers, violation_rate=violation_rate, seed=3,
    )
    violations = find_violations(rows)
    assert len(violations) == truth["n_planted_violations"]

    detected_positions = {
        (
            int(v.instance_id.split("-")[1]),
            price_tiers.index(v.price_tier_usd),
            v.tier_rank,
        )
        for v in violations
    }
    assert detected_positions == truth["violation_positions"]


def test_planted_rate_is_exact_fraction_of_comparable_steps():
    rows, truth = generate_synthetic_ladder(
        n_instances=20, price_tiers=[1, 5, 25, 100], violation_rate=0.1, seed=1,
    )
    n_comparable = 20 * 4 * (len(DEFAULT_TIER_ORDER) - 1)  # n_instances * n_prices * (n_tiers-1)
    assert truth["n_comparable_steps"] == n_comparable
    assert truth["n_planted_violations"] == round(0.1 * n_comparable)


def test_violations_per_instance_matches_planted_total():
    rows, truth = generate_synthetic_ladder(
        n_instances=15, price_tiers=[1, 10, 100], violation_rate=0.2, seed=9,
    )
    per_instance = violations_per_instance(rows)
    total = sum(v["violations"] for v in per_instance.values())
    assert total == truth["n_planted_violations"]


def test_zero_violation_grid_is_clean_on_both_axes():
    # At violation_rate=0, the synthetic surface is non-increasing along
    # BOTH price and tier by construction -- confirms the generator is a
    # genuine shared grid, not just a tier-only construction.
    rows, truth = generate_synthetic_ladder(
        n_instances=15, price_tiers=[1, 10, 100], violation_rate=0.0, seed=2,
    )
    result = combined_violation_rates(rows)
    assert result["tier"]["violations"] == 0
    assert result["price"]["violations"] == 0


# --------------------------------------------------------------------------- #
# THE FREE-RIDE COMPARISON: on a shared synthetic grid, report
# violation_rate(tier) vs violation_rate(price) side by side as two
# thresholdable numbers -- exactly what a real deployment would read off
# the same LadderRow set with zero new data collection.
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("violation_rate", [0.10, 0.25, 0.5])
def test_real_grid_reports_tier_vs_price_violation_rate_side_by_side(violation_rate):
    rows, truth = generate_synthetic_ladder(
        n_instances=30, price_tiers=[1, 5, 25, 100, 500], violation_rate=violation_rate, seed=11,
    )
    result = combined_violation_rates(rows)
    print(f"\n[violation_rate comparison, planted tier rate={violation_rate}] "
          f"tier={result['tier']['rate']:.4f} ({result['tier']['violations']}/"
          f"{result['tier']['comparable_steps']})  "
          f"price={result['price']['rate']:.4f} ({result['price']['violations']}/"
          f"{result['price']['comparable_steps']})")
    # This grid deliberately injects violations ONLY on the tier axis (the
    # price axis is otherwise a clean monotone surface), so the tier rate
    # must recover the exact planted rate -- already checked above via
    # test_recovers_planted_capability_violation_rate_exactly. Here we just
    # assert both numbers are real, comparable, thresholdable floats on the
    # SAME rows, and that the tier axis (where violations were actually
    # planted) reads higher than the price axis (which only picks up rare
    # overshoot spillover at the same coordinates).
    assert result["tier"]["rate"] == pytest.approx(violation_rate, abs=1e-9)
    assert 0.0 <= result["price"]["rate"] <= 1.0
    if violation_rate > 0:
        assert result["tier"]["rate"] >= result["price"]["rate"]
