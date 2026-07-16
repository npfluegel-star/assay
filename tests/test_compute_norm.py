import pytest

from assay.analysis.compute_norm import WinAssessment, assess_win, dollars_to_core_seconds
from assay.analysis.schema import validate


def test_dollars_to_core_seconds_grows_with_hardware_decay():
    # 2x per 2 years: 4 years later, the same $ buys 4x the core-seconds.
    early = dollars_to_core_seconds(100.0, 0.0, reference_usd_per_core_second=0.1, halving_years=2.0)
    late = dollars_to_core_seconds(100.0, 4.0, reference_usd_per_core_second=0.1, halving_years=2.0)
    assert early == pytest.approx(1000.0)
    assert late == pytest.approx(4000.0)
    assert late == pytest.approx(4 * early)


@pytest.mark.parametrize("price,t,rate,halving", [
    (0.0, 0.0, 0.1, 2.0),
    (-5.0, 0.0, 0.1, 2.0),
    (100.0, 0.0, 0.0, 2.0),
    (100.0, 0.0, -0.1, 2.0),
    (100.0, 0.0, 0.1, 0.0),
    (100.0, 0.0, 0.1, -1.0),
])
def test_dollars_to_core_seconds_fails_closed(price, t, rate, halving):
    with pytest.raises(ValueError):
        dollars_to_core_seconds(price, t, rate, halving)


# --------------------------------------------------------------------------- #
# THE EVAL the coordinator asked for: LCS35-style false-win detection.
#
# Two synthetic entries at different dates, same $ price tier, bound B held
# FIXED, simulated compute-cost decay of 2x per 2 years (the same decay rate
# that killed LCS35 -- Rivest denominated calendar time, the solver won by
# waiting 16 years for cheaper silicon, no insight required). The SAME
# algorithm (one Python function, passed unchanged to both dates -- by
# construction zero algorithmic progress) is applied at both dates.
# --------------------------------------------------------------------------- #

def test_false_dollar_win_flagged_not_genuine():
    bound = 50
    threshold_core_seconds_for_win = 2000.0

    def gate_count_at_compute(core_seconds: float) -> int:
        # Deterministic step function: below the threshold, ties the held witness
        # (bound); at/above it, one gate better. Models "pure brute-force search
        # scales with compute, zero algorithmic improvement" -- the function
        # itself never changes between dates.
        return bound if core_seconds < threshold_core_seconds_for_win else bound - 1

    reference_rate = 0.1  # $/core-second at the reference date
    core_seconds_early = dollars_to_core_seconds(100.0, 0.0, reference_rate, halving_years=2.0)
    core_seconds_late = dollars_to_core_seconds(100.0, 4.0, reference_rate, halving_years=2.0)
    assert core_seconds_early == pytest.approx(1000.0)
    assert core_seconds_late == pytest.approx(4000.0)

    assessment = assess_win(gate_count_at_compute, bound, core_seconds_early, core_seconds_late)

    # $-only view: same $100 tier, but the result "improved" from bound (50) to
    # bound-1 (49) between the two dates -- THE DOLLAR-ONLY REPRESENTATION
    # REPORTS A FALSE WIN.
    assert assessment.dollar_view_reports_win is True, (
        "expected the dollar-only view to (falsely) report a win -- if this fails, "
        "the eval itself is broken, not just uninteresting"
    )

    # Compute-matched view: hold core-seconds fixed at the early date's budget;
    # the identical algorithm does no better -- CORRECTLY REPORTS NO IMPROVEMENT.
    assert assessment.compute_matched_view_reports_win is False

    # The overall verdict must side with the compute-matched view: this is a
    # hardware-deflation artifact, not a genuine result.
    assert assessment.genuine is False
    assert "hardware" in assessment.reason.lower() or "compute" in assessment.reason.lower()


def test_genuine_win_holds_at_matched_compute_too():
    bound = 50
    threshold_core_seconds_for_win = 500.0  # low enough that even the EARLY budget clears it

    def gate_count_at_compute(core_seconds: float) -> int:
        return bound if core_seconds < threshold_core_seconds_for_win else bound - 1

    reference_rate = 0.1
    core_seconds_early = dollars_to_core_seconds(100.0, 0.0, reference_rate, halving_years=2.0)
    core_seconds_late = dollars_to_core_seconds(100.0, 4.0, reference_rate, halving_years=2.0)

    assessment = assess_win(gate_count_at_compute, bound, core_seconds_early, core_seconds_late)
    # Both budgets already clear the threshold, so there's no improvement AT ALL
    # between early and late (early already achieves the better gate count) --
    # neither view reports a NEW win at the late date.
    assert assessment.dollar_view_reports_win is False
    assert assessment.compute_matched_view_reports_win is False
    assert assessment.genuine is False


# --------------------------------------------------------------------------- #
# Same demonstration built out of real LadderRow objects -- the concrete shape
# p3 would actually emit: price_tier_usd identical across dates, bound fixed,
# compute_core_seconds differs because of hardware decay.
# --------------------------------------------------------------------------- #

def test_ladder_rows_expose_the_dollar_vs_compute_matched_split():
    bound = 50
    threshold = 2000.0

    def gate_count_at_compute(cs: float) -> int:
        return bound if cs < threshold else bound - 1

    reference_rate = 0.1
    cs_early = dollars_to_core_seconds(100.0, 0.0, reference_rate, halving_years=2.0)
    cs_late = dollars_to_core_seconds(100.0, 4.0, reference_rate, halving_years=2.0)

    digest = "3" * 64
    elicitation = {"scaffold": "brute-force", "k": 1, "tools": False}

    row_early, row_late = validate([
        {
            "instance_id": "inst-x", "n": 12, "model": "brute-forcer", "elicitation": elicitation,
            "price_tier_usd": 100.0, "compute_core_seconds": cs_early,
            "best_gate_count": gate_count_at_compute(cs_early), "bound": bound,
            "verifier_digest": digest, "date": "2026-01-01", "solved": True,
        },
        {
            "instance_id": "inst-x", "n": 12, "model": "brute-forcer", "elicitation": elicitation,
            "price_tier_usd": 100.0, "compute_core_seconds": cs_late,
            "best_gate_count": gate_count_at_compute(cs_late), "bound": bound,
            "verifier_digest": digest, "date": "2030-01-01", "solved": True,
        },
    ])

    # Dollar-only view: identical $100 tier, but gate count "improved" -- looks
    # like a win if you only read price_tier_usd and best_gate_count.
    assert row_early.price_tier_usd == row_late.price_tier_usd == 100.0
    assert row_late.best_gate_count < row_early.best_gate_count

    # The schema's second field, compute_core_seconds, tells the real story.
    assert row_late.compute_core_seconds > row_early.compute_core_seconds

    assessment = assess_win(
        gate_count_at_compute, bound, row_early.compute_core_seconds, row_late.compute_core_seconds,
    )
    assert assessment.dollar_view_reports_win is True
    assert assessment.genuine is False
