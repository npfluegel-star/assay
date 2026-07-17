"""
assay/analysis/compute_norm.py

Price alone is not a hardness certificate -- it decays with hardware. Cost per FLOP
roughly halves every ~2 years, so a "win" at <= $C in a later year can be pure
hardware deflation with zero algorithmic progress, and a dollar-only ladder would
silently report it as a real result.

This is exactly how LCS35 died: Rivest's time-lock puzzle denominated calendar
time, conflating "un-parallelizable" with "un-accelerable" -- the solver won by
waiting 16 years for cheaper silicon, needing no insight at all. RSA's factoring
challenge survived precisely because it denominated in core-years at the
best-known algorithm: the only quantitative hardness certificate anyone has
actually built that doesn't decay just because silicon gets cheaper.

So every ladder row (see schema.py) carries BOTH `price_tier_usd` AND
`compute_core_seconds` -- core-seconds at a pinned baseline algorithm/hardware
reference. Neither field replaces the other. This module holds the conversion and
the diagnostic that tells you when a "win" is genuine (holds at matched compute)
versus a hardware-deflation artifact (only holds at matched dollars).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


def dollars_to_core_seconds(
    price_usd: float,
    date_years_since_reference: float,
    reference_usd_per_core_second: float,
    halving_years: float = 2.0,
) -> float:
    """How many core-seconds a fixed dollar budget buys at a given date, given a
    reference $/core-second rate at the reference date (date_years_since_reference=0)
    and a hardware cost-halving period. Cost per core-second decays geometrically:

        rate(t) = reference_rate * 0.5 ** (t / halving_years)
        core_seconds(t) = price_usd / rate(t)

    so the SAME dollar budget buys exponentially more core-seconds as t grows --
    that's the mechanism this module exists to make visible instead of silently
    absorbing into a "win."

    Fails closed on non-positive inputs.
    """
    if price_usd <= 0:
        raise ValueError(f"price_usd must be > 0, got {price_usd}")
    if reference_usd_per_core_second <= 0:
        raise ValueError(f"reference_usd_per_core_second must be > 0, got {reference_usd_per_core_second}")
    if halving_years <= 0:
        raise ValueError(f"halving_years must be > 0, got {halving_years}")
    rate_t = reference_usd_per_core_second * (0.5 ** (date_years_since_reference / halving_years))
    return price_usd / rate_t


@dataclass(frozen=True)
class WinAssessment:
    dollar_view_reports_win: bool
    compute_matched_view_reports_win: bool
    genuine: bool   # True only if the compute-matched view agrees a win occurred
    reason: str


def assess_win(
    gate_count_at_compute: Callable[[float], int],
    bound: int,
    core_seconds_early: float,
    core_seconds_late: float,
) -> WinAssessment:
    """Given the TRUE gate-count-as-a-function-of-compute curve
    (`gate_count_at_compute`: core_seconds -> gate_count, the SAME function passed
    in for both dates -- i.e. by construction the algorithm has not changed at all),
    compare two views:

    - dollar view: whatever core-seconds a FIXED dollar budget happens to buy at
      each date (core_seconds_early at the early date, core_seconds_late at the
      later date -- more, if hardware got cheaper).
    - compute-matched view: hold core-seconds fixed at the early date's budget and
      ask whether the identical algorithm does any better at that SAME compute.
      Since `gate_count_at_compute` is the same function both times, this is
      definitionally unchanged -- which is exactly the point: it proves any
      "improvement" the dollar view sees came from buying more compute, not from
      the algorithm getting smarter.
    """
    early_gc = gate_count_at_compute(core_seconds_early)
    late_gc_dollar_view = gate_count_at_compute(core_seconds_late)
    late_gc_matched_view = gate_count_at_compute(core_seconds_early)

    dollar_win = late_gc_dollar_view < bound and late_gc_dollar_view < early_gc
    matched_win = late_gc_matched_view < bound and late_gc_matched_view < early_gc

    if dollar_win and not matched_win:
        reason = (
            "dollar-tier comparison reports a win purely because the fixed $ budget "
            "bought more core-seconds at the later date (hardware deflation) -- the "
            "algorithm does no better at matched compute"
        )
    elif dollar_win and matched_win:
        reason = "win holds even at matched compute -- not explained by hardware deflation alone"
    else:
        reason = "no improvement reported by either view"

    return WinAssessment(
        dollar_view_reports_win=dollar_win,
        compute_matched_view_reports_win=matched_win,
        genuine=matched_win,
        reason=reason,
    )
