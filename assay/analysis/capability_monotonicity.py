"""
assay/analysis/capability_monotonicity.py

The correlated-panel canary: for a fixed (instance, price_tier_usd,
elicitation), best_gate_count at a HIGHER capability tier (walking
haiku -> sonnet -> opus) must never be worse (higher) than the best already
achieved at any LOWER capability tier. A stronger model getting a strictly
worse answer than a weaker one already found cannot be explained by budget
alone -- exactly the same logic monotonicity.py already applies to the
PRICE axis, pivoted onto the MODEL axis.

Why this is worth building, and why it's free: it consumes exactly the same
LadderRow grid the price canary (monotonicity.py) already reads -- zero new
data collection. And it gives an independent read on the correlated-panel
problem ordinal.py names: haiku/sonnet/opus are one family, not three
independent draws from a population of models (this is Quorum's named
residual -- two of three supposedly-independent Claude tiers shipping a
byte-identical bug is a correlated-family failure, not sampling noise). If
capability-order violations occur at a much higher rate than price-order
violations on the same grid, that is cheap, direct evidence the tier panel
is NOT a clean ordinal ladder -- i.e. correlated-family noise is swamping
genuine capability separation, which is exactly the risk ordinal.py's
trend/departure split exists to surface on the variance side.

All comparisons here are gated by `assert_same_verifier` (see schema.py):
rows on different verifier digests are not the same instrument and are
never compared -- identical contract to monotonicity.py.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, List, Sequence

import numpy as np

from assay.analysis.schema import LadderRow, assert_same_verifier
from assay.analysis import monotonicity as _price_monotonicity

_SYNTHETIC_DIGEST = hashlib.sha256(
    b"assay.analysis.capability_monotonicity:synthetic-verifier-v1"
).hexdigest()

# Ascending capability order. This module does not infer capability from a
# model string beyond matching against this explicit list -- getting the
# order right is the caller's job, exactly like ordinal.py's column-order
# contract (a wrong order here would silently invert what "violation" means).
DEFAULT_TIER_ORDER = ("haiku", "sonnet", "opus")


@dataclass(frozen=True)
class Violation:
    instance_id: str
    price_tier_usd: float
    model: str
    tier_rank: int
    effective_gate_count: int
    prior_best: int
    prior_best_model: str
    prior_best_tier_rank: int


def _tier_rank(model: str, tier_order: Sequence[str]) -> int:
    """Map a model string to its position in tier_order. Tries an exact
    match first, then a case-insensitive substring match (so "claude-3-5-
    haiku-latest" matches "haiku"). Fails closed: a model that matches no
    tier raises ValueError rather than being silently skipped or guessed
    into a default rank -- an unrecognized model is not evidence of
    anything about capability order.
    """
    if model in tier_order:
        return tier_order.index(model)
    lowered = model.lower()
    matches = [i for i, name in enumerate(tier_order) if name.lower() in lowered]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f"model {model!r} matches more than one tier in {tier_order} -- ambiguous, "
            "supply an unambiguous tier_order or model naming"
        )
    raise ValueError(
        f"model {model!r} does not match any tier in {tier_order} -- "
        "capability_monotonicity requires an explicit, unambiguous tier mapping"
    )


def _effective(row: LadderRow) -> int:
    """Identical convention to monotonicity._effective: the verified gate
    count if solved, else the fallback bound (never treated as no-data)."""
    if row.solved and row.best_gate_count is not None:
        return row.best_gate_count
    return row.bound


def find_violations(rows: Iterable[LadderRow],
                     tier_order: Sequence[str] = DEFAULT_TIER_ORDER) -> List[Violation]:
    """For each (instance_id, price_tier_usd, elicitation), sort rows by
    tier_rank ascending (haiku -> sonnet -> opus) and walk the running
    best-so-far. Any tier whose effective gate count is strictly WORSE
    (higher) than the best already achieved at a strictly lower (weaker)
    tier is a violation. Ties are not violations -- only strictly worse
    counts. Exact pattern-mirror of monotonicity.find_violations with the
    walked axis pivoted from price_tier_usd to tier_rank.
    """
    rows = list(rows)
    if rows:
        assert_same_verifier(rows)

    groups = defaultdict(list)
    for r in rows:
        groups[(r.instance_id, r.price_tier_usd, r.elicitation)].append(r)

    violations: List[Violation] = []
    for (instance_id, price_tier_usd, _elicitation), group_rows in groups.items():
        ordered = sorted(group_rows, key=lambda r: _tier_rank(r.model, tier_order))
        best_so_far = None
        best_so_far_model = None
        best_so_far_rank = None
        for r in ordered:
            rank = _tier_rank(r.model, tier_order)
            eff = _effective(r)
            if best_so_far is not None and eff > best_so_far:
                violations.append(Violation(
                    instance_id=instance_id, price_tier_usd=price_tier_usd,
                    model=r.model, tier_rank=rank, effective_gate_count=eff,
                    prior_best=best_so_far, prior_best_model=best_so_far_model,
                    prior_best_tier_rank=best_so_far_rank,
                ))
            if best_so_far is None or eff < best_so_far:
                best_so_far = eff
                best_so_far_model = r.model
                best_so_far_rank = rank

    return violations


def violations_per_instance(rows: Iterable[LadderRow],
                             tier_order: Sequence[str] = DEFAULT_TIER_ORDER) -> dict:
    """Per-instance capability-violation count and rate (violations /
    comparable steps). Exact mirror of monotonicity.violations_per_instance.
    `comparable_steps` counts one step per (instance, price_tier, elicitation,
    tier-after-the-first) tuple -- every place a violation COULD have
    occurred.
    """
    rows = list(rows)
    violations = find_violations(rows, tier_order=tier_order)

    viol_count = defaultdict(int)
    for v in violations:
        viol_count[v.instance_id] += 1

    groups = defaultdict(list)
    for r in rows:
        groups[(r.instance_id, r.price_tier_usd, r.elicitation)].append(r)

    comparable = defaultdict(int)
    for (instance_id, _price, _elic), group_rows in groups.items():
        n = len(group_rows)
        if n > 1:
            comparable[instance_id] += n - 1

    result = {}
    for iid in {r.instance_id for r in rows}:
        n_comp = comparable.get(iid, 0)
        n_viol = viol_count.get(iid, 0)
        result[iid] = {
            "violations": n_viol,
            "comparable_steps": n_comp,
            "rate": (n_viol / n_comp) if n_comp > 0 else 0.0,
        }
    return result


def overall_violation_rate(rows: Iterable[LadderRow],
                            tier_order: Sequence[str] = DEFAULT_TIER_ORDER) -> dict:
    """Aggregate (not per-instance) violation count/rate across the whole
    grid -- the single thresholdable number `combined_violation_rates` below
    reports side-by-side against the price axis."""
    per_instance = violations_per_instance(rows, tier_order=tier_order)
    n_viol = sum(v["violations"] for v in per_instance.values())
    n_comp = sum(v["comparable_steps"] for v in per_instance.values())
    return {
        "violations": n_viol,
        "comparable_steps": n_comp,
        "rate": (n_viol / n_comp) if n_comp > 0 else 0.0,
    }


def combined_violation_rates(rows: Iterable[LadderRow],
                              tier_order: Sequence[str] = DEFAULT_TIER_ORDER) -> dict:
    """The comparison this module exists to make cheap: violation_rate(tier)
    vs violation_rate(price) on the SAME grid -- zero new data collection,
    both computed by walking the identical LadderRow set along a different
    axis. If tier violations occur at a much higher rate than price
    violations, that's cheap direct evidence the tier panel is not a clean
    ordinal ladder (correlated-family noise swamping genuine capability
    separation).
    """
    rows = list(rows)
    price = overall_violation_rate_price(rows)
    tier = overall_violation_rate(rows, tier_order=tier_order)
    return {"price": price, "tier": tier}


def overall_violation_rate_price(rows: Iterable[LadderRow]) -> dict:
    """Aggregate price-axis violation rate, using monotonicity.py's own
    detector unmodified -- the exact same rows, walked along price instead
    of tier."""
    per_instance = _price_monotonicity.violations_per_instance(rows)
    n_viol = sum(v["violations"] for v in per_instance.values())
    n_comp = sum(v["comparable_steps"] for v in per_instance.values())
    return {
        "violations": n_viol,
        "comparable_steps": n_comp,
        "rate": (n_viol / n_comp) if n_comp > 0 else 0.0,
    }


def generate_synthetic_ladder(
    n_instances: int,
    price_tiers,
    tier_order: Sequence[str] = DEFAULT_TIER_ORDER,
    violation_rate: float = 0.0,
    seed: int = 0,
    bound: int = 1000,
    verifier_digest: str = _SYNTHETIC_DIGEST,
    date: str = "2026-07-16",
):
    """Build a synthetic ladder grid where, absent injected violations,
    best_gate_count is non-increasing along BOTH axes -- price ascending
    (for a fixed tier) AND tier ascending haiku -> sonnet -> opus (for a
    fixed price) -- via a separable additive surface (val = base -
    cum_price_drop(p) - cum_tier_drop(t)). This is deliberate: it makes the
    grid usable for a genuine side-by-side price-vs-tier violation-rate
    comparison (see combined_violation_rates), not just a tier-only canary,
    matching the brief's "rides completely free on the same grid the price
    canary already consumes" framing -- the SAME rows are valid input to
    both monotonicity.find_violations (price axis) and this module's
    find_violations (tier axis).

    Then inject EXACTLY round(violation_rate * n_comparable_steps)
    structural violations on the TIER axis at uniformly chosen (instance,
    price_tier, tier-after-the-first) positions, so this module's own
    detector's recovered rate can be checked against an EXACT planted count
    -- same deterministic-structural-property, exact-recovery-is-the-bar
    convention as monotonicity.generate_synthetic_ladder. (A sparse, rare
    side effect of injecting a tier-axis violation can also register as a
    price-axis violation at that same coordinate if the injected jump
    overshoots the price-axis cumulative drop -- this is not suppressed,
    since a real correlated-family capability regression could plausibly
    show up as a price-axis oddity too; it does not affect the exact
    tier-axis recovery check below, which only concerns this module's own
    detector.)

    Returns (rows: list[LadderRow], truth: dict) where truth carries the
    exact planted violation count/rate and the chosen positions.
    """
    from assay.analysis.schema import Elicitation

    price_tiers = sorted(price_tiers)
    n_prices = len(price_tiers)
    n_tiers = len(tier_order)
    if n_tiers < 2:
        raise ValueError("need >= 2 capability tiers to have a comparable step")
    if n_prices < 1:
        raise ValueError("need >= 1 price tier")
    if not (0.0 <= violation_rate <= 1.0):
        raise ValueError(f"violation_rate must be in [0,1], got {violation_rate}")

    rng = np.random.default_rng(seed)
    instance_ids = [f"inst-{i:04d}" for i in range(n_instances)]

    all_positions = [
        (i, p, t) for i in range(n_instances) for p in range(n_prices) for t in range(1, n_tiers)
    ]
    n_comparable = len(all_positions)
    n_target = round(violation_rate * n_comparable)
    chosen_idx = rng.choice(n_comparable, size=n_target, replace=False) if n_target > 0 else np.array([], dtype=int)
    violation_positions = {all_positions[k] for k in chosen_idx}

    rows: List[LadderRow] = []
    elicitation = Elicitation(scaffold="synthetic", k=1, tools=False)
    for i, iid in enumerate(instance_ids):
        base = int(rng.integers(bound // 2, bound))
        # cumulative, strictly nonneg drops along each axis -> a separable
        # surface that is non-increasing in both p and t by construction.
        price_drops = rng.integers(0, 15, size=n_prices)
        price_drops[0] = 0
        cum_price_drop = np.cumsum(price_drops)
        tier_drops = rng.integers(0, 15, size=n_tiers)
        tier_drops[0] = 0
        cum_tier_drop = np.cumsum(tier_drops)

        for p, price in enumerate(price_tiers):
            best_so_far = None
            for t, model in enumerate(tier_order):
                clean_val = max(1, base - int(cum_price_drop[p]) - int(cum_tier_drop[t]))
                if t == 0:
                    val = clean_val
                elif (i, p, t) in violation_positions:
                    jump = int(rng.integers(1, 50))
                    val = best_so_far + jump  # strictly worse than running best -> a genuine violation
                else:
                    val = min(clean_val, best_so_far)
                if best_so_far is None or val < best_so_far:
                    best_so_far = val
                rows.append(LadderRow(
                    instance_id=iid, n=8, model=model, elicitation=elicitation,
                    price_tier_usd=float(price),
                    compute_core_seconds=float(price) * 1000.0 + 1.0,
                    best_gate_count=val, bound=bound, verifier_digest=verifier_digest,
                    date=date, solved=True,
                ))

    truth = {
        "n_comparable_steps": n_comparable,
        "n_planted_violations": n_target,
        "planted_rate": n_target / n_comparable if n_comparable else 0.0,
        "violation_positions": violation_positions,
    }
    return rows, truth
