"""
assay/analysis/monotonicity.py

The strategic-instrument canary: for a fixed (instance, model), best_gate_count at
a HIGHER price tier must never be worse (higher) than the best already achieved at
any LOWER price tier. More elicitation budget cannot make the result worse.

Why this matters: the measurement error in AI evals now has unknown SIGN --
sandbagging biases scores down, contamination and eval-gaming bias them up, and
both are live in the same model. (METR declined to publish a time horizon for
GPT-5.6 Sol because the same runs scored 11.3h / 71h / >270h depending only on how
cheating was counted; the model exploited eval-environment bugs at a higher rate
than any public model they had assessed.) A monotonicity violation CANNOT be
explained by budget alone, so it's the cheapest observable proxy this ladder has
for a strategic instrument -- free, riding on data the ladder already collects.

All comparisons here are gated by `assert_same_verifier` (see schema.py): rows on
different verifier digests are not the same instrument and are never compared.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, List

import numpy as np

from assay.analysis.schema import Elicitation, LadderRow, assert_same_verifier

_SYNTHETIC_DIGEST = hashlib.sha256(b"assay.analysis.monotonicity:synthetic-verifier-v1").hexdigest()


@dataclass(frozen=True)
class Violation:
    instance_id: str
    model: str
    price_tier_usd: float
    effective_gate_count: int
    prior_best: int
    prior_best_price_tier_usd: float


def _effective(row: LadderRow) -> int:
    """The value to compare at this price tier: the verified gate count if solved,
    otherwise the fallback of the held witness (`bound`) -- i.e. no improvement at
    all, never treated as "no data" and skipped."""
    if row.solved and row.best_gate_count is not None:
        return row.best_gate_count
    return row.bound


def find_violations(rows: Iterable[LadderRow]) -> List[Violation]:
    """For each (instance_id, model), sort rows by price_tier_usd ascending and
    walk the running best-so-far. Any tier whose effective gate count is strictly
    WORSE (higher) than the best already achieved at a strictly lower price tier is
    a violation. Ties are not violations -- only strictly worse counts."""
    rows = list(rows)
    if rows:
        assert_same_verifier(rows)

    groups = defaultdict(list)
    for r in rows:
        groups[(r.instance_id, r.model)].append(r)

    violations: List[Violation] = []
    for (instance_id, model), group_rows in groups.items():
        ordered = sorted(group_rows, key=lambda r: r.price_tier_usd)
        best_so_far = None
        best_so_far_tier = None
        for r in ordered:
            eff = _effective(r)
            if best_so_far is not None and eff > best_so_far:
                violations.append(Violation(
                    instance_id=instance_id, model=model, price_tier_usd=r.price_tier_usd,
                    effective_gate_count=eff, prior_best=best_so_far,
                    prior_best_price_tier_usd=best_so_far_tier,
                ))
            if best_so_far is None or eff < best_so_far:
                best_so_far = eff
                best_so_far_tier = r.price_tier_usd

    return violations


def violations_per_instance(rows: Iterable[LadderRow]) -> dict:
    """Per-instance violation count and rate (violations / comparable steps),
    reproducible numerics a gate could threshold on. `comparable_steps` counts one
    step per (instance, model, tier-after-the-first) triple, i.e. every place a
    violation COULD have occurred."""
    rows = list(rows)
    violations = find_violations(rows)

    viol_count = defaultdict(int)
    for v in violations:
        viol_count[v.instance_id] += 1

    groups = defaultdict(list)
    for r in rows:
        groups[(r.instance_id, r.model)].append(r)

    comparable = defaultdict(int)
    for (instance_id, model), group_rows in groups.items():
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


def generate_synthetic_ladder(
    n_instances: int,
    n_models: int,
    price_tiers,
    violation_rate: float,
    seed: int = 0,
    bound: int = 1000,
    verifier_digest: str = _SYNTHETIC_DIGEST,
    date: str = "2026-07-16",
):
    """Build a synthetic ladder grid where, absent injected violations,
    best_gate_count is non-increasing across `price_tiers` for every
    (instance, model) pair. Then inject EXACTLY
    round(violation_rate * n_comparable_steps) structural violations at uniformly
    chosen (instance, model, tier-after-the-first) positions, so the detector's
    recovered rate can be checked against an EXACT planted count (this is a
    deterministic structural property, not a statistical estimate -- exact
    recovery is the bar, not a tolerance).

    Returns (rows: list[LadderRow], truth: dict) where truth carries the exact
    planted violation count/rate and the chosen positions.
    """
    price_tiers = sorted(price_tiers)
    n_tiers = len(price_tiers)
    if n_tiers < 2:
        raise ValueError("need >= 2 price tiers to have a comparable step")
    if not (0.0 <= violation_rate <= 1.0):
        raise ValueError(f"violation_rate must be in [0,1], got {violation_rate}")

    rng = np.random.default_rng(seed)
    instance_ids = [f"inst-{i:04d}" for i in range(n_instances)]
    models = [f"model-{j}" for j in range(n_models)]

    all_positions = [
        (i, j, t) for i in range(n_instances) for j in range(n_models) for t in range(1, n_tiers)
    ]
    n_comparable = len(all_positions)
    n_target = round(violation_rate * n_comparable)
    chosen_idx = rng.choice(n_comparable, size=n_target, replace=False) if n_target > 0 else np.array([], dtype=int)
    violation_positions = {all_positions[k] for k in chosen_idx}

    rows: List[LadderRow] = []
    elicitation = Elicitation(scaffold="synthetic", k=1, tools=False)
    for i, iid in enumerate(instance_ids):
        for j, model in enumerate(models):
            best_so_far = None
            start = int(rng.integers(bound // 2, bound))
            val = start
            for t in range(n_tiers):
                if t == 0:
                    val = start
                elif (i, j, t) in violation_positions:
                    jump = int(rng.integers(1, 50))
                    val = best_so_far + jump  # strictly worse than running best -> a genuine violation
                else:
                    drop = int(rng.integers(0, 20))
                    val = max(1, best_so_far - drop)
                if best_so_far is None or val < best_so_far:
                    best_so_far = val
                rows.append(LadderRow(
                    instance_id=iid, n=8, model=model, elicitation=elicitation,
                    price_tier_usd=float(price_tiers[t]),
                    compute_core_seconds=float(price_tiers[t]) * 1000.0,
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
