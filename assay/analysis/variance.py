"""
assay/analysis/variance.py

The item x model variance-components split: what fraction of scoring variance on
the ladder grid is item (instance) MAIN EFFECT -- a scalar per-instance difficulty
-- versus item x model INTERACTION -- difficulty that exists only relative to a
specific solver?

Psychometrics has modeled difficulty as an item x test-taker interaction (with a
per-item discrimination parameter) for roughly 60 years (Item Response Theory).
Mathematically, difficulty is not a scalar attribute of a question. ML benchmark
design has essentially never internalized this. On ARC-AGI-3, simple CNNs scored
12.58% while frontier LLMs scored 0.2-0.37% -- 34x better -- which is exactly what
a large interaction term looks like: the benchmark was not hard, it was hard FOR
LLMs SPECIFICALLY.

ESTIMATOR CHOICE: classical ANOVA method-of-moments (Henderson's Method I) for a
balanced two-way random-effects design with one observation per (instance, model)
cell, NOT statsmodels MixedLM.

Why, even though statsmodels imports cleanly in this environment: for a fully
crossed two-way random design with exactly one observation per cell, the
interaction term is by construction confounded with residual error, and getting
MixedLM's variance-component parameterization to expose exactly that quantity
(rather than silently reducing to a one-way model, or requiring a fabricated
replicate/grouping structure it wasn't built for) is easy to get subtly wrong
without a second, independent implementation to cross-check it against. The ANOVA
estimator here is the textbook expected-mean-squares algebra (Searle, Casella &
McCulloch, *Variance Components*, 1992) -- about twenty lines, fully transparent,
and directly checkable against planted ground truth in this module's own eval
(see tests/test_variance.py for the actual measured recovery numbers). We prefer
the route we can actually validate over the more "sophisticated" one we can't.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np

from assay.analysis.schema import (
    GenreMismatch,
    LadderRow,
    VerifierMismatch,
    assert_same_genre,
    assert_same_verifier,
)


@dataclass(frozen=True)
class VarianceComponents:
    item_var: float
    model_var: float
    interaction_var: float
    item_share: float
    model_share: float
    interaction_share: float
    n_instances: int
    n_models: int
    grand_mean: float


def decompose(grid: np.ndarray, rows: Optional[Iterable["LadderRow"]] = None) -> VarianceComponents:
    """Two-way random-effects ANOVA variance-components decomposition.

    `grid`: a (n_instances, n_models) array of real-valued scores (this function is
    agnostic to direction -- lower-is-better gate counts work the same as
    higher-is-better scores, since it only measures dispersion). Requires a
    BALANCED, complete grid: no NaNs, exactly one observation per cell. Fails
    closed on anything else -- a caller with unsolved/missing cells must make an
    explicit choice about how to fill them (e.g. fall back to `bound`) before
    calling this, never have NaNs silently ignored here.

    `rows`: optional -- the exact LadderRow objects `grid` was built from (e.g. via
    rows_to_grid()). When given, decompose() independently re-checks
    assert_same_verifier() and assert_same_genre() before proceeding, as defense in
    depth alongside rows_to_grid()'s own check -- for a caller who builds `grid`
    through some other path and wants the same "never silently pool two
    instruments, or two genres, into one decomposition" guarantee at the point of
    decomposition itself. Omitted entirely (the default), decompose() has no row
    identity to check and trusts the caller, exactly as before this parameter
    existed -- fully backward compatible with every existing `decompose(grid)` call.
    """
    if rows is not None:
        rows = list(rows)
        assert_same_verifier(rows)
        assert_same_genre(rows)

    grid = np.asarray(grid, dtype=float)
    if grid.ndim != 2:
        raise ValueError(f"grid must be 2D (n_instances, n_models), got shape {grid.shape}")
    n_i, n_j = grid.shape
    if n_i < 2 or n_j < 2:
        raise ValueError(
            f"need >= 2 instances and >= 2 models to estimate an interaction, got {grid.shape}"
        )
    if not np.all(np.isfinite(grid)):
        raise ValueError(
            "grid contains NaN/inf -- fill or drop unsolved cells explicitly before decomposing"
        )

    grand_mean = float(grid.mean())
    row_means = grid.mean(axis=1)   # per instance, averaged over models
    col_means = grid.mean(axis=0)   # per model, averaged over instances

    ss_instance = n_j * float(np.sum((row_means - grand_mean) ** 2))
    ss_model = n_i * float(np.sum((col_means - grand_mean) ** 2))
    ss_total = float(np.sum((grid - grand_mean) ** 2))
    ss_residual = ss_total - ss_instance - ss_model   # = interaction: no replication, so
                                                       # residual IS the interaction term

    df_instance = n_i - 1
    df_model = n_j - 1
    df_residual = df_instance * df_model

    ms_instance = ss_instance / df_instance
    ms_model = ss_model / df_model
    ms_residual = ss_residual / df_residual if df_residual > 0 else 0.0

    # Expected mean squares for the balanced two-way random-effects model
    # (Searle, Casella & McCulloch 1992, ch. 4):
    #   E[MS_instance] = sigma_int^2 + n_j * sigma_item^2
    #   E[MS_model]    = sigma_int^2 + n_i * sigma_model^2
    #   E[MS_residual] = sigma_int^2
    # Method-of-moments: invert, clipping negative estimates to 0 (a known property
    # of this method -- it can produce small negative estimates from sampling noise
    # when the true component is near zero; clipping is the standard fix, and is
    # itself part of what we validate against planted ground truth below).
    sigma_int2 = max(ms_residual, 0.0)
    sigma_item2 = max((ms_instance - ms_residual) / n_j, 0.0)
    sigma_model2 = max((ms_model - ms_residual) / n_i, 0.0)

    total = sigma_item2 + sigma_model2 + sigma_int2
    if total <= 0:
        item_share = model_share = interaction_share = 0.0
    else:
        item_share = sigma_item2 / total
        model_share = sigma_model2 / total
        interaction_share = sigma_int2 / total

    return VarianceComponents(
        item_var=sigma_item2, model_var=sigma_model2, interaction_var=sigma_int2,
        item_share=item_share, model_share=model_share, interaction_share=interaction_share,
        n_instances=n_i, n_models=n_j, grand_mean=grand_mean,
    )


def rows_to_grid(rows: Iterable[LadderRow], value: str = "best_gate_count",
                  unsolved_fallback: str = "bound"):
    """Build a dense (n_instances, n_models) grid from validated LadderRow objects
    for exactly one (elicitation, price_tier) slice -- callers must pre-filter to a
    single slice, since mixing slices in one grid would confound the thing being
    measured. Enforces `assert_same_verifier` first: rows on different verifier
    digests are not the same instrument and must never be silently averaged into
    one decomposition.

    Fails closed if the (instance_id, model) pairs don't form a complete balanced
    grid (every instance x every model, exactly once) -- a partial grid must be
    resolved by the caller (e.g. drop instances with missing cells), never silently
    zero-filled here.

    Also enforces assert_same_genre() -- not redundant with assert_same_verifier():
    verifier_digest differing between genres today is INCIDENTAL (it happens only
    because different genres' verify_fn source text happens to differ), not a
    genre-level guarantee anything else checks. See GenreMismatch's docstring.
    """
    rows = list(rows)
    if not rows:
        raise ValueError("no rows given")
    assert_same_verifier(rows)
    assert_same_genre(rows)

    instance_ids = sorted({r.instance_id for r in rows})
    models = sorted({r.model for r in rows})
    index = {(r.instance_id, r.model): r for r in rows}
    if len(index) != len(rows):
        raise ValueError("duplicate (instance_id, model) cells -- pre-filter to one slice per cell")
    expected = len(instance_ids) * len(models)
    if len(index) != expected:
        raise ValueError(
            f"incomplete grid: {len(index)} cells present, {expected} required for a balanced "
            f"{len(instance_ids)} x {len(models)} grid -- fill or drop before decomposing"
        )

    grid = np.empty((len(instance_ids), len(models)), dtype=float)
    for i, iid in enumerate(instance_ids):
        for j, m in enumerate(models):
            r = index[(iid, m)]
            if r.solved and r.best_gate_count is not None:
                grid[i, j] = float(r.best_gate_count)
            elif unsolved_fallback == "bound":
                grid[i, j] = float(r.bound)
            else:
                raise ValueError(f"row ({iid}, {m}) is unsolved and unsolved_fallback={unsolved_fallback!r}")
    return grid, instance_ids, models


def bootstrap_interaction_share(grid: np.ndarray, n_boot: int = 500, seed: int = 0,
                                 ci: float = 0.95):
    """Percentile bootstrap CI for the interaction share, resampling INSTANCES
    (rows) with replacement. The model panel is treated as fixed -- a real ladder
    run deliberately chooses which models to test, it does not sample them from a
    population of models, so only the instance dimension is resampled.

    Returns (point_estimate, ci_low, ci_high).
    """
    grid = np.asarray(grid, dtype=float)
    n_i = grid.shape[0]
    point = decompose(grid).interaction_share
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n_i, size=n_i)
        boots[b] = decompose(grid[idx, :]).interaction_share
    alpha = 1.0 - ci
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi)


def generate_synthetic_grid(n_instances: int, n_models: int, interaction_share: float,
                             model_share: float = 0.0, total_var: float = 1.0,
                             mean: float = 0.0, seed: int = 0):
    """Synthetic ladder grid with PLANTED, known variance components:

        item_share = 1 - interaction_share - model_share
        Y_ij = mean + item_effect_i + model_effect_j + interaction_ij

    with item_effect ~ N(0, item_share * total_var), model_effect ~ N(0,
    model_share * total_var), interaction ~ N(0, interaction_share * total_var),
    all independent. Returns (grid, truth_dict) so the eval can check recovery
    against exact ground truth.
    """
    if not (0.0 <= interaction_share <= 1.0):
        raise ValueError(f"interaction_share must be in [0,1], got {interaction_share}")
    if not (0.0 <= model_share <= 1.0):
        raise ValueError(f"model_share must be in [0,1], got {model_share}")
    item_share = 1.0 - interaction_share - model_share
    if item_share < -1e-12:
        raise ValueError("interaction_share + model_share must be <= 1")
    item_share = max(item_share, 0.0)
    if n_instances < 2 or n_models < 2:
        raise ValueError("need >= 2 instances and >= 2 models")

    rng = np.random.default_rng(seed)
    sigma_item = math.sqrt(item_share * total_var)
    sigma_model = math.sqrt(model_share * total_var)
    sigma_int = math.sqrt(interaction_share * total_var)

    item_effects = rng.normal(0.0, sigma_item, size=n_instances) if sigma_item > 0 else np.zeros(n_instances)
    model_effects = rng.normal(0.0, sigma_model, size=n_models) if sigma_model > 0 else np.zeros(n_models)
    interaction = (rng.normal(0.0, sigma_int, size=(n_instances, n_models))
                   if sigma_int > 0 else np.zeros((n_instances, n_models)))

    grid = mean + item_effects[:, None] + model_effects[None, :] + interaction
    truth = {"item_share": item_share, "model_share": model_share, "interaction_share": interaction_share}
    return grid, truth


def min_sample_size_for_ci(
    target_width: float = 0.2,
    interaction_share: float = 0.3,
    model_share: float = 0.0,
    candidates: Optional[Sequence[tuple]] = None,
    n_boot: int = 300,
    n_trials: int = 5,
    seed: int = 0,
):
    """Sweep candidate (n_instances, n_models) grid sizes at a fixed planted
    interaction_share, compute the average bootstrap 95% CI width for the
    interaction-share estimate (averaged over n_trials independent synthetic draws
    to smooth sampling noise), and return the smallest-by-cell-count grid whose
    average CI width falls below `target_width`.

    Fails closed on the reporting side: if nothing in the swept range achieves the
    target, returns n_instances=n_models=None rather than extrapolating or
    inventing a number outside what was actually tested -- `swept` carries every
    candidate that WAS tested and its measured width, so the caller sees the real
    curve.
    """
    if candidates is None:
        candidates = [(n_i, n_j) for n_i in (10, 20, 40, 80, 160) for n_j in (4, 8, 16)]
    swept = []
    for n_i, n_j in sorted(candidates, key=lambda t: t[0] * t[1]):
        widths = []
        for trial in range(n_trials):
            trial_seed = seed * 100_003 + trial
            grid, _ = generate_synthetic_grid(n_i, n_j, interaction_share, model_share, seed=trial_seed)
            _, lo, hi = bootstrap_interaction_share(grid, n_boot=n_boot, seed=trial_seed)
            widths.append(hi - lo)
        avg_width = float(np.mean(widths))
        entry = {"n_instances": n_i, "n_models": n_j, "avg_ci_width": avg_width}
        swept.append(entry)
        if avg_width < target_width:
            return {"n_instances": n_i, "n_models": n_j, "avg_ci_width": avg_width, "swept": swept}
    return {"n_instances": None, "n_models": None, "avg_ci_width": None, "swept": swept}
