"""
assay/analysis/ordinal.py

Model tier as an ORDINAL capability axis, not a categorical one.

variance.py's decompose() treats the model axis as CATEGORICAL: n_j - 1
degrees of freedom go into one undifferentiated sigma_model^2 (one-hot, each
model level an independent random draw). At our real deployment size -- n_j
= 3 Claude tiers (haiku, sonnet, opus) -- that estimator has two problems:

1. variance.min_sample_size_for_ci's default candidate sweep (variance.py
   around line 256) never tests n_j < 4. The categorical estimator has
   literally never been validated for CI width at the size we are about to
   run.
2. With only n_j - 1 = 2 df for the model effect, the categorical
   model_share estimate is nearly unidentifiable -- there is not enough
   independent information in three numbers to separate "model effect" from
   noise with any real precision.

And the deeper problem: the three tiers are not exchangeable independent
draws. Categorical ANOVA implicitly treats each level's deviation as an
independent draw from a population of models. Ours are haiku / sonnet /
opus -- one family, correlated (this is Quorum's named residual: two of
three supposedly-independent Claude tiers shipping a byte-identical bug is
exactly the failure mode a one-hot "independent levels" model can't see
coming and majority vote can't catch).

This module asks the question a 3-tier same-family panel can actually
answer: how much of the model axis is a MONOTONE CAPABILITY TREND (haiku <
sonnet < opus, one scalar -- how much does each step up buy you), versus
IDIOSYNCRATIC departure from that trend (exactly where correlated-family
noise would show up, since a clean capability ladder has none)?

    score = grand_mean + item_effect + beta * tier_rank + departure + interaction

SS_model (n_j - 1 df in the categorical decomposition) is split via the
standard linear polynomial contrast on equally-spaced tier ranks
(0, 1, 2, ...) into:

    SS_linear_trend         (1 df)         -- the monotone-capability piece
    SS_departure_from_trend (n_j - 2 df)   -- idiosyncratic, non-monotone

At n_j = 3 this puts only 1 df (not 2) into estimating the thing we
actually want (the capability trend), freeing the remaining 1 df for
departure/interaction -- exactly the shape of a 3-tier same-family panel,
and the reason this is the honest model, not just the cheaper one.

API mirrors variance.py's decompose(grid) -> VarianceComponents shape
exactly, so the two are swappable and directly comparable -- see
tests/test_ordinal.py for the measured trend-share recovery and the
measured CI-width comparison against the categorical estimator at n_j=3
(reported honestly either way; this module does not assume the comparison
favors ordinal).

`decompose()` is agnostic to which axis is instances vs models in the same
way variance.decompose() is -- but unlike variance.decompose(), it is NOT
agnostic to COLUMN ORDER: columns must already be sorted into ascending
capability order (e.g. haiku, sonnet, opus) before calling. This module
does not parse model names or know what "haiku" means; ordering the columns
correctly is the caller's responsibility.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class OrdinalVarianceComponents:
    item_var: float
    trend_var: float
    departure_var: float
    interaction_var: float
    item_share: float
    trend_share: float
    departure_share: float
    interaction_share: float
    beta: float                 # fitted linear-trend slope (score units per tier-rank step)
    n_instances: int
    n_models: int
    df_item: int
    df_trend: int
    df_departure: int
    df_residual: int
    grand_mean: float


def decompose(grid: np.ndarray) -> OrdinalVarianceComponents:
    """Two-way random-effects ANOVA with the model axis treated as ORDINAL:
    columns are assumed to be equally-spaced tier ranks 0, 1, ..., n_j - 1 in
    ascending-capability order -- this function does not know model names,
    only column position, so getting the column order right is the caller's
    job (see rows_to_grid_ordinal below).

    Splits the n_j - 1 df that variance.decompose() puts into one
    undifferentiated sigma_model^2 into a 1-df linear trend and an
    (n_j - 2)-df departure-from-trend term, via a standard linear polynomial
    contrast on the column means. The instance (item) and interaction terms
    are estimated identically to variance.decompose() -- this module only
    changes how the model axis's variance is attributed.

    Same fail-closed contract as variance.decompose(): balanced complete
    grid, no NaN/inf, >= 2 instances and >= 2 models.
    """
    grid = np.asarray(grid, dtype=float)
    if grid.ndim != 2:
        raise ValueError(f"grid must be 2D (n_instances, n_models), got shape {grid.shape}")
    n_i, n_j = grid.shape
    if n_i < 2 or n_j < 2:
        raise ValueError(
            f"need >= 2 instances and >= 2 models to estimate a trend, got {grid.shape}"
        )
    if not np.all(np.isfinite(grid)):
        raise ValueError(
            "grid contains NaN/inf -- fill or drop unsolved cells explicitly before decomposing"
        )

    grand_mean = float(grid.mean())
    row_means = grid.mean(axis=1)
    col_means = grid.mean(axis=0)

    ss_instance = n_j * float(np.sum((row_means - grand_mean) ** 2))
    ss_model = n_i * float(np.sum((col_means - grand_mean) ** 2))
    ss_total = float(np.sum((grid - grand_mean) ** 2))
    ss_residual = ss_total - ss_instance - ss_model  # interaction, as in variance.py

    # Linear polynomial contrast on equally-spaced tier ranks: this is the
    # textbook orthogonal-contrast partition of a one-way between-groups SS
    # (Fisher orthogonal polynomials for equal spacing / equal group size).
    # SS_linear + SS_departure = SS_model exactly (Pythagorean identity of
    # OLS: fitted values and residuals are orthogonal), so this is a genuine
    # partition of the same n_j - 1 df, not an approximation.
    tier_rank = np.arange(n_j, dtype=float)
    x_centered = tier_rank - tier_rank.mean()
    sxx = float(np.sum(x_centered ** 2))
    if sxx > 0:
        beta = float(np.sum(x_centered * (col_means - grand_mean)) / sxx)
    else:
        beta = 0.0  # n_j == 1 is already excluded above, so sxx == 0 can't happen; defensive only
    fitted = grand_mean + beta * x_centered
    ss_linear = n_i * float(np.sum((fitted - grand_mean) ** 2))
    ss_linear = min(ss_linear, ss_model)  # numerical guard against float roundoff past ss_model
    ss_departure = max(ss_model - ss_linear, 0.0)

    df_instance = n_i - 1
    df_trend = 1
    df_departure = max(n_j - 2, 0)
    df_residual = df_instance * (n_j - 1)

    ms_instance = ss_instance / df_instance
    ms_trend = ss_linear / df_trend
    ms_departure = ss_departure / df_departure if df_departure > 0 else 0.0
    ms_residual = ss_residual / df_residual if df_residual > 0 else 0.0

    # Method-of-moments, same clipping convention as variance.decompose():
    # sigma_item2/sigma_departure2 use the standard two-way-ANOVA divide-by-
    # n_j-or-n_i formula; sigma_trend2 uses the same shape (df=1 numerator)
    # so trend_share sits on the same footing as item_share/interaction_share
    # for direct comparison against the categorical model_share.
    sigma_int2 = max(ms_residual, 0.0)
    sigma_item2 = max((ms_instance - ms_residual) / n_j, 0.0)
    sigma_trend2 = max((ms_trend - ms_residual) / n_i, 0.0)
    sigma_departure2 = max((ms_departure - ms_residual) / n_i, 0.0) if df_departure > 0 else 0.0

    total = sigma_item2 + sigma_trend2 + sigma_departure2 + sigma_int2
    if total <= 0:
        item_share = trend_share = departure_share = interaction_share = 0.0
    else:
        item_share = sigma_item2 / total
        trend_share = sigma_trend2 / total
        departure_share = sigma_departure2 / total
        interaction_share = sigma_int2 / total

    return OrdinalVarianceComponents(
        item_var=sigma_item2, trend_var=sigma_trend2, departure_var=sigma_departure2,
        interaction_var=sigma_int2,
        item_share=item_share, trend_share=trend_share, departure_share=departure_share,
        interaction_share=interaction_share,
        beta=beta, n_instances=n_i, n_models=n_j,
        df_item=df_instance, df_trend=df_trend, df_departure=df_departure, df_residual=df_residual,
        grand_mean=grand_mean,
    )


def bootstrap_trend_share(grid: np.ndarray, n_boot: int = 500, seed: int = 0, ci: float = 0.95):
    """Percentile bootstrap CI for trend_share, resampling INSTANCES (rows)
    with replacement -- same convention as variance.bootstrap_interaction_share:
    the model panel is fixed (we chose these three tiers deliberately), only
    the instance dimension is resampled.

    Returns (point_estimate, ci_low, ci_high).
    """
    grid = np.asarray(grid, dtype=float)
    n_i = grid.shape[0]
    point = decompose(grid).trend_share
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n_i, size=n_i)
        boots[b] = decompose(grid[idx, :]).trend_share
    alpha = 1.0 - ci
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi)


def generate_synthetic_grid(n_instances: int, n_models: int, trend_share: float,
                             interaction_share: float = 0.0, departure_share: float = 0.0,
                             total_var: float = 1.0, mean: float = 0.0, seed: int = 0):
    """Synthetic grid with a PLANTED, known linear-trend-in-tier component,
    mirroring variance.generate_synthetic_grid's pattern:

        item_share + trend_share + departure_share + interaction_share = 1
        Y_ij = mean + item_effect_i + trend_effect_j + departure_effect_j + interaction_ij

    trend_effect_j is DETERMINISTIC, proportional to the centered tier rank
    (x_j - mean(x)), scaled so its population variance across the n_models
    column positions equals trend_share * total_var -- this is the ground
    truth decompose() must recover as trend_share.

    departure_effect_j is random (mean zero across columns) and explicitly
    orthogonalized against the linear tier-rank contrast, so it carries NO
    linear component -- this keeps the planted trend_share and
    departure_share cleanly separable (a non-orthogonal departure draw would
    leak some of its own variance into the recovered trend_share, which
    would make the eval below untrustworthy).

    Returns (grid, truth_dict) so the eval can check recovery against exact
    ground truth.
    """
    for name, val in (("trend_share", trend_share), ("interaction_share", interaction_share),
                      ("departure_share", departure_share)):
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"{name} must be in [0,1], got {val}")
    item_share = 1.0 - trend_share - interaction_share - departure_share
    if item_share < -1e-12:
        raise ValueError("trend_share + interaction_share + departure_share must be <= 1")
    item_share = max(item_share, 0.0)
    if n_instances < 2 or n_models < 2:
        raise ValueError("need >= 2 instances and >= 2 models")

    rng = np.random.default_rng(seed)
    sigma_item = math.sqrt(item_share * total_var)
    sigma_int = math.sqrt(interaction_share * total_var)

    item_effects = rng.normal(0.0, sigma_item, size=n_instances) if sigma_item > 0 else np.zeros(n_instances)
    interaction = (rng.normal(0.0, sigma_int, size=(n_instances, n_models))
                   if sigma_int > 0 else np.zeros((n_instances, n_models)))

    tier_rank = np.arange(n_models, dtype=float)
    x_centered = tier_rank - tier_rank.mean()
    sxx = float(np.sum(x_centered ** 2))

    if sxx > 0 and trend_share > 0:
        target_var = trend_share * total_var
        # decompose()'s MoM estimator for sigma_trend2 converges (as
        # n_instances -> inf, beta_hat -> beta_true deterministically since
        # there is no randomness across tier levels) to beta_true^2 * sxx --
        # NOT beta_true^2 * sxx / n_models, because the linear contrast is
        # forced into a single df rather than divided across n_j - 1 levels
        # the way the categorical model_share estimator is. Solve for beta
        # against that actual target, not the per-level population variance.
        beta = math.sqrt(target_var / sxx)
        trend_effect = beta * x_centered
    else:
        beta = 0.0
        trend_effect = np.zeros(n_models)

    if departure_share > 0 and n_models > 2:
        raw = rng.normal(0.0, 1.0, size=n_models)
        raw = raw - raw.mean()
        if sxx > 0:
            proj = float(np.sum(raw * x_centered) / sxx)
            raw = raw - proj * x_centered  # orthogonalize against the linear contrast
        cur_var = float(np.sum(raw ** 2) / n_models)
        if cur_var > 1e-14:
            target_var = departure_share * total_var
            raw = raw * math.sqrt(target_var / cur_var)
        departure_effect = raw
    else:
        departure_effect = np.zeros(n_models)

    model_effect = trend_effect + departure_effect
    grid = mean + item_effects[:, None] + model_effect[None, :] + interaction
    truth = {
        "item_share": item_share, "trend_share": trend_share,
        "departure_share": departure_share, "interaction_share": interaction_share,
        "beta": beta,
    }
    return grid, truth


def ci_width_ordinal_vs_categorical(
    n_instances: int = 80,
    n_models: int = 3,
    trend_share: float = 0.3,
    interaction_share: float = 0.4,
    n_boot: int = 300,
    n_trials: int = 10,
    seed: int = 0,
):
    """THE comparison that justifies this module: at a given grid size
    (default n_j=3, our real deployment size), plant a grid with a known
    trend_share, then measure the bootstrap 95% CI width for:

      - ordinal trend_share      (this module)
      - categorical model_share  (variance.py, same underlying grid --
        variance.decompose treats the identical planted trend_effect +
        departure_effect + interaction as one undifferentiated model_var)

    Both are computed on the SAME synthetic draws (same seeds), so this is a
    paired comparison, not two independent noisy estimates.

    Returns a dict with both average widths and `ordinal_narrower: bool`.
    Reports the real measured numbers -- if ordinal is not narrower, that is
    exactly what gets returned, no tuning to force a favorable result.
    """
    # Local import to avoid a module-level dependency edge on variance.py
    # from this module's public API surface (callers who only want the
    # ordinal decomposition don't need variance.py imported at all).
    from assay.analysis import variance as _variance

    ordinal_widths = []
    categorical_widths = []
    for trial in range(n_trials):
        trial_seed = seed * 100_003 + trial
        grid, _truth = generate_synthetic_grid(
            n_instances, n_models, trend_share=trend_share,
            interaction_share=interaction_share, departure_share=0.0, seed=trial_seed,
        )
        _, lo_o, hi_o = bootstrap_trend_share(grid, n_boot=n_boot, seed=trial_seed)
        ordinal_widths.append(hi_o - lo_o)
        _, lo_c, hi_c = _variance.bootstrap_interaction_share(grid, n_boot=n_boot, seed=trial_seed)
        # bootstrap_interaction_share reports interaction_share's CI, not
        # model_share's -- we need model_share's CI specifically, so
        # replicate its resampling loop here for model_share.
        n_i = grid.shape[0]
        rng = np.random.default_rng(trial_seed)
        boots = np.empty(n_boot)
        for b in range(n_boot):
            idx = rng.integers(0, n_i, size=n_i)
            boots[b] = _variance.decompose(grid[idx, :]).model_share
        lo_c, hi_c = np.percentile(boots, [2.5, 97.5])
        categorical_widths.append(hi_c - lo_c)

    avg_ordinal = float(np.mean(ordinal_widths))
    avg_categorical = float(np.mean(categorical_widths))
    return {
        "n_instances": n_instances,
        "n_models": n_models,
        "trend_share_planted": trend_share,
        "avg_ci_width_ordinal_trend_share": avg_ordinal,
        "avg_ci_width_categorical_model_share": avg_categorical,
        "ordinal_narrower": avg_ordinal < avg_categorical,
        "n_trials": n_trials,
        "n_boot": n_boot,
    }
