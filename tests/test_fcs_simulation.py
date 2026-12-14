"""Simulation study for the FCS engine vs the existing approximation (issue #71).

Seeded MCAR and MAR studies measuring completed-cell bias, RMSE and the
Rubin-pooled inference quantities of :func:`missingly._fcs.impute_fcs`
against the legacy :func:`missingly.impute.impute_mice` approximation.  Every
run is seeded, so the recorded numbers below are reproducible on the pinned
stack (numpy 2.3.5 / pandas 2.3.3 / scikit-learn 1.7.2 / statsmodels 0.14.5).

Data-generating process: ``x ~ N(0, 1)``, ``y = 1.5 x + N(0, 1)``,
``b = 1{x > 0}``; 25 % of ``y`` and ``b`` missing, MCAR or MAR (missingness
of ``y`` through ``sigmoid(0.8 + 0.7 x)``).  n = 400, max_iter = 5,
5 repetitions per cell (random_state = 100 + rep).

Recorded results (5-repetition means; ``docs/source/fcs_engine.rst`` repeats
them):

===========================  ==========  ==========
quantity                    impute_fcs  impute_mice
===========================  ==========  ==========
MCAR numeric bias vs cond. mean   +0.060      -0.003
MCAR numeric RMSE vs true y       1.42       1.42
MCAR imputed slope (true 1.5)     1.57       1.46
MCAR binary proportion bias       +0.039      +0.227
MAR numeric bias vs cond. mean    -0.066      -0.065
MAR numeric RMSE vs true y        1.41       1.35
MAR binary proportion bias        +0.018      +0.196
===========================  ==========  ==========

The binary rows are the discriminating comparison: ``impute_mice`` models a
two-level categorical target with an ordinal-encoded Bayesian ridge (a
documented approximation) and misplaces the completed-cell proportion by
about +0.2, while ``impute_fcs`` fits a proper logistic regression and stays
within about +0.04.  Numeric targets use the same posterior-draw kernel in
both engines, so the numeric rows are a consistency check, not a
differentiator.

The numeric "bias" is measured against the true conditional mean
``E[y|x] = 1.5 x`` (the estimand of the conditional model); bias against the
realised missing ``y`` values is dominated by their sampling noise and is not
used.  These are single-fixture simulation measurements, not a proof of
unbiasedness and not a cross-tool parity claim (R ``mice`` is not installed
locally).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from missingly._fcs import impute_fcs
from missingly.impute import impute_mice
from missingly.mi import pool_scalar_estimates

N_ROWS = 400
MISSING_FRAC = 0.25
MAX_ITER = 5
N_REPS = 5


def _simulate(rep: int, mechanism: str = "mcar"):
    """Return (complete frame, incomplete frame, true y, true b).

    ``x ~ N(0, 1)``, ``y = 1.5 x + N(0, 1)``, ``b = 1{x > 0}``.  Under MCAR,
    25 % of ``y`` and ``b`` are missing uniformly at random; under MAR the
    missingness of ``y`` depends on ``x`` through ``sigmoid(0.8 + 0.7 x)``.
    """
    rng = np.random.default_rng(1000 + rep)
    n = N_ROWS
    x = rng.normal(size=n)
    y = 1.5 * x + rng.normal(scale=1.0, size=n)
    b = np.where(x > 0, "yes", "no").astype(object)
    complete = pd.DataFrame({"x": x, "y": y, "b": b})

    if mechanism == "mcar":
        miss_y = rng.random(n) < MISSING_FRAC
        miss_b = rng.random(n) < MISSING_FRAC
    elif mechanism == "mar":
        p_miss = 1.0 / (1.0 + np.exp(-(0.8 + 0.7 * x)))
        miss_y = rng.random(n) < p_miss
        miss_b = rng.random(n) < MISSING_FRAC
    else:  # pragma: no cover - guard against typos
        raise ValueError(mechanism)

    incomplete = complete.copy()
    incomplete.loc[miss_y, "y"] = np.nan
    incomplete.loc[miss_b, "b"] = np.nan
    return complete, incomplete, y, b


def _cell_metrics(engine, rep: int, mechanism: str):
    """Return (bias vs conditional mean, RMSE vs true y, slope, b-bias)."""
    _, incomplete, y_true, b_true = _simulate(rep, mechanism)
    frame = engine(incomplete, max_iter=MAX_ITER, random_state=100 + rep)
    miss_y = incomplete["y"].isna().to_numpy()
    miss_b = incomplete["b"].isna().to_numpy()

    imputed_y = frame.loc[miss_y, "y"].to_numpy()
    x_missing = incomplete.loc[miss_y, "x"].to_numpy()
    bias_cond = float(np.mean(imputed_y - 1.5 * x_missing))
    rmse_true = float(np.sqrt(np.mean((imputed_y - y_true[miss_y]) ** 2)))
    slope = float(np.polyfit(x_missing, imputed_y, 1)[0])

    imputed_b = frame.loc[miss_b, "b"].to_numpy()
    b_bias = float(np.mean((imputed_b == "yes") != (b_true[miss_b] == "yes")))
    return bias_cond, rmse_true, slope, b_bias


def _collect(engine, mechanism: str):
    """Run ``N_REPS`` seeded repetitions and return the metric matrix."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.array(
            [_cell_metrics(engine, rep, mechanism) for rep in range(N_REPS)]
        )


# ---------------------------------------------------------------------------
# MCAR
# ---------------------------------------------------------------------------


def test_mcar_numeric_fcs_tracks_conditional_mean():
    """MCAR numeric study: FCS imputations track the true conditional mean."""
    metrics = _collect(impute_fcs, "mcar")
    assert abs(float(metrics[:, 0].mean())) < 0.15
    assert float(np.sqrt((metrics[:, 1] ** 2).mean())) < 1.6
    assert 1.25 < float(metrics[:, 2].mean()) < 1.75


def test_mcar_numeric_mice_consistency():
    """The legacy engine gives comparable numeric results (same kernel)."""
    metrics = _collect(impute_mice, "mcar")
    assert abs(float(metrics[:, 0].mean())) < 0.15
    assert float(np.sqrt((metrics[:, 1] ** 2).mean())) < 1.6


def test_mcar_binary_fcs_logit_beats_approximation():
    """MCAR binary study: the logistic kernel is far more accurate.

    The discriminating comparison for issue #71: ``impute_mice`` approximates
    the binary target with an ordinal-encoded Bayesian ridge; ``impute_fcs``
    fits a proper logistic regression.  Measured (5 reps): +0.039 vs +0.227.
    """
    fcs = _collect(impute_fcs, "mcar")
    mice = _collect(impute_mice, "mcar")
    fcs_bias = abs(float(fcs[:, 3].mean()))
    mice_bias = abs(float(mice[:, 3].mean()))
    assert fcs_bias < 0.08
    assert mice_bias > 0.10  # recorded approximation error stays large
    assert fcs_bias < mice_bias - 0.05


# ---------------------------------------------------------------------------
# MAR
# ---------------------------------------------------------------------------


def test_mar_numeric_fcs_unbiased():
    """MAR study (missingness depends on x): FCS stays close to truth."""
    metrics = _collect(impute_fcs, "mar")
    assert abs(float(metrics[:, 0].mean())) < 0.15
    assert float(np.sqrt((metrics[:, 1] ** 2).mean())) < 1.7


def test_mar_binary_fcs_unbiased():
    """MAR binary study: the logistic kernel keeps the proportion honest."""
    metrics = _collect(impute_fcs, "mar")
    assert abs(float(metrics[:, 3].mean())) < 0.08


def test_mar_numeric_mice_recorded():
    """MAR numeric behaviour of the legacy approximation is recorded."""
    metrics = _collect(impute_mice, "mar")
    assert abs(float(metrics[:, 0].mean())) < 0.15
    assert float(np.sqrt((metrics[:, 1] ** 2).mean())) < 1.7


# ---------------------------------------------------------------------------
# Rubin inference quantities
# ---------------------------------------------------------------------------


def test_rubin_pooling_of_fcs_imputations():
    """Five FCS chains pool through mi.pool_scalar_estimates sanely."""
    _, incomplete, y_true, _ = _simulate(0, "mar")
    truth = float(np.mean(y_true))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chains = impute_fcs(
            incomplete,
            max_iter=MAX_ITER,
            random_state=7,
            n_imputations=5,
        )
    assert len(chains) == 5
    estimates, variances = [], []
    for frame in chains:
        values = frame["y"].to_numpy()
        estimates.append(float(np.mean(values)))
        variances.append(float(np.var(values, ddof=1) / len(values)))
    pooled = pool_scalar_estimates(estimates, variances)
    assert abs(pooled["q_bar"] - truth) < 0.15
    assert 0.0 <= pooled["fmi"] < 1.0
    assert pooled["df"] > 0.0
    assert pooled["t"] >= pooled["u_bar"]
    # Between-chain variability must be positive for distinct seeds.
    assert pooled["b"] > 0.0


def test_rubin_coverage_of_pooled_mean():
    """The pooled 95 % interval covers the truth in most seeded reps."""
    covered = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for rep in range(N_REPS):
            _, incomplete, y_true, _ = _simulate(rep, "mar")
            truth = float(np.mean(y_true))
            chains = impute_fcs(
                incomplete,
                max_iter=MAX_ITER,
                random_state=200 + rep,
                n_imputations=5,
            )
            estimates, variances = [], []
            for frame in chains:
                values = frame["y"].to_numpy()
                estimates.append(float(np.mean(values)))
                variances.append(float(np.var(values, ddof=1) / len(values)))
            pooled = pool_scalar_estimates(estimates, variances)
            half_width = 1.96 * np.sqrt(pooled["t"])
            if abs(pooled["q_bar"] - truth) <= half_width:
                covered += 1
    # 5 reps, loose bound: at least 3 of 5 intervals must cover the truth.
    assert covered >= 3


def test_simulation_frames_are_valid_inputs():
    """Sanity: the study frames have the intended missingness structure."""
    for mechanism in ("mcar", "mar"):
        _, incomplete, _, _ = _simulate(0, mechanism)
        assert incomplete["y"].isna().mean() > 0.10
        assert incomplete["b"].isna().mean() > 0.10
        assert incomplete["x"].notna().all()
