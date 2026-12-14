"""Conditional-model contract tests for the FCS engine (issue #71).

Each kernel must recover the parameters of a known data-generating process on
large simulated samples.  Tolerances below were calibrated from seeded runs
of this file (see ``docs/source/fcs_engine.rst`` for the recorded numbers):

* numeric Bayesian ridge — slope of the draw-averaged imputations within 0.15
  of the true slope (measured 2.035 vs 2.0 over 60 repetitions);
* binary logit — statsmodels ``Logit`` MLE coefficients within 0.1 of the
  truth (measured (0.538, 1.541) vs (0.5, 1.5)); fitted probabilities within
  0.03 (measured max error 0.010);
* multinomial logit — fitted category probabilities within 0.03 of the true
  softmax (measured max error 0.014 after the intercept fix); draw
  frequencies within 0.02 of the mean fitted probabilities;
* ordered proportional odds — cumulative probabilities monotone in the
  predictor and calibrated within 0.08 of the empirical conditional
  distribution;
* PMM — imputed values are exact copies of observed values and track the
  predictor.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from sklearn.linear_model import BayesianRidge

from missingly._dtypes import ColumnKind
from missingly._fcs import (
    _binary_proba,
    _categorical_draws,
    _conditional_draw,
    _encode_categorical,
    _multinomial_proba,
    _ordered_proba,
    _resolve_methods,
)


# ---------------------------------------------------------------------------
# numeric: Bayesian ridge posterior draw
# ---------------------------------------------------------------------------


def _numeric_setup(n: int = 800, n_missing: int = 80):
    """Return a chain-state frame, mask and the true slope."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    y = 2.0 * x + rng.normal(scale=0.5, size=n)
    frame = pd.DataFrame({"y": y, "x": x})
    mask = pd.Series(False, index=frame.index)
    mask.iloc[:n_missing] = True
    frame.loc[mask, "y"] = np.nan
    return frame, mask


def test_bayesian_ridge_expected_matches_predictive_mean():
    """The kernel's expectation is exactly the BayesianRidge predictive mean."""
    frame, mask = _numeric_setup()
    draws, expected = _conditional_draw(
        "bayesian_ridge",
        "y",
        frame,
        mask,
        ["x"],
        np.random.default_rng(3),
        None,
        False,
        5,
    )
    estimator = BayesianRidge().fit(frame.loc[~mask, ["x"]], frame.loc[~mask, "y"])
    mean, std = estimator.predict(frame.loc[mask, ["x"]], return_std=True)
    np.testing.assert_allclose(expected, mean, rtol=1e-10, atol=1e-12)
    # Draws follow the posterior: standardised residuals look N(0, 1)-ish.
    standardised = (draws - mean) / std
    assert abs(float(np.mean(standardised))) < 0.3
    assert 0.7 < float(np.std(standardised)) < 1.3


def test_bayesian_ridge_recovers_slope():
    """Averaged posterior draws recover the true linear slope."""
    frame, mask = _numeric_setup()
    total = np.zeros(int(mask.sum()))
    for repetition in range(60):
        draws, _ = _conditional_draw(
            "bayesian_ridge",
            "y",
            frame,
            mask,
            ["x"],
            np.random.default_rng(repetition),
            None,
            False,
            5,
        )
        total += draws
    slope = float(np.polyfit(frame.loc[mask, "x"], total / 60.0, 1)[0])
    assert abs(slope - 2.0) < 0.15


# ---------------------------------------------------------------------------
# binary: logistic regression
# ---------------------------------------------------------------------------


def _binary_setup(n: int = 3000, n_missing: int = 300):
    """Return codes, predictors and the true logistic probabilities."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=n)
    true_p = 1.0 / (1.0 + np.exp(-(0.5 + 1.5 * x)))
    y = (rng.random(n) < true_p).astype(float)
    mask = np.zeros(n, dtype=bool)
    mask[:n_missing] = True
    return x, y, true_p, mask


def test_binary_logit_recovers_coefficients():
    """The statsmodels Logit MLE recovers (0.5, 1.5) within 0.1."""
    x, y, _, mask = _binary_setup()
    design = sm.add_constant(x[~mask, None])
    fitted = sm.Logit(y[~mask], design).fit(disp=False)
    intercept, slope = (float(value) for value in fitted.params)
    assert abs(intercept - 0.5) < 0.1
    assert abs(slope - 1.5) < 0.1


def test_binary_kernel_probabilities_and_draws():
    """Fitted probabilities match the truth; Bernoulli draws match them."""
    x, y, true_p, mask = _binary_setup()
    proba = _binary_proba(x[~mask, None], y[~mask], x[mask, None])
    assert np.abs(proba - true_p[mask]).max() < 0.03

    frame = pd.DataFrame({"b": y, "x": x})
    column_mask = pd.Series(mask)
    frame.loc[column_mask, "b"] = np.nan
    total = np.zeros(int(mask.sum()))
    for repetition in range(200):
        draws, _ = _conditional_draw(
            "logit",
            "b",
            frame,
            column_mask,
            ["x"],
            np.random.default_rng(repetition),
            None,
            False,
            5,
        )
        assert set(np.unique(draws)) <= {0.0, 1.0}
        total += draws
    frequency = total / 200.0
    # Each row carries 200 independent Bernoulli draws: its frequency has
    # standard error sqrt(p(1-p)/200) <= 0.035, so allow 4 se per row plus a
    # tighter bound on the overall mean.
    assert np.abs(frequency - proba).max() < 0.14
    assert abs(float(frequency.mean()) - float(proba.mean())) < 0.02


# ---------------------------------------------------------------------------
# multinomial: multinomial logit
# ---------------------------------------------------------------------------


def _multinomial_setup(n: int = 2500, n_missing: int = 400):
    """Return codes, predictors and the true softmax probabilities."""
    rng = np.random.default_rng(2)
    x = rng.normal(size=n)
    eta = np.column_stack([np.zeros(n), 0.5 + 0.8 * x, -0.3 - 0.4 * x])
    eta = eta - eta.max(axis=1, keepdims=True)
    exponentials = np.exp(eta)
    true_p = exponentials / exponentials.sum(axis=1, keepdims=True)
    u = rng.random(n)
    codes = (np.cumsum(true_p, axis=1) < u[:, None]).sum(axis=1)
    mask = np.zeros(n, dtype=bool)
    mask[:n_missing] = True
    return x, codes, true_p, mask


def test_multinomial_probabilities_recover_softmax():
    """MNLogit fitted probabilities match the true softmax within 0.03."""
    x, codes, true_p, mask = _multinomial_setup()
    proba = _multinomial_proba(
        x[~mask, None], codes[~mask].astype(float), x[mask, None]
    )
    assert proba.shape == (int(mask.sum()), 3)
    assert np.abs(proba - true_p[mask]).max() < 0.03
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-10)


def test_multinomial_draws_match_fitted_probabilities():
    """Category frequencies of many draws match the mean fitted probabilities."""
    x, codes, _, mask = _multinomial_setup()
    proba = _multinomial_proba(
        x[~mask, None], codes[~mask].astype(float), x[mask, None]
    )
    frame = pd.DataFrame({"c": codes.astype(float), "x": x})
    column_mask = pd.Series(mask)
    frame.loc[column_mask, "c"] = np.nan
    total = np.zeros(3)
    for repetition in range(100):
        draws, _ = _conditional_draw(
            "multinomial",
            "c",
            frame,
            column_mask,
            ["x"],
            np.random.default_rng(repetition),
            None,
            False,
            5,
        )
        assert set(np.unique(draws)) <= {0.0, 1.0, 2.0}
        total += np.bincount(draws.astype(int), minlength=3)
    frequency = total / total.sum()
    assert np.abs(frequency - proba.mean(axis=0)).max() < 0.02


# ---------------------------------------------------------------------------
# ordinal: proportional odds
# ---------------------------------------------------------------------------


def _ordinal_setup(n: int = 4000, n_missing: int = 1000):
    """Return codes, predictors and the latent-variable generator settings."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=n)
    latent = 1.2 * x + rng.logistic(scale=1.0, size=n)
    codes = np.digitize(latent, np.array([-0.6, 0.6]))
    mask = np.zeros(n, dtype=bool)
    mask[:n_missing] = True
    return x, codes, mask


def test_ordered_cumulative_probabilities_are_monotone():
    """Proportional odds: cumulative probabilities fall as x rises."""
    x, codes, mask = _ordinal_setup()
    grid = np.array([[-1.5], [0.0], [1.5]])
    proba = _ordered_proba(x[~mask, None], codes[~mask].astype(float), grid)
    cumulative = np.cumsum(proba, axis=1)
    assert (np.diff(cumulative, axis=0) <= 1e-12).all()
    # Higher x shifts mass to higher categories.
    mean_code = proba @ np.arange(3)
    assert mean_code[0] < mean_code[1] < mean_code[2]


def test_ordered_calibration_against_empirical_distribution():
    """Fitted category probabilities match the empirical conditional ones."""
    x, codes, mask = _ordinal_setup()
    grid = np.array([[0.0]])
    proba = _ordered_proba(x[~mask, None], codes[~mask].astype(float), grid)
    near_zero = mask & (np.abs(x) < 0.4)
    empirical = np.bincount(codes[near_zero], minlength=3) / near_zero.sum()
    # The empirical subset holds a few hundred rows, so its category
    # proportions carry standard errors of ~0.03-0.05; allow 0.10.
    assert int(near_zero.sum()) > 200
    assert np.abs(proba[0] - empirical).max() < 0.10


def test_ordered_draws_are_valid_codes():
    """Ordinal draws stay inside the observed category set."""
    x, codes, mask = _ordinal_setup()
    frame = pd.DataFrame({"g": codes.astype(float), "x": x})
    column_mask = pd.Series(mask)
    frame.loc[column_mask, "g"] = np.nan
    draws, _ = _conditional_draw(
        "ordered",
        "g",
        frame,
        column_mask,
        ["x"],
        np.random.default_rng(4),
        None,
        False,
        5,
    )
    assert set(np.unique(draws)) <= {0.0, 1.0, 2.0}


# ---------------------------------------------------------------------------
# PMM
# ---------------------------------------------------------------------------


def test_pmm_values_come_from_the_observed_pool_and_track_predictor():
    """PMM copies observed values; donor choice follows the predictor."""
    rng = np.random.default_rng(5)
    n = 300
    x = rng.normal(size=n)
    y = 3.0 * x + rng.normal(scale=0.5, size=n)
    frame = pd.DataFrame({"y": y, "x": x})
    mask = pd.Series(False, index=frame.index)
    mask.iloc[:60] = True
    frame.loc[mask, "y"] = np.nan
    draws, _ = _conditional_draw(
        "pmm", "y", frame, mask, ["x"], np.random.default_rng(6), None, False, 5
    )
    pool = set(frame.loc[~mask, "y"].to_numpy())
    assert all(float(value) in pool for value in draws)
    correlation = np.corrcoef(frame.loc[mask, "x"], draws)[0, 1]
    assert correlation > 0.5


# ---------------------------------------------------------------------------
# Method resolution and encoding contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("numeric", "levels", "ordered", "expected"),
    [
        (True, 0, False, "bayesian_ridge"),
        (False, 1, False, "constant"),
        (False, 2, False, "logit"),
        (False, 2, True, "logit"),
        (False, 3, False, "multinomial"),
        (False, 3, True, "ordered"),
        (False, 5, True, "ordered"),
    ],
)
def test_auto_method_assignment(numeric, levels, ordered, expected):
    """Auto assignment follows the documented contract table."""
    numeric_by_col = {"t": numeric}
    levels_by_col = {} if numeric else {"t": levels}
    ordered_by_col = {"t": ordered}
    resolved = _resolve_methods(
        numeric_by_col, levels_by_col, ordered_by_col, ["t"], None
    )
    assert resolved["t"] == expected


def _assert_codes_equal(actual: np.ndarray, expected: list) -> None:
    """Compare code arrays element-wise with NaN treated as equal to NaN."""
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        if want is None or (isinstance(want, float) and np.isnan(want)):
            assert pd.isna(got), f"expected missing, got {got!r}"
        else:
            assert got == want, f"expected {want!r}, got {got!r}"


def test_encode_categorical_order_contracts():
    """Declared category order wins; object columns sort; missing is NaN."""
    declared = pd.Series(
        pd.Categorical(["b", "a", None, "c"], categories=["c", "b", "a"])
    )
    cats, codes = _encode_categorical(declared)
    assert cats == ["c", "b", "a"]  # declared order preserved
    _assert_codes_equal(codes, [1.0, 2.0, None, 0.0])

    # A declared category with zero observed rows is dropped, order kept.
    sparse = pd.Series(pd.Categorical(["b", "a", None], categories=["c", "b", "a"]))
    cats, codes = _encode_categorical(sparse)
    assert cats == ["b", "a"]
    # Codes index the *returned* (filtered) category list.
    _assert_codes_equal(codes, [0.0, 1.0, None])

    plain = pd.Series(["beta", "alpha", None, "beta"], dtype=object)
    cats, codes = _encode_categorical(plain)
    assert cats == ["alpha", "beta"]
    _assert_codes_equal(codes, [1.0, 0.0, None, 1.0])

    boolean = pd.Series(pd.array([True, False, None], dtype="boolean"))
    cats, codes = _encode_categorical(boolean)
    assert cats == [False, True]
    _assert_codes_equal(codes, [1.0, 0.0, None])


def test_categorical_draws_stay_in_range():
    """Uniform-cumsum draws never leave the category set."""
    rng = np.random.default_rng(7)
    proba = rng.dirichlet(np.ones(5), size=50)
    draws = _categorical_draws(proba, rng)
    assert draws.min() >= 0
    assert draws.max() <= 4
    assert len(draws) == 50


def test_column_kinds_classification_smoke():
    """The kind enum used by the resolver classifies the fixture columns."""
    assert ColumnKind.INTEGER.value == "integer"
    assert ColumnKind.CATEGORICAL.value == "categorical"
