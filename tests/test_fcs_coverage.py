"""Coverage-driven contract tests for the FCS engine's defensive branches.

These tests exercise the reachable kernel paths of :mod:`missingly._fcs`
that the engine-level suite does not reach (issue #69): the scikit-learn
fallbacks behind the statsmodels conditional models, the no-predictor
categorical kernel branch, the non-numeric model-failure fallback, the
method-contract ``TypeError``, the single-level constant rewrite, the
``where`` provenance stamp and the single-chain ``return_history`` shape.
They follow the direct-kernel-call convention of ``test_fcs_contracts.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.discrete.discrete_model as sm_discrete
import statsmodels.miscmodels.ordinal_model as sm_ordinal

from missingly._fcs import (
    _check_constant_targets,
    _conditional_draw,
    _multinomial_proba,
    _no_predictor_draw,
    _ordered_proba,
    impute_fcs,
)


# ---------------------------------------------------------------------------
# deterministic kernel fixtures
# ---------------------------------------------------------------------------


def _two_class_setup(n: int = 80, n_obs: int = 60):
    """Return predictors and balanced binary codes for multinomial probes."""
    rng = np.random.default_rng(11)
    x = rng.normal(size=(n, 2))
    codes = (np.arange(n) % 2).astype(np.int64)
    return x[:n_obs], codes[:n_obs], x[n_obs:]


def _three_class_setup(n: int = 90, n_obs: int = 60):
    """Return predictors and cycling 3-level codes for ordered probes."""
    rng = np.random.default_rng(12)
    x = rng.normal(size=(n, 2))
    codes = np.tile(np.arange(3, dtype=np.int64), n // 3 + 1)[:n]
    return x[:n_obs], codes[:n_obs], x[n_obs:]


class _ExplodingMNLogit:
    """Stand-in whose construction always fails like a broken estimator."""

    def __init__(self, endog, exog):
        self.endog = endog
        self.exog = exog
        raise ValueError("stubbed-mnlogit-failure")


class _ExplodingOrderedModel:
    """Stand-in whose construction always fails like a broken estimator."""

    def __init__(self, endog, exog, distr=None):
        self.endog = endog
        self.exog = exog
        self.distr = distr
        raise ValueError("stubbed-orderedmodel-failure")


class _WrongWidthOrderedModel:
    """Ordered-model stub that predicts one column short of the code count."""

    def __init__(self, endog, exog, distr=None):
        self.endog = endog
        self.exog = exog
        self.distr = distr

    def fit(self, **kwargs):
        self.fit_kwargs = kwargs
        return self

    def predict(self, x):
        return np.zeros((x.shape[0], 1))


# ---------------------------------------------------------------------------
# statsmodels -> scikit-learn fallbacks (_multinomial_proba / _ordered_proba)
# ---------------------------------------------------------------------------


def test_multinomial_proba_uses_sklearn_fallback_when_statsmodels_fails(monkeypatch):
    """A MNLogit failure falls back to reordered LogisticRegression output."""
    monkeypatch.setattr(sm_discrete, "MNLogit", _ExplodingMNLogit)
    x_obs, codes_obs, x_miss = _two_class_setup()
    proba = _multinomial_proba(x_obs, codes_obs, x_miss)
    assert proba.shape == (x_miss.shape[0], 2)
    assert proba.dtype == np.float64
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-10)


def test_ordered_proba_falls_back_when_statsmodels_raises(monkeypatch):
    """An OrderedModel failure delegates the column to the multinomial fit."""
    monkeypatch.setattr(sm_ordinal, "OrderedModel", _ExplodingOrderedModel)
    x_obs, codes_obs, x_miss = _three_class_setup()
    proba = _ordered_proba(x_obs, codes_obs, x_miss)
    assert proba.shape == (x_miss.shape[0], 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-10)


def test_ordered_proba_falls_back_on_predict_width_mismatch(monkeypatch):
    """Predictions with the wrong category width are rejected, not trusted."""
    monkeypatch.setattr(sm_ordinal, "OrderedModel", _WrongWidthOrderedModel)
    x_obs, codes_obs, x_miss = _three_class_setup()
    proba = _ordered_proba(x_obs, codes_obs, x_miss)
    assert proba.shape == (x_miss.shape[0], 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-10)


# ---------------------------------------------------------------------------
# no-predictor and model-failure kernel branches
# ---------------------------------------------------------------------------


def test_no_predictor_draw_uses_category_distribution_for_non_numeric_target():
    """The no-predictor kernel draws from category counts, not resampling.

    The engine encodes categoricals to float codes before the chain loop, so
    this kernel branch is exercised directly, as in ``test_fcs_contracts``.
    """
    frame = pd.DataFrame({"g": pd.array([1.0, 2.0, np.nan], dtype=object)})
    mask = frame["g"].isna()
    draws, expected = _no_predictor_draw(frame, "g", mask, np.random.default_rng(0))
    assert set(np.unique(draws)) <= {1.0, 2.0}
    assert expected.tolist() == [1.5]


def test_conditional_draw_non_numeric_target_falls_back_to_mode():
    """A failing classifier on a non-numeric target falls back to the mode."""
    z = pd.DataFrame(
        {
            "g": pd.array([0.0, 0.0, 0.0, np.nan], dtype=object),
            "x": [1.0, 2.0, 3.0, 4.0],
        }
    )
    mask = pd.Series([False, False, False, True])
    with pytest.warns(UserWarning, match="falling back to the observed column"):
        draws, expected = _conditional_draw(
            "multinomial",
            "g",
            z,
            mask,
            ["x"],
            np.random.default_rng(2),
            None,
            False,
            5,
        )
    assert draws.tolist() == [0.0]
    assert expected.tolist() == [0.0]


# ---------------------------------------------------------------------------
# method-contract and degenerate-target rewrites
# ---------------------------------------------------------------------------


def test_non_string_method_override_raises_type_error():
    """A non-string ``methods`` value is a TypeError, not an engine crash."""
    df = pd.DataFrame({"x": [1.0, np.nan, 3.0, 4.0], "y": [1.0, 2.0, 3.0, 4.0]})
    with pytest.raises(TypeError, match="must be a string"):
        impute_fcs(df, methods={"x": 5}, max_iter=2, random_state=0)


def test_check_constant_targets_rewrites_single_level_observations():
    """A classifier on single-level observations collapses to ``constant``."""
    work = pd.DataFrame({"g": [0.0, 0.0, 0.0]})
    mask = pd.DataFrame({"g": [False, False, False]})
    methods = {"g": "logit"}
    _check_constant_targets(methods, work, mask)
    assert methods["g"] == "constant"


def test_check_constant_targets_rewrites_empty_observations():
    """A classifier with no observed cells at all also collapses."""
    work = pd.DataFrame({"g": [0.0, 1.0]})
    mask = pd.DataFrame({"g": [True, True]})
    methods = {"g": "multinomial"}
    _check_constant_targets(methods, work, mask)
    assert methods["g"] == "constant"


def test_check_constant_targets_keeps_two_level_observations():
    """Two observed levels stay on the requested classifier method."""
    work = pd.DataFrame({"g": [0.0, 1.0, 0.0]})
    mask = pd.DataFrame({"g": [False, False, False]})
    methods = {"g": "ordered"}
    _check_constant_targets(methods, work, mask)
    assert methods["g"] == "ordered"


# ---------------------------------------------------------------------------
# result-construction branches of the public entry point
# ---------------------------------------------------------------------------


def test_where_mask_provenance_flag_recorded():
    """``where`` runs stamp the plan provenance with the mask flag."""
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0], "b": [np.nan, 2.0, 3.0, 4.0]})
    result = impute_fcs(
        df, max_iter=2, random_state=0, where=df.isna(), return_result=True
    )
    assert result.data.plan.provenance["where_mask"] == "original_missing_subset"


def test_return_history_single_chain_returns_frame_and_history():
    """``return_history`` with one chain returns a pair, not lists."""
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0], "b": [np.nan, 2.0, 3.0, 4.0]})
    frame, history = impute_fcs(df, max_iter=2, random_state=0, return_history=True)
    assert isinstance(frame, pd.DataFrame)
    assert not frame.isna().any().any()
    assert isinstance(history, dict)
    assert set(history) == {"a", "b"}
