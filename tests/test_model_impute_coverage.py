"""Coverage-driven tests for the model-imputer fallback branches (issue #69).

Targets the uncovered defensive paths of :mod:`missingly._model_impute` —
``_is_nan_scalar``'s exception guard, the polr ordered-fill ``.values``
unwrap, the temporal-target label remap and the strict-mode multinomial
raise — plus the mode-fallback branch of ``_decode`` in
:mod:`missingly._impute_helpers`.  Direct-kernel calls follow the
convention of the existing conditional-fallback contract tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import missingly._model_impute as model_impute
from missingly._impute_helpers import _decode, _split_encode
from missingly._model_impute import (
    _is_nan_scalar,
    _polr_multinomial_fill,
    _polr_ordered_fill,
)
from missingly.exceptions import ImputationError


def test_is_nan_scalar_swallows_isna_failures(monkeypatch):
    """A raising ``pd.isna`` degrades the scalar check to ``False``.

    pandas 2.x ``isna`` never raises on plain scalars, so the guard is
    exercised with a stubbed ``isna`` that fails like an exotic scalar
    would.
    """

    def _boom(_value):
        raise ValueError("stubbed-isna-failure")

    monkeypatch.setattr(model_impute.pd, "isna", _boom)
    assert _is_nan_scalar(object()) is False


def test_is_nan_scalar_normal_path_control():
    """Control: without the stub, missing and observed scalars classify."""
    assert _is_nan_scalar(pd.NA) is True
    assert _is_nan_scalar(np.nan) is True
    assert _is_nan_scalar("observed") is False


class _DataFramePredictOrderedModel:
    """Ordered-model stub whose ``predict`` returns a pandas frame."""

    def __init__(self, endog, exog, distr=None):
        self.endog = endog
        self.exog = exog
        self.distr = distr

    def fit(self, **kwargs):
        self.fit_kwargs = kwargs
        return self

    def predict(self, x):
        return pd.DataFrame(
            np.array([[0.7, 0.3], [0.4, 0.6]]),
            index=[f"row_{i}" for i in range(x.shape[0])],
        )


def test_polr_ordered_fill_unwraps_pandas_predictions():
    """The ordered fill unwraps ``.values`` when predict returns a frame."""
    result = pd.DataFrame({"c": pd.array(["a", "b", None, None], dtype=object)})
    missing_mask = result["c"].isna()
    y_obs = result.loc[~missing_mask, "c"].to_numpy()
    x_obs_clean = np.array([[1.0, 2.0], [2.0, 1.0]])
    x_miss_clean = np.array([[3.0, 1.0], [2.0, 2.0]])
    ok = _polr_ordered_fill(
        result,
        missing_mask,
        "c",
        x_obs_clean,
        x_miss_clean,
        y_obs,
        ["a", "b"],
        _DataFramePredictOrderedModel,
        False,
    )
    assert ok is True
    assert not result["c"].isna().any()
    assert result["c"].tolist() == ["a", "b", "a", "b"]


def test_polr_multinomial_fill_remaps_temporal_labels():
    """Datetime targets are encoded to codes and mapped back for output."""
    result = pd.DataFrame({"d": pd.to_datetime(["2020-01-01", "2020-01-08", None])})
    missing_mask = result["d"].isna()
    y_obs = result.loc[~missing_mask, "d"].to_numpy()
    x_obs_clean = np.array([[1.0], [2.0]])
    x_miss_clean = np.array([[1.5]])
    _polr_multinomial_fill(
        result, missing_mask, "d", x_obs_clean, x_miss_clean, y_obs, 0, False
    )
    assert not result["d"].isna().any()
    allowed = {pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-08")}
    assert pd.Timestamp(result.loc[missing_mask, "d"].iloc[0]) in allowed


def test_polr_multinomial_fill_strict_mode_raises():
    """A second model failure under strict_mode raises ImputationError."""
    result = pd.DataFrame({"c": pd.array(["a", "a", "a", None], dtype=object)})
    missing_mask = result["c"].isna()
    y_obs = np.array(["a", "a", "a"])
    x_obs_clean = np.array([[1.0], [2.0], [3.0]])
    x_miss_clean = np.array([[1.5]])
    with pytest.raises(ImputationError):
        _polr_multinomial_fill(
            result, missing_mask, "c", x_obs_clean, x_miss_clean, y_obs, 0, True
        )


def test_decode_fills_leftover_nan_with_category_mode():
    """NaN among valid codes decodes through the observed category mode."""
    source = pd.DataFrame({"label": ["a", "b", "a", None]})
    encoded, cat_cols, num_cols, encoder, cat_dtypes = _split_encode(source)
    assert cat_cols == ["label"]
    assert num_cols == []
    decoded = _decode(encoded, cat_cols, encoder, cat_dtypes)
    assert decoded["label"].tolist() == ["a", "b", "a", "a"]
