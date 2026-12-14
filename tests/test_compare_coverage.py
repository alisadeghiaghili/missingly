"""Degenerate-input coverage for the comparison utilities (issue #69).

Covers the default method/strategy lists, the no-column guard, the
mixed-metric error row, and the non-estimator fallback of the classifier
detection.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from missingly.compare import compare_imputations, cv_compare_imputations


class _UninspectableRegressor:
    """Duck-typed regressor whose sklearn tag lookup raises AttributeError.

    ``sklearn.base.is_classifier`` re-raises an ``AttributeError`` whose
    message is not the "no attribute" fallback text, so
    :func:`cv_compare_imputations` must fall back to the regressor (KFold)
    path for such objects.
    """

    def __init__(self, **params):
        self._impl = LinearRegression(**params)

    def __getattr__(self, name):
        if name.startswith("__sklearn"):
            raise AttributeError
        return getattr(self._impl, name)

    def get_params(self, deep=True):
        return self._impl.get_params(deep=deep)

    def set_params(self, **params):
        self._impl.set_params(**params)
        return self

    def fit(self, x, y):
        self._impl.fit(x, y)
        return self

    def predict(self, x):
        return self._impl.predict(x)

    def score(self, x, y):
        return self._impl.score(x, y)


def test_compare_imputations_default_methods_run_all_seven():
    """The default method list covers all seven built-in imputers."""
    frame = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "y": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        }
    )
    result = compare_imputations(frame, mask_frac=0.2, random_state=0)
    assert set(result.index) == {
        "impute_mean",
        "impute_median",
        "impute_mode",
        "impute_knn",
        "impute_mice",
        "impute_rf",
        "impute_gb",
    }
    assert result["RMSE"].notna().all()


def test_compare_imputations_requires_columns():
    """A frame without columns has nothing to evaluate."""
    with pytest.raises(ValueError, match="no columns to evaluate"):
        compare_imputations(pd.DataFrame())


class _DeliberateFailureError(RuntimeError):
    """Sentinel error raised to exercise the error-row path."""

    def __init__(self):
        super().__init__("deliberate failure")


def _failing_method(_frame):
    raise _DeliberateFailureError()


def test_compare_imputations_error_row_keeps_both_metrics_nan():
    """A failing method on a mixed frame NaNs both metrics and flags Error."""
    frame = pd.DataFrame({"num": [1.0, 2.0, 3.0, 4.0], "cat": ["a", "b", "a", "b"]})
    result = compare_imputations(
        frame, methods=[_failing_method], mask_frac=0.25, random_state=0
    )
    assert result["RMSE"].isna().all()
    assert result["Accuracy"].isna().all()
    assert result["Score"].isna().all()
    assert "deliberate failure" in result["Error"].iloc[0]


def test_compare_imputations_error_row_categorical_only():
    """A failing method on a categorical frame reports Accuracy only."""
    frame = pd.DataFrame({"cat": ["a", "b", "a", "b"]})
    result = compare_imputations(
        frame, methods=[_failing_method], mask_frac=0.25, random_state=0
    )
    assert "RMSE" not in result.columns
    assert result["Accuracy"].isna().all()
    assert "deliberate failure" in result["Error"].iloc[0]


def test_cv_compare_default_strategy_list():
    """The default strategy list is the documented five-strategy set."""
    rng = np.random.default_rng(0)
    features = pd.DataFrame({"a": rng.normal(size=30), "b": rng.normal(size=30)})
    features.iloc[[0, 7, 14], 0] = np.nan
    y = rng.integers(0, 2, size=30)
    result = cv_compare_imputations(
        features, y, estimator=LogisticRegression(), n_splits=2, random_state=0
    )
    assert set(result.index) == {"mean", "median", "mode", "knn", "mice"}
    assert result["mean_score"].notna().all()


def test_cv_compare_accepts_tag_less_estimator():
    """An estimator that breaks tag lookup falls back to the KFold path."""
    rng = np.random.default_rng(1)
    features = pd.DataFrame({"a": rng.normal(size=24), "b": rng.normal(size=24)})
    features.iloc[[0, 5, 9], 0] = np.nan
    y = rng.normal(size=24)
    result = cv_compare_imputations(
        features,
        y,
        estimator=_UninspectableRegressor(),
        strategies=["mean"],
        n_splits=2,
    )
    assert list(result.index) == ["mean"]
    assert np.isfinite(result["mean_score"].iloc[0])
