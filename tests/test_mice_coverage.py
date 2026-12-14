"""Execution-control coverage for the MICE engine (issue #69).

Covers both seeding branches of the manual loop and the bounds/where
validation guards.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator
from sklearn.linear_model import LinearRegression

from missingly.mice import impute_mice


class _SeededRegressor(BaseEstimator):
    """Deterministic regressor that exposes ``random_state``.

    scikit-learn 1.7 dropped ``random_state`` from ``BayesianRidge`` and
    ``LinearRegression``, so the manual loop's seeding branch needs an
    estimator that still declares the parameter.
    """

    def __init__(self, random_state=None):
        self.random_state = random_state
        self._fill = 0.0

    def fit(self, _x, y):
        self._fill = float(np.mean(y)) if len(y) else 0.0
        return self

    def predict(self, x):
        return np.full(len(x), self._fill)


def _frame():
    """Return a small frame with missing values in both columns."""
    return pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0], "b": [np.nan, 2.0, 3.0, np.nan]})


def test_mice_history_accepts_estimator_without_random_state():
    """The manual loop seeds only estimators that expose random_state."""
    imputed, history = impute_mice(
        _frame(),
        max_iter=2,
        return_history=True,
        estimator=LinearRegression(),
    )
    assert not imputed.isna().any().any()
    assert len(history["a"]) == 2
    assert len(history["b"]) == 2


def test_mice_history_seeds_estimators_with_random_state():
    """Estimators exposing random_state receive a per-iteration draw."""
    imputed, history = impute_mice(
        _frame(),
        max_iter=2,
        return_history=True,
        estimator=_SeededRegressor(),
    )
    assert not imputed.isna().any().any()
    assert len(history["a"]) == 2
    assert len(history["b"]) == 2


def test_mice_bounds_require_pair():
    """A bounds value that is not a (lower, upper) pair is rejected."""
    with pytest.raises(TypeError, match="lower, upper"):
        impute_mice(_frame(), bounds={"a": (0.0, 1.0, 2.0)})


def test_mice_bounds_require_finite_limits():
    """Non-finite bounds limits are rejected."""
    with pytest.raises(ValueError, match="finite numeric limits"):
        impute_mice(_frame(), bounds={"a": (0.0, float("nan"))})


def test_mice_where_must_be_dataframe():
    """The where control must be an aligned boolean DataFrame."""
    with pytest.raises(TypeError, match="where must be a pandas DataFrame"):
        impute_mice(_frame(), where={"a": True})
