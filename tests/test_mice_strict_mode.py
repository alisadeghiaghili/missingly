"""W-03: impute_mice must honour strict_mode and never swallow estimator failures.

The manual MICE loop (used for ``return_history`` / ``return_result`` /
execution controls) previously caught ``(ValueError, LinAlgError,
NotFittedError)`` and silently fell back to the column mean, contradicting the
module's "no exception is swallowed silently" contract and the package-wide
``strict_mode`` rule documented in :mod:`missingly.config`.

These tests are the red phase of W-03 in
engineering-docs/missingly/docs/PLAN-2026-12-execution-worklist.md.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin

from missingly.exceptions import ConfigurationError, ImputationError
from missingly.impute import impute_mice

_FAILURE_MESSAGE = "deliberate conditional-model failure"


class _ModelFailureError(ValueError):
    """Marker for a deliberate conditional-model failure in tests."""


class _FailingEstimator(BaseEstimator, RegressorMixin):
    """An estimator whose ``fit`` always raises, to exercise the failure path."""

    def fit(self, x, y):  # noqa: ARG002 - sklearn API; the fit always fails
        raise _ModelFailureError(_FAILURE_MESSAGE)

    def predict(self, x):
        return np.zeros(len(x))


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "a": [1.0, 2.0, np.nan, 4.0],
            "b": [np.nan, 2.0, 3.0, 4.0],
        }
    )


def test_mice_manual_loop_strict_mode_raises_imputation_error():
    # return_history=True forces the manual loop where the fallback lived.
    with pytest.raises(ImputationError):
        impute_mice(
            _frame(),
            estimator=_FailingEstimator(),
            return_history=True,
            strict_mode=True,
            random_state=0,
        )


def test_mice_manual_loop_non_strict_warns_and_falls_back():
    frame = _frame()
    with pytest.warns(UserWarning, match="strict_mode"):
        result = impute_mice(
            frame,
            estimator=_FailingEstimator(),
            return_history=True,
            strict_mode=False,
            random_state=0,
        )
    # The fallback still completes the frame (no NaN remains).
    assert not result[0].isna().any().any()


def test_impute_mice_rejects_invalid_strict_mode():
    with pytest.raises(ConfigurationError):
        impute_mice(_frame(), strict_mode=1, random_state=0)


def test_mice_sklearn_path_still_raises_on_estimator_failure():
    # The default (sklearn IterativeImputer) path propagates failures loudly;
    # this must keep working and is not silenced by strict_mode.
    with pytest.raises(ValueError, match="deliberate"):
        impute_mice(_frame(), estimator=_FailingEstimator(), random_state=0)
