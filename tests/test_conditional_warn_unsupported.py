"""W-04 / F-104: conditional imputers must not *silently* leave NaN behind.

``impute_logreg`` / ``impute_polyreg`` / ``impute_polr`` model only their
narrow target types; other incomplete columns are used as predictors and
returned as-is.  Earlier releases did this silently (confirmed finding F-104),
so a caller could receive a frame that still contained NaN without knowing it.

The contract is now: those columns still trigger a :class:`UserWarning` naming
every incomplete column left unimputed and pointing to an imputer that
completes the whole frame.  The imputers deliberately do **not** raise — the
single-target design (and the frozen v1 column-order oracle) depends on them
processing mixed frames.

These tests are W-04 in
engineering-docs/missingly/docs/PLAN-2026-12-execution-worklist.md.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from missingly.impute import impute_logreg, impute_polr, impute_polyreg


def _frame_with_extra_incomplete() -> pd.DataFrame:
    """Binary target ``b`` (logreg) plus an incomplete 3-level numeric column."""
    return pd.DataFrame(
        {
            "b": [1.0, 0.0, 1.0, 0.0, np.nan],
            "multi": [1.0, 2.0, 3.0, 4.0, 5.0],
            "pred": [0.1, 0.2, 0.3, 0.4, 0.5],
        }
    )


def test_logreg_warns_about_incomplete_non_target_column():
    frame = _frame_with_extra_incomplete()
    frame.loc[4, "multi"] = np.nan
    with pytest.warns(UserWarning, match="multi"):
        result = impute_logreg(frame, random_state=0)
    # The target is still imputed; the frame is returned (no raise).
    assert not result["b"].isna().any()


def test_polyreg_warns_about_incomplete_numeric_column():
    frame = pd.DataFrame(
        {
            "cat": ["a", "b", "c", "a", np.nan],
            "num3": [1.0, 2.0, 3.0, 1.0, 2.0],
            "pred": [0.1, 0.2, 0.3, 0.4, 0.5],
        }
    )
    frame.loc[4, "num3"] = np.nan
    with pytest.warns(UserWarning, match="num3"):
        result = impute_polyreg(frame, random_state=0)
    assert not result["cat"].isna().any()


def test_polr_warns_about_incomplete_numeric_column():
    frame = pd.DataFrame(
        {
            "cat": ["a", "b", "c", "a", np.nan],
            "num3": [1.0, 2.0, 3.0, 1.0, 2.0],
            "pred": [0.1, 0.2, 0.3, 0.4, 0.5],
        }
    )
    frame.loc[4, "num3"] = np.nan
    with pytest.warns(UserWarning, match="num3"):
        result = impute_polr(frame, random_state=0)
    assert not result["cat"].isna().any()


def test_warning_names_every_unsupported_column():
    frame = pd.DataFrame(
        {
            "b": [1.0, 0.0, 1.0, 0.0],
            "n1": [1.0, 2.0, np.nan, 4.0],
            "n2": [1.0, 2.0, 3.0, np.nan],
            "pred": [0.1, 0.2, 0.3, 0.4],
        }
    )
    with pytest.warns(UserWarning, match="n1") as record:
        impute_logreg(frame, random_state=0)
    message = " ".join(str(w.message) for w in record)
    assert "n1" in message
    assert "n2" in message


def test_no_warning_when_all_incomplete_columns_are_targets():
    # Both incomplete columns are binary (valid logreg targets); the numeric
    # predictor is complete.  No unimputed column remains, so no warning.
    frame = pd.DataFrame(
        {
            "a": [1.0, 0.0, 1.0, 0.0, np.nan],
            "b": [0.0, 1.0, 0.0, 1.0, np.nan],
            "pred": [0.1, 0.2, 0.3, 0.4, 0.5],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        result = impute_logreg(frame, random_state=0)
    assert not result.isna().any().any()


def test_complete_frame_is_returned_unchanged_without_warning():
    frame = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0],
            "y": [5.0, 6.0, 7.0, 8.0],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        result = impute_logreg(frame, random_state=0)
    pd.testing.assert_frame_equal(result, frame)
