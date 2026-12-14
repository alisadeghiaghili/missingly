"""Edge coverage for the legacy statistics helpers (issue #69).

Covers the sentinel-replacement branches, the invalid-method guard, and
the complete-frame empty return of the nullity correlation matrix.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from missingly.stats_extra import missing_correlation_matrix, pattern_monotone_test


def test_pattern_monotone_test_treats_sentinels_as_missing():
    """Sentinel values become NaN before the monotonicity scan."""
    frame = pd.DataFrame({"a": [1.0, -99.0, 3.0], "b": [np.nan, 2.0, -99.0]})
    with pytest.warns(FutureWarning):
        result = pattern_monotone_test(frame, missing_values=[-99.0])
    assert result["is_monotone"] is False
    assert result["n_violating_rows"] == 1
    assert result["sorted_columns"] == ["a", "b"]


def test_missing_correlation_matrix_rejects_unknown_method():
    """An unknown correlation method is rejected before any computation."""
    frame = pd.DataFrame({"a": [1.0, np.nan], "b": [np.nan, 2.0]})
    with (
        pytest.warns(FutureWarning),
        pytest.raises(ValueError, match="method must be one of"),
    ):
        missing_correlation_matrix(frame, method="kendalll")


def test_missing_correlation_matrix_treats_sentinels_as_missing():
    """Sentinel replacement feeds the nullity correlation."""
    frame = pd.DataFrame({"a": [1.0, -99.0, 3.0], "b": [-99.0, 2.0, 3.0]})
    with pytest.warns(FutureWarning):
        result = missing_correlation_matrix(frame, missing_values=[-99.0])
    assert not result.empty
    assert list(result.columns) == ["a", "b"]


def test_missing_correlation_matrix_complete_frame_is_empty():
    """A frame without any missing column yields an empty matrix."""
    frame = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    with pytest.warns(FutureWarning):
        result = missing_correlation_matrix(frame)
    assert result.empty
    assert list(result.columns) == []
