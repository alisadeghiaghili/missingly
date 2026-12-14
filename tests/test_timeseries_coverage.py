"""Edge-case coverage for the time-series module (issue #69).

Covers the sentinel-aware nullity paths, the legacy boxplot compatibility
branch, explicit-figsize branches, and the ``method``/``strategy`` resolver.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from missingly.timeseries import (
    _boxplot_compat,
    gap_table,
    impute_ts,
    miss_ts_summary,
    vis_gap_lengths,
    vis_miss_over_time,
    vis_ts_miss,
)


@pytest.fixture(autouse=True)
def close_figures():
    """Close matplotlib figures created by each rendering test."""
    yield
    plt.close("all")


@pytest.fixture
def sentinel_ts_frame():
    """Return a time-indexed frame mixing NaN and a sentinel value."""
    index = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"])
    return pd.DataFrame(
        {"a": [1.0, -99.0, np.nan, 4.0], "b": [2.0, 3.0, 4.0, 5.0]},
        index=index,
    )


def test_vis_ts_miss_counts_sentinels(sentinel_ts_frame):
    """The tile heatmap treats configured sentinels as missing."""
    ax = vis_ts_miss(sentinel_ts_frame, missing_values=[-99.0])
    assert ax.get_ylabel() == "Variable"
    assert ax.get_xlabel() == "Time"


def test_vis_ts_miss_accepts_explicit_figsize(sentinel_ts_frame):
    """An explicit figsize short-circuits the column-count default."""
    ax = vis_ts_miss(sentinel_ts_frame, figsize=(6, 3))
    assert ax.get_title() == "Time Series Missingness"


def test_gap_table_lists_sentinel_gaps(sentinel_ts_frame):
    """gap_table reports one contiguous sentinel-driven gap for column a."""
    with pytest.warns(FutureWarning):
        table = gap_table(sentinel_ts_frame, missing_values=[-99.0])
    assert table["column"].tolist() == ["a"]
    assert table["length"].tolist() == [2]


def test_miss_ts_summary_uses_sentinels(sentinel_ts_frame):
    """miss_ts_summary counts sentinels on top of native NaN."""
    summary = miss_ts_summary(sentinel_ts_frame, missing_values=[-99.0])
    assert summary.loc["a", "n_miss"] == 2
    assert summary.loc["a", "n_gaps"] == 1
    assert summary.loc["b", "n_miss"] == 0


def test_timezone_index_supported():
    """Gap analysis works on a time-zone-aware index."""
    index = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"], utc=True)
    frame = pd.DataFrame({"a": [1.0, np.nan, 3.0]}, index=index)
    summary = miss_ts_summary(frame)
    assert summary.loc["a", "max_gap"] == 1
    with pytest.warns(FutureWarning):
        table = gap_table(frame)
    assert table["length"].tolist() == [1]


class _LegacyBoxplotAxes:
    """Stand-in for an old Axes whose boxplot lacks tick_labels."""

    def __init__(self):
        self.calls = []

    def boxplot(self, data, labels=None):
        self.calls.append((data, labels))


def test_boxplot_compat_uses_labels_for_old_matplotlib():
    """The compatibility branch passes labels positionally by keyword."""
    ax = _LegacyBoxplotAxes()
    _boxplot_compat(ax, [[1.0, 2.0, 3.0]], ["col"])
    assert ax.calls == [([[1.0, 2.0, 3.0]], ["col"])]


def test_vis_gap_lengths_accepts_explicit_figsize(sentinel_ts_frame):
    """An explicit figsize short-circuits the panel-count default."""
    with pytest.warns(FutureWarning):
        fig = vis_gap_lengths(
            sentinel_ts_frame,
            kind="hist",
            figsize=(5, 3),
            missing_values=[-99.0],
        )
    assert fig.get_suptitle() == "Gap Length Distribution"


def test_vis_miss_over_time_accepts_explicit_figsize(sentinel_ts_frame):
    """An explicit figsize short-circuits the rolling-plot default."""
    ax = vis_miss_over_time(sentinel_ts_frame, figsize=(7, 3))
    assert ax.get_xlabel() == "Time"


def test_impute_ts_defaults_to_linear():
    """With no method or strategy, interpolation defaults to linear."""
    frame = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
    result = impute_ts(frame)
    assert result.loc[1, "a"] == 2.0


def test_impute_ts_rejects_conflicting_method_and_strategy():
    """Passing disagreeing method and strategy raises instead of guessing."""
    frame = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
    with pytest.raises(ValueError, match="Conflicting values"):
        impute_ts(frame, method="linear", strategy="ffill")
