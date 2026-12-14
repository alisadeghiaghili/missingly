"""Edge-case coverage for the tidy naniar-compatible API (issue #69).

Covers the default (no-sentinel) branches, the self-created-figure branches
of the ggplot-style helpers, and the sentinel-aware paths the main suite
does not exercise.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from missingly.naniar import (
    gg_miss_case,
    gg_miss_fct,
    gg_miss_upset,
    gg_miss_var,
    n_miss_case,
    n_miss_var,
    shadow_matrix,
    shadow_wide,
    special_missing,
)


@pytest.fixture(autouse=True)
def close_figures():
    """Close matplotlib figures created by each rendering test."""
    yield
    plt.close("all")


def test_shadow_matrix_without_sentinels():
    """The default shadow matrix flags native NaN only."""
    frame = pd.DataFrame({"a": [1.0, np.nan], "b": [np.nan, 2.0]})
    shadow = shadow_matrix(frame)
    assert shadow.loc[0, "a"] == "!"
    assert shadow.loc[0, "b"] == "NA"
    assert shadow.loc[1, "a"] == "NA"
    assert shadow.loc[1, "b"] == "!"


def test_shadow_matrix_with_sentinels():
    """Configured sentinels are marked missing on top of native NaN."""
    frame = pd.DataFrame({"a": [-99.0, 2.0]})
    shadow = shadow_matrix(frame, missing_values=[-99.0])
    assert shadow.loc[0, "a"] == "NA"
    assert shadow.loc[1, "a"] == "!"


def test_shadow_wide_without_sentinels():
    """The default wide matrix flags native NaN only."""
    frame = pd.DataFrame({"a": [1.0, np.nan]})
    wide = shadow_wide(frame)
    assert not bool(wide.loc[0, "a"])
    assert bool(wide.loc[1, "a"])


def test_shadow_wide_with_sentinels():
    """Configured sentinels widen the boolean indicator."""
    frame = pd.DataFrame({"a": [-99.0, 2.0]})
    wide = shadow_wide(frame, missing_values=[-99.0])
    assert bool(wide.loc[0, "a"])
    assert not bool(wide.loc[1, "a"])


def test_special_missing_ignores_unknown_columns():
    """Unknown replacement keys are skipped; known columns keep their dtype."""
    frame = pd.DataFrame({"response": ["yes", "dk", "na"]})
    result = special_missing(frame, {"response": ["dk", "na"], "ghost": "x"})
    assert int(result["response"].isna().sum()) == 2
    assert "ghost" not in result.columns


def test_special_missing_scalar_value():
    """A scalar replacement is treated as a single-value list."""
    frame = pd.DataFrame({"x": [1, -1, 3]})
    result = special_missing(frame, {"x": -1})
    assert int(result["x"].isna().sum()) == 1


def test_native_only_count_paths():
    """Variable and case counts work without any sentinel list."""
    frame = pd.DataFrame({"a": [1.0, np.nan], "b": [np.nan, 2.0]})
    assert n_miss_var(frame).tolist() == [1, 1]
    assert n_miss_case(frame).tolist() == [1, 1]


def test_gg_miss_var_creates_own_figure():
    """gg_miss_var builds its own axes and keeps the default labels."""
    frame = pd.DataFrame({"a": [1.0, np.nan], "b": [np.nan, 2.0]})
    ax = gg_miss_var(frame)
    assert isinstance(ax, plt.Axes)
    assert ax.get_title() == "Missing values per variable"
    assert sorted(t.get_text() for t in ax.get_yticklabels()) == ["a", "b"]


def test_gg_miss_var_sentinels_without_pct_labels():
    """Sentinel-aware counts render without percentage annotations."""
    frame = pd.DataFrame({"a": [1.0, -99.0, 3.0], "b": [np.nan, 2.0, -99.0]})
    ax = gg_miss_var(frame, missing_values=[-99.0], show_pct=False)
    assert sorted(t.get_text() for t in ax.get_yticklabels()) == ["a", "b"]


def test_gg_miss_case_creates_own_figure():
    """gg_miss_case builds its own axes for per-row counts."""
    frame = pd.DataFrame({"a": [1.0, np.nan], "b": [np.nan, 2.0]})
    ax = gg_miss_case(frame)
    assert isinstance(ax, plt.Axes)
    assert ax.get_title() == "Missing values per case"


def test_gg_miss_fct_creates_own_figure():
    """gg_miss_fct builds its own heatmap axes for a known factor."""
    frame = pd.DataFrame({"group": ["A", "A", "B"], "value": [1.0, np.nan, 3.0]})
    ax = gg_miss_fct(frame, fct="group")
    assert ax.get_title() == "Missing values by group"


def test_gg_miss_fct_sentinels():
    """gg_miss_fct accepts configured sentinels."""
    frame = pd.DataFrame({"group": ["A", "B"], "value": [-99.0, 3.0]})
    ax = gg_miss_fct(frame, fct="group", missing_values=[-99.0])
    assert isinstance(ax, plt.Axes)


def test_gg_miss_fct_unknown_factor_raises():
    """An unknown factor column is rejected before any plotting."""
    frame = pd.DataFrame({"group": ["A"], "value": [1.0]})
    with pytest.raises(ValueError, match="not found in DataFrame"):
        gg_miss_fct(frame, fct="ghost")


def test_gg_miss_upset_native_and_complete_rows():
    """The default UpSet labels include the complete-row combination."""
    frame = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [np.nan, np.nan, 3.0]})
    ax = gg_miss_upset(frame)
    labels = sorted(t.get_text() for t in ax.get_yticklabels())
    assert labels == ["(complete)", "a + b", "b"]


def test_gg_miss_upset_sentinels():
    """gg_miss_upset counts configured sentinels as missing."""
    frame = pd.DataFrame({"a": [-99.0, 2.0], "b": [1.0, 2.0]})
    ax = gg_miss_upset(frame, missing_values=[-99.0])
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert "a" in labels
