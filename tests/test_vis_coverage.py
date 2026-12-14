"""Coverage tests for reachable branches across the visualisation stack.

Issue #69 raises executable-line coverage; this module exercises the
degenerate-input, optional-dependency, and font-discovery branches that the
original suite does not reach in:

* :mod:`missingly.visualisation._fonts` (license path, absent/corrupt font),
* :mod:`missingly.visualisation._base` (sentinel exception fallback,
  Plotly RTL layout, import fallbacks when the RTL libraries are absent),
* :mod:`missingly.visualisation._static_common` (percentage helper, row cap,
  datetime ticks, non-frame degenerate classification),
* the Plotly backends (clustering success, unnormalised co-occurrence,
  unsorted case bars, empty UpSet combinations, unmasked heatmap),
* static back-end branches in ``matrix_plots``, ``special_plots`` and
  ``summary_plots`` (explicit ``figsize``, ``labels=False``, ``log=True``,
  datetime ``freq``, single-facet panels, dict imputation inputs).

Plotly-dependent tests skip with a reason when Plotly is not installed.
Python 3.9 compatible; headless matplotlib (Agg) only.
"""

from __future__ import annotations

import builtins
import importlib
import sys
import warnings
from pathlib import Path
from unittest import mock

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from missingly import visualise
from missingly.visualisation import _base, _fonts
from missingly.visualisation._static_common import (
    _cap_rows,
    _degenerate_case,
    _pct_missing,
    _set_datetime_yticks,
)
from missingly.visualisation.matrix_plots import _insignificant_pair_mask
from missingly.visualisation.special_plots import (
    miss_impute_compare,
    shadow_scatter,
    vis_parallel_coords,
)


@pytest.fixture
def go():
    """Plotly ``graph_objects`` module; skips when Plotly is not installed."""
    return pytest.importorskip("plotly.graph_objects")


def _small_df() -> pd.DataFrame:
    """Six-row numeric frame with scattered missing values."""
    return pd.DataFrame(
        {
            "a": [1.0, np.nan, 3.0, 4.0, np.nan, 6.0],
            "b": [np.nan, 2.0, 3.0, np.nan, 5.0, 6.0],
            "c": [1.0, 2.0, np.nan, 4.0, 5.0, np.nan],
        }
    )


@pytest.fixture(autouse=True)
def _close_figures():
    """Keep pyplot state clean across tests."""
    yield
    plt.close("all")


# ---------------------------------------------------------------------------
# _fonts — discovery and validation branches
# ---------------------------------------------------------------------------


class TestFontsModule:
    def test_bundled_license_path_name(self):
        """The license helper reports the packaged OFL.txt path."""
        assert _fonts.bundled_license_path().name == _fonts.LICENSE_FILENAME

    @pytest.mark.parametrize(
        ("header", "expected"),
        [
            (b"\x00\x01\x00\x00" + b"\x00" * 8, True),  # TrueType sfnt magic
            (b"OTTO" + b"\x00" * 8, True),  # OpenType magic
            (b"RIFF" + b"\x00" * 8, False),  # unrelated container
            (b"", False),  # empty file
        ],
    )
    def test_is_valid_font_file_headers(self, tmp_path, header, expected):
        """Only sfnt-magic headers validate; other content does not."""
        candidate = tmp_path / "font.ttf"
        candidate.write_bytes(header)
        assert _fonts.is_valid_font_file(candidate) is expected

    def test_is_valid_font_file_missing_path(self, tmp_path):
        """A missing file yields False instead of raising."""
        assert _fonts.is_valid_font_file(tmp_path / "absent.ttf") is False

    def test_find_bundled_font_none_when_asset_missing(self, tmp_path, monkeypatch):
        """A stripped installation reports None instead of a bad path."""
        monkeypatch.setattr(
            _fonts, "bundled_font_path", lambda: tmp_path / "absent.ttf"
        )
        assert _fonts.find_bundled_font() is None

    def test_bundled_font_properties_none_when_asset_missing(
        self, monkeypatch, tmp_path
    ):
        """Properties are None when no valid bundled asset exists."""
        monkeypatch.setattr(
            _fonts, "bundled_font_path", lambda: tmp_path / "absent.ttf"
        )
        assert _fonts.bundled_font_properties() is None

    def test_bundled_font_properties_with_valid_asset(self):
        """With the bundled asset present, properties bind to that file."""
        if _fonts.find_bundled_font() is None:
            pytest.skip("bundled Vazirmatn asset not distributed in this install")
        props = _fonts.bundled_font_properties()
        assert props is not None
        assert Path(props.get_file()).name == _fonts.FONT_FILENAME


# ---------------------------------------------------------------------------
# _base — sentinel fallback, Plotly RTL layout, import fallbacks
# ---------------------------------------------------------------------------


class _ExplodingSentinel:
    """Sentinel whose equality check always raises ``TypeError``."""

    def __eq__(self, other: object) -> bool:
        raise TypeError

    def __hash__(self) -> int:
        return 0


class TestBaseModule:
    def test_nullity_sentinel_exception_is_swallowed(self):
        """A sentinel that raises during comparison leaves the NaN mask intact."""
        frame = pd.DataFrame({"a": [1.0, np.nan], "b": [np.nan, 2.0]})
        result = _base._nullity(frame, missing_values=[_ExplodingSentinel()])
        assert result["a"].tolist() == [False, True]
        assert result["b"].tolist() == [True, False]

    def test_rtl_plotly_layout_for_rtl_labels(self):
        """RTL labels produce the reversed-axis Plotly layout fragment."""
        saved_registered = _base._RTL_FONT_REGISTERED
        saved_warned = _base._RTL_FONT_WARNED
        try:
            layout = _base._rtl_plotly_layout(
                ["\u0633\u0646", "\u062f\u0631\u0622\u0645\u062f"]
            )
        finally:
            _base._RTL_FONT_REGISTERED = saved_registered
            _base._RTL_FONT_WARNED = saved_warned
        assert "font" in layout
        assert layout["xaxis"] == {"autorange": "reversed"}
        assert layout["yaxis"] == {"autorange": "reversed"}

    def test_rtl_plotly_layout_ltr_is_empty(self):
        """Purely LTR labels produce no layout fragment."""
        assert _base._rtl_plotly_layout(["age", "income"]) == {}

    def test_rtl_plotly_layout_resolves_font_when_unresolved(self):
        """The first RTL call resolves and caches an RTL font family."""
        saved_registered = _base._RTL_FONT_REGISTERED
        saved_warned = _base._RTL_FONT_WARNED
        try:
            _base._RTL_FONT_REGISTERED = None
            layout = _base._rtl_plotly_layout(["\u0633\u0646"])
        finally:
            _base._RTL_FONT_REGISTERED = saved_registered
            _base._RTL_FONT_WARNED = saved_warned
        assert layout["font"]["family"]

    def test_rtl_safe_bidi_flag_without_display_function(self):
        """A True bidi flag with no display function leaves the run unchanged."""
        with mock.patch.multiple(
            "missingly.visualisation._base",
            _HAVE_RESHAPER=False,
            _HAVE_BIDI=True,
            _bidi_get_display=None,
        ):
            result = _base._rtl_safe("\u0633\u0646")
        assert result.startswith("\u200f")
        assert result.endswith("\u200e")
        # Neither reshaped nor reversed: the raw run survives between markers.
        core = result.lstrip("\u200f").rstrip("\u200e")
        assert core == "\u0633\u0646"

    def test_import_fallbacks_when_rtl_libs_absent(self):
        """Reloading with the RTL libraries blocked runs the ImportError fallbacks."""
        module_name = "missingly.visualisation._base"
        module = sys.modules[module_name]
        before = (module._HAVE_RESHAPER, module._HAVE_BIDI)
        real_import = builtins.__import__

        def blocking_import(name, *args, **kwargs):
            root = name.split(".")[0]
            if root in ("arabic_reshaper", "bidi"):
                raise ImportError
            return real_import(name, *args, **kwargs)

        builtins.__import__ = blocking_import
        try:
            blocked = importlib.reload(module)
            try:
                assert blocked._HAVE_RESHAPER is False
                assert blocked._HAVE_BIDI is False
                assert blocked._ar_reshaper is None
                assert blocked._bidi_get_display is None
                # Last-resort reversal still works in the blocked state.
                rtl = blocked._rtl_safe("\u0633\u0646")
                assert rtl.startswith("\u200f")
                assert rtl.endswith("\u200e")
            finally:
                builtins.__import__ = real_import
                importlib.reload(module)
        finally:
            builtins.__import__ = real_import

        restored = sys.modules[module_name]
        assert before == (restored._HAVE_RESHAPER, restored._HAVE_BIDI)


# ---------------------------------------------------------------------------
# _static_common — helpers not reached by the public suite
# ---------------------------------------------------------------------------


class TestStaticCommonHelpers:
    def test_pct_missing(self):
        """``_pct_missing`` reports per-column missing percentages."""
        frame = pd.DataFrame({"a": [1.0, np.nan], "b": [np.nan, np.nan]})
        result = _pct_missing(frame)
        assert result["a"] == pytest.approx(50.0)
        assert result["b"] == pytest.approx(100.0)

    def test_cap_rows_subsamples_large_frame(self):
        """Frames larger than ``max_rows`` are evenly subsampled with a warning."""
        frame = pd.DataFrame({"a": np.arange(10, dtype=float)})
        with pytest.warns(UserWarning, match="subsampled 10 rows to 4"):
            result = _cap_rows(frame, 4, "demo")
        assert len(result) == 4

    @pytest.mark.parametrize("max_rows", [None, 100])
    def test_cap_rows_passthrough(self, max_rows):
        """None or a generous cap leaves the frame untouched."""
        frame = pd.DataFrame({"a": np.arange(10, dtype=float)})
        assert _cap_rows(frame, max_rows, "demo") is frame

    def test_set_datetime_yticks(self):
        """Datetime boundaries become y ticks with formatted labels."""
        index = pd.date_range("2024-01-01", periods=10, freq="D")
        fig, ax = plt.subplots()
        _set_datetime_yticks(ax, index, "3D", 9)
        assert len(ax.get_yticks()) == 4
        assert ax.get_yaxis().get_ticklabels()[0].get_text() == "2024-01-01"
        plt.close(fig)

    @pytest.mark.parametrize("payload", [[1, 2, 3], None, "not a frame"])
    def test_degenerate_case_non_frame(self, payload):
        """Non-DataFrame inputs are never classified as degenerate."""
        assert _degenerate_case(payload, None) is None


# ---------------------------------------------------------------------------
# Interactive (Plotly) backends — skip when Plotly is absent
# ---------------------------------------------------------------------------


class TestInteractiveBackendBranches:
    """Uses the ``go`` fixture, which skips when Plotly is not installed."""

    def test_vis_miss_cluster_orders_rows(self, go):
        """The clustering success path reorders rows before plotting."""
        fig = visualise.vis_miss(_small_df(), interactive=True, cluster=True)
        assert isinstance(fig, go.Figure)

    def test_heatmap_without_significance_masking(self, go):
        """``mask_insignificant=False`` skips the masking branch."""
        fig = visualise.heatmap(_small_df(), interactive=True, mask_insignificant=False)
        assert isinstance(fig, go.Figure)

    def test_miss_cooccurrence_unnormalised_counts(self, go):
        """``normalize=False`` renders integer counts instead of fractions."""
        fig = visualise.miss_cooccurrence(
            _small_df(), interactive=True, normalize=False
        )
        assert isinstance(fig, go.Figure)
        assert "count" in fig.layout.title.text

    def test_miss_case_unsorted(self, go):
        """``sort=False`` keeps the original row order."""
        fig = visualise.miss_case(_small_df(), interactive=True, sort=False)
        assert isinstance(fig, go.Figure)

    def test_upset_empty_combinations_annotation(self, go):
        """Patterns below ``min_subset_size`` leave nothing to plot."""
        frame = pd.DataFrame(
            {
                "a": [np.nan, 1.0, 2.0],
                "b": [1.0, np.nan, 2.0],
                "c": [1.0, 2.0, np.nan],
            }
        )
        fig = visualise.upset(frame, interactive=True, min_subset_size=2)
        assert isinstance(fig, go.Figure)
        assert len(fig.layout.annotations) == 1


# ---------------------------------------------------------------------------
# matrix_plots — label, datetime, figsize and facet branches
# ---------------------------------------------------------------------------


class TestMatrixPlotsBranches:
    def test_matrix_without_labels_and_explicit_figsize(self):
        """``labels=False`` clears x ticks; an explicit figsize is honoured."""
        ax = visualise.matrix(_small_df(), labels=False, figsize=(6, 4))
        assert ax.get_xticks().tolist() == []

    def test_matrix_datetime_freq_ticks(self):
        """A DatetimeIndex with ``freq`` produces date y ticks."""
        frame = pd.DataFrame(
            {"a": [1.0, np.nan, 3.0]},
            index=pd.date_range("2024-01-01", periods=3, freq="D"),
        )
        ax = visualise.matrix(frame, freq="D")
        assert len(ax.get_yticks()) == 3

    def test_miss_patterns_explicit_figsize(self):
        """An explicit figsize bypasses the default sizing branch."""
        ax = visualise.miss_patterns(_small_df(), figsize=(5, 5))
        assert ax.figure.get_size_inches()[0] == pytest.approx(5.0)

    def test_miss_cooccurrence_explicit_figsize(self):
        """An explicit figsize bypasses the default sizing branch."""
        ax = visualise.miss_cooccurrence(_small_df(), figsize=(5, 5))
        assert ax.figure.get_size_inches()[0] == pytest.approx(5.0)

    def test_heatmap_explicit_figsize(self):
        """An explicit figsize bypasses the default sizing branch."""
        ax = visualise.heatmap(_small_df(), figsize=(5, 5))
        assert ax.figure.get_size_inches()[0] == pytest.approx(5.0)

    def test_miss_cluster_explicit_figsize(self):
        """An explicit figsize bypasses the default sizing branch."""
        ax = visualise.miss_cluster(_small_df(), figsize=(5, 5))
        assert ax.figure.get_size_inches()[0] == pytest.approx(5.0)

    def test_vis_miss_fct_single_group(self):
        """A single facet value produces one panel wrapped in a list."""
        frame = pd.DataFrame({"g": ["a", "a", "a"], "x": [1.0, np.nan, 3.0]})
        ax = visualise.vis_miss_fct(frame, "g", figsize=(6, 3))
        assert ax.get_title() == "g = a"

    def test_insignificant_pair_mask_handles_non_finite_pvalues(self):
        """Non-finite Pearson p-values keep the pair masked (p = 1)."""
        sub = pd.DataFrame(
            {
                "a": [0.0, np.nan, 1.0],
                "b": [1.0, 0.0, np.nan],
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mask = _insignificant_pair_mask(sub, ["a", "b"], 0.05)
        assert mask.shape == (2, 2)
        assert mask.all()

    def test_insignificant_pair_mask_tolerates_scipy_raising(self) -> None:
        """Older scipy (1.13, the last line for Python 3.9) raises on
        non-finite input instead of returning a NaN p-value; the pair must
        stay masked either way. Simulated here on any stack."""

        def _raising_pearsonr(_left, _right):
            raise ValueError

        with mock.patch("scipy.stats.pearsonr", _raising_pearsonr):
            sub = pd.DataFrame({"a": [0.0, 1.0], "b": [1.0, 0.0]})
            mask = _insignificant_pair_mask(sub, ["a", "b"], 0.05)
        assert mask.shape == (2, 2)
        assert mask.all()


# ---------------------------------------------------------------------------
# special_plots — comparison, shadow scatter, parallel coords branches
# ---------------------------------------------------------------------------


class TestSpecialPlotsBranches:
    def _original(self) -> pd.DataFrame:
        return pd.DataFrame({"x": [1.0, None, 3.0], "y": [2.0, 4.0, None]})

    def _imputed(self) -> pd.DataFrame:
        return pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [2.0, 4.0, 5.0]})

    def test_compare_rejects_both_column_and_columns(self):
        """``column`` and ``columns`` are mutually exclusive."""
        with pytest.raises(ValueError, match="not both"):
            miss_impute_compare(
                self._original(), self._imputed(), column="x", columns=["x"]
            )

    def test_compare_single_column(self):
        """An explicit ``column`` plots just that column."""
        fig = miss_impute_compare(self._original(), self._imputed(), column="x")
        assert len(fig.axes) == 2

    def test_compare_unknown_column(self):
        """Unknown column names raise before any drawing."""
        with pytest.raises(ValueError, match="not found"):
            miss_impute_compare(self._original(), self._imputed(), column="absent")

    def test_compare_dict_inputs_skip_missing_column(self):
        """A dict of imputations may omit a column for some methods."""
        imputed_dict = {
            "M1": self._imputed(),
            "M2": self._imputed().drop(columns=["y"]),
        }
        fig = miss_impute_compare(self._original(), imputed_dict, columns=["x", "y"])
        # 2 columns x (1 original + 2 methods) panels
        assert len(fig.axes) == 6

    def test_compare_explicit_figsize(self):
        """An explicit figsize bypasses the default sizing branch."""
        fig = miss_impute_compare(self._original(), self._imputed(), figsize=(8, 6))
        assert fig.get_size_inches()[0] == pytest.approx(8.0)

    def test_shadow_scatter_without_missing_rug_points(self):
        """Rows missing x also miss y, so no x-missing rug is drawn."""
        frame = pd.DataFrame({"x": [1.0, 2.0, np.nan], "y": [2.0, 3.0, np.nan]})
        ax = shadow_scatter(frame, "x", "y")
        assert ax is not None

    def test_vis_parallel_coords_explicit_figsize(self):
        """An explicit figsize bypasses the default sizing branch."""
        ax = vis_parallel_coords(_small_df(), figsize=(8, 5))
        assert ax.figure.get_size_inches()[0] == pytest.approx(8.0)


# ---------------------------------------------------------------------------
# summary_plots — labels, log scale and figsize branches
# ---------------------------------------------------------------------------


class TestSummaryPlotsBranches:
    def test_bar_without_labels_and_explicit_figsize(self):
        """``labels=False`` clears x ticks; an explicit figsize is honoured."""
        ax = visualise.bar(_small_df(), labels=False, figsize=(6, 4))
        assert ax.get_xticks().tolist() == []
        assert ax.figure.get_size_inches()[0] == pytest.approx(6.0)

    def test_bar_log_scale(self):
        """``log=True`` switches the count axis to a log scale."""
        ax = visualise.bar(_small_df(), log=True)
        assert ax.get_yscale() == "log"

    def test_miss_case_explicit_figsize(self):
        """An explicit figsize bypasses the default sizing branch."""
        ax = visualise.miss_case(_small_df(), figsize=(5, 5))
        assert ax.figure.get_size_inches()[0] == pytest.approx(5.0)

    def test_miss_var_pct_explicit_figsize(self):
        """An explicit figsize bypasses the default sizing branch."""
        ax = visualise.miss_var_pct(_small_df(), figsize=(5, 5))
        assert ax.figure.get_size_inches()[0] == pytest.approx(5.0)

    def test_miss_which_explicit_figsize(self):
        """An explicit figsize bypasses the default sizing branch."""
        ax = visualise.miss_which(_small_df(), figsize=(5, 5))
        assert ax.figure.get_size_inches()[0] == pytest.approx(5.0)

    def test_vis_miss_by_group_explicit_figsize(self):
        """An explicit figsize bypasses the default sizing branch."""
        frame = _small_df()
        frame["g"] = ["x", "y", "x", "y", "x", "y"]
        ax = visualise.vis_miss_by_group(frame, "g", figsize=(5, 5))
        assert ax.figure.get_size_inches()[0] == pytest.approx(5.0)
