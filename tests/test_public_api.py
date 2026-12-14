"""Tests for the v1 public API surface of missingly.

Checks:
- All v1 surface symbols exist in the missingly namespace and are callable.
- Legacy / experimental functions emit FutureWarning when called.
- The DQT forwarding shims removed in the v2 line (issue #81) are gone.
"""

from __future__ import annotations

import importlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import missingly


def test_runtime_version_matches_distribution_metadata():
    """Runtime and build metadata expose one consistent release version.

    The expected value is not hard-coded: ``missingly._version`` is the single
    source of truth, so a version bump must not require editing this test.
    """
    import re
    from importlib.metadata import version

    assert missingly.__version__ == version("missingly")
    assert re.fullmatch(r"\d+\.\d+\.\d+", missingly.__version__)


def test_license_files_are_declared_for_distribution():
    """W-22: the license texts must ship in the sdist and the wheel.

    ``XeroGraph_LICENSE`` carries the Apache-2.0 attribution for the two
    functions adapted from XeroGraph (``mcar_test`` and ``_em_mle_estimation``),
    so silently dropping it would be a compliance regression.  setuptools
    (>=77, PEP 639) places every ``license-files`` entry in the sdist root and
    in the wheel's ``.dist-info/licenses/``; this guards that the files and the
    declaration stay in place.
    """
    root = Path(__file__).resolve().parents[1]
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert "license-files" in pyproject, "pyproject.toml has no license-files"
    for name in ("LICENSE", "NOTICE", "XeroGraph_LICENSE"):
        assert (root / name).is_file(), f"{name} missing from the repo root"
        assert name in pyproject, f"{name} not referenced in pyproject.toml"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def simple_df():
    """A small DataFrame with some missing values."""
    return pd.DataFrame({
        "a": [1.0, np.nan, 3.0, np.nan, 5.0],
        "b": [np.nan, 2.0, 3.0, 4.0, np.nan],
        "c": [1.0, 2.0, 3.0, 4.0, 5.0],
    })


# ---------------------------------------------------------------------------
# v1 surface \u2014 existence + callable
# ---------------------------------------------------------------------------

V1_SYMBOLS = [
    # summary
    "bind_shadow", "n_miss", "n_complete", "pct_miss", "pct_complete",
    "miss_var_summary", "miss_case_summary",
    # diagnosis
    "mcar_test", "missingness_association_test", "mar_mnar_test", "diagnose_missing",
    "analysis_provenance", "dataframe_fingerprint",
    # visualisation core
    "matrix", "bar", "miss_case", "miss_var_pct", "vis_miss", "miss_which",
    "upset", "miss_patterns", "miss_cooccurrence", "heatmap", "miss_cluster",
    # report
    "create_report",
    # timeseries (v1 subset)
    "miss_ts_summary", "vis_ts_miss", "vis_miss_over_time", "impute_ts",
    # evaluation
    "compare_imputations", "cv_compare_imputations",
    # sklearn-style
    "MissinglyImputer", "FittedImputer", "make_imputer",
    # impute helpers
    "impute_mean", "impute_median", "impute_mode",
    "impute_knn", "impute_mice", "impute_rf", "impute_gb",
    # manipulation helpers
    "replace_with_na", "replace_with_na_all",
]


@pytest.mark.parametrize("symbol", V1_SYMBOLS)
def test_v1_symbol_exists_and_callable(symbol):
    """Every v1 surface symbol must exist in missingly and be callable."""
    obj = getattr(missingly, symbol, None)
    assert obj is not None, (
        f"missingly.{symbol} is missing from the package namespace"
    )
    assert callable(obj), (
        f"missingly.{symbol} exists but is not callable"
    )


def test_v1_symbols_in_all():
    """Core v1 symbols must appear in __all__."""
    for sym in V1_SYMBOLS:
        assert sym in missingly.__all__, (
            f"{sym} is a v1 symbol but is absent from missingly.__all__"
        )


# ---------------------------------------------------------------------------
# df.miss accessor
# ---------------------------------------------------------------------------

def test_miss_accessor_registered(simple_df):
    """df.miss accessor must be registered after importing missingly."""
    assert hasattr(simple_df, "miss"), "df.miss accessor not registered"


def test_miss_accessor_n_miss(simple_df):
    assert simple_df.miss.n_miss() == 4


def test_miss_accessor_summary(simple_df):
    result = simple_df.miss.miss_var_summary()
    assert isinstance(result, pd.DataFrame)
    assert "n_miss" in result.columns


# ---------------------------------------------------------------------------
# Legacy / experimental API \u2014 FutureWarning
# ---------------------------------------------------------------------------

LEGACY_SYMBOLS = [
    "simulate_mcar", "simulate_mar", "simulate_mnar", "simulate_mixed",
    "gap_table", "vis_gap_lengths",
    "miss_as_feature",
    "pattern_monotone_test", "missing_correlation_matrix",
]


@pytest.mark.parametrize("sym", LEGACY_SYMBOLS)
def test_legacy_symbol_exists(sym):
    """Legacy symbols must still exist in the namespace."""
    assert hasattr(missingly, sym), f"missingly.{sym} is missing"
    assert callable(getattr(missingly, sym))


# ---------------------------------------------------------------------------
# Removed DQT forwarding shims (issue #81) — pinned absence
# ---------------------------------------------------------------------------

REMOVED_DQT_SHIMS = [
    "clean_names", "remove_empty", "coalesce_columns",
    "memory_usage_mb", "optimize_dtypes", "chunk_apply",
    "hotelling_test",
]


@pytest.mark.parametrize("sym", REMOVED_DQT_SHIMS)
def test_removed_dqt_shim_absent_from_namespace(sym):
    """The v2 removal of the DQT forwarding shims (#81) is deliberate.

    A clean removal means the name simply disappears; the supported
    replacements live in the sister package ``data_quality_toolkit``,
    which ``missingly`` must never import.
    """
    assert not hasattr(missingly, sym), (
        f"missingly.{sym} was removed in the v2 line (issue #81); use the "
        f"data_quality_toolkit equivalent instead"
    )
    assert sym not in missingly.__all__


@pytest.mark.parametrize(
    ("module_name", "attr"),
    [
        ("missingly.manipulation", "clean_names"),
        ("missingly.manipulation", "remove_empty"),
        ("missingly.manipulation", "coalesce_columns"),
        ("missingly.stats_extra", "hotelling_test"),
    ],
)
def test_removed_dqt_shim_absent_from_source_module(module_name, attr):
    """The forwarding shims are gone from their defining modules too."""
    module = importlib.import_module(module_name)
    assert not hasattr(module, attr)


def test_removed_performance_module_absent():
    """``missingly.performance`` held only DQT forwarders; it is deleted."""
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("missingly.performance")


def test_simulate_mcar_works():
    """simulate_mcar should work without FutureWarning (no longer deprecated)."""
    df_complete = pd.DataFrame({
        "x": list(range(1, 11, 1)),
        "y": list(range(10, 0, -1)),
    }, dtype=float)
    result = missingly.simulate_mcar(df_complete, frac=0.2, random_state=0)
    assert result is not None
    assert result.shape == df_complete.shape


def test_missing_correlation_matrix_emits_future_warning():
    """missing_correlation_matrix must emit FutureWarning (legacy API)."""
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [np.nan, 2.0, 3.0]})
    with pytest.warns(FutureWarning, match="experimental / legacy"):
        missingly.missing_correlation_matrix(frame=df)


def test_pattern_monotone_test_emits_future_warning():
    """pattern_monotone_test must emit FutureWarning (legacy API)."""
    df = pd.DataFrame({
        "a": [1.0, np.nan, 3.0, np.nan],
        "b": [np.nan, 2.0, np.nan, 4.0],
    })
    with pytest.warns(FutureWarning, match="experimental / legacy"):
        missingly.pattern_monotone_test(frame=df)


def test_miss_as_feature_emits_future_warning():
    """miss_as_feature must emit FutureWarning (legacy API)."""
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [np.nan, 2.0, 3.0]})
    with pytest.warns(FutureWarning, match="experimental / legacy"):
        missingly.miss_as_feature(df=df)


def test_legacy_alias_emits_single_future_warning():
    """W-18: a deprecated alias must warn exactly once, not twice.

    ``__init__`` re-wrapped functions that their source modules already
    decorate with ``@deprecated_api``, so every call emitted the same
    FutureWarning twice.
    """
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [np.nan, 2.0, 3.0]})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        missingly.pattern_monotone_test(df)
    future = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert len(future) == 1


# ---------------------------------------------------------------------------
# Backward-compat aliases (private — not in __all__)
# ---------------------------------------------------------------------------

def test_test_pattern_monotone_alias_exists():
    """test_pattern_monotone is a private alias for pattern_monotone_test."""
    from missingly import _test_pattern_monotone
    assert _test_pattern_monotone is missingly.pattern_monotone_test


# ---------------------------------------------------------------------------
# MI inference breadth / MNAR sensitivity / MI I/O (issue #79)
# ---------------------------------------------------------------------------

MI_INFERENCE_FUNCTIONS = [
    "barnard_rubin_df", "mi_t_inference", "mi_joint_wald_test",
    "pool_model_results", "pool_linear_contrast", "pool_predictions",
    "d1_mi_vs_reference", "d2_between_variability",
    "d3_imputation_sensitivity", "composite_imputation_diagnostic",
    "delta_adjust_frame", "run_delta_sensitivity", "tipping_point",
    "compute_missingness_patterns", "apply_pattern_offsets",
    "pattern_mixture_sensitivity",
    "to_long_format", "from_long_format", "to_wide_format",
    "from_wide_format", "validate_mi_roundtrip",
    "mi_object_fingerprint", "mi_provenance", "verify_mi_provenance",
]

MI_INFERENCE_TYPES = [
    "PooledModelResult", "MiTInference", "JointWaldResult", "DDiagnostic",
    "DeltaSensitivityResult", "TippingPointResult",
]


@pytest.mark.parametrize("symbol", MI_INFERENCE_FUNCTIONS + MI_INFERENCE_TYPES)
def test_mi_inference_symbol_exists_and_in_all(symbol):
    """Every issue-#79 MI symbol must exist and appear in ``__all__``."""
    assert hasattr(missingly, symbol), f"missingly.{symbol} is missing"
    assert symbol in missingly.__all__, f"{symbol} is absent from __all__"


@pytest.mark.parametrize("symbol", MI_INFERENCE_FUNCTIONS)
def test_mi_inference_function_is_callable(symbol):
    """Every issue-#79 MI function must be callable."""
    assert callable(getattr(missingly, symbol))


# ---------------------------------------------------------------------------
# FCS engine (issue #71) — additive public surface
# ---------------------------------------------------------------------------


def test_impute_fcs_exported_and_callable():
    """The FCS engine is a public, callable member of the package namespace."""
    assert hasattr(missingly, "impute_fcs")
    assert callable(missingly.impute_fcs)
    assert "impute_fcs" in missingly.__all__


def test_impute_fcs_fills_missing_cells_via_public_namespace():
    """A public-namespace smoke run fills missing cells and keeps observed ones."""
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [np.nan, 2.0, 3.0]})
    result = missingly.impute_fcs(df, max_iter=2, random_state=0)
    assert not result.isna().any().any()
    pd.testing.assert_series_equal(
        result.loc[[0, 2], "a"], df.loc[[0, 2], "a"], check_names=False
    )


# ---------------------------------------------------------------------------
# Automatic imputation (issue #132) — additive public surface
# ---------------------------------------------------------------------------


def test_impute_auto_exported_and_callable():
    """impute_auto is a public, callable member of the package namespace."""
    assert hasattr(missingly, "impute_auto")
    assert callable(missingly.impute_auto)
    assert "impute_auto" in missingly.__all__


def test_impute_auto_fills_mixed_frame_via_public_namespace():
    """A public-namespace smoke run fills numeric and categorical columns."""
    df = pd.DataFrame({"num": [1.0, np.nan, 3.0], "cat": ["a", np.nan, "a"]})
    result = missingly.impute_auto(df)
    assert not result.isna().any().any()
    assert result["num"].tolist() == [1.0, 2.0, 3.0]
    assert result["cat"].tolist() == ["a", "a", "a"]
