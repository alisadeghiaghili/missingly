"""missingly — comprehensive missing-data analysis and imputation toolkit.

Public API
----------

**Visualisation**::

    matrix, bar, miss_case, miss_var_pct, vis_miss, miss_which,
    upset, miss_patterns, miss_cooccurrence, heatmap, miss_cluster, ...

**Summary / stats**::

    summarise, miss_scan_count, miss_summary,
    miss_var_summary, miss_case_summary,
    n_miss, n_complete, pct_miss, pct_complete, bind_shadow

**Diagnosis**::

    mcar_test, missingness_association_test, mar_mnar_test, diagnose_missing

**Imputation**::

    impute_mean, impute_median, impute_mode, impute_auto,
    impute_knn, impute_mice, impute_rf, impute_gb,
    impute_hotdeck_random, impute_hotdeck_sequential, impute_hotdeck_weighted,
    make_imputer, impute_fcs

**sklearn-style**::

    MissinglyImputer, FittedImputer, make_imputer

**Comparison**::

    compare_imputations, cv_compare_imputations

**Time-series**::

    miss_ts_summary, vis_ts_miss, vis_miss_over_time, impute_ts

**MI Workflow (R-style mice::with / mice::pool)**::

    mi_with, mi_fit, pool_linear_models

**Evaluation**::

    compare_imputations, cv_compare_imputations

**Report**::

    create_report

**Accessor**::

    df.miss.n_miss(), df.miss.vis_miss(), ...
"""

from __future__ import annotations

from missingly._version import __version__ as __version__
from missingly.exceptions import (
    ConfigurationError,
    ImputationError,
    InsufficientDataError,
    InvalidSeedError,
    InvalidStrategyError,
    MissingColumnError,
    MissinglyError,
    UnsupportedDtypeError,
)
from missingly.benchmark import BenchmarkManifest
from missingly.config import MissinglyConfig, config
from missingly.mi_contracts import (
    FCSKernel,
    ImputationPlan,
    ImputationResult,
    MIData,
    MissingnessSchema,
)
from missingly.provenance import analysis_provenance, dataframe_fingerprint

# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------
from missingly.visualise import (
    matrix,
    bar,
    miss_case,
    miss_var_pct,
    vis_miss,
    miss_which,
    upset,
    miss_patterns,
    miss_cooccurrence,
    heatmap,
    dendrogram,
    miss_cluster,
    miss_row_profile,
    shadow_scatter,
    vis_miss_fct,
    vis_miss_by_group,
    vis_impute_dist,
    miss_impute_compare,
    scatter_miss,
    vis_miss_cumsum_var,
    vis_miss_cumsum_case,
    vis_miss_span,
    vis_parallel_coords,
)

# ---------------------------------------------------------------------------
# Summary / stats  (canonical source: diagnostics)
# ---------------------------------------------------------------------------
from missingly.diagnostics import (
    bind_shadow,
    n_miss,
    n_complete,
    pct_miss,
    pct_complete,
    miss_var_summary,
    miss_case_summary,
    summarise,
    miss_scan_count,
    miss_summary,
    mcar_test,
    missingness_association_test,
    mar_mnar_test,
    diagnose_missing,
    mice_convergence,
    plot_mice_convergence,
)

# ---------------------------------------------------------------------------
# Imputation
# ---------------------------------------------------------------------------
from missingly.impute import (
    impute_mean,
    impute_median,
    impute_mode,
    impute_auto,
    impute_knn,
    impute_mice,
    impute_pmm,
    impute_logreg,
    impute_polyreg,
    impute_polr,
    impute_rf,
    impute_gb,
    make_imputer,
    FittedImputer,
)

# ---------------------------------------------------------------------------
# Fully conditional specification (FCS) engine (issue #71)
# ---------------------------------------------------------------------------
from missingly._fcs import impute_fcs

# Hot-deck imputation
from missingly.hotdeck import (
    impute_hotdeck_random,
    impute_hotdeck_sequential,
    impute_hotdeck_weighted,
)

# ---------------------------------------------------------------------------
# sklearn-style transformer
# ---------------------------------------------------------------------------
from missingly.transformer import (
    MissinglyImputer,
)

# ---------------------------------------------------------------------------
# Multiple Imputation pooling utilities
# ---------------------------------------------------------------------------
from missingly.mi import (
    pool_scalar_estimates,
    pool_linear_regression_results,
)

# ---------------------------------------------------------------------------
# MI Workflow (R-style mice::with / mice::pool)
# ---------------------------------------------------------------------------
from missingly.mi_workflow import (
    mi_with,
    mi_fit,
    pool_linear_models,
)

# ---------------------------------------------------------------------------
# MI inference breadth, MNAR sensitivity, and MI import/export (issue #79)
# ---------------------------------------------------------------------------
from missingly._mi_inference import (
    DDiagnostic,
    JointWaldResult,
    MiTInference,
    PooledModelResult,
    barnard_rubin_df,
    composite_imputation_diagnostic,
    d1_mi_vs_reference,
    d2_between_variability,
    d3_imputation_sensitivity,
    mi_joint_wald_test,
    mi_t_inference,
    pool_linear_contrast,
    pool_model_results,
    pool_predictions,
)
from missingly._mi_sensitivity import (
    DeltaSensitivityResult,
    TippingPointResult,
    apply_pattern_offsets,
    compute_missingness_patterns,
    delta_adjust_frame,
    pattern_mixture_sensitivity,
    run_delta_sensitivity,
    tipping_point,
)
from missingly._mi_io import (
    from_long_format,
    from_wide_format,
    mi_object_fingerprint,
    mi_provenance,
    to_long_format,
    to_wide_format,
    validate_mi_roundtrip,
    verify_mi_provenance,
)

# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------
from missingly.compare import (
    compare_imputations,
    cv_compare_imputations,
)

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
from missingly.report import create_report

# ---------------------------------------------------------------------------
# Time-series
# ---------------------------------------------------------------------------
from missingly.timeseries import (
    miss_ts_summary,
    vis_ts_miss,
    vis_miss_over_time,
    impute_ts,
)

# ---------------------------------------------------------------------------
# Tidy missingness exploration (naniar parity)
# ---------------------------------------------------------------------------
from missingly.naniar import (
    shadow_matrix,
    shadow_long,
    shadow_wide,
    special_missing,
    n_miss_var,
    n_miss_case,
    pct_miss_var,
    gg_miss_var,
    gg_miss_case,
    gg_miss_fct,
    gg_miss_upset,
)

# ---------------------------------------------------------------------------
# Simulation (v1 stable)
# ---------------------------------------------------------------------------
from missingly.simulate import (
    simulate_mcar,
    simulate_mar,
    simulate_mnar,
    simulate_mixed,
)

# ---------------------------------------------------------------------------
# Manipulation
# ---------------------------------------------------------------------------
from missingly.manipulation import (
    replace_with_na,
    replace_with_na_all,
    add_any_miss_var,
    bind_shadow_matrix,
)

# ---------------------------------------------------------------------------
# Legacy / experimental APIs  (importable but NOT in __all__)
# Each emits FutureWarning on use; they may be moved, renamed, or removed in a
# future release without a major-version bump (see _deprecation.deprecated_api).
# The DQT forwarding shims (clean_names, remove_empty, coalesce_columns,
# memory_usage_mb, optimize_dtypes, chunk_apply, hotelling_test) and the
# missingly.performance module were removed in the v2 line (issue #81);
# missingly never imports data_quality_toolkit.
# ---------------------------------------------------------------------------
from missingly.stats_extra import (
    pattern_monotone_test as _pattern_monotone_test,
    missing_correlation_matrix as _missing_correlation_matrix,
)
from missingly.timeseries import (
    gap_table as _gap_table,
    vis_gap_lengths as _vis_gap_lengths,
)
from missingly.manipulation import (
    miss_as_feature as _miss_as_feature,
)

# Deprecated aliases.  Each source function is already decorated with
# @deprecated_api in its own module (with a more specific message); re-wrapping
# them here emitted the FutureWarning twice, so re-export them directly.
pattern_monotone_test = _pattern_monotone_test
missing_correlation_matrix = _missing_correlation_matrix
gap_table = _gap_table
vis_gap_lengths = _vis_gap_lengths
miss_as_feature = _miss_as_feature

_test_pattern_monotone = pattern_monotone_test

# ---------------------------------------------------------------------------
# Accessor (side-effect import — registers df.miss)
# ---------------------------------------------------------------------------
import missingly.accessor  # noqa: F401

__all__ = [
    "__version__",
    "MissinglyConfig", "config",
    # Exceptions
    "MissinglyError", "ImputationError", "InsufficientDataError",
    "InvalidStrategyError", "MissingColumnError", "UnsupportedDtypeError",
    "ConfigurationError", "InvalidSeedError",
    # Visualisation
    "matrix", "bar", "miss_case", "miss_var_pct", "vis_miss", "miss_which",
    "upset", "miss_patterns", "miss_cooccurrence", "heatmap", "dendrogram",
    "miss_cluster", "miss_row_profile", "shadow_scatter", "vis_miss_fct",
    "vis_miss_by_group", "vis_impute_dist", "miss_impute_compare",
    "scatter_miss", "vis_miss_cumsum_var", "vis_miss_cumsum_case",
    "vis_miss_span", "vis_parallel_coords",
    # Summary
    "bind_shadow", "n_miss", "n_complete", "pct_miss", "pct_complete",
    "miss_var_summary", "miss_case_summary", "summarise",
    "miss_scan_count", "miss_summary",
    # Diagnosis
    "mcar_test", "missingness_association_test", "mar_mnar_test", "diagnose_missing", "mice_convergence", "plot_mice_convergence",
    # Imputation — simple
    "impute_mean", "impute_median", "impute_mode", "impute_auto",
    # Imputation — model-based
    "impute_knn", "impute_mice", "impute_pmm",
    "impute_logreg", "impute_polyreg", "impute_polr",
    "impute_rf", "impute_gb",
    # Imputation — validated FCS engine (issue #71)
    "impute_fcs",
    # Imputation — hot-deck
    "impute_hotdeck_random", "impute_hotdeck_sequential", "impute_hotdeck_weighted",
    # FittedImputer factory
    "make_imputer", "FittedImputer",
    # sklearn-style
    "MissinglyImputer",
    # MI pooling
    "pool_scalar_estimates", "pool_linear_regression_results",
    # MI Workflow
    "mi_with", "mi_fit", "pool_linear_models",
    # MI inference breadth / MNAR sensitivity / MI I/O (issue #79)
    "barnard_rubin_df", "mi_t_inference", "MiTInference",
    "mi_joint_wald_test", "JointWaldResult",
    "pool_model_results", "PooledModelResult",
    "pool_linear_contrast", "pool_predictions",
    "d1_mi_vs_reference", "d2_between_variability", "d3_imputation_sensitivity",
    "DDiagnostic", "composite_imputation_diagnostic",
    "delta_adjust_frame", "run_delta_sensitivity", "DeltaSensitivityResult",
    "tipping_point", "TippingPointResult",
    "compute_missingness_patterns", "apply_pattern_offsets",
    "pattern_mixture_sensitivity",
    "to_long_format", "from_long_format", "to_wide_format", "from_wide_format",
    "validate_mi_roundtrip",
    "mi_object_fingerprint", "mi_provenance", "verify_mi_provenance",
    # Comparison
    "compare_imputations", "cv_compare_imputations",
    # Report
    "create_report",
    # Time-series
    "miss_ts_summary", "vis_ts_miss", "vis_miss_over_time", "impute_ts",
    # Tidy missingness exploration (naniar parity)
    "shadow_matrix", "shadow_long", "shadow_wide", "special_missing",
    "n_miss_var", "n_miss_case", "pct_miss_var",
    "gg_miss_var", "gg_miss_case", "gg_miss_fct", "gg_miss_upset",
    # Simulation
    "simulate_mcar", "simulate_mar", "simulate_mnar", "simulate_mixed",
    # Manipulation
    "replace_with_na", "replace_with_na_all", "add_any_miss_var", "bind_shadow_matrix",
    "analysis_provenance", "dataframe_fingerprint", "BenchmarkManifest",
    "MissingnessSchema", "ImputationPlan", "FCSKernel", "MIData", "ImputationResult",
]
