"""Public re-exports for the visualisation sub-package.

The matplotlib plot functions are defined in the plot-family modules
:mod:`missingly.visualisation.matrix_plots`,
:mod:`missingly.visualisation.summary_plots` and
:mod:`missingly.visualisation.special_plots`, and re-exported unchanged by
:mod:`missingly.visualisation.static`; the Plotly wrappers live in
:mod:`missingly.visualisation.interactive`.

This ``__init__`` re-exports every public name so callers may write either::

    from missingly.visualisation import matrix, heatmap
    # or
    from missingly import visualise; visualise.matrix(...)
"""
from missingly.visualisation.static import (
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

# Internal guard/plumbing helpers, re-exported here so sibling modules such as
# missingly.visualise import them from the package entry point instead of
# reaching into missingly.visualisation._base directly.
from missingly.visualisation._base import _rtl_safe, _safe_labels  # noqa: F401

__all__ = [
    "matrix",
    "bar",
    "miss_case",
    "miss_var_pct",
    "vis_miss",
    "miss_which",
    "upset",
    "miss_patterns",
    "miss_cooccurrence",
    "heatmap",
    "dendrogram",
    "miss_cluster",
    "miss_row_profile",
    "shadow_scatter",
    "vis_miss_fct",
    "vis_miss_by_group",
    "vis_impute_dist",
    "miss_impute_compare",
    "scatter_miss",
    "vis_miss_cumsum_var",
    "vis_miss_cumsum_case",
    "vis_miss_span",
    "vis_parallel_coords",
]
