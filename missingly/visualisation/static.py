"""Static (matplotlib / seaborn) visualisations for missing-data analysis.

Return types and the ``ax`` keyword
-----------------------------------
Unless noted below, every public function accepts an optional *ax* keyword
that draws into an existing :class:`~matplotlib.axes.Axes` and returns the
:class:`~matplotlib.axes.Axes` that was drawn on.  The exceptions are:

* :func:`upset` always creates its own figure and returns a ``dict`` of axes
  keyed by ``intersections``, ``matrix`` and ``totals``.
* :func:`vis_miss_fct` creates one figure with a facet per group, has no
  *ax* keyword and returns only the last facet's axes (the others are
  reachable through ``ax.figure.axes``).
* :func:`miss_impute_compare` creates a grid of histograms, has no *ax*
  keyword and returns the :class:`~matplotlib.figure.Figure`.

Interactive output
------------------
Only :func:`vis_miss`, :func:`heatmap`, :func:`matrix`, :func:`bar`,
:func:`miss_var_pct`, :func:`miss_cooccurrence`, :func:`miss_case`,
:func:`upset` and :func:`miss_patterns` have a Plotly backend, selected with
``backend="plotly"`` or ``interactive=True``.  Styling arguments that the
Plotly backend cannot honour are reported with a warning.

Unsupported keyword arguments
-----------------------------
Functions that accept ``**kwargs`` without a documented target currently
ignore unsupported keywords.  Each such call emits a :class:`FutureWarning`
naming the argument; a future release will raise :class:`TypeError` instead.

Degenerate inputs and figure lifetime
-------------------------------------
A frame with no rows or no columns is rejected with :class:`ValueError` when
no plot can be drawn, and otherwise drawn as an annotated empty state (for
example "No missing values" or "All values are missing") without runtime
warnings. A figure created by a call is closed if the call raises, and a call
given *ax* never creates a figure.

RTL support
-----------
Column names and index values that contain Arabic / Persian characters are
automatically reshaped and bidi-reordered via :func:`_rtl_safe_labels`
before being passed to matplotlib.
"""

from missingly.visualisation.matrix_plots import (
    dendrogram,
    heatmap,
    matrix,
    miss_cluster,
    miss_cooccurrence,
    miss_patterns,
    miss_row_profile,
    vis_miss,
)
from missingly.visualisation.summary_plots import (
    bar,
    miss_case,
    miss_var_pct,
    miss_which,
    vis_miss_by_group,
    vis_miss_cumsum_case,
    vis_miss_cumsum_var,
    vis_miss_fct,
    vis_miss_span,
)
from missingly.visualisation.special_plots import (
    miss_impute_compare,
    scatter_miss,
    shadow_scatter,
    upset,
    vis_impute_dist,
    vis_parallel_coords,
)

__all__ = [
    "bar",
    "dendrogram",
    "heatmap",
    "matrix",
    "miss_case",
    "miss_cluster",
    "miss_cooccurrence",
    "miss_impute_compare",
    "miss_patterns",
    "miss_row_profile",
    "miss_var_pct",
    "miss_which",
    "scatter_miss",
    "shadow_scatter",
    "upset",
    "vis_impute_dist",
    "vis_miss",
    "vis_miss_by_group",
    "vis_miss_cumsum_case",
    "vis_miss_cumsum_var",
    "vis_miss_fct",
    "vis_miss_span",
    "vis_parallel_coords",
]
