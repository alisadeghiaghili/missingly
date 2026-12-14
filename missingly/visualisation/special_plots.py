"""Special-purpose plots (upset, scatter shadows, distributions).

Extracted verbatim from :mod:`missingly.visualisation.static`; every public
name below is re-exported unchanged by that module.
"""

from __future__ import annotations


import warnings
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from missingly.visualisation._base import (
    _apply_rtl_font,
    _is_rtl,
    _require_plotly,
    _rtl_safe,
    _rtl_safe_labels,
)
from missingly.visualisation._static_common import (
    _clean_ax,
    _empty_upset_axes,
    _guarded,
    _KEEP_NO_ROWS_COLS_OR_MISSING,
    _null_matrix,
    _RAISE_NO_COLS,
    _use_plotly,
    _warn_ignored_on_plotly,
    _warn_unsupported_kwargs,
    _apply_sentinels,
)


# ===========================================================================
# upset
# ===========================================================================


def _annotate_intersection_percentages(
    intersections_ax,
    x_positions,
    intersection_values,
    total_rows: float,
) -> None:
    """Label each intersection bar with its share of the rows."""
    for x_pos, value in zip(x_positions, intersection_values):
        intersections_ax.text(
            float(x_pos),
            value,
            f"{100 * value / total_rows:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )


def _draw_upset_matrix(
    matrix_ax, patterns, cols_with_missing: list, x_positions
) -> None:
    """Draw the pattern-matrix panel: connector lines and status dots."""
    pattern_values = [
        tuple(bool(value) for value in pattern)
        if isinstance(pattern, tuple)
        else (bool(pattern),)
        for pattern in patterns.index.tolist()
    ]
    for x_pos, pattern in zip(x_positions, pattern_values):
        active = [idx for idx, value in enumerate(pattern) if value]
        if len(active) > 1:
            matrix_ax.plot([x_pos, x_pos], [min(active), max(active)], color="#333333")
        for y_pos, value in enumerate(pattern):
            matrix_ax.scatter(
                x_pos,
                y_pos,
                color="#333333" if value else "#D9D9D9",
                s=36,
                zorder=3,
            )
    matrix_ax.set_yticks(range(len(cols_with_missing)))
    matrix_ax.set_yticklabels(_rtl_safe_labels(cols_with_missing, ax=matrix_ax))
    matrix_ax.set_xticks(x_positions)
    matrix_ax.set_xticklabels([str(index + 1) for index in x_positions])
    matrix_ax.set_xlabel("Pattern")
    matrix_ax.invert_yaxis()


@_guarded(keeps=_KEEP_NO_ROWS_COLS_OR_MISSING, result="upset")
def upset(
    df: pd.DataFrame,
    *,
    figsize: tuple[float, float] | None = None,
    min_subset_size: int = 1,
    backend: str = "matplotlib",
    interactive: bool = False,
    missing_values=None,
    **kwargs: Any,
) -> dict | Any:
    """UpSet plot of missing-value co-occurrence patterns.

    Parameters
    ----------
    df : pandas.DataFrame
        Input data whose joint missingness patterns are plotted.
    figsize : tuple of float, optional
        Matplotlib figure size.  A readable default is selected when omitted.
    min_subset_size : int, default 1
        Minimum number of rows required for an intersection to be displayed.
    backend : {"matplotlib", "plotly"}, default "matplotlib"
        Rendering backend.  ``interactive=True`` also selects Plotly.
    interactive : bool, default False
        Whether to return an interactive Plotly figure.
    missing_values : optional
        Additional sentinel value or values treated as missing.
    **kwargs : Any
        Backend-specific options.  The native Matplotlib backend accepts
        ``show_pct``; Plotly options are forwarded to its implementation.

    Returns
    -------
    dict or plotly.graph_objects.Figure
        Matplotlib axes under ``intersections``, ``matrix``, and ``totals``;
        or an interactive Plotly figure.

    Raises
    ------
    ImportError
        If Plotly is requested but not installed.
    TypeError
        If an unsupported Matplotlib keyword argument is supplied.

    Warns
    -----
    FutureWarning
        If *backend* is neither ``"matplotlib"`` nor ``"plotly"``; the call
        falls back to Matplotlib and a future release will raise.
    UserWarning
        If ``figsize`` is given together with the Plotly backend, which does
        not honour it.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from missingly.visualisation.static import upset
    >>> frame = pd.DataFrame({"a": [1.0, np.nan], "b": [np.nan, np.nan]})
    >>> axes = upset(frame)
    >>> sorted(axes)
    ['intersections', 'matrix', 'totals']
    """
    if _use_plotly("upset", backend, interactive):
        _require_plotly()
        _warn_ignored_on_plotly(upset, figsize=figsize)
        from missingly.visualisation.interactive import _upset_plotly

        return _upset_plotly(
            _apply_sentinels(df, missing_values),
            min_subset_size=min_subset_size,
            **kwargs,
        )

    show_pct = bool(kwargs.pop("show_pct", False))
    if kwargs:
        unknown = ", ".join(sorted(kwargs))
        raise TypeError(f"Unsupported UpSet keyword arguments: {unknown}")

    df = _apply_sentinels(df, missing_values)
    null_mat = _null_matrix(df)
    if not null_mat.any(axis=None):
        return _empty_upset_axes(figsize, "No missingness patterns to display")

    cols_with_missing = [c for c in null_mat.columns if null_mat[c].any()]
    if not cols_with_missing:
        return _empty_upset_axes(figsize, "No missingness patterns to display")

    patterns = (
        null_mat[cols_with_missing]
        .value_counts(sort=True)
        .loc[lambda counts: counts >= min_subset_size]
    )
    if patterns.empty:
        return _empty_upset_axes(figsize, "No missingness patterns to display")

    figure = plt.figure(figsize=figsize or (9, 5), constrained_layout=True)
    grid = figure.add_gridspec(
        2,
        2,
        width_ratios=(1.2, 4.0),
        height_ratios=(2.2, 1.4),
    )
    blank_ax = figure.add_subplot(grid[0, 0])
    blank_ax.axis("off")
    intersections_ax = figure.add_subplot(grid[0, 1])
    totals_ax = figure.add_subplot(grid[1, 0])
    matrix_ax = figure.add_subplot(grid[1, 1])

    x_positions = np.arange(len(patterns))
    intersection_values = patterns.to_numpy(dtype=float)
    intersections_ax.bar(x_positions, intersection_values, color="#4C72B0")
    intersections_ax.set_ylabel("Rows")
    intersections_ax.set_xticks([])
    intersections_ax.set_title("Missingness pattern intersections")
    if show_pct:
        total_rows = float(len(df))
        _annotate_intersection_percentages(
            intersections_ax, x_positions, intersection_values, total_rows
        )

    _draw_upset_matrix(matrix_ax, patterns, cols_with_missing, x_positions)

    totals = null_mat[cols_with_missing].sum().to_numpy(dtype=float)
    y_positions = np.arange(len(cols_with_missing))
    totals_ax.barh(y_positions, totals, color="#7A9CC6")
    totals_ax.set_yticks([])
    totals_ax.set_xlabel("Missing")
    totals_ax.invert_xaxis()
    totals_ax.invert_yaxis()

    return {
        "intersections": intersections_ax,
        "matrix": matrix_ax,
        "totals": totals_ax,
    }


# ===========================================================================
# shadow_scatter  – scatter with missingness shadow
# ===========================================================================


@_guarded(raises=_RAISE_NO_COLS)
def shadow_scatter(
    df: pd.DataFrame,
    x: str,
    y: str,
    *,
    shadow_col: Optional[str] = None,
    hue: Optional[str] = None,
    figsize: tuple[float, float] = (7, 5),
    color_present: str = "#4C72B0",
    color_missing: str = "#dd8452",
    alpha: float = 0.7,
    ax: Any = None,
    missing_values=None,
    **kwargs: Any,
) -> Any:
    """Scatter with margin rug for rows missing *x* or *y*.

    Parameters
    ----------
    df : pandas.DataFrame
        Input data.
    x, y : str
        Columns plotted on the horizontal and vertical axes.
    shadow_col : str, optional
        Column to use for colouring shadow points (alias for hue).
    hue : str, optional
        Column whose categories colour the present points.
    figsize : tuple of float, default (7, 5)
        Figure size used when *ax* is not given.
    color_present, color_missing : str
        Colours of present points and of the missing-value rug.
    alpha : float, default 0.7
        Point opacity.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    missing_values : optional
        Additional sentinel value or values treated as missing.
    **kwargs : Any
        Unsupported; this function has no interactive backend.

    Returns
    -------
    matplotlib.axes.Axes
        The axes that were drawn on.

    Raises
    ------
    ValueError
        If the frame has no columns.

    Warns
    -----
    FutureWarning
        If any keyword argument (including ``interactive``) is given; it is
        ignored and a future release will raise ``TypeError``.

    Examples
    --------
    >>> import pandas as pd
    >>> frame = pd.DataFrame({"x": [1.0, None, 3.0], "y": [2.0, 2.0, None]})
    >>> ax = shadow_scatter(frame, "x", "y")
    >>> ax.get_xlabel()
    'x'
    """
    _warn_unsupported_kwargs("shadow_scatter", kwargs)
    df = _apply_sentinels(df, missing_values)
    # shadow_col is an alias for hue
    if shadow_col is not None and hue is None:
        hue = shadow_col

    if ax is not None:
        fig = ax.figure
        ax_ = ax
    else:
        fig, ax_ = plt.subplots(figsize=figsize, constrained_layout=True)

    xv = pd.to_numeric(df[x], errors="coerce")
    yv = pd.to_numeric(df[y], errors="coerce")
    present = xv.notna() & yv.notna()

    if hue is not None and hue in df.columns:
        categories = df.loc[present, hue].astype(str).unique()
        for cat in categories:
            mask = present & (df[hue].astype(str) == cat)
            ax_.scatter(xv[mask], yv[mask], alpha=alpha, label=str(cat))
    else:
        ax_.scatter(
            xv[present], yv[present], c=color_present, alpha=alpha, label="Present"
        )

    x_rng = (xv.max() - xv.min()) if present.any() else 1.0
    y_rng = (yv.max() - yv.min()) if present.any() else 1.0
    j = 0.02

    xm = xv.isna() & yv.notna()
    if xm.any():
        ax_.scatter(
            np.full(xm.sum(), xv.min() - j * x_rng),
            yv[xm],
            c=color_missing,
            alpha=alpha,
            marker="|",
            label=f"{x} missing",
        )

    ym = yv.isna() & xv.notna()
    if ym.any():
        ax_.scatter(
            xv[ym],
            np.full(ym.sum(), yv.min() - j * y_rng),
            c=color_missing,
            alpha=alpha,
            marker="_",
            label=f"{y} missing",
        )

    xl, yl = _rtl_safe(str(x)), _rtl_safe(str(y))
    if _is_rtl(str(x)) or _is_rtl(str(y)):
        _apply_rtl_font(ax_)
    ax_.set_xlabel(xl)
    ax_.set_ylabel(yl)
    title = f"Shadow scatter: {xl} vs {yl}"
    if hue is not None:
        title += f" by {_rtl_safe(str(hue))}"
    ax_.set_title(title)
    ax_.legend(fontsize=9)
    _clean_ax(ax_)
    return ax_


# ===========================================================================
# scatter_miss  – alias kept for API compatibility
# ===========================================================================


def scatter_miss(
    df: pd.DataFrame,
    x: str,
    y: str,
    **kwargs: Any,
) -> Any:
    """Alias for :func:`shadow_scatter`.

    Parameters
    ----------
    df : pandas.DataFrame
        Input data.
    x : str
        Column plotted on the horizontal axis.
    y : str
        Column plotted on the vertical axis.

    Returns
    -------
    matplotlib.axes.Axes
        The axes that were drawn on. All additional keyword arguments are
        forwarded to :func:`shadow_scatter`.

    Examples
    --------
    >>> import pandas as pd
    >>> ax = scatter_miss(pd.DataFrame({"x": [1.0, None], "y": [2.0, 2.0]}), "x", "y")
    >>> ax.get_xlabel()
    'x'
    """
    return shadow_scatter(df, x, y, **kwargs)


# ===========================================================================
# vis_impute_dist  – before/after imputation distributions
# ===========================================================================


@_guarded(raises=_RAISE_NO_COLS)
def vis_impute_dist(
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    column: str,
    *,
    figsize: tuple[float, float] = (8, 4),
    bins: int = 30,
    color_before: str = "#4C72B0",
    color_after: str = "#dd8452",
    fontsize: int = 11,
    ax: Any = None,
    missing_values=None,
    **kwargs: Any,
) -> Any:
    """Overlay histograms comparing a column before and after imputation.

    Parameters
    ----------
    df_before : pandas.DataFrame
        Data before imputation.
    df_after : pandas.DataFrame
        Data after imputation.
    column : str
        Column to compare.
    figsize : tuple of float, default (8, 4)
        Figure size used when *ax* is not given.
    bins : int, default 30
        Number of histogram bins, shared by both panels.
    color_before, color_after : str
        Colours of the before and after histograms.
    fontsize : int, default 11
        Font size for labels and title.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    missing_values : optional
        Additional sentinel value or values treated as missing.

    Returns
    -------
    matplotlib.axes.Axes
        The axes that were drawn on.

    Raises
    ------
    ValueError
        If the frame has no columns.

    Examples
    --------
    >>> import pandas as pd
    >>> before = pd.DataFrame({"x": [1.0, None, 3.0]})
    >>> after = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    >>> ax = vis_impute_dist(before, after, "x")
    >>> ax.get_title()
    "Distribution of 'x': before vs after imputation"
    """
    df_before = _apply_sentinels(df_before, missing_values)
    df_after = _apply_sentinels(df_after, missing_values)

    if ax is not None:
        fig = ax.figure
        ax_ = ax
    else:
        fig, ax_ = plt.subplots(figsize=figsize, constrained_layout=True)

    before_vals = pd.to_numeric(df_before[column].dropna(), errors="coerce").dropna()
    after_vals = pd.to_numeric(df_after[column].dropna(), errors="coerce").dropna()

    all_vals = pd.concat([before_vals, after_vals])
    edges = np.histogram_bin_edges(all_vals.dropna(), bins=bins)

    ax_.hist(
        before_vals, bins=edges, alpha=0.6, color=color_before, label="Before", **kwargs
    )
    ax_.hist(
        after_vals, bins=edges, alpha=0.6, color=color_after, label="After", **kwargs
    )
    col_label = _rtl_safe(str(column))
    ax_.set_xlabel(col_label, fontsize=fontsize)
    ax_.set_ylabel("Count", fontsize=fontsize)
    ax_.set_title(f"Distribution of '{col_label}': before vs after imputation")
    ax_.legend(fontsize=fontsize)
    _clean_ax(ax_)
    return ax_


# ===========================================================================
# miss_impute_compare  – multiple imputers side-by-side
# ===========================================================================


def _compare_columns(
    original: pd.DataFrame,
    column: str | None,
    columns: list[str] | None,
) -> list:
    """Resolve the ordered columns ``miss_impute_compare`` will plot.

    An explicit *column* or *columns* list wins; otherwise every numeric
    column with missing values in *original* is compared.
    """
    if column is not None and columns is not None:
        raise ValueError("Use either column or columns, not both")
    if columns is not None:
        cols_to_plot = list(columns)
    elif column is not None:
        cols_to_plot = [column]
    else:
        cols_to_plot = [
            c
            for c in original.columns
            if original[c].isnull().any() and pd.api.types.is_numeric_dtype(original[c])
        ]
        if not cols_to_plot:
            raise ValueError(
                "No numeric columns with missing values are available to compare"
            )
    unknown = [name for name in cols_to_plot if name not in original.columns]
    if unknown:
        raise ValueError(f"Columns not found in original data: {unknown}")
    return cols_to_plot


def _draw_compare_row(
    axes_row,
    col,
    method_items: list,
    bins: int,
    fontsize: int,
    kwargs: dict,
) -> str:
    """Draw one comparison row of histograms; return the row's column label."""
    col_label = _rtl_safe(str(col))
    all_vals_col = pd.concat([d[col] for _, d in method_items if col in d.columns])
    edges = np.histogram_bin_edges(
        pd.to_numeric(all_vals_col, errors="coerce").dropna(), bins=bins
    )
    for col_j, (label, data) in enumerate(method_items):
        ax_ = axes_row[col_j]
        if col in data.columns:
            vals = pd.to_numeric(data[col], errors="coerce").dropna()
            ax_.hist(vals, bins=edges, color="#4C72B0", edgecolor="white", **kwargs)
        ax_.set_title(label, fontsize=fontsize)
        ax_.set_xlabel(col_label, fontsize=fontsize)
        _clean_ax(ax_)
    return col_label


@_guarded(keeps=_KEEP_NO_ROWS_COLS_OR_MISSING, result="figure")
def miss_impute_compare(
    original: pd.DataFrame,
    imputed: pd.DataFrame | Dict[str, pd.DataFrame],
    column: Optional[str] = None,
    *,
    columns: Optional[list[str]] = None,
    figsize: tuple[float, float] | None = None,
    bins: int = 30,
    fontsize: int = 11,
    missing_values=None,
    **kwargs: Any,
) -> Any:
    """Grid of histograms comparing columns across multiple imputation results.

    Parameters
    ----------
    original : pd.DataFrame
        Data before imputation.
    imputed : pd.DataFrame or dict[str, pd.DataFrame]
        Either a single imputed DataFrame or a mapping of label -> DataFrame.
    column : str, optional
        Single column to compare.  If None and imputed is a DataFrame, all
        numeric columns with missing values in *original* are compared.
    columns : list of str, optional
        Explicit ordered subset of numeric columns to compare. This cannot
        be combined with *column*.

    Returns
    -------
    matplotlib.figure.Figure
        The figure containing the grid of histograms.

    Examples
    --------
    >>> import pandas as pd
    >>> original = pd.DataFrame({"x": [1.0, None, 3.0]})
    >>> after = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    >>> fig = miss_impute_compare(original, after)
    >>> len(fig.axes)
    2
    """
    original = _apply_sentinels(original, missing_values)

    # Normalise imputed to a dict
    if isinstance(imputed, pd.DataFrame):
        imputed_dict: Dict[str, pd.DataFrame] = {"Imputed": imputed}
    else:
        imputed_dict = imputed

    cols_to_plot = _compare_columns(original, column, columns)

    n_cols_plot = len(cols_to_plot)
    n_methods = len(imputed_dict) + 1  # original + each method

    if figsize is None:
        figsize = (4 * n_methods, 4 * n_cols_plot)

    fig, axes = plt.subplots(
        n_cols_plot,
        n_methods,
        figsize=figsize,
        constrained_layout=True,
        squeeze=False,
    )

    method_items = [("Original", original)] + list(imputed_dict.items())

    for row_i, col in enumerate(cols_to_plot):
        col_label = _draw_compare_row(
            axes[row_i], col, method_items, bins, fontsize, kwargs
        )
        axes[row_i, 0].set_ylabel(col_label, fontsize=fontsize)

    fig.suptitle("Imputation comparison", fontsize=fontsize + 1)
    return fig


# ===========================================================================
# vis_parallel_coords  – parallel coordinates coloured by missingness
# ===========================================================================


@_guarded(keeps=_KEEP_NO_ROWS_COLS_OR_MISSING)
def vis_parallel_coords(
    df: pd.DataFrame,
    *,
    color_complete: str = "#4C72B0",
    color_missing: str = "#dd8452",
    alpha: float = 0.3,
    figsize: tuple[float, float] | None = None,
    fontsize: int = 11,
    ax: Any = None,
    missing_values=None,
    **kwargs: Any,
) -> Any:
    """Parallel coordinates plot coloured by whether any value is missing.

    Parameters
    ----------
    df : pandas.DataFrame
        Input data; only numeric columns are drawn.
    color_complete, color_missing : str
        Line colours for rows without and with a missing value; the legend
        names them.
    alpha : float, default 0.3
        Line opacity.
    figsize : tuple of float, optional
        Figure size for a newly-created figure.
    fontsize : int, default 11
        Font size for column labels.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    missing_values : optional
        Additional sentinel value or values treated as missing.
    **kwargs : Any
        Unsupported; this function has no interactive backend.

    Returns
    -------
    matplotlib.axes.Axes
        The axes that were drawn on.

    Warns
    -----
    FutureWarning
        If any keyword argument (including ``interactive``) is given; it is
        ignored and a future release will raise ``TypeError``.

    Examples
    --------
    >>> import pandas as pd
    >>> frame = pd.DataFrame({"a": [1.0, None, 3.0], "b": [2.0, 2.5, 1.0]})
    >>> ax = vis_parallel_coords(frame)
    >>> ax.get_title()
    'Parallel coordinates'
    """
    _warn_unsupported_kwargs("vis_parallel_coords", kwargs)
    df = _apply_sentinels(df, missing_values)
    num_df = df.select_dtypes(include=[np.number])
    if num_df.empty:
        if ax is not None:
            ax_ = ax
        else:
            _, ax_ = plt.subplots(figsize=figsize or (6, 4), constrained_layout=True)
        ax_.text(
            0.5,
            0.5,
            "No numeric columns available",
            ha="center",
            va="center",
            transform=ax_.transAxes,
        )
        return ax_

    norm = (num_df - num_df.min()) / (num_df.max() - num_df.min()).replace(0, 1)
    has_missing = df.isnull().any(axis=1)

    n_cols = norm.shape[1]
    if figsize is None:
        figsize = (max(6, n_cols * 1.2), 4)

    if ax is not None:
        fig = ax.figure
        ax_ = ax
    else:
        fig, ax_ = plt.subplots(figsize=figsize, constrained_layout=True)

    xs = np.arange(n_cols)
    n_skipped = 0
    for idx in range(len(norm)):
        row = norm.iloc[idx].values
        valid = ~np.isnan(row)
        if valid.sum() < 2:
            n_skipped += 1
            continue
        color = color_missing if has_missing.iloc[idx] else color_complete
        ax_.plot(xs[valid], row[valid], color=color, alpha=alpha, linewidth=0.8)
    if n_skipped:
        warnings.warn(
            f"vis_parallel_coords: skipped {n_skipped} row(s) with fewer than "
            "two valid numeric values; a parallel-coordinates line needs at "
            "least two points.",
            UserWarning,
            stacklevel=2,
        )

    col_labels = _rtl_safe_labels(list(num_df.columns), ax=ax_)
    ax_.set_xticks(xs)
    ax_.set_xticklabels(col_labels, fontsize=fontsize)
    ax_.set_yticks([])
    ax_.set_title("Parallel coordinates")
    _clean_ax(ax_)

    from matplotlib.lines import Line2D

    ax_.legend(
        handles=[
            Line2D([0], [0], color=color_complete, label="Complete"),
            Line2D([0], [0], color=color_missing, label="Has missing"),
        ],
        fontsize=fontsize - 1,
    )
    return ax_
