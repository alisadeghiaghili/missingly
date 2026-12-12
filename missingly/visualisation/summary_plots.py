"""Summary and percentage plots for missing data.

Extracted verbatim from :mod:`missingly.visualisation.static`; every public
name below is re-exported unchanged by that module.
"""

from __future__ import annotations


import warnings
from typing import Any, Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from missingly.visualisation._base import (
    _require_plotly,
    _rtl_safe,
    _rtl_safe_labels,
)
from missingly.visualisation._static_common import (
    _cap_rows,
    _clean_ax,
    _guarded,
    _MISS_CASE_SORTED_LABEL,
    _null_matrix,
    _RAISE_NO_COLS,
    _RAISE_NO_ROWS_OR_COLS,
    _use_plotly,
    _warn_ignored_on_plotly,
    _warn_unsupported_kwargs,
    _apply_sentinels,
)
from missingly.visualisation.matrix_plots import vis_miss


# ===========================================================================
# bar
# ===========================================================================


@_guarded()
def bar(
    df: pd.DataFrame,
    *,
    figsize: tuple[float, float] | None = None,
    color: str = "#4C72B0",
    log: bool = False,
    labels: bool = True,
    fontsize: int = 12,
    sort: bool = False,
    ax: Any = None,
    backend: str = "matplotlib",
    interactive: bool = False,
    missing_values=None,
    **kwargs: Any,
) -> Any:
    """Bar chart of per-column missing-value counts.

    Parameters
    ----------
    df : pandas.DataFrame
        Input data whose missing values are counted by column.
    figsize : tuple of float, optional
        Figure size for a newly-created Matplotlib axes.
    color : str, default "#4C72B0"
        Bar colour for the Matplotlib backend.
    log : bool, default False
        Whether to use a logarithmic count axis in the Matplotlib backend.
    labels : bool, default True
        Whether to display column labels in the Matplotlib backend.
    fontsize : int, default 12
        Font size for Matplotlib axis labels.
    sort : bool, default False
        Whether to sort counts descending while preserving caller order for ties.
    ax : matplotlib.axes.Axes, optional
        Existing Matplotlib axes to draw on.
    backend : {"matplotlib", "plotly"}, default "matplotlib"
        Rendering backend.  ``interactive=True`` also selects Plotly.
    interactive : bool, default False
        Whether to return an interactive Plotly figure.
    missing_values : optional
        Additional sentinel value or values treated as missing.
    **kwargs : Any
        Forwarded to the Plotly backend.  On the Matplotlib backend they are
        ignored.

    Returns
    -------
    matplotlib.axes.Axes or plotly Figure
        A chart whose bar heights are the number of missing values per column.

    Raises
    ------
    ImportError
        If Plotly output is requested but Plotly is not installed.

    Warns
    -----
    FutureWarning
        If an unsupported keyword argument or an unknown *backend* is given;
        a future release will raise instead.
    UserWarning
        If styling arguments are given together with the Plotly backend,
        which does not honour them.

    Examples
    --------
    >>> import pandas as pd
    >>> axis = bar(pd.DataFrame({"a": [1.0, None], "b": [2.0, 3.0]}))
    >>> [int(patch.get_height()) for patch in axis.patches]
    [1, 0]
    """
    if _use_plotly("bar", backend, interactive):
        _require_plotly()
        _warn_ignored_on_plotly(
            bar,
            figsize=figsize,
            color=color,
            log=log,
            labels=labels,
            fontsize=fontsize,
            ax=ax,
        )
        from missingly.visualisation.interactive import _bar_plotly

        return _bar_plotly(
            _apply_sentinels(df, missing_values),
            sort=sort,
            **kwargs,
        )

    _warn_unsupported_kwargs("bar", kwargs)
    df = _apply_sentinels(df, missing_values)
    counts = df.isnull().sum()
    if sort:
        counts = counts.sort_values(ascending=False, kind="stable")

    n = len(counts)
    if figsize is None:
        figsize = (min(12, max(4, n * 0.6)), 4)

    if ax is not None:
        fig = ax.figure
    else:
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)

    col_labels = _rtl_safe_labels(list(counts.index), ax=ax)
    x = np.arange(n)
    ax.bar(x, counts.values, color=color)

    if labels:
        ax.set_xticks(x)
        ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=fontsize)
    else:
        ax.set_xticks([])

    ax.set_ylabel("Number of Missing Values", fontsize=fontsize)
    if log:
        ax.set_yscale("log")
    else:
        ax.set_ylim(0, max(1, counts.max() * 1.1))
    _clean_ax(ax)
    return ax


# ===========================================================================
# miss_case  – missing values per row
# ===========================================================================


@_guarded()
def miss_case(
    df: pd.DataFrame,
    *,
    figsize: tuple[float, float] | None = None,
    color: str = "#4C72B0",
    fontsize: int = 12,
    sort: bool = True,
    ax: Any = None,
    backend: str = "matplotlib",
    interactive: bool = False,
    missing_values=None,
    **kwargs: Any,
) -> Any:
    """Bar chart of missing-value counts per row (case).

    Parameters
    ----------
    df : pandas.DataFrame
        Input data whose missing values are counted by row.
    figsize : tuple of float, optional
        Figure size for a newly-created figure.
    color : str, default "#4C72B0"
        Bar colour for the Matplotlib backend.
    fontsize : int, default 12
        Font size for axis labels.
    sort : bool, default True
        Whether to order the bars by descending count.  When sorted, the
        x positions are ranks and the axis is labelled accordingly.  Row
        identifiers are shown as tick labels for at most 50 rows.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    backend : {"matplotlib", "plotly"}, default "matplotlib"
        Rendering backend.  ``interactive=True`` also selects Plotly.
    interactive : bool, default False
        Whether to return an interactive Plotly figure.
    missing_values : optional
        Additional sentinel value or values treated as missing.
    **kwargs : Any
        Forwarded to the Plotly backend.  On the Matplotlib backend they are
        ignored.

    Returns
    -------
    matplotlib.axes.Axes or plotly Figure
        A bar chart with one bar per row.

    Raises
    ------
    ImportError
        If Plotly output is requested but Plotly is not installed.

    Warns
    -----
    FutureWarning
        If an unsupported keyword argument or an unknown *backend* is given;
        a future release will raise instead.
    UserWarning
        If styling arguments are given together with the Plotly backend,
        which does not honour them.

    Examples
    --------
    >>> import pandas as pd
    >>> ax = miss_case(pd.DataFrame({"a": [1.0, None], "b": [None, None]}))
    >>> ax.get_ylabel()
    '# Missing'
    """
    if _use_plotly("miss_case", backend, interactive):
        _require_plotly()
        _warn_ignored_on_plotly(
            miss_case,
            figsize=figsize,
            color=color,
            fontsize=fontsize,
            ax=ax,
        )
        from missingly.visualisation.interactive import _miss_case_plotly

        return _miss_case_plotly(
            _apply_sentinels(df, missing_values),
            sort=sort,
            **kwargs,
        )

    _warn_unsupported_kwargs("miss_case", kwargs)
    df = _apply_sentinels(df, missing_values)
    counts = df.isnull().sum(axis=1)
    if sort:
        counts = counts.sort_values(ascending=False, kind="stable")

    n = len(counts)
    if figsize is None:
        figsize = (min(14, max(4, n * 0.15)), 4)

    if ax is not None:
        fig = ax.figure
    else:
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)

    ax.bar(np.arange(n), counts.values, color=color)
    x_label = _MISS_CASE_SORTED_LABEL if sort else "Row index"
    ax.set_xlabel(x_label, fontsize=fontsize)
    ax.set_ylabel("# Missing", fontsize=fontsize)
    ax.set_title("Missing values per case (row)")
    if n <= 50:
        ax.set_xticks(np.arange(n))
        ax.set_xticklabels(
            [str(i) for i in counts.index],
            rotation=45,
            ha="right",
            fontsize=fontsize - 2,
        )
    else:
        ax.set_xticks([])
    _clean_ax(ax)
    return ax


# ===========================================================================
# miss_var_pct  – % missing per variable
# ===========================================================================


@_guarded()
def miss_var_pct(
    df: pd.DataFrame,
    *,
    figsize: tuple[float, float] | None = None,
    color: str = "#4C72B0",
    fontsize: int = 12,
    sort: bool = True,
    ax: Any = None,
    backend: str = "matplotlib",
    interactive: bool = False,
    missing_values=None,
    **kwargs: Any,
) -> Any:
    """Horizontal bar chart of percentage missing per variable.

    Parameters
    ----------
    df : pandas.DataFrame
        Input data whose missing share is computed per column.
    figsize : tuple of float, optional
        Figure size for a newly-created figure.
    color : str, default "#4C72B0"
        Bar colour for the Matplotlib backend.
    fontsize : int, default 12
        Font size for tick and axis labels.
    sort : bool, default True
        Whether to order the bars by ascending percentage.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    backend : {"matplotlib", "plotly"}, default "matplotlib"
        Rendering backend.  ``interactive=True`` also selects Plotly.
    interactive : bool, default False
        Whether to return an interactive Plotly figure.
    missing_values : optional
        Additional sentinel value or values treated as missing.
    **kwargs : Any
        Forwarded to the Plotly backend.  On the Matplotlib backend they are
        ignored.

    Returns
    -------
    matplotlib.axes.Axes or plotly Figure
        A horizontal bar chart of the percentage missing per column.

    Raises
    ------
    ImportError
        If Plotly output is requested but Plotly is not installed.

    Warns
    -----
    FutureWarning
        If an unsupported keyword argument or an unknown *backend* is given;
        a future release will raise instead.
    UserWarning
        If styling arguments are given together with the Plotly backend,
        which does not honour them.

    Examples
    --------
    >>> import pandas as pd
    >>> ax = miss_var_pct(pd.DataFrame({"a": [1.0, None], "b": [2.0, 3.0]}))
    >>> ax.get_xlabel()
    '% Missing'
    """
    if _use_plotly("miss_var_pct", backend, interactive):
        _require_plotly()
        _warn_ignored_on_plotly(
            miss_var_pct,
            figsize=figsize,
            color=color,
            fontsize=fontsize,
            ax=ax,
        )
        from missingly.visualisation.interactive import _miss_var_pct_plotly

        return _miss_var_pct_plotly(
            _apply_sentinels(df, missing_values),
            sort=sort,
            **kwargs,
        )

    _warn_unsupported_kwargs("miss_var_pct", kwargs)
    df = _apply_sentinels(df, missing_values)
    pct = df.isnull().mean() * 100
    if sort:
        pct = pct.sort_values(ascending=True, kind="stable")

    n = len(pct)
    if figsize is None:
        figsize = (7, max(3, n * 0.4))

    if ax is not None:
        fig = ax.figure
    else:
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)

    col_labels = _rtl_safe_labels(list(pct.index), ax=ax)
    y = np.arange(n)
    ax.barh(y, pct.values, color=color)
    ax.set_yticks(y)
    ax.set_yticklabels(col_labels, fontsize=fontsize)
    ax.set_xlabel("% Missing", fontsize=fontsize)
    ax.set_xlim(0, 105)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=100))
    _clean_ax(ax)
    return ax


# ===========================================================================
# miss_which  – indicator grid (rows x missing cols)
# ===========================================================================


@_guarded()
def miss_which(
    df: pd.DataFrame,
    *,
    figsize: tuple[float, float] | None = None,
    fontsize: int = 10,
    ax: Any = None,
    missing_values=None,
    max_rows: int | None = None,
    **kwargs: Any,
) -> Any:
    """Heatmap showing *which* cells are missing (rows x columns).

    Parameters
    ----------
    df : pandas.DataFrame
        Input data.  Only columns with at least one missing value are shown.
    figsize : tuple of float, optional
        Figure size for a newly-created figure.
    fontsize : int, default 10
        Font size for column labels; row labels are one point smaller.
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
        If any keyword argument (including ``interactive`` or ``backend``) is
        given; it is ignored and a future release will raise ``TypeError``.

    Examples
    --------
    >>> import pandas as pd
    >>> ax = miss_which(pd.DataFrame({"a": [1.0, None], "b": [2.0, 3.0]}))
    >>> ax.get_title()
    'Which values are missing?'
    """
    df = _cap_rows(df, max_rows, "miss_which")

    _warn_unsupported_kwargs("miss_which", kwargs)
    df = _apply_sentinels(df, missing_values)
    null_mat = _null_matrix(df)
    cols_miss = [c for c in null_mat.columns if null_mat[c].any()]
    sub = null_mat[cols_miss] if cols_miss else null_mat

    n_rows, n_cols = sub.shape
    if figsize is None:
        figsize = (max(4, n_cols * 0.7), max(3, n_rows * 0.25))

    if ax is not None:
        fig = ax.figure
        ax_ = ax
    else:
        fig, ax_ = plt.subplots(figsize=figsize, constrained_layout=True)

    ax_.imshow(
        sub.astype(float).values,
        aspect="auto",
        cmap="Reds",
        interpolation="none",
        vmin=0,
        vmax=1,
    )
    col_labels = _rtl_safe_labels(list(sub.columns), ax=ax_)
    ax_.set_xticks(range(n_cols))
    ax_.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=fontsize)
    ax_.set_yticks(range(n_rows))
    ax_.set_yticklabels([str(i) for i in sub.index], fontsize=fontsize - 1)
    ax_.set_title("Which values are missing?")
    return ax_


# ===========================================================================
# vis_miss_fct  – vis_miss faceted by a grouping variable
# ===========================================================================


@_guarded(raises=_RAISE_NO_ROWS_OR_COLS)
def vis_miss_fct(
    df: pd.DataFrame,
    fct: str,
    *,
    figsize: tuple[float, float] | None = None,
    fontsize: int = 10,
    missing_values=None,
    **kwargs: Any,
) -> Any:
    """Faceted vis_miss split by a categorical column.

    Parameters
    ----------
    df : pandas.DataFrame
        Input data.
    fct : str
        Column whose distinct values define the facets.
    figsize : tuple of float, optional
        Figure size; a size proportional to the facet count is used if omitted.
    fontsize : int, default 10
        Font size for labels and facet titles.
    missing_values : optional
        Additional sentinel value or values treated as missing.
    **kwargs : Any
        Forwarded to :func:`vis_miss` for every facet.

    Returns
    -------
    matplotlib.axes.Axes
        The last facet's axes; the others are reachable through
        ``ax.figure.axes``.  This function has no *ax* keyword.

    Warns
    -----
    FutureWarning
        If :func:`vis_miss` does not support a keyword argument; it is ignored
        and a future release will raise ``TypeError``.

    Raises
    ------
    ValueError
        If the frame has no rows or no columns.

    Examples
    --------
    >>> import pandas as pd
    >>> frame = pd.DataFrame({"g": ["a", "b"], "x": [1.0, None]})
    >>> ax = vis_miss_fct(frame, "g")
    """
    df = _apply_sentinels(df, missing_values)
    n_nan_fct = int(df[fct].isna().sum())
    if n_nan_fct:
        warnings.warn(
            f"vis_miss_fct: {n_nan_fct} row(s) have a missing '{fct}' value "
            "and are not shown in any facet (a missing group label matches "
            "no group).",
            UserWarning,
            stacklevel=2,
        )
    groups = df[fct].unique()
    n_groups = len(groups)
    data_cols = [c for c in df.columns if c != fct]

    if figsize is None:
        figsize = (max(6, len(data_cols) * 0.7), 3 * n_groups)

    fig, axes = plt.subplots(n_groups, 1, figsize=figsize, constrained_layout=True)
    if n_groups == 1:
        axes = [axes]

    for ax_, grp in zip(axes, groups):
        sub = df.loc[df[fct] == grp, data_cols]
        vis_miss(sub, ax=ax_, fontsize=fontsize, **kwargs)
        ax_.set_title(f"{fct} = {grp}", fontsize=fontsize)

    return axes[-1]


# ===========================================================================
# vis_miss_by_group  – aggregate % missing per group
# ===========================================================================


@_guarded(raises=_RAISE_NO_COLS)
def vis_miss_by_group(
    df: pd.DataFrame,
    group_col: str,
    *,
    figsize: tuple[float, float] | None = None,
    cmap: str = "YlOrRd",
    fontsize: int = 11,
    annot: bool = True,
    fmt: str = ".0f",
    ax: Any = None,
    missing_values=None,
    **kwargs: Any,
) -> Any:
    """Heatmap of % missing per column per group.

    Parameters
    ----------
    df : pandas.DataFrame
        Input data.
    group_col : str
        Column to group by.
    figsize : tuple of float, optional
        Figure size for a newly-created figure.
    cmap : str, default "YlOrRd"
        Matplotlib colormap.
    fontsize : int, default 11
        Tick-label font size.
    annot : bool, default True
        Whether to annotate cells with their values.
    fmt : str, default ".0f"
        Numeric format used for annotations.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    missing_values : optional
        Additional sentinel value or values treated as missing.
    **kwargs : Any
        Forwarded to :func:`seaborn.heatmap`.

    Returns
    -------
    matplotlib.axes.Axes
        The heatmap axes.

    Raises
    ------
    ValueError
        If the frame has no columns.

    Examples
    --------
    >>> import pandas as pd
    >>> frame = pd.DataFrame({"g": ["a", "b"], "x": [1.0, None]})
    >>> ax = vis_miss_by_group(frame, "g", fontsize=9)
    """
    df = _apply_sentinels(df, missing_values)
    data_cols = [c for c in df.columns if c != group_col]
    n_nan_grp = int(df[group_col].isna().sum())
    if n_nan_grp:
        warnings.warn(
            f"vis_miss_by_group: {n_nan_grp} row(s) have a missing "
            f"'{group_col}' value and are excluded from the heatmap (pandas "
            "groupby drops missing keys).",
            UserWarning,
            stacklevel=2,
        )
    pct = df.groupby(group_col)[data_cols].apply(lambda g: g.isnull().mean() * 100)

    n_grp, n_col = pct.shape
    if figsize is None:
        figsize = (max(4, n_col * 0.8), max(3, n_grp * 0.6))

    if ax is not None:
        fig = ax.figure
        ax_ = ax
    else:
        fig, ax_ = plt.subplots(figsize=figsize, constrained_layout=True)

    col_labels = _rtl_safe_labels(list(pct.columns), ax=ax_)
    pct.columns = col_labels
    sns.heatmap(
        pct,
        ax=ax_,
        cmap=cmap,
        annot=annot,
        fmt=fmt,
        vmin=0,
        vmax=100,
        linewidths=0.3,
        **kwargs,
    )
    ax_.tick_params(axis="both", labelsize=fontsize)
    ax_.set_title(f"% missing per column by '{group_col}'")
    return ax_


# ===========================================================================
# vis_miss_cumsum_var  – cumulative missingness by variable
# ===========================================================================


@_guarded()
def vis_miss_cumsum_var(
    df: pd.DataFrame,
    *,
    figsize: tuple[float, float] = (8, 4),
    color: str = "#4C72B0",
    fontsize: int = 11,
    ax: Any = None,
    missing_values=None,
    **kwargs: Any,
) -> Any:
    """Line plot of cumulative % missing as variables are added.

    Returns
    -------
    matplotlib.axes.Axes
    """
    df = _apply_sentinels(df, missing_values)
    pct = df.isnull().mean().sort_values(ascending=False) * 100
    cumsum = pct.cumsum() / pct.sum() * 100

    if ax is not None:
        fig = ax.figure
        ax_ = ax
    else:
        fig, ax_ = plt.subplots(figsize=figsize, constrained_layout=True)

    x = np.arange(1, len(cumsum) + 1)
    ax_.plot(x, cumsum.values, color=color, marker="o", linewidth=2, **kwargs)
    col_labels = _rtl_safe_labels(list(pct.index), ax=ax_)
    ax_.set_xticks(x)
    ax_.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=fontsize - 1)
    ax_.set_ylabel("Cumulative % of total missingness", fontsize=fontsize)
    ax_.set_title("Cumulative missingness by variable")
    ax_.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100))
    ax_.set_ylim(0, 105)
    _clean_ax(ax_)
    return ax_


# ===========================================================================
# vis_miss_cumsum_case  – cumulative missingness by case
# ===========================================================================


@_guarded()
def vis_miss_cumsum_case(
    df: pd.DataFrame,
    *,
    figsize: tuple[float, float] = (8, 4),
    color: str = "#dd8452",
    fontsize: int = 11,
    ax: Any = None,
    missing_values=None,
    **kwargs: Any,
) -> Any:
    """Line plot of cumulative % missing as rows are added.

    Returns
    -------
    matplotlib.axes.Axes
    """
    df = _apply_sentinels(df, missing_values)
    row_miss = df.isnull().mean(axis=1).sort_values(ascending=False)
    cumsum = row_miss.cumsum() / row_miss.sum() * 100

    if ax is not None:
        fig = ax.figure
        ax_ = ax
    else:
        fig, ax_ = plt.subplots(figsize=figsize, constrained_layout=True)

    ax_.plot(
        np.arange(1, len(cumsum) + 1), cumsum.values, color=color, linewidth=2, **kwargs
    )
    ax_.set_xlabel("Cases (sorted by missingness)", fontsize=fontsize)
    ax_.set_ylabel("Cumulative % of total missingness", fontsize=fontsize)
    ax_.set_title("Cumulative missingness by case")
    ax_.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100))
    ax_.set_ylim(0, 105)
    _clean_ax(ax_)
    return ax_


# ===========================================================================
# vis_miss_span  – rolling window missingness over time
# ===========================================================================


@_guarded(raises=_RAISE_NO_COLS)
def vis_miss_span(
    df: pd.DataFrame,
    column: str,
    span_every: int = 20,
    *,
    span: Optional[int] = None,
    figsize: tuple[float, float] = (10, 4),
    color: str = "#4C72B0",
    fontsize: int = 11,
    ax: Any = None,
    missing_values=None,
    **kwargs: Any,
) -> Any:
    """Rolling-window missing rate for a single column over the row index.

    Parameters
    ----------
    column : str
        Column name to analyse.
    span_every : int
        Rolling window size (preferred parameter name).
    span : int, optional
        Alias for *span_every* (kept for backwards compatibility).

    Returns
    -------
    matplotlib.axes.Axes
    Raises
    ------
    ValueError
        If the frame has no columns.

    """
    df = _apply_sentinels(df, missing_values)
    window = span if span is not None else span_every
    miss = df[column].isnull().astype(float)
    rolling = miss.rolling(window=window, min_periods=1).mean() * 100

    if ax is not None:
        fig = ax.figure
        ax_ = ax
    else:
        fig, ax_ = plt.subplots(figsize=figsize, constrained_layout=True)

    ax_.plot(rolling.index, rolling.values, color=color, linewidth=1.5, **kwargs)
    ax_.fill_between(rolling.index, rolling.values, alpha=0.15, color=color)
    col_label = _rtl_safe(str(column))
    ax_.set_xlabel("Row index", fontsize=fontsize)
    ax_.set_ylabel(f"Rolling {window}-row miss rate (%)", fontsize=fontsize)
    ax_.set_title(f"Missingness span: '{col_label}' (window={window})")
    ax_.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100))
    _clean_ax(ax_)
    return ax_
