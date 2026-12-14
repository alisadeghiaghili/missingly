"""Matrix and structure plots for missing data.

Extracted verbatim from :mod:`missingly.visualisation.static`; every public
name below is re-exported unchanged by that module.
"""

from __future__ import annotations


import warnings
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from numpy.typing import NDArray

from missingly.visualisation._base import (
    _require_plotly,
    _rtl_safe_labels,
)
from missingly.visualisation._static_common import (
    _cap_rows,
    _clean_ax,
    _guarded,
    _KEEP_NO_ROWS_COLS_OR_MISSING,
    _KEEP_NO_ROWS_OR_COLS,
    _null_matrix,
    _RAISE_NO_COLS,
    _RAISE_NO_ROWS_OR_COLS,
    _set_datetime_yticks,
    _use_plotly,
    _warn_ignored_on_plotly,
    _warn_unsupported_kwargs,
    _apply_sentinels,
)


# ===========================================================================
# matrix
# ===========================================================================


@_guarded(raises=_RAISE_NO_ROWS_OR_COLS)
def matrix(
    df: pd.DataFrame,
    *,
    figsize: tuple[float, float] | None = None,
    color: str | tuple[float, float, float] = (0.25, 0.25, 0.25),
    fontsize: int = 12,
    labels: bool = True,
    sparkline: bool = True,
    freq: str | None = None,
    ax: Any = None,
    backend: str = "matplotlib",
    interactive: bool = False,
    missing_values=None,
    max_rows: int | None = None,
    **kwargs: Any,
) -> Any:
    """Nullity matrix.

    Parameters
    ----------
    df : pandas.DataFrame
        Input data whose missing cells are drawn.
    figsize : tuple of float, optional
        Figure size for a newly-created figure.
    color : str or tuple of float, default (0.25, 0.25, 0.25)
        Colour of present values and of the sparkline.  Any Matplotlib colour
        specification accepted by :func:`matplotlib.colors.to_rgb` is allowed.
    fontsize : int, default 12
        Font size for tick labels.
    labels : bool, default True
        Whether to display column labels.
    sparkline : bool, default True
        Whether to draw the per-row completeness sparkline.  It is only
        drawn when the figure is created here, not when *ax* is supplied.
    freq : str, optional
        Date offset alias for y-axis ticks when the index is a
        :class:`pandas.DatetimeIndex`.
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
        The matrix axes, or an interactive Plotly figure.

    Raises
    ------
    ValueError
        If the frame has no rows or no columns.
    ValueError
        If *color* is not a valid Matplotlib colour.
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
    >>> frame = pd.DataFrame({"a": [1.0, None], "b": [2.0, 3.0]})
    >>> ax = matrix(frame, color="red", sparkline=False)
    """
    df = _cap_rows(df, max_rows, "matrix")

    if _use_plotly("matrix", backend, interactive):
        _require_plotly()
        _warn_ignored_on_plotly(
            matrix,
            figsize=figsize,
            color=color,
            fontsize=fontsize,
            labels=labels,
            sparkline=sparkline,
            freq=freq,
            ax=ax,
        )
        from missingly.visualisation.interactive import _matrix_plotly

        return _matrix_plotly(_apply_sentinels(df, missing_values), **kwargs)

    _warn_unsupported_kwargs("matrix", kwargs)
    rgb = mcolors.to_rgb(color)
    df = _apply_sentinels(df, missing_values)
    null_mat = _null_matrix(df)
    n_rows, n_cols = null_mat.shape

    if figsize is None:
        figsize = (min(10, max(4, n_cols * 0.6)), min(8, max(3, n_rows * 0.12)))

    if ax is not None:
        fig = ax.figure
        main_ax = ax
        spark_ax = None
    elif sparkline and n_rows > 1:
        fig, (main_ax, spark_ax) = plt.subplots(
            1,
            2,
            figsize=figsize,
            gridspec_kw={"width_ratios": [20, 1]},
            constrained_layout=True,
        )
    else:
        fig, main_ax = plt.subplots(figsize=figsize, constrained_layout=True)
        spark_ax = None

    # float32 not float64: RGBA values are in [0, 1], so float32 renders
    # identically and halves this buffer's memory for large frames (W-16).
    rgba = np.ones((n_rows, n_cols, 4), dtype=np.float32)
    present = ~null_mat.to_numpy()
    for c in range(3):
        rgba[:, :, c] = np.where(present, rgb[c], 1.0)

    main_ax.imshow(rgba, aspect="auto", interpolation="none")
    main_ax.set_xlim(-0.5, n_cols - 0.5)
    main_ax.set_ylim(n_rows - 0.5, -0.5)

    if labels:
        col_labels = _rtl_safe_labels(list(df.columns), ax=main_ax)
        main_ax.set_xticks(range(n_cols))
        main_ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=fontsize)
    else:
        main_ax.set_xticks([])

    if freq and isinstance(df.index, pd.DatetimeIndex):
        _set_datetime_yticks(main_ax, df.index, freq, fontsize)
    else:
        main_ax.set_yticks([])

    main_ax.tick_params(axis="x", which="both", bottom=False)
    main_ax.set_facecolor("white")
    for spine in main_ax.spines.values():
        spine.set_visible(False)

    if spark_ax is not None:
        completeness = present.sum(axis=1) / n_cols
        spark_ax.plot(completeness, range(n_rows), color=rgb, linewidth=1)
        spark_ax.set_ylim(n_rows - 0.5, -0.5)
        spark_ax.set_xlim(0, 1)
        spark_ax.set_xticks([0, 1])
        spark_ax.set_xticklabels(["0", str(n_cols)], fontsize=fontsize - 2)
        spark_ax.set_yticks([])
        for spine in spark_ax.spines.values():
            spine.set_visible(False)

    return main_ax


# ===========================================================================
# miss_patterns
# ===========================================================================


@_guarded()
def miss_patterns(
    df: pd.DataFrame,
    *,
    top_n: int = 10,
    figsize: tuple[float, float] | None = None,
    color: str = "#4C72B0",
    fontsize: int = 11,
    ax: Any = None,
    backend: str = "matplotlib",
    interactive: bool = False,
    missing_values=None,
    **kwargs: Any,
) -> Any:
    """Bar chart of the most common missingness patterns.

    Parameters
    ----------
    df : pandas.DataFrame
        Input data whose row-wise missingness patterns are counted.
    top_n : int, default 10
        Maximum number of patterns to display.
    figsize : tuple of float, optional
        Figure size for a newly-created figure.
    color : str, default "#4C72B0"
        Bar colour for the Matplotlib backend.
    fontsize : int, default 11
        Font size for tick and axis labels.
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
        A horizontal bar chart of pattern frequencies.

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
    >>> ax = miss_patterns(pd.DataFrame({"a": [1.0, None], "b": [2.0, 3.0]}))
    >>> ax.get_xlabel()
    'Row count'
    """
    if _use_plotly("miss_patterns", backend, interactive):
        _require_plotly()
        _warn_ignored_on_plotly(
            miss_patterns,
            figsize=figsize,
            color=color,
            fontsize=fontsize,
            ax=ax,
        )
        from missingly.visualisation.interactive import _miss_patterns_plotly

        return _miss_patterns_plotly(
            _apply_sentinels(df, missing_values), top_n=top_n, **kwargs
        )

    _warn_unsupported_kwargs("miss_patterns", kwargs)
    df = _apply_sentinels(df, missing_values)
    null_mat = _null_matrix(df)

    def _label(row: pd.Series) -> str:
        cols = [str(c) for c, v in row.items() if v]
        return "(complete)" if not cols else " + ".join(cols)

    patterns = null_mat.apply(_label, axis=1)
    counts = patterns.value_counts().head(top_n).sort_values()

    n = len(counts)
    if figsize is None:
        figsize = (7, max(3, n * 0.45))

    if ax is not None:
        fig = ax.figure
        ax_ = ax
    else:
        fig, ax_ = plt.subplots(figsize=figsize, constrained_layout=True)

    y = np.arange(n)
    ax_.barh(y, counts.values, color=color)
    ax_.set_yticks(y)
    ax_.set_yticklabels(counts.index.tolist(), fontsize=fontsize)
    ax_.set_xlabel("Row count", fontsize=fontsize)
    ax_.set_title(f"Top-{top_n} Missingness Patterns")
    _clean_ax(ax_)
    return ax_


# ===========================================================================
# miss_cooccurrence
# ===========================================================================


@_guarded(raises=_RAISE_NO_COLS)
def miss_cooccurrence(
    df: pd.DataFrame,
    *,
    normalize: bool = True,
    figsize: tuple[float, float] | None = None,
    cmap: str = "Blues",
    fontsize: int = 11,
    annot: bool = True,
    fmt: str = ".2f",
    ax: Any = None,
    backend: str = "matplotlib",
    interactive: bool = False,
    missing_values=None,
    **kwargs: Any,
) -> Any:
    """Co-occurrence heatmap of column missingness.

    Parameters
    ----------
    df : pandas.DataFrame
        Input data whose columns' joint missingness is counted.
    normalize : bool, default True
        Whether to divide counts by the number of rows.
    figsize : tuple of float, optional
        Figure size for a newly-created figure.
    cmap : str, default "Blues"
        Matplotlib colormap.
    fontsize : int, default 11
        Tick-label font size.
    annot : bool, default True
        Whether to annotate cells with their values.
    fmt : str, default ".2f"
        Numeric format used for annotations.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    backend : {"matplotlib", "plotly"}, default "matplotlib"
        Rendering backend.  ``interactive=True`` also selects Plotly.
    interactive : bool, default False
        Whether to return an interactive Plotly figure.
    missing_values : optional
        Additional sentinel value or values treated as missing.
    **kwargs : Any
        Forwarded to :func:`seaborn.heatmap` (or to the Plotly backend).

    Returns
    -------
    matplotlib.axes.Axes or plotly Figure
        The heatmap axes, or an interactive Plotly figure.

    Raises
    ------
    ValueError
        If the frame has no columns.
    ImportError
        If Plotly output is requested but Plotly is not installed.

    Warns
    -----
    FutureWarning
        If an unknown *backend* is given; the call falls back to Matplotlib
        and a future release will raise.
    UserWarning
        If styling arguments are given together with the Plotly backend,
        which does not honour them.

    Examples
    --------
    >>> import pandas as pd
    >>> frame = pd.DataFrame({"a": [1.0, None], "b": [None, 2.0]})
    >>> ax = miss_cooccurrence(frame, fontsize=9)
    >>> ax.get_title()
    'Missingness co-occurrence (fraction)'
    """
    if _use_plotly("miss_cooccurrence", backend, interactive):
        _require_plotly()
        _warn_ignored_on_plotly(
            miss_cooccurrence,
            figsize=figsize,
            cmap=cmap,
            fontsize=fontsize,
            annot=annot,
            fmt=fmt,
            ax=ax,
        )
        from missingly.visualisation.interactive import _miss_cooccurrence_plotly

        return _miss_cooccurrence_plotly(
            _apply_sentinels(df, missing_values), normalize=normalize, **kwargs
        )

    df = _apply_sentinels(df, missing_values)
    null_mat = _null_matrix(df).astype(int)
    cooc = null_mat.T.dot(null_mat)
    if normalize:
        cooc = cooc / len(df)

    n = len(cooc)
    if figsize is None:
        figsize = (max(4, n * 0.8), max(3, n * 0.7))

    if ax is not None:
        fig = ax.figure
        ax_ = ax
    else:
        fig, ax_ = plt.subplots(figsize=figsize, constrained_layout=True)

    col_labels = _rtl_safe_labels(list(cooc.columns), ax=ax_)
    cooc.columns = col_labels
    cooc.index = col_labels
    sns.heatmap(cooc, ax=ax_, cmap=cmap, annot=annot, fmt=fmt, linewidths=0.4, **kwargs)
    ax_.tick_params(axis="both", labelsize=fontsize)
    ax_.set_title(
        "Missingness co-occurrence" + (" (fraction)" if normalize else " (count)")
    )
    return ax_


# ===========================================================================
# heatmap
# ===========================================================================


def _insignificant_pair_mask(
    sub: pd.DataFrame,
    cols_with_missing: list,
    significance: float,
) -> NDArray[np.bool_]:
    """Boolean mask of off-diagonal pairs not significant at *significance*.

    Pairs whose indicators are constant, or whose two-sided Pearson
    ``pearsonr`` p-value is not finite, stay masked (p-value 1).
    """
    from scipy.stats import pearsonr

    p_values: NDArray[np.float64] = np.ones(
        (len(cols_with_missing), len(cols_with_missing)), dtype=float
    )
    for left_idx, left_col in enumerate(cols_with_missing):
        for right_idx in range(left_idx):
            right_col = cols_with_missing[right_idx]
            left = sub[left_col]
            right = sub[right_col]
            if left.nunique() < 2 or right.nunique() < 2:
                continue
            try:
                _, p_value = pearsonr(left, right)
            except ValueError:
                # Older scipy (e.g. 1.13, the last line supporting Python 3.9)
                # raises on non-finite input instead of returning a non-finite
                # p-value. The documented contract is that such pairs stay
                # masked (p = 1), so skip them; newer scipy returns NaN, which
                # the isfinite guard below already treats the same way.
                continue
            if np.isfinite(p_value):
                p_values[left_idx, right_idx] = p_value
                p_values[right_idx, left_idx] = p_value
    return p_values >= significance


@_guarded(keeps=_KEEP_NO_ROWS_COLS_OR_MISSING)
def heatmap(
    df: pd.DataFrame,
    *,
    figsize: tuple[float, float] | None = None,
    cmap: str = "RdYlGn",
    fontsize: int = 12,
    annot: bool = True,
    fmt: str = ".2f",
    vmin: float = -1.0,
    vmax: float = 1.0,
    center: float = 0.0,
    linewidths: float = 0.5,
    ax: Any = None,
    backend: str = "matplotlib",
    interactive: bool = False,
    mask_insignificant: bool = True,
    significance: float = 0.05,
    method: str = "pearson",
    missing_values=None,
    **kwargs: Any,
) -> Any:
    """Plot correlations among per-column missingness indicators.

    Parameters
    ----------
    df : pandas.DataFrame
        Input data whose missingness indicators are correlated.
    figsize : tuple of float, optional
        Matplotlib figure size. A readable default is selected when omitted.
    cmap : str, default "RdYlGn"
        Matplotlib colormap for the correlation matrix.
    fontsize : int, default 12
        Tick-label font size.
    annot : bool, default True
        Whether to annotate visible matrix cells with correlation values.
    fmt : str, default ".2f"
        Numeric format used for annotations.
    vmin, vmax, center : float
        Colormap bounds and midpoint forwarded to seaborn.
    linewidths : float, default 0.5
        Width of grid lines between matrix cells.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw into.
    backend : {"matplotlib", "plotly"}, default "matplotlib"
        Rendering backend. ``interactive=True`` also selects Plotly.
    interactive : bool, default False
        Whether to return an interactive Plotly figure.
    mask_insignificant : bool, default True
        Mask off-diagonal correlations whose two-sided Pearson p-value is at
        least ``significance``. Constant nullity indicators remain masked.
    significance : float, default 0.05
        Strictly positive p-value cutoff no greater than one.
    method : {"pearson", "phi"}, default "pearson"
        Correlation name. Both calculate Pearson correlation on binary
        missingness indicators, which is the phi coefficient.
    missing_values : optional
        Additional sentinel value or values treated as missing.
    **kwargs : Any
        Additional keyword arguments forwarded to :func:`seaborn.heatmap`
        (or to the Plotly backend).

    Returns
    -------
    matplotlib.axes.Axes or plotly Figure
        The supplied or newly created axes for static output, or a Plotly
        figure when interactive output is selected.

    Raises
    ------
    ValueError
        If ``method`` is unsupported or ``significance`` is outside ``(0, 1]``
        while significance masking is enabled.
    ImportError
        If Plotly output is requested but Plotly is not installed.

    Warns
    -----
    FutureWarning
        If an unknown *backend* is given; the call falls back to Matplotlib
        and a future release will raise.
    UserWarning
        If styling arguments are given together with the Plotly backend,
        which does not honour them.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> frame = pd.DataFrame({"a": [1.0, np.nan], "b": [np.nan, 2.0]})
    >>> heatmap(frame, annot=False).get_title()
    ''
    """
    if method not in {"pearson", "phi"}:
        raise ValueError("method must be either 'pearson' or 'phi'")
    if mask_insignificant and not 0 < significance <= 1:
        raise ValueError("significance must be in the interval (0, 1]")

    if _use_plotly("heatmap", backend, interactive):
        _require_plotly()
        _warn_ignored_on_plotly(
            heatmap,
            figsize=figsize,
            cmap=cmap,
            fontsize=fontsize,
            annot=annot,
            fmt=fmt,
            vmin=vmin,
            vmax=vmax,
            center=center,
            linewidths=linewidths,
            ax=ax,
        )
        from missingly.visualisation.interactive import _heatmap_plotly

        return _heatmap_plotly(
            _apply_sentinels(df, missing_values),
            method=method,
            mask_insignificant=mask_insignificant,
            significance=significance,
            **kwargs,
        )

    df = _apply_sentinels(df, missing_values)
    null_mat = _null_matrix(df)
    cols_with_missing = [c for c in null_mat.columns if null_mat[c].any()]
    if len(cols_with_missing) < 2:
        if ax is not None:
            ax_ = ax
        else:
            _, ax_ = plt.subplots(figsize=figsize or (4, 3), constrained_layout=True)
        ax_.text(
            0.5,
            0.5,
            "Not enough columns with missing values",
            ha="center",
            va="center",
            transform=ax_.transAxes,
        )
        return ax_

    sub = null_mat[cols_with_missing].astype(float)
    # Pearson correlation between two binary indicators is the phi
    # coefficient, so both public names intentionally use this calculation.
    corr = sub.corr(method="pearson")
    diag_mask: NDArray[np.bool_] = np.eye(len(cols_with_missing), dtype=bool)
    final_mask = diag_mask | corr.isna().to_numpy()
    if mask_insignificant:
        final_mask |= _insignificant_pair_mask(sub, cols_with_missing, significance)

    if figsize is None:
        n = len(cols_with_missing)
        figsize = (max(4, n * 0.8), max(3, n * 0.7))

    if ax is not None:
        fig = ax.figure
        ax_ = ax
    else:
        fig, ax_ = plt.subplots(figsize=figsize, constrained_layout=True)

    col_labels = _rtl_safe_labels(cols_with_missing, ax=ax_)
    corr.columns = col_labels
    corr.index = col_labels

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*set_bad.*")
        sns.heatmap(
            corr,
            mask=final_mask,
            ax=ax_,
            cmap=cmap,
            annot=annot,
            fmt=fmt,
            vmin=vmin,
            vmax=vmax,
            center=center,
            linewidths=linewidths,
            **kwargs,
        )
    ax_.tick_params(axis="both", labelsize=fontsize)
    return ax_


# ===========================================================================
# dendrogram
# ===========================================================================


@_guarded(keeps=_KEEP_NO_ROWS_COLS_OR_MISSING)
def dendrogram(
    df: pd.DataFrame,
    *,
    figsize: tuple[float, float] = (10, 4),
    fontsize: int = 12,
    orientation: str = "bottom",
    method: str = "average",
    ax: Any = None,
    missing_values=None,
    **kwargs: Any,
) -> Any:
    """Hierarchical-clustering dendrogram of column nullity correlation.

    Parameters
    ----------
    df : pandas.DataFrame
        Data whose columns are clustered by nullity correlation.
    figsize : tuple of float, default (10, 4)
        Figure size used when ``ax`` is not given.
    fontsize : int, default 12
        Size of the leaf labels (the x axis for ``"top"``/``"bottom"``, the
        y axis for ``"left"``/``"right"``).
    orientation : str, default "bottom"
        Dendrogram orientation passed to :func:`scipy.cluster.hierarchy.dendrogram`.
    method : str, default "average"
        Linkage method passed to :func:`scipy.cluster.hierarchy.linkage`
        (for example ``"average"``, ``"complete"`` or ``"single"``).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.
    missing_values : list, optional
        Extra sentinel values to treat as missing.
    **kwargs
        Forwarded to :func:`scipy.cluster.hierarchy.dendrogram`.

    Returns
    -------
    matplotlib.axes.Axes

    Raises
    ------
    ValueError
        If ``method`` is not a valid linkage method.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> from missingly.visualisation.static import dendrogram
    >>> frame = pd.DataFrame({"a": [1, np.nan, 3, 4], "b": [np.nan, 2, 3, 4],
    ...                       "c": [1, 2, np.nan, np.nan]})
    >>> ax = dendrogram(frame, method="complete")
    """
    from scipy.cluster import hierarchy
    from scipy.spatial.distance import squareform

    df = _apply_sentinels(df, missing_values)
    null_mat = _null_matrix(df)
    cols_with_missing = [c for c in null_mat.columns if null_mat[c].any()]
    if len(cols_with_missing) < 2:
        if ax is not None:
            ax_ = ax
        else:
            _, ax_ = plt.subplots(figsize=figsize, constrained_layout=True)
        ax_.text(
            0.5,
            0.5,
            "Not enough columns with missing values",
            ha="center",
            va="center",
            transform=ax_.transAxes,
        )
        ax_.set_title("Dendrogram of Variables by Missing Data Patterns")
        return ax_

    sub = null_mat[cols_with_missing].astype(float)
    corr = sub.corr(method="pearson").fillna(0)
    dist = 1 - corr.abs()
    # copy to avoid read-only array issue
    dist_values = np.array(dist.values, copy=True)
    np.fill_diagonal(dist_values, 0)
    linkage = hierarchy.linkage(
        squareform(np.clip(dist_values, 0, None)), method=method
    )

    if ax is not None:
        fig = ax.figure
        ax_ = ax
    else:
        fig, ax_ = plt.subplots(figsize=figsize, constrained_layout=True)

    col_labels = _rtl_safe_labels(cols_with_missing, ax=ax_)
    hierarchy.dendrogram(
        linkage, labels=col_labels, orientation=orientation, ax=ax_, **kwargs
    )
    ax_.set_title("Dendrogram of Variables by Missing Data Patterns")
    label_axis = "y" if orientation in {"left", "right"} else "x"
    ax_.tick_params(axis=label_axis, labelsize=fontsize)
    _clean_ax(ax_)
    return ax_


# ===========================================================================
# vis_miss
# ===========================================================================


@_guarded()
def vis_miss(
    df: pd.DataFrame,
    *,
    figsize: tuple[float, float] | None = None,
    fontsize: int = 12,
    sort: bool = False,
    cluster: bool = False,
    ax: Any = None,
    backend: str = "matplotlib",
    interactive: bool = False,
    missing_values=None,
    max_rows: int | None = None,
    **kwargs: Any,
) -> Any:
    """Pixel-level heatmap of present / missing values (naniar-style).

    Parameters
    ----------
    df : pandas.DataFrame
        Input data whose missing cells are drawn.
    figsize : tuple of float, optional
        Figure size for a newly-created figure.
    fontsize : int, default 12
        Font size for tick and axis labels.
    sort : bool, default False
        Whether to order columns by descending missing share.
    cluster : bool, default False
        Whether to order rows by hierarchical clustering.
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
        The heatmap axes, or an interactive Plotly figure.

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
    >>> ax = vis_miss(pd.DataFrame({"a": [1.0, None], "b": [2.0, 3.0]}))
    >>> ax.get_xlabel()
    '25.0% missing'
    """
    df = _cap_rows(df, max_rows, "vis_miss")

    if _use_plotly("vis_miss", backend, interactive):
        _require_plotly()
        _warn_ignored_on_plotly(vis_miss, figsize=figsize, fontsize=fontsize, ax=ax)
        from missingly.visualisation.interactive import _vis_miss_plotly

        return _vis_miss_plotly(
            _apply_sentinels(df, missing_values),
            sort=sort,
            cluster=cluster,
            **kwargs,
        )

    _warn_unsupported_kwargs("vis_miss", kwargs)
    df = _apply_sentinels(df, missing_values)
    null_mat = _null_matrix(df)

    if sort:
        order = null_mat.mean().sort_values(ascending=False, kind="stable").index
        null_mat = null_mat[order]

    if cluster and len(df) > 1:
        from scipy.cluster import hierarchy

        data = null_mat.astype(float).values
        try:
            lnk = hierarchy.linkage(data, method="ward", metric="euclidean")
            null_mat = null_mat.iloc[hierarchy.leaves_list(lnk)]
        except ValueError as exc:
            warnings.warn(
                "vis_miss: clustering could not form valid distances "
                f"({exc}); using original order.",
                UserWarning,
                stacklevel=2,
            )

    n_rows, n_cols = null_mat.shape
    if figsize is None:
        figsize = (min(12, max(4, n_cols * 0.6)), min(8, max(3, n_rows * 0.06)))

    if ax is not None:
        fig = ax.figure
        ax_ = ax
    else:
        fig, ax_ = plt.subplots(figsize=figsize, constrained_layout=True)

    ax_.imshow(
        null_mat.astype(float).values,
        aspect="auto",
        interpolation="none",
        cmap=plt.get_cmap("gray_r"),
        vmin=0,
        vmax=1,
    )
    ax_.set_xlim(-0.5, n_cols - 0.5)
    ax_.set_ylim(n_rows - 0.5, -0.5)

    col_labels = _rtl_safe_labels(list(null_mat.columns), ax=ax_)
    ax_.set_xticks(range(n_cols))
    ax_.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=fontsize)
    ax_.set_yticks([])
    for spine in ax_.spines.values():
        spine.set_visible(False)
    ax_.set_xlabel(
        f"{null_mat.values.mean() * 100:.1f}% missing", fontsize=fontsize, labelpad=6
    )
    return ax_


# ===========================================================================
# vis_miss_fct  - vis_miss faceted by a grouping variable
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

    Raises
    ------
    ValueError
        If the frame has no rows or no columns.

    Warns
    -----
    FutureWarning
        If :func:`vis_miss` does not support a keyword argument; it is ignored
        and a future release will raise ``TypeError``.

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

    _, axes = plt.subplots(n_groups, 1, figsize=figsize, constrained_layout=True)
    if n_groups == 1:
        axes = [axes]

    for ax_, grp in zip(axes, groups):
        sub = df.loc[df[fct] == grp, data_cols]
        vis_miss(sub, ax=ax_, fontsize=fontsize, **kwargs)
        ax_.set_title(f"{fct} = {grp}", fontsize=fontsize)

    return axes[-1]


# ===========================================================================
# miss_cluster  – heatmap after row+col clustering
# ===========================================================================


@_guarded()
def miss_cluster(
    df: pd.DataFrame,
    *,
    figsize: tuple[float, float] | None = None,
    cmap: str = "gray_r",
    fontsize: int = 10,
    ax: Any = None,
    missing_values=None,
    max_rows: int | None = None,
    **kwargs: Any,
) -> Any:
    """Clustered heatmap of missing indicator matrix.

    Parameters
    ----------
    df : pandas.DataFrame
        Input data whose missing indicators are clustered by rows and columns.
    figsize : tuple of float, optional
        Figure size for a newly-created figure.
    cmap : str, default "gray_r"
        Matplotlib colormap.
    fontsize : int, default 10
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
        If any keyword argument (including ``interactive`` or ``method``) is
        given; it is ignored and a future release will raise ``TypeError``.
    UserWarning
        If clustering cannot form valid distances and the original order is
        used.

    Examples
    --------
    >>> import pandas as pd
    >>> frame = pd.DataFrame({"a": [1.0, None, 3.0], "b": [None, 2.0, 3.0]})
    >>> ax = miss_cluster(frame)
    >>> ax.get_title()
    'Clustered missing indicator matrix'
    """
    df = _cap_rows(df, max_rows, "miss_cluster")

    _warn_unsupported_kwargs("miss_cluster", kwargs)
    df = _apply_sentinels(df, missing_values)
    null_mat = _null_matrix(df).astype(float)
    try:
        from scipy.cluster.hierarchy import linkage, leaves_list

        row_order = leaves_list(
            linkage(null_mat.values, method="ward", metric="euclidean")
        )
        col_order = leaves_list(
            linkage(null_mat.values.T, method="ward", metric="euclidean")
        )
        null_mat = null_mat.iloc[row_order, col_order]
    except ValueError as exc:
        warnings.warn(
            "miss_cluster: clustering could not form valid distances "
            f"({exc}); using original order.",
            UserWarning,
            stacklevel=2,
        )

    n_rows, n_cols = null_mat.shape
    if figsize is None:
        figsize = (min(12, max(4, n_cols * 0.6)), min(8, max(3, n_rows * 0.08)))

    if ax is not None:
        fig = ax.figure
        ax_ = ax
    else:
        fig, ax_ = plt.subplots(figsize=figsize, constrained_layout=True)

    ax_.imshow(
        null_mat.values,
        aspect="auto",
        interpolation="none",
        cmap=plt.get_cmap(cmap),
        vmin=0,
        vmax=1,
    )
    col_labels = _rtl_safe_labels(list(null_mat.columns), ax=ax_)
    ax_.set_xticks(range(n_cols))
    ax_.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=fontsize)
    ax_.set_yticks([])
    ax_.set_title("Clustered missing indicator matrix")
    return ax_


# ===========================================================================
# miss_row_profile  – per-row completeness summary
# ===========================================================================


@_guarded(keeps=_KEEP_NO_ROWS_OR_COLS)
def miss_row_profile(
    df: pd.DataFrame,
    *,
    figsize: tuple[float, float] = (8, 4),
    color: str = "#4C72B0",
    fontsize: int = 11,
    ax: Any = None,
    missing_values=None,
    **kwargs: Any,
) -> Any:
    """Histogram of per-row completeness fractions.

    Parameters
    ----------
    df : pd.DataFrame
        Input data. The function does not mutate it.
    figsize : tuple of float, default (8, 4)
        Figure size used only when *ax* is not supplied.
    color : str, default "#4C72B0"
        Histogram bar colour.
    fontsize : int, default 11
        Font size for axis labels.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    missing_values : sequence, optional
        Additional sentinel values treated as missing.
    **kwargs : Any
        Unsupported.

    Returns
    -------
    matplotlib.axes.Axes
        The supplied or newly created axes. Empty row or column inputs return
        annotated axes instead of attempting an undefined histogram.

    Warns
    -----
    FutureWarning
        If any keyword argument is given; it is ignored and a future release
        will raise ``TypeError``.

    Examples
    --------
    >>> import pandas as pd
    >>> ax = miss_row_profile(pd.DataFrame({"score": [1.0, None]}))
    >>> ax.get_title()
    'Row Missingness Profile'
    """
    _warn_unsupported_kwargs("miss_row_profile", kwargs)
    if ax is not None:
        fig = ax.figure
        ax_ = ax
    else:
        fig, ax_ = plt.subplots(figsize=figsize, constrained_layout=True)

    df = _apply_sentinels(df, missing_values)
    if df.empty or df.shape[1] == 0:
        ax_.text(
            0.5,
            0.5,
            "No row completeness data to display",
            ha="center",
            va="center",
            transform=ax_.transAxes,
        )
        ax_.set_title("Row Missingness Profile")
        _clean_ax(ax_)
        return ax_

    completeness = 1 - df.isnull().mean(axis=1)

    ax_.hist(completeness.values, bins=min(30, len(df)), color=color, edgecolor="white")
    ax_.set_xlabel("Row completeness", fontsize=fontsize)
    ax_.set_ylabel("Count", fontsize=fontsize)
    ax_.set_title("Row Missingness Profile")
    ax_.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    _clean_ax(ax_)
    return ax_
