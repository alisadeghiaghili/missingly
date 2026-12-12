"""Shared plumbing for the static (matplotlib) visualisation backend.

Extracted from :mod:`missingly.visualisation.static` so the plot-family
modules can share the backend contract, the degenerate-input guard and the
figure-lifetime helpers without importing each other.
"""

from __future__ import annotations

import functools
import inspect
import warnings
from typing import Any, Callable, Dict, TypeVar, cast
from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_BACKENDS = frozenset({"matplotlib", "plotly"})
_MISS_CASE_SORTED_LABEL = "Row (sorted by # missing)"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _warn_unsupported_kwargs(
    func_name: str,
    kwargs: Dict[str, Any],
    stacklevel: int = 3,
) -> None:
    """Warn that unsupported keyword arguments were ignored.

    Parameters
    ----------
    func_name : str
        Public function that received the keywords.
    kwargs : dict
        Keyword arguments the function does not use.
    stacklevel : int, default 3
        Stack level of the reported warning; the default points at the caller
        of the public function.

    Warns
    -----
    FutureWarning
        If *kwargs* is not empty. A future release will raise ``TypeError``.

    Examples
    --------
    >>> _warn_unsupported_kwargs("bar", {})
    """
    if not kwargs:
        return
    names = ", ".join(sorted(kwargs))
    warnings.warn(
        f"{func_name}() ignored unsupported keyword argument(s): {names}; "
        "passing unsupported keyword arguments will raise TypeError in a "
        "future release.",
        FutureWarning,
        stacklevel=stacklevel,
    )


def _use_plotly(func_name: str, backend: str, interactive: bool) -> bool:
    """Return whether the Plotly backend is selected, validating ``backend``.

    Parameters
    ----------
    func_name : str
        Public function that received the arguments.
    backend : str
        Requested backend name.
    interactive : bool
        Whether interactive output was requested.

    Returns
    -------
    bool
        ``True`` when ``backend == "plotly"`` or *interactive* is true.

    Warns
    -----
    FutureWarning
        If *backend* is neither ``"matplotlib"`` nor ``"plotly"``. The call
        falls back to Matplotlib; a future release will raise ``ValueError``.

    Examples
    --------
    >>> _use_plotly("bar", "matplotlib", False)
    False
    """
    if backend not in _BACKENDS:
        warnings.warn(
            f"{func_name}() received unknown backend {backend!r}; falling back "
            "to 'matplotlib'. Unknown backends will raise ValueError in a "
            "future release.",
            FutureWarning,
            stacklevel=3,
        )
    return backend == "plotly" or interactive


def _warn_ignored_on_plotly(func: Callable[..., Any], **given: Any) -> None:
    """Warn about styling arguments the Plotly backend does not honour.

    Parameters
    ----------
    func : callable
        Public function whose signature supplies the defaults.
    **given : Any
        Argument names mapped to the values the caller passed.

    Warns
    -----
    UserWarning
        If any value differs from the parameter default of *func*.

    Examples
    --------
    >>> def _demo(color="#4C72B0"):
    ...     pass
    >>> _warn_ignored_on_plotly(_demo, color="#4C72B0")
    """
    parameters = inspect.signature(func).parameters
    ignored = sorted(
        name
        for name, value in given.items()
        if value is not parameters[name].default and value != parameters[name].default
    )
    if ignored:
        warnings.warn(
            f"{func.__name__}() ignored styling argument(s) not supported by "
            f"the Plotly backend: {', '.join(ignored)}.",
            UserWarning,
            stacklevel=3,
        )


def _null_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return a boolean DataFrame: True where *df* has a missing value."""
    return df.isnull()


def _pct_missing(df: pd.DataFrame) -> pd.Series:
    """Return the percentage of missing values per column."""
    return df.isnull().mean() * 100


def _apply_sentinels(df: pd.DataFrame, missing_values=None) -> pd.DataFrame:
    """Replace custom sentinel values with NaN."""
    if missing_values:
        df = df.replace(missing_values, np.nan)
    return df


def _cap_rows(df: pd.DataFrame, max_rows: int | None, func_name: str) -> pd.DataFrame:
    """Subsample *df* to at most *max_rows* rows so huge frames stay plottable.

    Returns *df* unchanged when *max_rows* is None (default) or it already fits.
    Otherwise keeps an even spread of rows and warns (W-16 plot memory cap).
    """
    if max_rows is None or len(df) <= max_rows:
        return df
    idx = np.linspace(0, len(df) - 1, max_rows).round().astype(int)
    warnings.warn(
        f"{func_name}: subsampled {len(df)} rows to {max_rows} for plotting "
        "(an even spread); raise max_rows or pass None to show more.",
        UserWarning,
        stacklevel=2,
    )
    return df.iloc[idx]


def _set_datetime_yticks(
    ax: Any,
    index: pd.DatetimeIndex,
    freq: str,
    fontsize: int,
) -> None:
    boundaries = pd.date_range(index.min(), index.max(), freq=freq)
    tick_positions = [np.searchsorted(index, dt) for dt in boundaries]
    tick_labels = [dt.strftime("%Y-%m-%d") for dt in boundaries]
    ax.set_yticks(tick_positions)
    ax.set_yticklabels(tick_labels, fontsize=fontsize)


def _clean_ax(ax: Any, spines: Sequence[str] = ("top", "right")) -> None:
    for spine in spines:
        ax.spines[spine].set_visible(False)


def _empty_upset_axes(
    figsize: tuple[float, float] | None,
    message: str,
) -> dict[str, Any]:
    """Create the documented UpSet axes schema for an empty pattern result.

    Parameters
    ----------
    figsize : tuple of float or None
        Requested matplotlib figure size. ``None`` selects the standard size.
    message : str
        Explanation rendered on the intersections axis.

    Returns
    -------
    dict of str to matplotlib.axes.Axes
        Axes keyed by ``intersections``, ``matrix``, and ``totals``.

    Examples
    --------
    >>> sorted(_empty_upset_axes(None, "No patterns"))
    ['intersections', 'matrix', 'totals']
    """
    figure = plt.figure(figsize=figsize or (9, 5), constrained_layout=True)
    grid = figure.add_gridspec(2, 2, width_ratios=(1.2, 4.0), height_ratios=(2.2, 1.4))
    blank_ax = figure.add_subplot(grid[0, 0])
    intersections_ax = figure.add_subplot(grid[0, 1])
    totals_ax = figure.add_subplot(grid[1, 0])
    matrix_ax = figure.add_subplot(grid[1, 1])
    blank_ax.axis("off")
    intersections_ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        transform=intersections_ax.transAxes,
    )
    intersections_ax.set_axis_off()
    totals_ax.set_axis_off()
    matrix_ax.set_axis_off()
    return {
        "intersections": intersections_ax,
        "matrix": matrix_ax,
        "totals": totals_ax,
    }


# ===========================================================================
# Figure lifetime and degenerate-input guard
# ===========================================================================

_ZERO_ROWS = "zero_rows"
_ZERO_COLS = "zero_cols"
_NO_MISSING = "no_missing"
_ALL_MISSING = "all_missing"
_EMPTY_STATE_TEXT = {
    _ZERO_ROWS: "No rows to display",
    _ZERO_COLS: "No columns to display",
    _NO_MISSING: "No missing values",
    _ALL_MISSING: "All values are missing",
}
_DEFAULT_EMPTY_FIGSIZE = (6, 4)
_FuncT = TypeVar("_FuncT", bound=Callable[..., Any])
_RAISE_NO_ROWS_OR_COLS = frozenset({_ZERO_ROWS, _ZERO_COLS})
_RAISE_NO_COLS = frozenset({_ZERO_COLS})
_KEEP_NO_ROWS_OR_COLS = frozenset({_ZERO_ROWS, _ZERO_COLS})
_KEEP_NO_ROWS_COLS_OR_MISSING = frozenset({_ZERO_ROWS, _ZERO_COLS, _NO_MISSING})


def _degenerate_case(frame: Any, missing_values: Any) -> str | None:
    """Classify a frame as degenerate, or return ``None`` if it is not one."""
    if not isinstance(frame, pd.DataFrame):
        return None
    if frame.shape[1] == 0:
        return _ZERO_COLS
    if frame.shape[0] == 0:
        return _ZERO_ROWS
    missing = _apply_sentinels(frame, missing_values).isnull().to_numpy()
    if not missing.any():
        return _NO_MISSING
    if missing.all():
        return _ALL_MISSING
    return None


def _close_figures_since(before: set[int]) -> None:
    """Close every pyplot figure that was opened after *before* was taken."""
    for number in set(plt.get_fignums()) - before:
        plt.close(number)


def _empty_state(
    case: str,
    ax: Any,
    figsize: tuple[float, float] | None,
    result: str,
) -> Any:
    """Return an annotated empty plot of the shape the public function returns."""
    message = _EMPTY_STATE_TEXT[case]
    if result == "upset":
        return _empty_upset_axes(figsize, message)
    if ax is None:
        _, ax = plt.subplots(
            figsize=figsize or _DEFAULT_EMPTY_FIGSIZE,
            constrained_layout=True,
        )
    ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes)
    ax.set_axis_off()
    return ax.figure if result == "figure" else ax


def _needs_message(func_name: str, case: str) -> str:
    noun = "row" if case == _ZERO_ROWS else "column"
    return f"{func_name}() needs at least one {noun}"


def _guarded(
    *,
    raises: frozenset[str] = frozenset(),
    keeps: frozenset[str] = frozenset(),
    result: str = "axes",
) -> Callable[[_FuncT], _FuncT]:
    """Release figures on failure and handle degenerate inputs for a public plot.

    Parameters
    ----------
    raises : frozenset of str, optional
        Degenerate cases (zero rows or zero columns) that raise ``ValueError``.
    keeps : frozenset of str, optional
        Degenerate cases the function already annotates itself; the body runs.
    result : {"axes", "figure", "upset"}, default "axes"
        Return shape used for the generic empty state.

    Returns
    -------
    callable
        Decorator that wraps a public plotting function.

    Examples
    --------
    >>> @_guarded(raises=frozenset({_ZERO_ROWS}))
    ... def _demo(df):
    ...     return df
    >>> _demo(pd.DataFrame({"a": [1.0, float("nan")]})).shape
    (2, 1)
    """

    def decorate(func: _FuncT) -> _FuncT:
        signature = inspect.signature(func)
        frame_name = next(iter(signature.parameters))

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            bound = signature.bind_partial(*args, **kwargs)
            before = set(plt.get_fignums())
            try:
                arguments = bound.arguments
                case = _degenerate_case(
                    arguments.get(frame_name), arguments.get("missing_values")
                )
                plotly_requested = arguments.get("interactive") or (
                    arguments.get("backend") == "plotly"
                )
                if plotly_requested or case is None or case in keeps:
                    return func(*args, **kwargs)
                if case in raises:
                    raise ValueError(_needs_message(func.__name__, case))
                return _empty_state(
                    case,
                    arguments.get("ax"),
                    arguments.get("figsize"),
                    result,
                )
            except BaseException:
                _close_figures_since(before)
                raise

        return cast(_FuncT, wrapper)

    return decorate
