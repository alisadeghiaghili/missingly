"""MNAR sensitivity workflows for multiple-imputation analyses.

 MAR-based multiple imputation answers "what if the data were missing at
 random?".  These workflows probe the opposite assumption: how does the
 conclusion change if the missing values are systematically different from the
 observed ones (missing not at random, MNAR)?  Three documented workflows are
 provided:

 1. **Delta adjustment** (:func:`delta_adjust_frame`,
    :func:`run_delta_sensitivity`).  Shift the observed values of selected
    columns (optionally restricted to selected rows) additively or
    multiplicatively by ``delta``, re-run a user-supplied impute-and-analyse
    callable, and collect the estimate path ``delta -> estimate``.

 2. **Tipping-point search** (:func:`tipping_point`).  Bisection over ``delta``
    for the value at which a user-supplied boolean conclusion (for example
    ``p < 0.05`` or a sign) flips.  Returns the tipping point plus bracket and
    iteration diagnostics.

 3. **Pattern-mixture sensitivity** (:func:`compute_missingness_patterns`,
    :func:`apply_pattern_offsets`, :func:`pattern_mixture_sensitivity`).  Apply
    per-missingness-pattern offsets to the observed data and re-analyse, a
    deliberately simple and testable stand-in for full pattern-mixture
    modelling (which is out of scope).

Design contract
---------------
Every sensitivity function takes a **user-supplied callable** for the
impute-and-analyse step; nothing here depends on a particular imputation
engine.  The callable receives a (possibly adjusted) ``pandas.DataFrame`` and
returns the analysis result.  The functions themselves are deterministic: any
randomness must live inside the user's callable (for example a seeded
:func:`missingly.impute.impute_mice` call), so a fixed seed reproduces the
whole sensitivity path.

No parity or superiority claim is made against any reference tool; the
workflows are verified against analytically computable tipping points and
round-trip properties in the test suite.

References
----------
* Carpenter, J. and Kenward, M. (2007). *Multiple Imputation and its
  Use*. Wiley.  (Sensitivity and pattern-mixture discussion.)
* van Buuren, S. (2018). *Flexible Imputation of Missing Data* (2nd ed.).
  CRC/Chapman & Hall.  (MNAR and ``midastouch``-style adjustments; see
  https://stefvanbuuren.name/fimd/.)
* Little, R. J. A. and Rubin, D. B. (2019). *Statistical Analysis with
  Missing Data* (3rd ed.). Wiley.  (MNAR and sensitivity-analysis framing.)
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "DeltaSensitivityResult",
    "TippingPointResult",
    "apply_pattern_offsets",
    "compute_missingness_patterns",
    "delta_adjust_frame",
    "pattern_mixture_sensitivity",
    "run_delta_sensitivity",
    "tipping_point",
]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Default bisection tolerance for the tipping-point search.
_DEFAULT_TOLERANCE = 1e-6

#: Default maximum number of bisection iterations.
_DEFAULT_MAX_ITER = 60


# ---------------------------------------------------------------------------
# Result objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeltaSensitivityResult:
    """Estimate path produced by a delta-adjustment sweep.

    Parameters
    ----------
    deltas : numpy.ndarray of shape (k,)
        The ``delta`` values tried, in the order supplied.
    estimates : numpy.ndarray of shape (k,)
        The analysis estimate obtained at each ``delta``.

    Examples
    --------
    >>> import pandas as pd
    >>> frame = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0]})
    >>> result = run_delta_sensitivity(
    ...     frame, lambda d: float(d["y"].mean()), column="y",
    ...     deltas=[0.0, 1.0],
    ... )
    >>> result.estimates
    array([2.5, 3.5])
    """

    deltas: np.ndarray
    estimates: np.ndarray


@dataclass(frozen=True)
class TippingPointResult:
    """Result of a tipping-point bisection search.

    Parameters
    ----------
    tipping_delta : float or None
        The ``delta`` at which the conclusion flips.  ``None`` when the
        conclusion did not flip anywhere inside the supplied bracket.
    bracket_lo : float
        Lower end of the searched bracket.
    bracket_hi : float
        Upper end of the searched bracket.
    iterations : int
        Number of bisection iterations performed.
    converged : bool
        ``True`` when the bracket narrowed below the tolerance (i.e. a tipping
        point was located), ``False`` when no flip was found.
    conclusion_at_lo : bool
        Value of the conclusion at ``bracket_lo``.
    conclusion_at_hi : bool
        Value of the conclusion at ``bracket_hi``.

    Examples
    --------
    >>> import pandas as pd
    >>> frame = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0]})
    >>> result = tipping_point(
    ...     frame, lambda d: float(d["y"].mean()), lambda est: est > 3.0,
    ...     column="y", delta_lo=-2.0, delta_hi=2.0,
    ... )
    >>> abs(result.tipping_delta - 0.5) < 1e-6
    True
    """

    tipping_delta: float | None
    bracket_lo: float
    bracket_hi: float
    iterations: int
    converged: bool
    conclusion_at_lo: bool
    conclusion_at_hi: bool


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _require_dataframe(frame: pd.DataFrame, name: str) -> None:
    """Raise unless ``frame`` is a pandas DataFrame.

    Parameters
    ----------
    frame : pandas.DataFrame
        Object to validate.
    name : str
        Argument name used in the error message.

    Raises
    ------
    TypeError
        If ``frame`` is not a DataFrame.
    """
    if not isinstance(frame, pd.DataFrame):
        msg = f"{name} must be a pandas DataFrame."
        raise TypeError(msg)


def _require_numeric_column(frame: pd.DataFrame, column: str) -> None:
    """Raise unless ``column`` exists in ``frame`` and is numeric.

    Parameters
    ----------
    frame : pandas.DataFrame
        Frame that must contain the column.
    column : str
        Column name to validate.

    Raises
    ------
    ValueError
        If the column is absent.
    TypeError
        If the column is not numeric.
    """
    if column not in frame.columns:
        msg = f"column {column!r} is not present in the frame."
        raise ValueError(msg)
    if not pd.api.types.is_numeric_dtype(frame[column]):
        msg = f"column {column!r} must be numeric for delta adjustment."
        raise TypeError(msg)


def _row_mask(frame: pd.DataFrame, rows: Any) -> np.ndarray:
    """Return a positional boolean mask selecting rows for adjustment.

    Parameters
    ----------
    frame : pandas.DataFrame
        Frame whose length the mask must match.
    rows : array-like of bool or None
        Positional boolean mask.  ``None`` selects every row.

    Returns
    -------
    numpy.ndarray
        Boolean mask of length ``len(frame)``.

    Raises
    ------
    ValueError
        If ``rows`` has the wrong length.
    """
    if rows is None:
        return np.ones(len(frame), dtype=bool)
    rows_arr = np.asarray(rows, dtype=bool)
    if rows_arr.shape[0] != len(frame):
        msg = "rows mask must have the same length as the frame."
        raise ValueError(msg)
    return rows_arr


def _evaluate_at_delta(
    frame: pd.DataFrame,
    analyze: Callable[[pd.DataFrame], Any],
    column: str,
    delta: float,
    rows: Any,
    multiplicative: bool,
) -> float:
    """Adjust ``frame`` by ``delta`` and return the analysis estimate.

    Parameters
    ----------
    frame : pandas.DataFrame
        Original (incomplete) frame.
    analyze : callable
        User impute-and-analyse callable applied to the adjusted frame.
    column : str
        Column whose observed values are shifted.
    delta : float
        Additive shift or multiplicative factor.
    rows : array-like of bool or None
        Optional positional row mask.
    multiplicative : bool
        Multiply instead of add when ``True``.

    Returns
    -------
    float
        The estimate returned by ``analyze`` coerced to ``float``.
    """
    adjusted = delta_adjust_frame(
        frame, column, delta, rows=rows, multiplicative=multiplicative
    )
    return float(analyze(adjusted))


# ---------------------------------------------------------------------------
# Delta adjustment
# ---------------------------------------------------------------------------


def delta_adjust_frame(
    frame: pd.DataFrame,
    column: str,
    delta: float,
    *,
    rows: Any = None,
    multiplicative: bool = False,
) -> pd.DataFrame:
    """Return a copy of ``frame`` with observed values shifted by ``delta``.

    Only the **observed** (non-missing) cells of ``column`` are shifted;
    missing cells stay missing.  This simulates the MNAR assumption that the
    values which are missing sit ``delta`` away from what the observed data
    suggest.  With ``multiplicative=False`` the shift is additive
    (``x + delta``); with ``multiplicative=True`` it is multiplicative
    (``x * delta``).

    Parameters
    ----------
    frame : pandas.DataFrame
        Input frame.  It is never modified; a copy is returned.
    column : str
        Name of the numeric column to adjust.
    delta : float
        Additive shift or multiplicative factor.
    rows : array-like of bool, optional
        Positional boolean mask restricting the adjustment to selected rows.
        ``None`` (default) adjusts every row.
    multiplicative : bool, default False
        Multiply observed values by ``delta`` instead of adding it.

    Returns
    -------
    pandas.DataFrame
        A copy of ``frame`` with the observed cells of ``column`` adjusted.

    Raises
    ------
    TypeError
        If ``frame`` is not a DataFrame or ``column`` is not numeric.
    ValueError
        If ``column`` is absent or ``rows`` has the wrong length.

    Examples
    --------
    >>> import pandas as pd
    >>> frame = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0]})
    >>> delta_adjust_frame(frame, "y", 1.0)["y"].tolist()
    [2.0, 3.0, 4.0, 5.0]
    >>> delta_adjust_frame(frame, "y", 2.0, multiplicative=True)["y"].tolist()
    [2.0, 4.0, 6.0, 8.0]
    """
    _require_dataframe(frame, "frame")
    _require_numeric_column(frame, column)
    mask = _row_mask(frame, rows)
    observed = frame[column].notna().to_numpy() & mask
    adjusted = frame.copy()
    # .copy() guarantees a writable array: newer pandas/numpy may hand back a
    # read-only view from to_numpy(), and the shift below writes in place.
    values = adjusted[column].to_numpy(dtype=float).copy()
    factor = float(delta)
    if multiplicative:
        values[observed] = values[observed] * factor
    else:
        values[observed] = values[observed] + factor
    adjusted[column] = values
    return adjusted


def run_delta_sensitivity(
    frame: pd.DataFrame,
    analyze: Callable[[pd.DataFrame], float],
    *,
    column: str,
    deltas: Any,
    rows: Any = None,
    multiplicative: bool = False,
) -> DeltaSensitivityResult:
    """Sweep ``delta`` and collect the estimate path ``delta -> estimate``.

    For each value in ``deltas`` the observed cells of ``column`` are adjusted
    (see :func:`delta_adjust_frame`) and ``analyze`` is re-run on the adjusted
    frame.  ``analyze`` is the user's impute-and-analyse callable; it may
    internally run a seeded imputation and pool the result.

    Parameters
    ----------
    frame : pandas.DataFrame
        Original (incomplete) frame.
    analyze : callable
        User callable ``analyze(df) -> float`` applied to each adjusted frame.
    column : str
        Column whose observed values are shifted.
    deltas : array-like of float
        The ``delta`` grid to try.
    rows : array-like of bool, optional
        Optional positional row mask passed to :func:`delta_adjust_frame`.
    multiplicative : bool, default False
        Multiply instead of add when ``True``.

    Returns
    -------
    DeltaSensitivityResult
        Object carrying the ``deltas`` grid and the corresponding ``estimates``.

    Raises
    ------
    TypeError
        If ``frame`` is not a DataFrame or ``column`` is not numeric.
    ValueError
        If ``column`` is absent, ``deltas`` is empty, or ``rows`` is invalid.

    Examples
    --------
    >>> import pandas as pd
    >>> frame = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0]})
    >>> result = run_delta_sensitivity(
    ...     frame, lambda d: float(d["y"].mean()), column="y",
    ...     deltas=[0.0, 1.0, 2.0],
    ... )
    >>> result.estimates
    array([2.5, 3.5, 4.5])
    """
    _require_dataframe(frame, "frame")
    _require_numeric_column(frame, column)
    deltas_arr = np.asarray(deltas, dtype=float)
    if deltas_arr.ndim != 1 or deltas_arr.size == 0:
        msg = "deltas must be a non-empty 1-D array of floats."
        raise ValueError(msg)
    estimates = np.empty(deltas_arr.shape[0], dtype=float)
    for i in range(deltas_arr.shape[0]):
        estimates[i] = _evaluate_at_delta(
            frame, analyze, column, float(deltas_arr[i]), rows, multiplicative
        )
    return DeltaSensitivityResult(deltas=deltas_arr, estimates=estimates)


# ---------------------------------------------------------------------------
# Tipping-point search
# ---------------------------------------------------------------------------


def tipping_point(
    frame: pd.DataFrame,
    analyze: Callable[[pd.DataFrame], float],
    conclusion: Callable[[float], bool],
    *,
    column: str,
    delta_lo: float,
    delta_hi: float,
    tolerance: float = _DEFAULT_TOLERANCE,
    max_iter: int = _DEFAULT_MAX_ITER,
    rows: Any = None,
    multiplicative: bool = False,
) -> TippingPointResult:
    """Find the ``delta`` at which a boolean conclusion flips (bisection).

    The conclusion is evaluated at the bracket ends ``delta_lo`` and
    ``delta_hi``.  If it already agrees at both ends there is no tipping point
    inside the bracket and ``tipping_delta`` is ``None``.  Otherwise the bracket
    is narrowed by bisection until its width is below ``tolerance``; the result
    is the boundary between the two conclusion regions.  The search assumes the
    conclusion is monotone in ``delta`` over the bracket (a single flip), which
    is the usual tipping-point situation.

    Parameters
    ----------
    frame : pandas.DataFrame
        Original (incomplete) frame.
    analyze : callable
        User callable ``analyze(df) -> float`` applied to each adjusted frame.
    conclusion : callable
        Predicate ``conclusion(estimate) -> bool``; ``True`` means the
        conclusion of interest holds (for example ``p < 0.05``).
    column : str
        Column whose observed values are shifted.
    delta_lo : float
        Lower end of the searched bracket.
    delta_hi : float
        Upper end of the searched bracket.
    tolerance : float, default 1e-6
        Bisection stops once the bracket width is below this.
    max_iter : int, default 60
        Maximum number of bisection iterations.
    rows : array-like of bool, optional
        Optional positional row mask passed to :func:`delta_adjust_frame`.
    multiplicative : bool, default False
        Multiply instead of add when ``True``.

    Returns
    -------
    TippingPointResult
        Object carrying the tipping delta (or ``None``), the bracket, the
        iteration count, convergence flag and the conclusion at each end.

    Raises
    ------
    TypeError
        If ``frame`` is not a DataFrame or ``column`` is not numeric.
    ValueError
        If ``column`` is absent, ``delta_lo >= delta_hi``, or ``rows`` is
        invalid.

    Examples
    --------
    >>> import pandas as pd
    >>> frame = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0]})
    >>> result = tipping_point(
    ...     frame, lambda d: float(d["y"].mean()), lambda est: est > 3.0,
    ...     column="y", delta_lo=-2.0, delta_hi=2.0,
    ... )
    >>> abs(result.tipping_delta - 0.5) < 1e-6
    True
    >>> result.converged
    True
    """
    _require_dataframe(frame, "frame")
    _require_numeric_column(frame, column)
    lo = float(delta_lo)
    hi = float(delta_hi)
    if lo >= hi:
        msg = "delta_lo must be strictly less than delta_hi."
        raise ValueError(msg)
    if tolerance <= 0.0:
        msg = "tolerance must be positive."
        raise ValueError(msg)

    estimate_lo = _evaluate_at_delta(frame, analyze, column, lo, rows, multiplicative)
    estimate_hi = _evaluate_at_delta(frame, analyze, column, hi, rows, multiplicative)
    conclusion_lo = bool(conclusion(estimate_lo))
    conclusion_hi = bool(conclusion(estimate_hi))

    if conclusion_lo == conclusion_hi:
        return TippingPointResult(
            tipping_delta=None,
            bracket_lo=lo,
            bracket_hi=hi,
            iterations=0,
            converged=False,
            conclusion_at_lo=conclusion_lo,
            conclusion_at_hi=conclusion_hi,
        )

    # Bisect: keep `a` on the side whose conclusion matches `conclusion_lo`.
    a = lo
    b = hi
    iterations = 0
    while (b - a) > tolerance and iterations < max_iter:
        mid = (a + b) / 2.0
        estimate_mid = _evaluate_at_delta(
            frame, analyze, column, mid, rows, multiplicative
        )
        if bool(conclusion(estimate_mid)) == conclusion_lo:
            a = mid
        else:
            b = mid
        iterations += 1

    return TippingPointResult(
        tipping_delta=(a + b) / 2.0,
        bracket_lo=lo,
        bracket_hi=hi,
        iterations=iterations,
        converged=True,
        conclusion_at_lo=conclusion_lo,
        conclusion_at_hi=conclusion_hi,
    )


# ---------------------------------------------------------------------------
# Pattern-mixture sensitivity
# ---------------------------------------------------------------------------


def compute_missingness_patterns(frame: pd.DataFrame) -> np.ndarray:
    """Return the missingness pattern label of each row.

    A row's pattern is the sorted tuple of column names that are missing in
    that row.  Rows with no missing values get the empty tuple ``()``.

    Parameters
    ----------
    frame : pandas.DataFrame
        Input frame (may contain missing values).

    Returns
    -------
    numpy.ndarray of shape (n_rows,)
        Object array of ``tuple[str, ...]`` pattern labels, one per row.

    Raises
    ------
    TypeError
        If ``frame`` is not a DataFrame.

    Examples
    --------
    >>> import pandas as pd
    >>> frame = pd.DataFrame({"x": [1.0, None], "y": [None, 2.0]})
    >>> list(compute_missingness_patterns(frame))
    [('y',), ('x',)]
    """
    _require_dataframe(frame, "frame")
    missing = frame.isna().to_numpy()
    columns = list(frame.columns)
    patterns = np.empty(len(frame), dtype=object)
    for i, row in enumerate(missing):
        patterns[i] = tuple(
            sorted(column for column, is_missing in zip(columns, row) if is_missing)
        )
    return patterns


def apply_pattern_offsets(
    frame: pd.DataFrame,
    column: str,
    pattern_offsets: Mapping[tuple[str, ...], float],
) -> pd.DataFrame:
    """Add a per-missingness-pattern offset to the observed values of ``column``.

    Each row's missingness pattern (see :func:`compute_missingness_patterns`)
    selects an offset from ``pattern_offsets``; rows whose pattern is absent
    from the mapping receive no shift.  Only observed cells are shifted.  This
    is a deliberately simple pattern-mixture adjustment: it lets the user
    encode "rows of pattern P have values ``offset`` away from the MAR
    assumption" without fitting a full pattern-mixture model.

    Parameters
    ----------
    frame : pandas.DataFrame
        Input frame.  It is never modified; a copy is returned.
    column : str
        Name of the numeric column to offset.
    pattern_offsets : mapping of tuple of str to float
        Per-pattern additive offsets keyed by the row's missingness pattern.

    Returns
    -------
    pandas.DataFrame
        A copy of ``frame`` with per-pattern offsets applied to ``column``.

    Raises
    ------
    TypeError
        If ``frame`` is not a DataFrame or ``column`` is not numeric.
    ValueError
        If ``column`` is absent.

    Examples
    --------
    >>> import pandas as pd
    >>> frame = pd.DataFrame({"x": [1.0, 2.0], "y": [None, 4.0]})
    >>> offsets = {("y",): 10.0}
    >>> apply_pattern_offsets(frame, "x", offsets)["x"].tolist()
    [11.0, 2.0]
    """
    _require_dataframe(frame, "frame")
    _require_numeric_column(frame, column)
    patterns = compute_missingness_patterns(frame)
    adjusted = frame.copy()
    values = adjusted[column].to_numpy(dtype=float).copy()
    for i in range(len(patterns)):
        offset = float(pattern_offsets.get(patterns[i], 0.0))
        if offset != 0.0 and not pd.isna(values[i]):
            values[i] += offset
    adjusted[column] = values
    return adjusted


def pattern_mixture_sensitivity(
    frame: pd.DataFrame,
    analyze: Callable[[pd.DataFrame], Any],
    *,
    column: str,
    pattern_offsets: Mapping[tuple[str, ...], float],
) -> Any:
    """Apply per-pattern offsets and re-run the user analysis.

    Convenience wrapper that applies :func:`apply_pattern_offsets` and passes
    the adjusted frame to the user's ``analyze`` callable.  It returns whatever
    ``analyze`` returns, so it can drive a single pattern-mixture fit or be
    combined with an imputation step inside ``analyze``.

    Parameters
    ----------
    frame : pandas.DataFrame
        Original (incomplete) frame.
    analyze : callable
        User callable ``analyze(df) -> Any`` applied to the adjusted frame.
    column : str
        Column whose observed values receive the per-pattern offsets.
    pattern_offsets : mapping of tuple of str to float
        Per-pattern additive offsets keyed by the row's missingness pattern.

    Returns
    -------
    Any
        The value returned by ``analyze`` on the offset-adjusted frame.

    Raises
    ------
    TypeError
        If ``frame`` is not a DataFrame or ``column`` is not numeric.
    ValueError
        If ``column`` is absent.

    Examples
    --------
    >>> import pandas as pd
    >>> frame = pd.DataFrame({"x": [1.0, 2.0], "y": [None, 4.0]})
    >>> offsets = {("y",): 10.0}
    >>> pattern_mixture_sensitivity(
    ...     frame, lambda d: float(d["x"].mean()), column="x",
    ...     pattern_offsets=offsets,
    ... )
    6.5
    """
    adjusted = apply_pattern_offsets(frame, column, pattern_offsets)
    return analyze(adjusted)
