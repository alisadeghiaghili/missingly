"""Native Polars operations for scalable missingness exploration.

The functions in this module intentionally accept only Polars objects. They do
not silently convert a frame to pandas, because that conversion can eagerly
materialize a large or lazy data set and undermine the caller's memory plan.

Execution policy
----------------
Nothing in this module materializes data implicitly. Every adapter accepts a
:class:`polars.DataFrame` or a :class:`polars.LazyFrame` and returns the same
execution mode:

* LazyFrame in -> LazyFrame out. No adapter calls ``collect()`` on the caller's
  data; ``collect()`` is the caller's explicit materialization decision, and
  it materializes only the small summary result, never the source frame.
* DataFrame in -> DataFrame out. An eager frame is run through the lazy plan
  and collected once, so the returned object matches the execution mode the
  caller already paid for.

Capability discovery
--------------------
:func:`polars_capabilities` returns a dictionary describing every adapter
this module provides (result columns, execution modes, null policy) without
importing Polars, so callers can ask what is supported before calling
anything. :data:`POLARS_ADAPTERS` maps the same capability names to the
adapter callables.

Null policy
-----------
Every adapter counts only native Polars nulls. Sentinel values such as
``-99`` or ``"N/A"`` are not missing unless the caller maps them to nulls
first; the pandas-side preprocessing equivalent is
:func:`missingly.naniar.special_missing`.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "POLARS_ADAPTERS",
    "polars_capabilities",
    "polars_complete_cases",
    "polars_miss_case",
    "polars_missing_patterns",
    "polars_missing_summary",
    "polars_shadow_wide",
]


def _require_polars() -> Any:
    """Import Polars only when a Polars-specific API is called.

    Returns
    -------
    module
        The imported :mod:`polars` module.

    Raises
    ------
    ImportError
        If the optional ``polars`` extra is not installed.

    Examples
    --------
    >>> module = _require_polars()
    >>> module.__name__
    'polars'
    """
    try:
        import polars as pl
    except ImportError as error:
        raise ImportError(
            "polars_missing_summary requires the optional 'polars' extra. "
            "Install it with `pip install missingly[polars]`."
        ) from error
    return pl


def _import_polars(api: str) -> Any:
    """Import Polars for the named adapter with an actionable error.

    Parameters
    ----------
    api : str
        Public adapter name quoted in the ImportError message.

    Returns
    -------
    module
        The imported :mod:`polars` module.

    Raises
    ------
    ImportError
        If the optional ``polars`` extra is not installed.
    """
    try:
        import polars as pl  # noqa: PLC0415
    except ImportError as error:
        raise ImportError(  # noqa: TRY003
            f"{api} requires the optional 'polars' extra. "
            "Install it with `pip install missingly[polars]`."
        ) from error
    return pl


def _as_lazy(frame: Any, pl: Any, api: str) -> tuple[Any, bool]:
    """Validate *frame* and return ``(lazy_frame, is_lazy)``.

    Parameters
    ----------
    frame : object
        Candidate Polars frame.
    pl : module
        The imported :mod:`polars` module.
    api : str
        Public adapter name quoted in the TypeError message.

    Returns
    -------
    tuple
        The frame as a LazyFrame and whether the input was already lazy.

    Raises
    ------
    TypeError
        If *frame* is not a Polars DataFrame or LazyFrame.
    """
    if not isinstance(frame, (pl.DataFrame, pl.LazyFrame)):
        raise TypeError(  # noqa: TRY003
            f"{api} expects a polars DataFrame or LazyFrame; "
            f"got {type(frame).__name__}."
        )
    is_lazy = isinstance(frame, pl.LazyFrame)
    return (frame if is_lazy else frame.lazy()), is_lazy


def polars_missing_summary(frame: Any) -> Any:
    """Summarize nulls in an eager or lazy Polars frame without pandas copies.

    The function treats only native Polars nulls as missing. It returns one row
    per input column with the number and percentage of null and non-null values.
    When given a :class:`polars.LazyFrame`, the returned LazyFrame retains lazy
    execution; call ``collect()`` explicitly to materialize the small summary.

    Parameters
    ----------
    frame : polars.DataFrame or polars.LazyFrame
        Eager or lazy Polars data to summarize. A pandas DataFrame is rejected
        to prevent an implicit, potentially large in-memory conversion.

    Returns
    -------
    polars.DataFrame or polars.LazyFrame
        A result of the same execution mode as ``frame`` with columns
        ``variable``, ``n_missing``, ``n_complete``, and ``pct_missing``.

    Raises
    ------
    ImportError
        If Polars is not installed.
    TypeError
        If ``frame`` is not a Polars DataFrame or LazyFrame.

    Examples
    --------
    >>> import polars as pl
    >>> frame = pl.DataFrame({"score": [1.0, None, 3.0]})
    >>> polars_missing_summary(frame).to_dicts()
    [{'variable': 'score', 'n_missing': 1, 'n_complete': 2, 'pct_missing': 33.333333333333336}]
    >>> lazy_result = polars_missing_summary(frame.lazy())
    >>> isinstance(lazy_result, pl.LazyFrame)
    True
    """
    pl = _require_polars()
    if not isinstance(frame, (pl.DataFrame, pl.LazyFrame)):
        raise TypeError(
            "frame must be a polars DataFrame or LazyFrame; "
            f"got {type(frame).__name__}."
        )

    is_lazy = isinstance(frame, pl.LazyFrame)
    lazy_frame = frame if is_lazy else frame.lazy()
    columns = lazy_frame.collect_schema().names()
    if not columns:
        empty = pl.DataFrame(
            schema={
                "variable": pl.String,
                "n_missing": pl.UInt32,
                "n_complete": pl.UInt32,
                "pct_missing": pl.Float64,
            }
        )
        return empty.lazy() if is_lazy else empty

    summaries = [
        lazy_frame.select(
            pl.lit(column).alias("variable"),
            pl.col(column).null_count().alias("n_missing"),
            (pl.len() - pl.col(column).null_count()).alias("n_complete"),
            (pl.col(column).null_count() * 100.0 / pl.len()).alias("pct_missing"),
        )
        for column in columns
    ]
    result = pl.concat(summaries)
    return result if is_lazy else result.collect()


def polars_missing_patterns(frame: Any) -> Any:
    """Count distinct per-row missingness patterns in a single pass.

    The result has one row per distinct missingness pattern with columns
    ``pattern`` (the missing column names joined with ``+``, or
    ``"(complete)"`` when no column is null), ``n_rows`` and ``pct_rows``.
    Patterns are ordered by ``n_rows`` descending and then ``pattern``
    ascending, so the output is deterministic. This mirrors the combination
    counting of :func:`missingly.naniar.gg_miss_upset` without materialising
    the indicator matrix. Only native Polars nulls count as missing.

    Parameters
    ----------
    frame : polars.DataFrame or polars.LazyFrame
        Eager or lazy Polars data to summarize. A pandas DataFrame is
        rejected to prevent an implicit, potentially large in-memory
        conversion.

    Returns
    -------
    polars.DataFrame or polars.LazyFrame
        A result of the same execution mode as ``frame`` with columns
        ``pattern``, ``n_rows`` and ``pct_rows``.

    Raises
    ------
    ImportError
        If Polars is not installed.
    TypeError
        If ``frame`` is not a Polars DataFrame or LazyFrame.

    Examples
    --------
    >>> import polars as pl
    >>> frame = pl.DataFrame({"a": [1.0, 2.0, None, 4.0],
    ...                       "b": [None, 2.0, 3.0, None]})
    >>> patterns = polars_missing_patterns(frame)
    >>> patterns["pattern"].to_list()
    ['b', '(complete)', 'a']
    >>> patterns["n_rows"].to_list()
    [2, 1, 1]
    >>> patterns["pct_rows"].to_list()
    [50.0, 25.0, 25.0]
    >>> isinstance(polars_missing_patterns(frame.lazy()), pl.LazyFrame)
    True
    """
    pl = _import_polars("polars_missing_patterns")
    lazy_frame, is_lazy = _as_lazy(frame, pl, "polars_missing_patterns")
    columns = lazy_frame.collect_schema().names()
    if not columns:
        empty = pl.DataFrame(
            schema={
                "pattern": pl.String,
                "n_rows": pl.UInt32,
                "pct_rows": pl.Float64,
            }
        )
        return empty.lazy() if is_lazy else empty

    label_parts = [
        pl.when(pl.col(column)).then(pl.lit(f"{column}+")).otherwise(pl.lit(""))
        for column in columns
    ]
    label = pl.concat_str(label_parts).str.replace(r"\+$", "")
    label = pl.when(label == pl.lit("")).then(pl.lit("(complete)")).otherwise(label)
    grouped = (
        lazy_frame.select([pl.col(column).is_null() for column in columns])
        .with_columns(label.alias("pattern"))
        .group_by("pattern")
        .agg(pl.len().alias("n_rows"))
    )
    result = grouped.with_columns(
        (pl.col("n_rows").cast(pl.Float64) * 100.0 / pl.col("n_rows").sum()).alias(
            "pct_rows"
        )
    ).sort(["n_rows", "pattern"], descending=[True, False])
    return result if is_lazy else result.collect()


def polars_miss_case(frame: Any) -> Any:
    """Count missing values per row in a single pass.

    The result has one row per input row with columns ``case`` (the
    positional row index, 0-based, because Polars frames do not carry an
    index), ``n_miss`` and ``pct_miss``. This mirrors
    :func:`missingly.diagnostics.miss_case_summary`. Only native Polars
    nulls count as missing.

    Parameters
    ----------
    frame : polars.DataFrame or polars.LazyFrame
        Eager or lazy Polars data to summarize. A pandas DataFrame is
        rejected to prevent an implicit, potentially large in-memory
        conversion.

    Returns
    -------
    polars.DataFrame or polars.LazyFrame
        A result of the same execution mode as ``frame`` with columns
        ``case``, ``n_miss`` and ``pct_miss``.

    Raises
    ------
    ImportError
        If Polars is not installed.
    TypeError
        If ``frame`` is not a Polars DataFrame or LazyFrame.

    Examples
    --------
    >>> import polars as pl
    >>> frame = pl.DataFrame({"a": [1.0, None], "b": [None, 2.0]})
    >>> miss_case = polars_miss_case(frame)
    >>> miss_case["n_miss"].to_list()
    [1, 1]
    >>> miss_case["pct_miss"].to_list()
    [50.0, 50.0]
    >>> isinstance(polars_miss_case(frame.lazy()), pl.LazyFrame)
    True
    """
    pl = _import_polars("polars_miss_case")
    lazy_frame, is_lazy = _as_lazy(frame, pl, "polars_miss_case")
    columns = lazy_frame.collect_schema().names()
    if not columns:
        result = lazy_frame.select(
            pl.int_range(0, pl.len()).alias("case"),
            pl.lit(0, dtype=pl.UInt32).alias("n_miss"),
            pl.lit(0.0, dtype=pl.Float64).alias("pct_miss"),
        )
    else:
        n_columns = float(len(columns))
        miss = pl.sum_horizontal(
            [pl.col(column).is_null().cast(pl.UInt32) for column in columns]
        )
        result = lazy_frame.select(
            pl.int_range(0, pl.len()).alias("case"),
            miss.alias("n_miss"),
            (miss.cast(pl.Float64) * 100.0 / pl.lit(n_columns)).alias("pct_miss"),
        )
    return result if is_lazy else result.collect()


def polars_complete_cases(frame: Any) -> Any:
    """Count rows that have no null in any column.

    The result is one row with columns ``n_complete_cases``, ``n_rows`` and
    ``pct_complete_cases``. A frame without columns has no nulls by
    definition, so every row is a complete case. Only native Polars nulls
    count as missing; the pandas-side equivalent is
    ``(df.isna().sum(axis=1) == 0).sum()``.

    Parameters
    ----------
    frame : polars.DataFrame or polars.LazyFrame
        Eager or lazy Polars data to summarize. A pandas DataFrame is
        rejected to prevent an implicit, potentially large in-memory
        conversion.

    Returns
    -------
    polars.DataFrame or polars.LazyFrame
        A result of the same execution mode as ``frame`` with one row and
        columns ``n_complete_cases``, ``n_rows`` and ``pct_complete_cases``.

    Raises
    ------
    ImportError
        If Polars is not installed.
    TypeError
        If ``frame`` is not a Polars DataFrame or LazyFrame.

    Examples
    --------
    >>> import polars as pl
    >>> frame = pl.DataFrame({"a": [1.0, None], "b": [None, 2.0]})
    >>> polars_complete_cases(frame).to_dicts()
    [{'n_complete_cases': 0, 'n_rows': 2, 'pct_complete_cases': 0.0}]
    >>> isinstance(polars_complete_cases(frame.lazy()), pl.LazyFrame)
    True
    """
    pl = _import_polars("polars_complete_cases")
    lazy_frame, is_lazy = _as_lazy(frame, pl, "polars_complete_cases")
    columns = lazy_frame.collect_schema().names()
    if not columns:
        n_complete = pl.len().cast(pl.UInt64)
    else:
        miss = pl.sum_horizontal(
            [pl.col(column).is_null().cast(pl.UInt32) for column in columns]
        )
        n_complete = (miss == 0).cast(pl.UInt64).sum()
    result = lazy_frame.select(
        n_complete.alias("n_complete_cases"),
        pl.len().cast(pl.UInt64).alias("n_rows"),
        pl.when(pl.len() > 0)
        .then(n_complete.cast(pl.Float64) * 100.0 / pl.len().cast(pl.Float64))
        .otherwise(pl.lit(0.0, dtype=pl.Float64))
        .alias("pct_complete_cases"),
    )
    return result if is_lazy else result.collect()


def polars_shadow_wide(frame: Any) -> Any:
    """Return the boolean missingness indicator matrix of a frame.

    The result has one Boolean column per input column; ``True`` marks a
    native Polars null. This mirrors :func:`missingly.naniar.shadow_wide`
    (and the indicator half of
    :func:`missingly.diagnostics.bind_shadow`) without converting to pandas.
    Only native Polars nulls count as missing.

    Parameters
    ----------
    frame : polars.DataFrame or polars.LazyFrame
        Eager or lazy Polars data. A pandas DataFrame is rejected to
        prevent an implicit, potentially large in-memory conversion.

    Returns
    -------
    polars.DataFrame or polars.LazyFrame
        A result of the same execution mode as ``frame`` with one Boolean
        column per input column.

    Raises
    ------
    ImportError
        If Polars is not installed.
    TypeError
        If ``frame`` is not a Polars DataFrame or LazyFrame.

    Examples
    --------
    >>> import polars as pl
    >>> frame = pl.DataFrame({"a": [1.0, None], "b": [None, 2.0]})
    >>> polars_shadow_wide(frame).to_dicts()
    [{'a': False, 'b': True}, {'a': True, 'b': False}]
    >>> isinstance(polars_shadow_wide(frame.lazy()), pl.LazyFrame)
    True
    """
    pl = _import_polars("polars_shadow_wide")
    lazy_frame, is_lazy = _as_lazy(frame, pl, "polars_shadow_wide")
    columns = lazy_frame.collect_schema().names()
    result = lazy_frame.select([pl.col(column).is_null() for column in columns])
    return result if is_lazy else result.collect()


# --------------------------------------------------------------------------
# Capability registry
# --------------------------------------------------------------------------

# Maps capability name -> adapter callable. The registry is static: reading
# it never imports Polars.
POLARS_ADAPTERS: dict[str, Any] = {
    "missing_summary": polars_missing_summary,
    "missing_patterns": polars_missing_patterns,
    "miss_case": polars_miss_case,
    "complete_cases": polars_complete_cases,
    "shadow_wide": polars_shadow_wide,
}

POLARS_CAPABILITY_INFO: dict[str, dict[str, Any]] = {
    "missing_summary": {
        "summary": "Per-column null counts and percentages.",
        "result_columns": ["variable", "n_missing", "n_complete", "pct_missing"],
    },
    "missing_patterns": {
        "summary": "One row per distinct per-row missingness pattern.",
        "result_columns": ["pattern", "n_rows", "pct_rows"],
    },
    "miss_case": {
        "summary": "Per-row missing counts and percentages.",
        "result_columns": ["case", "n_miss", "pct_miss"],
    },
    "complete_cases": {
        "summary": "Rows without any null, as a one-row summary.",
        "result_columns": ["n_complete_cases", "n_rows", "pct_complete_cases"],
    },
    "shadow_wide": {
        # The indicator matrix is row-preserving; its width is the input's.
        "summary": "Boolean missingness indicator matrix.",
        "result_columns": None,
    },
}


def polars_capabilities() -> dict[str, dict[str, Any]]:
    """Describe every Polars adapter this module provides.

    The registry is static and does not import Polars, so the supported
    surface can be discovered even when the optional extra is absent.

    Returns
    -------
    dict
        Maps capability name to metadata with the keys ``function``,
        ``summary``, ``result_columns`` (``None`` when the result width
        depends on the input), ``modes`` and ``null_policy``.

    Examples
    --------
    >>> caps = polars_capabilities()
    >>> len(caps)
    5
    >>> caps["missing_summary"]["result_columns"]
    ['variable', 'n_missing', 'n_complete', 'pct_missing']
    >>> caps["miss_case"]["modes"]
    ('eager', 'lazy')
    """
    return {
        name: {
            **POLARS_CAPABILITY_INFO[name],
            "function": POLARS_ADAPTERS[name].__name__,
            "modes": ("eager", "lazy"),
            "null_policy": "native polars nulls only",
        }
        for name in POLARS_ADAPTERS
    }
