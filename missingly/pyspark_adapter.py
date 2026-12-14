"""Native PySpark summary adapters for distributed missingness exploration.

The functions in this module intentionally accept only PySpark
:class:`pyspark.sql.DataFrame` objects. They do not silently convert a frame
from pandas or another backend, because that conversion can eagerly
materialize a large data set and undermine the caller's memory plan. This is
the T2 (distributed) tier defined by the W-47 scale ADR: one-pass summary and
diagnostic adapters only â€” no imputation engines, no visualisation, no
write-back.

Execution policy
----------------
Spark DataFrames are lazy. Every adapter accepts a
:class:`pyspark.sql.DataFrame` and returns a :class:`pyspark.sql.DataFrame`;
nothing calls ``collect()`` on the caller's data. ``collect()`` is the
caller's explicit materialization decision, and it materializes only the
small summary result, never the source frame.

Session lifecycle
-----------------
:func:`get_pyspark_session` lazily creates and caches a process-wide local
``SparkSession`` (``local[*]``) for callers that need one to build test or
benchmark frames; the adapters themselves work with whatever session the
caller's frame already carries. :func:`stop_pyspark_session` stops the cached
session and clears the cache, so the next :func:`get_pyspark_session` starts a
fresh one. The cache is process-wide and best-effort thread-safe (a lock
guards creation and shutdown).

Null policy
-----------
Every adapter counts only native Spark nulls. Sentinel values such as
``-99`` or ``"N/A"`` are not missing unless the caller maps them to nulls
first; the pandas-side preprocessing equivalent is
:func:`missingly.naniar.special_missing`.
"""

from __future__ import annotations

import operator
from functools import reduce
import threading
from typing import Any

__all__ = [
    "PYSPARK_ADAPTERS",
    "get_pyspark_session",
    "pyspark_capabilities",
    "pyspark_complete_cases",
    "pyspark_miss_case",
    "pyspark_missing_patterns",
    "pyspark_missing_summary",
    "stop_pyspark_session",
]


class _SessionCache:
    """Process-wide SparkSession cache with a creation/shutdown lock.

    Attributes
    ----------
    session : object or None
        The cached SparkSession, or ``None`` when no session exists.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._session: Any = None

    def get(self) -> Any:
        """Return the cached session, creating it on first use."""
        if self._session is None:
            with self._lock:
                if self._session is None:
                    self._session = _create_local_session()
        return self._session

    def stop(self) -> bool:
        """Stop and clear the cached session.

        Returns
        -------
        bool
            ``True`` when a session was stopped, ``False`` when the cache was
            already empty.
        """
        with self._lock:
            if self._session is None:
                return False
            self._session.stop()
            self._session = None
            return True


_SESSION_CACHE = _SessionCache()


def _create_local_session() -> Any:
    """Build a local-mode SparkSession for the cache.

    Returns
    -------
    pyspark.sql.SparkSession
        A session with ``master("local[*]")`` and app name ``missingly``.
    """
    from pyspark.sql import SparkSession  # noqa: PLC0415

    return SparkSession.builder.master("local[*]").appName("missingly").getOrCreate()


def _require_pyspark() -> Any:
    """Import PySpark only when a PySpark-specific API is called.

    Returns
    -------
    module
        The imported :mod:`pyspark` module.

    Raises
    ------
    ImportError
        If the optional ``pyspark`` extra is not installed.

    Examples
    --------
    >>> module = _require_pyspark()
    >>> module.__name__
    'pyspark'
    """
    try:
        import pyspark  # noqa: PLC0415
    except ImportError as error:
        raise ImportError(  # noqa: TRY003
            "pyspark_missing_summary requires the optional 'pyspark' extra. "
            "Install it with `pip install missingly[pyspark]`."
        ) from error
    return pyspark


def _import_pyspark(api: str) -> Any:
    """Import PySpark for the named adapter with an actionable error.

    Parameters
    ----------
    api : str
        Public adapter name quoted in the ImportError message.

    Returns
    -------
    module
        The imported :mod:`pyspark` module.

    Raises
    ------
    ImportError
        If the optional ``pyspark`` extra is not installed.
    """
    try:
        import pyspark  # noqa: PLC0415
    except ImportError as error:
        raise ImportError(  # noqa: TRY003
            f"{api} requires the optional 'pyspark' extra. "
            "Install it with `pip install missingly[pyspark]`."
        ) from error
    return pyspark


def _as_spark(frame: Any, api: str) -> Any:
    """Validate that *frame* is a native PySpark DataFrame.

    Parameters
    ----------
    frame : object
        Candidate PySpark frame.
    api : str
        Public adapter name quoted in the TypeError message.

    Returns
    -------
    pyspark.sql.DataFrame
        The validated frame, unchanged.

    Raises
    ------
    TypeError
        If *frame* is not a :class:`pyspark.sql.DataFrame`.
    """
    from pyspark.sql import DataFrame  # noqa: PLC0415

    if not isinstance(frame, DataFrame):
        raise TypeError(  # noqa: TRY003
            f"{api} expects a pyspark.sql.DataFrame; got {type(frame).__name__}."
        )
    return frame


def _empty_result(frame: Any, fields: list[tuple[str, str]]) -> Any:
    """Build an empty Spark DataFrame with an explicit schema.

    Parameters
    ----------
    frame : pyspark.sql.DataFrame
        Any frame from the caller; only its ``sparkSession`` is used.
    fields : list of tuple of (str, str)
        ``(column name, Spark SQL type name)`` pairs for the empty result.

    Returns
    -------
    pyspark.sql.DataFrame
        A zero-row DataFrame with exactly the given columns.
    """
    from pyspark.sql import types as _spark_types  # noqa: PLC0415
    from pyspark.sql.types import StructField, StructType  # noqa: PLC0415

    # pyspark's StructField requires an actual DataType instance, while the
    # adapters describe their result columns with simple type names.
    _type_classes = {
        "string": _spark_types.StringType,
        "long": _spark_types.LongType,
        "double": _spark_types.DoubleType,
    }
    schema = StructType(
        [StructField(name, _type_classes[kind]()) for name, kind in fields]
    )
    return frame.sparkSession.createDataFrame([], schema)


def get_pyspark_session() -> Any:
    """Return the cached local SparkSession, creating it on first call.

    The session is created lazily with ``master("local[*]")``, so no cluster
    configuration is required. Adapters do not need this session â€” they work
    with the session the caller's frame already carries â€” but callers building
    frames for the adapters (tests, benchmarks, scripts) need one. Call
    :func:`stop_pyspark_session` to shut it down; the next call here starts a
    fresh session.

    Returns
    -------
    pyspark.sql.SparkSession
        The cached process-wide SparkSession.

    Examples
    --------
    >>> get_pyspark_session().sparkContext.master
    'local[*]'
    """
    return _SESSION_CACHE.get()


def stop_pyspark_session() -> None:
    """Stop the cached SparkSession, if any, and clear the cache.

    This is the documented shutdown contract: tests and long-running scripts
    should call it in teardown so no JVM outlives the process work. A later
    :func:`get_pyspark_session` creates a fresh session.

    Examples
    --------
    >>> stop_pyspark_session()
    """
    _SESSION_CACHE.stop()


def pyspark_missing_summary(frame: Any) -> Any:
    """Summarize nulls in a Spark DataFrame without pandas copies.

    The function treats only native Spark nulls as missing. It returns one row
    per input column with the number and percentage of null and non-null
    values, mirroring :func:`missingly.polars_adapter.polars_missing_summary`
    on the same data. The result is a lazy Spark DataFrame; call
    ``collect()`` explicitly to materialize the small summary. Rows follow
    the input column order.

    Parameters
    ----------
    frame : pyspark.sql.DataFrame
        Spark data to summarize. A pandas DataFrame (or any foreign frame) is
        rejected to prevent an implicit, potentially large in-memory
        conversion.

    Returns
    -------
    pyspark.sql.DataFrame
        A lazy result with columns ``variable``, ``n_missing``,
        ``n_complete``, and ``pct_missing``.

    Raises
    ------
    ImportError
        If PySpark is not installed.
    TypeError
        If ``frame`` is not a :class:`pyspark.sql.DataFrame`.

    Examples
    --------
    >>> session = get_pyspark_session()
    >>> frame = session.createDataFrame([(1.0, "x"), (None, "y")], ["a", "b"])
    >>> rows = pyspark_missing_summary(frame).collect()
    >>> [(row.variable, row.n_missing, row.n_complete) for row in rows]
    [('a', 1, 1), ('b', 0, 2)]
    >>> [row.pct_missing for row in rows]
    [50.0, 0.0]
    """
    _require_pyspark()
    from pyspark.sql import functions as F  # noqa: N812, PLC0415

    _as_spark(frame, "pyspark_missing_summary")
    columns = frame.columns
    if not columns:
        return _empty_result(
            frame,
            [
                ("variable", "string"),
                ("n_missing", "long"),
                ("n_complete", "long"),
                ("pct_missing", "double"),
            ],
        )

    # One aggregate pass: total row count plus a null sum per column. The
    # positional aliases avoid ambiguity when the frame has duplicate column
    # names; F.sum over zero rows is null, so coalesce to 0.
    totals = [
        F.sum(F.when(F.col(name).isNull(), 1).otherwise(0)).alias(f"__miss_{index}")
        for index, name in enumerate(columns)
    ]
    aggregated = frame.agg(F.count(F.lit(1)).alias("__n_rows"), *totals)
    items = F.array(
        *[
            F.struct(
                F.lit(name).alias("variable"),
                F.coalesce(F.col(f"__miss_{index}"), F.lit(0))
                .cast("long")
                .alias("n_missing"),
                F.col("__n_rows").cast("long").alias("n_rows"),
            )
            for index, name in enumerate(columns)
        ]
    )
    return aggregated.select(F.explode(items).alias("item")).select(
        F.col("item.variable").cast("string").alias("variable"),
        F.col("item.n_missing").alias("n_missing"),
        (F.col("item.n_rows") - F.col("item.n_missing"))
        .cast("long")
        .alias("n_complete"),
        F.when(
            F.col("item.n_rows") > 0,
            F.col("item.n_missing").cast("double")
            * F.lit(100.0)
            / F.col("item.n_rows").cast("double"),
        )
        .otherwise(F.lit(0.0))
        .alias("pct_missing"),
    )


def pyspark_miss_case(frame: Any) -> Any:
    """Count missing values per row in a single pass.

    The result has one row per input row with columns ``case`` (the
    positional row index, 0-based, mirroring
    :func:`missingly.polars_adapter.polars_miss_case`), ``n_miss`` and
    ``pct_miss``. The positional index requires a global row ordering
    (``row_number()`` over a constant key), which Spark must funnel through
    one partition; the null counting itself is a single pass. Only native
    Spark nulls count as missing.

    Parameters
    ----------
    frame : pyspark.sql.DataFrame
        Spark data to summarize. A pandas DataFrame (or any foreign frame) is
        rejected to prevent an implicit, potentially large in-memory
        conversion.

    Returns
    -------
    pyspark.sql.DataFrame
        A lazy result with columns ``case``, ``n_miss`` and ``pct_miss``.

    Raises
    ------
    ImportError
        If PySpark is not installed.
    TypeError
        If ``frame`` is not a :class:`pyspark.sql.DataFrame`.

    Examples
    --------
    >>> session = get_pyspark_session()
    >>> frame = session.createDataFrame(
    ...     [(1.0, None), (None, 2.0)], ["a", "b"]
    ... )
    >>> sorted(
    ...     (row["case"], row["n_miss"])
    ...     for row in pyspark_miss_case(frame).collect()
    ... )
    [(0, 1), (1, 1)]
    """
    _import_pyspark("pyspark_miss_case")
    from pyspark.sql import Window, functions as F  # noqa: N812, PLC0415

    _as_spark(frame, "pyspark_miss_case")
    columns = frame.columns
    if columns:
        # Row-wise count of null indicators. pyspark's ``F.sum`` aggregates a
        # single column (its signature is ``sum(col)``), so the per-column
        # indicator expressions are combined with ``+`` — Column.__add__ is
        # row-wise addition, stable across pyspark versions.
        indicators = [F.col(name).isNull().cast("long") for name in columns]
        miss = reduce(operator.add, indicators)
        denominator = F.lit(float(len(columns)))
    else:
        # A frame without columns has no nulls by definition, and the pandas
        # path reports 0.0 percent when there is nothing to divide by.
        miss = F.lit(0).cast("long")
        denominator = F.lit(1.0)
    return frame.select(
        (F.row_number().over(Window.orderBy(F.lit(1))) - F.lit(1))
        .cast("long")
        .alias("case"),
        miss.cast("long").alias("n_miss"),
        (miss.cast("double") * F.lit(100.0) / denominator).alias("pct_miss"),
    )


def pyspark_missing_patterns(frame: Any) -> Any:
    """Count distinct per-row missingness patterns in a single pass.

    The result has one row per distinct missingness pattern with columns
    ``pattern`` (the missing column names joined with ``+``, or
    ``"(complete)"`` when no column is null), ``n_rows`` and ``pct_rows``.
    Patterns are ordered by ``n_rows`` descending and then ``pattern``
    ascending, the same deterministic ordering rule as
    :func:`missingly.polars_adapter.polars_missing_patterns`. Only native
    Spark nulls count as missing.

    Parameters
    ----------
    frame : pyspark.sql.DataFrame
        Spark data to summarize. A pandas DataFrame (or any foreign frame) is
        rejected to prevent an implicit, potentially large in-memory
        conversion.

    Returns
    -------
    pyspark.sql.DataFrame
        A lazy result with columns ``pattern``, ``n_rows`` and ``pct_rows``.

    Raises
    ------
    ImportError
        If PySpark is not installed.
    TypeError
        If ``frame`` is not a :class:`pyspark.sql.DataFrame`.

    Examples
    --------
    >>> session = get_pyspark_session()
    >>> frame = session.createDataFrame(
    ...     [(1.0, None), (2.0, 2.0), (None, 3.0), (4.0, None)], ["a", "b"]
    ... )
    >>> [
    ...     (row["pattern"], row["n_rows"])
    ...     for row in pyspark_missing_patterns(frame).collect()
    ... ]
    [('b', 2), ('(complete)', 1), ('a', 1)]
    """
    _import_pyspark("pyspark_missing_patterns")
    from pyspark.sql import Window, functions as F  # noqa: N812, PLC0415

    _as_spark(frame, "pyspark_missing_patterns")
    columns = frame.columns
    if not columns:
        return _empty_result(
            frame, [("pattern", "string"), ("n_rows", "long"), ("pct_rows", "double")]
        )

    label_parts = [
        F.when(F.col(name).isNull(), F.lit(f"{name}+")).otherwise(F.lit(""))
        for name in columns
    ]
    label = F.concat(*label_parts)
    label = F.regexp_replace(label, r"\+$", "")
    label = F.when(label == F.lit(""), F.lit("(complete)")).otherwise(label)
    grouped = (
        frame.select(label.alias("pattern"))
        .groupBy("pattern")
        .agg(F.count(F.lit(1)).alias("n_rows"))
        .withColumn("__all", F.lit(1))
    )
    total = F.sum("n_rows").over(Window.partitionBy("__all"))
    return (
        grouped.withColumn(
            "pct_rows",
            F.col("n_rows").cast("double") * F.lit(100.0) / total.cast("double"),
        )
        .orderBy(F.col("n_rows").desc(), F.col("pattern").asc())
        .select("pattern", "n_rows", "pct_rows")
    )


def pyspark_complete_cases(frame: Any) -> Any:
    """Count rows that have no null in any column.

    The result is one row with columns ``n_complete_cases``, ``n_rows`` and
    ``pct_complete_cases``, mirroring
    :func:`missingly.polars_adapter.polars_complete_cases`. A frame without
    columns has no nulls by definition, so every row is a complete case.
    Only native Spark nulls count as missing; the pandas-side equivalent is
    ``(df.isna().sum(axis=1) == 0).sum()``.

    Parameters
    ----------
    frame : pyspark.sql.DataFrame
        Spark data to summarize. A pandas DataFrame (or any foreign frame) is
        rejected to prevent an implicit, potentially large in-memory
        conversion.

    Returns
    -------
    pyspark.sql.DataFrame
        A lazy result with one row and columns ``n_complete_cases``,
        ``n_rows`` and ``pct_complete_cases``.

    Raises
    ------
    ImportError
        If PySpark is not installed.
    TypeError
        If ``frame`` is not a :class:`pyspark.sql.DataFrame`.

    Examples
    --------
    >>> session = get_pyspark_session()
    >>> frame = session.createDataFrame(
    ...     [(1.0, None), (None, 2.0)], ["a", "b"]
    ... )
    >>> pyspark_complete_cases(frame).collect()
    [Row(n_complete_cases=0, n_rows=2, pct_complete_cases=0.0)]
    """
    _import_pyspark("pyspark_complete_cases")
    from pyspark.sql import functions as F  # noqa: N812, PLC0415

    _as_spark(frame, "pyspark_complete_cases")
    columns = frame.columns
    if columns:
        # Row-wise "every column is non-null" flag: combine the per-column
        # isNotNull indicators with ``&`` (Column.__and__ is boolean AND),
        # then aggregate the row-level flag with a single F.sum — nesting an
        # aggregate inside another aggregate is rejected by Spark
        # (NESTED_AGGREGATE_FUNCTION).
        not_null = [F.col(name).isNotNull() for name in columns]
        complete_flag = reduce(operator.and_, not_null)
    else:
        complete_flag = F.lit(True)
    aggregated = frame.agg(
        F.coalesce(F.sum(F.when(complete_flag, 1).otherwise(0)), F.lit(0))
        .cast("long")
        .alias("n_complete_cases"),
        F.count(F.lit(1)).cast("long").alias("n_rows"),
    )
    return aggregated.select(
        "n_complete_cases",
        "n_rows",
        F.when(
            F.col("n_rows") > 0,
            F.col("n_complete_cases").cast("double")
            * F.lit(100.0)
            / F.col("n_rows").cast("double"),
        )
        .otherwise(F.lit(0.0))
        .alias("pct_complete_cases"),
    )


# --------------------------------------------------------------------------
# Capability registry
# --------------------------------------------------------------------------

# Maps capability name -> adapter callable. The registry is static: reading
# it never imports PySpark. Per the W-47 ADR Â§7 the distributed surface is
# exactly the four summary adapters; shadow_wide stays in the in-process
# Polars tier.
PYSPARK_ADAPTERS: dict[str, Any] = {
    "missing_summary": pyspark_missing_summary,
    "miss_case": pyspark_miss_case,
    "missing_patterns": pyspark_missing_patterns,
    "complete_cases": pyspark_complete_cases,
}

PYSPARK_CAPABILITY_INFO: dict[str, dict[str, Any]] = {
    "missing_summary": {
        "summary": "Per-column null counts and percentages.",
        "result_columns": ["variable", "n_missing", "n_complete", "pct_missing"],
    },
    "miss_case": {
        "summary": "Per-row missing counts and percentages.",
        "result_columns": ["case", "n_miss", "pct_miss"],
    },
    "missing_patterns": {
        "summary": "One row per distinct per-row missingness pattern.",
        "result_columns": ["pattern", "n_rows", "pct_rows"],
    },
    "complete_cases": {
        "summary": "Rows without any null, as a one-row summary.",
        "result_columns": ["n_complete_cases", "n_rows", "pct_complete_cases"],
    },
}


def pyspark_capabilities() -> dict[str, dict[str, Any]]:
    """Describe every PySpark adapter this module provides.

    The registry is static and does not import PySpark, so the supported
    surface can be discovered even when the optional extra is absent. It
    mirrors :func:`missingly.polars_adapter.polars_capabilities` for the
    distributed tier.

    Returns
    -------
    dict
        Maps capability name to metadata with the keys ``function``,
        ``summary``, ``result_columns``, ``modes`` (Spark frames are always
        lazy: a Spark DataFrame goes in, a lazy Spark DataFrame comes out)
        and ``null_policy``.

    Examples
    --------
    >>> caps = pyspark_capabilities()
    >>> len(caps)
    4
    >>> caps["missing_summary"]["result_columns"]
    ['variable', 'n_missing', 'n_complete', 'pct_missing']
    >>> caps["miss_case"]["modes"]
    ('lazy',)
    """
    return {
        name: {
            **PYSPARK_CAPABILITY_INFO[name],
            "function": PYSPARK_ADAPTERS[name].__name__,
            "modes": ("lazy",),
            "null_policy": "native Spark nulls only",
        }
        for name in PYSPARK_ADAPTERS
    }
