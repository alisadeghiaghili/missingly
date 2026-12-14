"""Native Apache Arrow summary operations for large-data exploration.

Like :mod:`missingly.polars_adapter`, this module accepts only native Arrow
objects (a :class:`pyarrow.Table`) and never converts to pandas, because a
conversion could eagerly materialize data and undermine the caller's memory
plan. Arrow tables are in-memory columnar containers with no lazy execution
tier; use :mod:`missingly.polars_adapter` for lazy, out-of-core work and
treat Arrow as the interchange format for large columnar data (for example
Parquet-backed frames).

Execution policy
----------------
Nothing here materializes data implicitly. :func:`arrow_missing_summary`
reads column null counts in one pass and builds the small summary table;
it never touches the row data beyond those counts.

Null policy
-----------
Only native Arrow nulls count as missing. Sentinel values such as ``-99`` or
``"N/A"`` are not missing unless the caller maps them to nulls first.
"""

from __future__ import annotations

from typing import Any

__all__ = ["arrow_missing_summary"]


def _require_pyarrow() -> Any:
    """Import pyarrow only when an Arrow-specific API is called.

    Returns
    -------
    module
        The imported :mod:`pyarrow` module.

    Raises
    ------
    ImportError
        If pyarrow is not installed.

    Examples
    --------
    >>> module = _require_pyarrow()
    >>> module.__name__
    'pyarrow'
    """
    try:
        import pyarrow as pa  # noqa: PLC0415
    except ImportError as error:
        raise ImportError(  # noqa: TRY003
            "arrow_missing_summary requires pyarrow. "
            "Install it with `pip install pyarrow`."
        ) from error
    return pa


def arrow_missing_summary(table: Any) -> Any:
    """Summarize nulls in an Arrow table without pandas copies.

    The function treats only native Arrow nulls as missing. It returns one
    row per input column with the number and percentage of null and
    non-null values, mirroring :func:`missingly.polars_adapter
    .polars_missing_summary` on the same data.

    Parameters
    ----------
    table : pyarrow.Table
        The Arrow table to summarize. A pandas DataFrame or Polars frame is
        rejected to prevent an implicit, potentially large conversion.

    Returns
    -------
    pyarrow.Table
        A table with columns ``variable``, ``n_missing``, ``n_complete``,
        and ``pct_missing``.

    Raises
    ------
    ImportError
        If pyarrow is not installed.
    TypeError
        If ``table`` is not a :class:`pyarrow.Table`.

    Examples
    --------
    >>> import pyarrow as pa
    >>> table = pa.table({"score": [1.0, None, 3.0]})
    >>> summary = arrow_missing_summary(table)
    >>> summary.column("n_missing").to_pylist()
    [1]
    >>> summary.column("pct_missing").to_pylist()
    [33.333333333333336]
    """
    pa = _require_pyarrow()
    if not isinstance(table, pa.Table):
        raise TypeError(  # noqa: TRY003
            f"table must be a pyarrow.Table; got {type(table).__name__}."
        )

    n_rows = table.num_rows
    variables: list[str] = []
    n_missing: list[int] = []
    n_complete: list[int] = []
    pct_missing: list[float] = []
    for name in table.column_names:
        missing = int(table.column(name).null_count)
        variables.append(name)
        n_missing.append(missing)
        n_complete.append(n_rows - missing)
        pct_missing.append(missing * 100.0 / n_rows if n_rows > 0 else 0.0)

    return pa.table(
        {
            "variable": pa.array(variables, type=pa.string()),
            "n_missing": pa.array(n_missing, type=pa.uint32()),
            "n_complete": pa.array(n_complete, type=pa.uint32()),
            "pct_missing": pa.array(pct_missing, type=pa.float64()),
        }
    )
