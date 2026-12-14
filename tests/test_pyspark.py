"""Contract and parity tests for the native PySpark summary adapters.

Issue #127 (scoped by ADR W-47 §7) requires numerical parity between the
pandas path (:mod:`missingly.diagnostics`) and the distributed tier on the
same deterministic fixture data:

* integer counts must match exactly — both engines sum the same null
  predicate over the same values, so there is no floating-point surface;
* percentages are compared with ``PCT_REL_TOL`` per ADR W-47 §7.3: Spark and
  pandas evaluate the float64 arithmetic in different orders
  (``n * 100 / len`` vs ``(n / len) * 100``) and may partition differently;
  both remain within a few ulps, and 1e-9 is orders of magnitude above that
  while still catching real logic errors. The tolerance must not be loosened
  without a new ADR note.

Every Spark-dependent test skips cleanly when the ``pyspark`` extra is
absent OR when the local Java runtime cannot run the installed PySpark
(pyspark 3.5 supports Java 8/11/17; pyspark 4 requires Java 17+). The
import-guard and capability-registry tests run without PySpark: the module
must behave like its Polars sibling even when the extra is missing.
"""

from __future__ import annotations

import builtins
import re
import shutil
import subprocess
import sys
from typing import Any

import pandas as pd
import pytest

from missingly.diagnostics import miss_case_summary, miss_var_summary
from missingly.pyspark_adapter import (
    PYSPARK_ADAPTERS,
    PYSPARK_CAPABILITY_INFO,
    get_pyspark_session,
    pyspark_capabilities,
    pyspark_complete_cases,
    pyspark_miss_case,
    pyspark_missing_patterns,
    pyspark_missing_summary,
    stop_pyspark_session,
)

# Relative tolerance for percentage parity; see ADR W-47 §7.3.
PCT_REL_TOL = 1e-9

FIXTURE_SCHEMA = "a DOUBLE, b DOUBLE, c STRING"
FIXTURE_ROWS: list[tuple[Any, Any, Any]] = [
    (1.0, None, "x"),
    (None, None, "y"),
    (3.0, 2.0, None),
    (None, 3.0, "w"),
    (5.0, None, "w"),
    (6.0, 6.0, None),
]


def _java_major_version() -> int | None:
    """Return the major version of the ``java`` on PATH, or ``None``.

    Returns
    -------
    int or None
        ``8`` for ``1.8.x``, ``17`` for ``17.x``, or ``None`` when no Java
        runtime is available.
    """
    executable = shutil.which("java")
    if executable is None:
        return None
    try:
        completed = subprocess.run(  # noqa: S603
            [executable, "-version"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    output = f"{completed.stderr}\n{completed.stdout}"
    match = re.search(r'version "([^"]+)"', output)
    if match is None:
        return None
    parts = match.group(1).split(".")
    try:
        if parts[0] == "1":  # legacy versioning: 1.8.0_491 -> Java 8
            return int(parts[1])
        return int(parts[0])
    except (IndexError, ValueError):
        return None


def _spark_unavailable_reason() -> str | None:
    """Return ``None`` when Spark can run locally, else an explicit reason.

    Returns
    -------
    str or None
        The skip reason, or ``None`` when both the extra and a compatible
        Java runtime are present.
    """
    try:
        import pyspark  # noqa: PLC0415
    except ImportError:
        return (
            "pyspark extra is not installed "
            "(pip install missingly[pyspark]); Spark tests skipped"
        )
    major = int(pyspark.__version__.split(".", 1)[0])
    java = _java_major_version()
    if java is None:
        return (
            f"pyspark {pyspark.__version__} is installed but no Java "
            "runtime was found on PATH; Spark tests skipped"
        )
    if major >= 4 and java < 17:
        return (
            f"pyspark {pyspark.__version__} requires Java 17+; "
            f"found Java {java}; Spark tests skipped"
        )
    if major == 3 and java not in (8, 11, 17):
        return (
            f"pyspark {pyspark.__version__} supports Java 8/11/17; "
            f"found Java {java}; Spark tests skipped"
        )
    return None


_SKIP_REASON = _spark_unavailable_reason()
requires_spark = pytest.mark.skipif(_SKIP_REASON is not None, reason=_SKIP_REASON or "")


@pytest.fixture(scope="module")
def spark() -> Any:
    """Module-scoped local SparkSession with a documented shutdown."""
    session = get_pyspark_session()
    yield session
    stop_pyspark_session()


def _spark_frame(spark: Any, rows: Any, schema: str = FIXTURE_SCHEMA) -> Any:
    """Build a Spark frame from explicit rows and schema."""
    return spark.createDataFrame(rows, schema)


def _pandas_frame() -> pd.DataFrame:
    """The deterministic fixture shared with the pandas parity path."""
    return pd.DataFrame(
        {
            "a": [1.0, None, 3.0, None, 5.0, 6.0],
            "b": [None, None, 2.0, 3.0, None, 6.0],
            "c": ["x", "y", None, "w", "w", None],
        }
    )


def test_module_import_never_loads_pyspark() -> None:
    """Importing the adapter module must not import PySpark (lazy extra).

    Runs in a fresh interpreter because this test process may have imported
    PySpark already.
    """
    probe = (
        "import sys, missingly.pyspark_adapter; "
        "assert 'pyspark' not in sys.modules, 'pyspark was imported eagerly'; "
        "print('CLEAN')"
    )
    completed = subprocess.run(  # noqa: S603
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert "CLEAN" in completed.stdout, completed.stderr


def test_import_guard_raises_actionable_import_error(monkeypatch: Any) -> None:
    """Without the extra, every adapter raises the actionable ImportError."""
    real_import = builtins.__import__

    def blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pyspark" or name.startswith("pyspark."):
            raise ModuleNotFoundError(  # noqa: TRY003
                f"No module named '{name}'"
            )
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    for adapter in PYSPARK_ADAPTERS.values():
        with pytest.raises(ImportError) as excinfo:
            adapter(pd.DataFrame({"x": [1.0, None]}))
        message = str(excinfo.value)
        assert "requires the optional 'pyspark' extra" in message
        assert "pip install missingly[pyspark]" in message
        assert excinfo.value.__cause__ is not None


def test_capabilities_registry_is_discoverable_without_calling_adapters() -> None:
    """The capability registry names every adapter and its result columns."""
    caps = pyspark_capabilities()

    assert sorted(caps) == sorted(PYSPARK_ADAPTERS)
    assert sorted(caps) == [
        "complete_cases",
        "miss_case",
        "missing_patterns",
        "missing_summary",
    ]
    assert caps["missing_summary"]["function"] == "pyspark_missing_summary"
    assert caps["missing_summary"]["result_columns"] == [
        "variable",
        "n_missing",
        "n_complete",
        "pct_missing",
    ]
    assert caps["miss_case"]["result_columns"] == ["case", "n_miss", "pct_miss"]
    assert caps["missing_patterns"]["result_columns"] == [
        "pattern",
        "n_rows",
        "pct_rows",
    ]
    assert caps["complete_cases"]["result_columns"] == [
        "n_complete_cases",
        "n_rows",
        "pct_complete_cases",
    ]
    # Spark frames are always lazy: a Spark DataFrame goes in, a lazy Spark
    # DataFrame comes out.
    assert caps["miss_case"]["modes"] == ("lazy",)
    assert caps["missing_summary"]["null_policy"] == "native Spark nulls only"


def test_registry_maps_capability_names_to_adapters() -> None:
    """Every registry entry is the callable whose name the registry quotes."""
    assert PYSPARK_ADAPTERS["missing_summary"] is pyspark_missing_summary
    assert PYSPARK_ADAPTERS["miss_case"] is pyspark_miss_case
    assert PYSPARK_ADAPTERS["missing_patterns"] is pyspark_missing_patterns
    assert PYSPARK_ADAPTERS["complete_cases"] is pyspark_complete_cases
    for name, adapter in PYSPARK_ADAPTERS.items():
        assert callable(adapter), name
        assert pyspark_capabilities()[name]["function"] == adapter.__name__


@requires_spark
@pytest.mark.parametrize("name", sorted(PYSPARK_ADAPTERS))
def test_adapters_reject_foreign_frames(name: str) -> None:
    """No adapter silently converts a pandas (or foreign) frame."""
    foreign = pd.DataFrame({"x": [1.0, None]})
    with pytest.raises(TypeError, match=r"pyspark\.sql\.DataFrame"):
        PYSPARK_ADAPTERS[name](foreign)
    with pytest.raises(TypeError, match=r"pyspark\.sql\.DataFrame"):
        PYSPARK_ADAPTERS[name]({"not": "a frame"})


@requires_spark
def test_missing_summary_matches_pandas_variable_summaries(spark: Any) -> None:
    """Per-column counts are exact; percentages match within tolerance."""
    pdf = _pandas_frame()
    sdf = _spark_frame(spark, FIXTURE_ROWS)

    got = {row["variable"]: row for row in pyspark_missing_summary(sdf).collect()}
    assert sorted(got) == sorted(pdf.columns)

    for row in miss_var_summary(pdf).to_dict("records"):
        entry = got[row["variable"]]
        assert entry["n_missing"] == int(row["n_miss"])
        assert entry["n_complete"] == len(pdf) - int(row["n_miss"])
        assert entry["pct_missing"] == pytest.approx(
            float(row["pct_miss"]), rel=PCT_REL_TOL
        )
        assert isinstance(entry["n_missing"], int)
        assert isinstance(entry["n_complete"], int)


@requires_spark
def test_miss_case_matches_pandas_case_summaries(spark: Any) -> None:
    """Per-row counts are exact; percentages match within tolerance."""
    pdf = _pandas_frame()
    sdf = _spark_frame(spark, FIXTURE_ROWS)

    cases = sorted(pyspark_miss_case(sdf).collect(), key=lambda row: row["case"])
    pandas_rows = miss_case_summary(pdf).to_dict("records")

    assert [row["case"] for row in cases] == list(range(len(pdf)))
    for got, want in zip(cases, pandas_rows):
        assert got["n_miss"] == int(want["n_miss"])
        assert got["pct_miss"] == pytest.approx(
            float(want["pct_miss"]), rel=PCT_REL_TOL
        )


@requires_spark
def test_complete_cases_matches_pandas_row_filter(spark: Any) -> None:
    """The complete-case count is an exact integer match."""
    pdf = _pandas_frame()
    sdf = _spark_frame(spark, FIXTURE_ROWS)

    got = pyspark_complete_cases(sdf).collect()[0]

    expected = int((pdf.isna().sum(axis=1) == 0).sum())
    assert got["n_complete_cases"] == expected
    assert got["n_rows"] == len(pdf)
    assert got["pct_complete_cases"] == pytest.approx(
        expected * 100.0 / len(pdf), rel=PCT_REL_TOL
    )


@requires_spark
def test_missing_patterns_matches_pandas_combination_counts(spark: Any) -> None:
    """Pattern counts are exact, cover every row, and follow the order rule."""
    pdf = _pandas_frame()
    sdf = _spark_frame(spark, FIXTURE_ROWS)

    def pattern_of(row: pd.Series) -> str:
        missing = [name for name in pdf.columns if row[name]]
        return "+".join(missing) if missing else "(complete)"

    expected = pdf.isna().apply(pattern_of, axis=1).value_counts()
    got_rows = pyspark_missing_patterns(sdf).collect()
    got = {row["pattern"]: row["n_rows"] for row in got_rows}

    assert got == {str(key): int(value) for key, value in expected.items()}
    assert sum(got.values()) == len(pdf)
    # ADR W-47 §7.1: same ordering rule as the Polars adapter — n_rows
    # descending, then pattern ascending.
    order = [(row["n_rows"], row["pattern"]) for row in got_rows]
    assert order == sorted(order, key=lambda item: (-item[0], item[1]))
    for row in got_rows:
        assert row["pct_rows"] == pytest.approx(
            row["n_rows"] * 100.0 / len(pdf), rel=PCT_REL_TOL
        )


@requires_spark
def test_zero_row_frame_matches_pandas_edge_semantics(spark: Any) -> None:
    """Zero rows: exact zero counts and 0.0 percentages everywhere."""
    pdf = pd.DataFrame(
        {"a": pd.Series(dtype="float64"), "b": pd.Series(dtype="float64")}
    )
    sdf = spark.createDataFrame([], "a DOUBLE, b DOUBLE")

    summary = pyspark_missing_summary(sdf).collect()
    assert [row["n_missing"] for row in summary] == [0, 0]
    assert [row["n_complete"] for row in summary] == [0, 0]
    assert [row["pct_missing"] for row in summary] == [0.0, 0.0]
    pandas_summary = miss_var_summary(pdf).to_dict("records")
    for got, want in zip(summary, pandas_summary):
        assert got["n_missing"] == int(want["n_miss"])
        assert got["pct_missing"] == pytest.approx(float(want["pct_miss"]))

    assert pyspark_miss_case(sdf).count() == 0
    assert pyspark_missing_patterns(sdf).count() == 0
    complete = pyspark_complete_cases(sdf).collect()[0]
    assert complete["n_complete_cases"] == 0
    assert complete["n_rows"] == 0
    assert complete["pct_complete_cases"] == 0.0
    assert int((pdf.isna().sum(axis=1) == 0).sum()) == 0


@requires_spark
def test_zero_column_frame_yields_empty_results_with_result_schema(
    spark: Any,
) -> None:
    """Zero columns: empty results carrying the documented result columns."""
    sdf = _zero_column_frame(spark)

    summary = pyspark_missing_summary(sdf)
    assert summary.columns == [
        "variable",
        "n_missing",
        "n_complete",
        "pct_missing",
    ]
    assert summary.count() == 0

    cases = pyspark_miss_case(sdf)
    assert cases.columns == ["case", "n_miss", "pct_miss"]
    assert cases.count() == 0

    patterns = pyspark_missing_patterns(sdf)
    assert patterns.columns == ["pattern", "n_rows", "pct_rows"]
    assert patterns.count() == 0

    # A frame without columns has no nulls, so every (zero) row is complete.
    complete = pyspark_complete_cases(sdf).collect()[0]
    assert complete["n_complete_cases"] == 0
    assert complete["n_rows"] == 0
    assert complete["pct_complete_cases"] == 0.0


def _zero_column_frame(spark: Any) -> Any:
    """Build a zero-column, zero-row frame in a version-portable way.

    ``SparkSession.emptyDataFrame`` does not exist in pyspark 3.5, so the
    canonical empty relation is built from an empty list with an empty
    :class:`pyspark.sql.types.StructType`; ``range(0).select()`` is the
    documented fallback for Spark versions that reject the empty schema.
    """
    from pyspark.sql.types import StructType  # noqa: PLC0415

    try:
        return spark.createDataFrame([], StructType([]))
    except Exception:  # noqa: BLE001 - version-portability shim
        return spark.range(0).select()


@requires_spark
def test_all_null_column_counts_match_pandas(spark: Any) -> None:
    """An all-null column is 100% missing on both paths, counts exact."""
    rows = [(None,), (None,), (None,)]
    pdf = pd.DataFrame({"only": [None, None, None]})
    sdf = spark.createDataFrame(rows, "only DOUBLE")

    got = pyspark_missing_summary(sdf).collect()[0]
    want = miss_var_summary(pdf).to_dict("records")[0]
    assert got["n_missing"] == 3 == int(want["n_miss"])
    assert got["n_complete"] == 0
    assert got["pct_missing"] == pytest.approx(float(want["pct_miss"]), rel=PCT_REL_TOL)
    assert got["pct_missing"] == pytest.approx(100.0)

    case_rows = pyspark_complete_cases(sdf).collect()[0]
    assert case_rows["n_complete_cases"] == 0
    assert case_rows["n_rows"] == 3

    patterns = pyspark_missing_patterns(sdf).collect()
    assert [(row["pattern"], row["n_rows"]) for row in patterns] == [("only", 3)]


@requires_spark
def test_adapters_return_lazy_spark_frames(spark: Any) -> None:
    """Spark in -> Spark out: results are Spark frames with result columns."""
    from pyspark.sql import DataFrame  # noqa: PLC0415

    sdf = _spark_frame(spark, FIXTURE_ROWS)
    for name, adapter in PYSPARK_ADAPTERS.items():
        result = adapter(sdf)
        assert isinstance(result, DataFrame), name
        expected = PYSPARK_CAPABILITY_INFO[name]["result_columns"]
        assert result.columns == expected, name
        # The result is a query plan: materializing it is the caller's
        # explicit collect() decision and works on demand.
        assert result.collect() is not None, name


@requires_spark
def test_session_lifecycle_create_reuse_stop_recreate() -> None:
    """get reuses one session; stop clears it; the next get starts fresh."""
    first = get_pyspark_session()
    assert get_pyspark_session() is first
    assert first.sparkContext.master == "local[*]"

    stop_pyspark_session()
    second = get_pyspark_session()
    assert second is not first
    assert second.sparkContext.master == "local[*]"
    stop_pyspark_session()
