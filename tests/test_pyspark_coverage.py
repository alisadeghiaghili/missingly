"""Code-path coverage for :mod:`missingly.pyspark_adapter` without a JVM.

Issue #69 raises the executable-line coverage of the PySpark adapter tier.
PySpark cannot run in this development environment (no JVM-capable runtime;
the session-dependent tests in ``tests/test_pyspark.py`` skip cleanly for
that reason). These tests inject a lightweight in-memory fake of the
``pyspark`` package (see ``tests/_fake_pyspark.py``) via ``sys.modules``
monkeypatching so every adapter executes end-to-end locally.

What these tests verify
-----------------------
* every adapter code path: the four adapters on populated, zero-row,
  zero-column, all-null, and duplicate-column frames;
* the foreign-frame ``TypeError`` paths and the ``ImportError``/success
  paths of ``_require_pyspark`` and ``_import_pyspark``;
* the session-cache lifecycle (create, reuse, stop, recreate) against the
  fake session, including the builder chain (``local[*]`` / ``missingly``);
* call structure: result column names and order, the patterns ordering rule
  (``n_rows`` descending, then ``pattern`` ascending), the positional
  ``__miss_*`` null-count aliases for duplicate column names, and that no
  adapter collects the caller's frame.

What these tests do NOT verify
------------------------------
Spark *semantics* — lazy evaluation, partitioning, SQL code generation,
floating-point determinism — are verified by the CI parity tests in
``tests/test_pyspark.py`` under the ``spark.yml`` workflow, which run against
real PySpark. The fake resolves duplicate column names to their first match;
real Spark may treat ambiguous references differently. The fixtures here are
the same deterministic rows the parity tests use, so the fake's results
mirror the parity expectations without a JVM.

The fake is injected per test via a fixture-scoped ``monkeypatch`` on
``sys.modules`` and is fully restored afterwards, so it cannot interfere with
``tests/test_pyspark.py`` (whose skip decision is made at collection time,
before any fixture runs).
"""

from __future__ import annotations

import sys

import pytest

from missingly import pyspark_adapter
from missingly.pyspark_adapter import (
    PYSPARK_ADAPTERS,
    PYSPARK_CAPABILITY_INFO,
    _import_pyspark,
    _require_pyspark,
    get_pyspark_session,
    pyspark_capabilities,
    pyspark_complete_cases,
    pyspark_miss_case,
    pyspark_missing_patterns,
    pyspark_missing_summary,
    stop_pyspark_session,
)
from tests._fake_pyspark import DataFrame, SparkSession, build_fake_pyspark, make_frame

# The deterministic fixture shared with the parity tests in test_pyspark.py.
FIXTURE_COLUMNS = ["a", "b", "c"]
FIXTURE_ROWS = [
    {"a": 1.0, "b": None, "c": "x"},
    {"a": None, "b": None, "c": "y"},
    {"a": 3.0, "b": 2.0, "c": None},
    {"a": None, "b": 3.0, "c": "w"},
    {"a": 5.0, "b": None, "c": "w"},
    {"a": 6.0, "b": 6.0, "c": None},
]


@pytest.fixture(autouse=True)
def fake_pyspark(monkeypatch):
    """Inject the fake pyspark package for every test in this module.

    The injection is fixture-scoped: ``monkeypatch`` restores ``sys.modules``
    after each test, so the fake cannot leak into other test modules (such as
    ``tests/test_pyspark.py``, whose skip decision is made at collection
    time anyway).
    """
    modules = build_fake_pyspark()
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return modules


def _fixture_frame() -> DataFrame:
    """The shared deterministic frame (same rows as the parity fixture)."""
    return make_frame(FIXTURE_ROWS, FIXTURE_COLUMNS)


# ---------------------------------------------------------------------------
# pyspark_missing_summary
# ---------------------------------------------------------------------------


def test_missing_summary_counts_order_and_percentages() -> None:
    """One row per input column, input order, null counts exact."""
    frame = _fixture_frame()

    result = pyspark_missing_summary(frame)

    rows = result.collect()
    assert [row["variable"] for row in rows] == FIXTURE_COLUMNS
    assert [row["n_missing"] for row in rows] == [2, 3, 2]
    assert [row["n_complete"] for row in rows] == [4, 3, 4]
    assert [row["pct_missing"] for row in rows] == pytest.approx(
        [2 * 100.0 / 6, 3 * 100.0 / 6, 2 * 100.0 / 6]
    )
    # The result is lazy Spark: the caller's frame was never collected.
    assert frame.collect_calls == 0


def test_missing_summary_zero_rows_reports_zeros() -> None:
    """Zero rows: counts 0 and 0.0 percent (the coalesce/otherwise path)."""
    frame = make_frame([], ["a", "b"])

    rows = pyspark_missing_summary(frame).collect()

    assert [
        (row["n_missing"], row["n_complete"], row["pct_missing"]) for row in rows
    ] == [
        (0, 0, 0.0),
        (0, 0, 0.0),
    ]


def test_missing_summary_zero_column_frame_keeps_result_schema() -> None:
    """Zero columns: empty result carrying the four result columns."""
    frame = make_frame([], [])

    result = pyspark_missing_summary(frame)

    assert (
        result.columns == PYSPARK_CAPABILITY_INFO["missing_summary"]["result_columns"]
    )
    assert result.collect() == []


def test_missing_summary_all_null_column_is_100_percent() -> None:
    """An all-null column is 100% missing with exact counts."""
    frame = make_frame([{"only": None}, {"only": None}, {"only": None}], ["only"])

    row = pyspark_missing_summary(frame).collect()[0]

    assert (row["variable"], row["n_missing"], row["n_complete"]) == ("only", 3, 0)
    assert row["pct_missing"] == pytest.approx(100.0)


def test_missing_summary_duplicate_columns_use_positional_aliases() -> None:
    """Duplicate column names: one result row per position (``__miss_*``)."""
    # The fake resolves a duplicate reference to its first match; the point
    # here is that the adapter emits one summary row per input position.
    frame = DataFrame(
        [[("a", 1.0), ("a", None)], [("a", None), ("a", 2.0)]],
        ["a", "a"],
    )

    rows = pyspark_missing_summary(frame).collect()

    assert [row["variable"] for row in rows] == ["a", "a"]
    assert [row["n_missing"] for row in rows] == [1, 1]
    assert [row["n_complete"] for row in rows] == [1, 1]
    assert [row["pct_missing"] for row in rows] == pytest.approx([50.0, 50.0])


# ---------------------------------------------------------------------------
# pyspark_miss_case
# ---------------------------------------------------------------------------


def test_miss_case_per_row_counts_and_case_index() -> None:
    """One row per input row with 0-based case index and null counts."""
    frame = _fixture_frame()

    result = pyspark_miss_case(frame)
    rows = result.collect()

    assert result.columns == PYSPARK_CAPABILITY_INFO["miss_case"]["result_columns"]
    assert [row["case"] for row in rows] == list(range(len(FIXTURE_ROWS)))
    assert [row["n_miss"] for row in rows] == [1, 2, 1, 1, 1, 1]
    assert [row["pct_miss"] for row in rows] == pytest.approx(
        [count * 100.0 / 3 for count in (1, 2, 1, 1, 1, 1)]
    )
    assert frame.collect_calls == 0


def test_miss_case_zero_row_frame_is_empty() -> None:
    """Zero rows: no rows out, but the result schema is intact."""
    frame = make_frame([], ["a", "b"])

    result = pyspark_miss_case(frame)

    assert result.columns == ["case", "n_miss", "pct_miss"]
    assert result.collect() == []


def test_miss_case_zero_column_frame_uses_literal_path() -> None:
    """Zero columns: the literal fallback path, zero rows out."""
    frame = make_frame([], [])

    result = pyspark_miss_case(frame)

    assert result.columns == ["case", "n_miss", "pct_miss"]
    assert result.collect() == []


# ---------------------------------------------------------------------------
# pyspark_missing_patterns
# ---------------------------------------------------------------------------


def test_missing_patterns_grouping_and_ordering_rule() -> None:
    """Patterns grouped, ordered n_rows desc then pattern asc, pct exact."""
    frame = _fixture_frame()

    result = pyspark_missing_patterns(frame)
    rows = result.collect()

    assert (
        result.columns == PYSPARK_CAPABILITY_INFO["missing_patterns"]["result_columns"]
    )
    # ADR W-47 §7.1 ordering rule: n_rows descending, then pattern ascending.
    assert [(row["pattern"], row["n_rows"]) for row in rows] == [
        ("b", 2),
        ("c", 2),
        ("a", 1),
        ("a+b", 1),
    ]
    assert [row["pct_rows"] for row in rows] == pytest.approx(
        [count * 100.0 / 6 for count in (2, 2, 1, 1)]
    )
    assert frame.collect_calls == 0


def test_missing_patterns_complete_pattern_label() -> None:
    """A row without nulls gets the ``(complete)`` label."""
    frame = make_frame([{"a": 1, "b": 2}, {"a": None, "b": 2}], ["a", "b"])

    rows = pyspark_missing_patterns(frame).collect()

    assert [(row["pattern"], row["n_rows"]) for row in rows] == [
        ("(complete)", 1),
        ("a", 1),
    ]


def test_missing_patterns_zero_row_and_zero_column_frames() -> None:
    """Zero rows: no groups; zero columns: empty result with schema."""
    zero_rows = pyspark_missing_patterns(make_frame([], ["a", "b"]))
    assert zero_rows.columns == ["pattern", "n_rows", "pct_rows"]
    assert zero_rows.collect() == []

    zero_cols = pyspark_missing_patterns(make_frame([], []))
    assert (
        zero_cols.columns
        == PYSPARK_CAPABILITY_INFO["missing_patterns"]["result_columns"]
    )
    assert zero_cols.collect() == []


# ---------------------------------------------------------------------------
# pyspark_complete_cases
# ---------------------------------------------------------------------------


def test_complete_cases_counts_complete_rows() -> None:
    """One-row summary: complete-case count, row count, percentage."""
    frame = make_frame([{"a": 1, "b": 2}, {"a": None, "b": 2}], ["a", "b"])

    result = pyspark_complete_cases(frame)
    row = result.collect()[0]

    assert result.columns == PYSPARK_CAPABILITY_INFO["complete_cases"]["result_columns"]
    assert (row["n_complete_cases"], row["n_rows"]) == (1, 2)
    assert row["pct_complete_cases"] == pytest.approx(50.0)
    assert frame.collect_calls == 0


def test_complete_cases_zero_rows_and_zero_columns() -> None:
    """Zero rows: zeros and 0.0 percent; zero columns: every row complete."""
    zero_rows = pyspark_complete_cases(make_frame([], ["a", "b"]))
    row = zero_rows.collect()[0]
    assert (row["n_complete_cases"], row["n_rows"], row["pct_complete_cases"]) == (
        0,
        0,
        0.0,
    )

    zero_cols = pyspark_complete_cases(make_frame([], []))
    row = zero_cols.collect()[0]
    assert (row["n_complete_cases"], row["n_rows"], row["pct_complete_cases"]) == (
        0,
        0,
        0.0,
    )


# ---------------------------------------------------------------------------
# Foreign frames, import guards, lazy results
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(PYSPARK_ADAPTERS))
def test_adapters_reject_foreign_frames(name) -> None:
    """No adapter silently converts a non-Spark frame (local guard test)."""
    foreign_frames = [{"not": "a frame"}, object(), "a string frame"]
    for foreign in foreign_frames:
        with pytest.raises(TypeError, match=r"pyspark\.sql\.DataFrame"):
            PYSPARK_ADAPTERS[name](foreign)


@pytest.mark.parametrize("name", sorted(PYSPARK_ADAPTERS))
def test_adapters_return_lazy_fake_frames(name) -> None:
    """Spark in -> Spark out: documented result columns, source untouched."""
    frame = _fixture_frame()

    result = PYSPARK_ADAPTERS[name](frame)

    assert isinstance(result, DataFrame)
    assert result.columns == PYSPARK_CAPABILITY_INFO[name]["result_columns"]
    assert frame.collect_calls == 0


def test_require_pyspark_success_path_returns_fake_module() -> None:
    """With the package present, both import helpers return it."""
    assert _require_pyspark().__name__ == "pyspark"
    assert _import_pyspark("pyspark_miss_case").__name__ == "pyspark"


def test_adapters_raise_actionable_import_error_without_pyspark(monkeypatch) -> None:
    """Without the extra, every adapter raises the actionable ImportError."""
    monkeypatch.setitem(sys.modules, "pyspark", None)
    for adapter in PYSPARK_ADAPTERS.values():
        with pytest.raises(ImportError) as excinfo:
            adapter(object())
        message = str(excinfo.value)
        assert "requires the optional 'pyspark' extra" in message
        assert "pip install missingly[pyspark]" in message
        assert excinfo.value.__cause__ is not None


def test_capabilities_registry_needs_no_pyspark() -> None:
    """The static registry stays discoverable while the fake is injected."""
    caps = pyspark_capabilities()

    assert sorted(caps) == sorted(PYSPARK_ADAPTERS)
    assert caps["complete_cases"]["function"] == "pyspark_complete_cases"
    assert caps["missing_patterns"]["modes"] == ("lazy",)


# ---------------------------------------------------------------------------
# Session lifecycle against the fake session
# ---------------------------------------------------------------------------


def test_session_lifecycle_create_reuse_stop_recreate() -> None:
    """get reuses one session; stop clears it; the next get starts fresh."""
    builder = SparkSession.builder
    builder.master_calls.clear()
    builder.app_name_calls.clear()
    try:
        first = get_pyspark_session()
        assert get_pyspark_session() is first
        assert not first.stopped
        # The cached session is created with local[*] and app name missingly.
        assert builder.master_calls == ["local[*]"]
        assert builder.app_name_calls == ["missingly"]

        stop_pyspark_session()
        assert first.stopped
        assert first.stop_calls == 1
        # Stopping an empty cache is a no-op, not an error.
        stop_pyspark_session()

        second = get_pyspark_session()
        assert second is not first
        assert not second.stopped
    finally:
        stop_pyspark_session()


def test_session_cache_honors_concurrent_creation(monkeypatch) -> None:
    """The lock's inner check skips creation when a race installed a session.

    Single-threaded tests cannot reach the double-checked-locking race branch
    (outer check empty, inner check filled by a concurrent creator), so this
    test simulates the other creator by installing a session inside the
    lock's ``__enter__``.
    """
    cache = pyspark_adapter._SESSION_CACHE
    pyspark_adapter.stop_pyspark_session()
    racing_session = SparkSession()

    class _RacingLock:
        """A lock whose ``__enter__`` installs a concurrent creator's session."""

        def __enter__(self):
            if cache._session is None:
                cache._session = racing_session
            return self

        def __exit__(self, *exc_info) -> bool:
            return False

    monkeypatch.setattr(cache, "_lock", _RacingLock())
    try:
        assert pyspark_adapter.get_pyspark_session() is racing_session
    finally:
        pyspark_adapter.stop_pyspark_session()
        assert racing_session.stopped
