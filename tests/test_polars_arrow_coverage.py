"""Adapter edge coverage for the Polars and Arrow backends (issue #69).

Covers the branches the main adapter suites leave open: empty-schema and
zero-row frames, the optional-dependency ``ImportError`` paths, and the
Arrow zero-row percentage guard.
"""

from __future__ import annotations

import sys

import pytest

from missingly.arrow_adapter import arrow_missing_summary
from missingly.polars_adapter import (
    polars_complete_cases,
    polars_miss_case,
    polars_missing_patterns,
    polars_missing_summary,
    polars_shadow_wide,
)

# Module-level skips mirror tests/test_polars.py: the whole module skips on
# stacks without the optional backends (the ImportError-guard tests below
# mask sys.modules themselves, so they need the real packages only to run).
pl = pytest.importorskip("polars")
pa = pytest.importorskip("pyarrow")


def test_missing_summary_empty_schema():
    """A frame without columns yields an empty, correctly typed summary."""
    frame = pl.DataFrame()
    eager = polars_missing_summary(frame)
    lazy = polars_missing_summary(frame.lazy())
    assert eager.columns == ["variable", "n_missing", "n_complete", "pct_missing"]
    assert eager.height == 0
    assert isinstance(lazy, pl.LazyFrame)
    assert lazy.collect().height == 0


def test_missing_patterns_empty_schema():
    """Pattern counting on a column-less frame returns an empty typed table."""
    frame = pl.DataFrame()
    eager = polars_missing_patterns(frame)
    lazy = polars_missing_patterns(frame.lazy())
    assert eager.columns == ["pattern", "n_rows", "pct_rows"]
    assert eager.height == 0
    assert isinstance(lazy, pl.LazyFrame)
    assert lazy.collect().height == 0


def test_miss_case_empty_schema():
    """Per-case counting on a column-less frame returns an empty typed table."""
    frame = pl.DataFrame()
    result = polars_miss_case(frame)
    assert result.columns == ["case", "n_miss", "pct_miss"]
    assert result.height == 0
    assert polars_miss_case(frame.lazy()).collect().height == 0


def test_complete_cases_empty_schema():
    """Complete-case counting on a column-less frame stays schema-stable."""
    frame = pl.DataFrame()
    result = polars_complete_cases(frame)
    assert result.columns == ["n_complete_cases", "n_rows", "pct_complete_cases"]
    assert result.to_dicts() == [
        {"n_complete_cases": 0, "n_rows": 0, "pct_complete_cases": 0.0}
    ]
    assert polars_complete_cases(frame.lazy()).collect().height == 1


def test_complete_cases_zero_rows_with_columns():
    """A zero-row frame with columns reports zero rows and a 0.0 percentage."""
    frame = pl.DataFrame(schema={"a": pl.Int64})
    result = polars_complete_cases(frame)
    assert result.to_dicts() == [
        {"n_complete_cases": 0, "n_rows": 0, "pct_complete_cases": 0.0}
    ]


def test_miss_case_zero_rows_with_columns():
    """A zero-row frame with columns yields an empty per-case table."""
    frame = pl.DataFrame(schema={"a": pl.Int64})
    assert polars_miss_case(frame).height == 0


def test_shadow_wide_empty_schema():
    """The indicator matrix of a column-less frame is empty and typed."""
    frame = pl.DataFrame()
    result = polars_shadow_wide(frame)
    assert result.width == 0
    assert polars_shadow_wide(frame.lazy()).collect().width == 0


def test_missing_summary_requires_polars_extra(monkeypatch):
    """The optional-extra guard raises an actionable ImportError."""
    monkeypatch.setitem(sys.modules, "polars", None)
    with pytest.raises(ImportError, match="polars' extra"):
        polars_missing_summary(pl.DataFrame({"x": [1.0]}))


def test_missing_patterns_requires_polars_extra(monkeypatch):
    """The shared importer names the requested adapter in its error."""
    monkeypatch.setitem(sys.modules, "polars", None)
    with pytest.raises(ImportError, match="polars_missing_patterns requires"):
        polars_missing_patterns(pl.DataFrame({"x": [1.0]}))


def test_arrow_summary_requires_pyarrow(monkeypatch):
    """The Arrow adapter guards its optional dependency with ImportError."""
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    with pytest.raises(ImportError, match="requires pyarrow"):
        arrow_missing_summary(pa.table({"x": [1.0]}))


def test_arrow_summary_zero_rows():
    """A zero-row table reports zero counts and a 0.0 percentage."""
    table = pa.table({"x": pa.array([], type=pa.float64())})
    summary = arrow_missing_summary(table)
    assert summary.column("variable").to_pylist() == ["x"]
    assert summary.column("n_missing").to_pylist() == [0]
    assert summary.column("n_complete").to_pylist() == [0]
    assert summary.column("pct_missing").to_pylist() == [0.0]
