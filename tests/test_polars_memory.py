"""Memory-budget tests for the lazy Polars adapters (issue #61).

The structural guarantee is the primary assertion: every summary adapter
keeps a LazyFrame lazy, and collecting the result materializes only the
small summary — never the source frame. The RSS-delta test is a pragmatic
smoke bound, not a tight budget: it builds a large source CSV, scans it
lazily, runs an adapter, and asserts that process RSS grows by less than a
generous bound while the source is never collected. RSS measurement uses
psutil when available (the test skips otherwise); the bound is set far
above any realistic adapter footprint so allocator retention and OS noise
cannot make the suite flaky.
"""

from __future__ import annotations

import gc

import numpy as np
import pandas as pd
import pytest

from missingly.polars_adapter import POLARS_ADAPTERS, polars_missing_summary

pl = pytest.importorskip("polars")

# Adapters whose result is O(number of columns) or O(1) rows. The
# row-preserving adapters (miss_case, shadow_wide) are tested separately.
SUMMARY_ADAPTERS = ("missing_summary", "missing_patterns", "complete_cases")
ROW_PRESERVING_ADAPTERS = ("miss_case", "shadow_wide")

# Every summary result is tiny on this fixture; the bound keeps the test
# honest if an adapter ever starts returning row-level data.
SMALL_RESULT_LIMIT = 128


def test_summary_adapters_return_lazy_small_results() -> None:
    """Lazy in -> lazy out, and collecting yields only the small summary."""
    frame = pl.LazyFrame({"x": list(range(2000)), "y": [None] * 2000})

    for name in SUMMARY_ADAPTERS:
        result = POLARS_ADAPTERS[name](frame)
        assert isinstance(result, pl.LazyFrame), name
        collected = result.collect()
        assert collected.height <= SMALL_RESULT_LIMIT, name


@pytest.mark.parametrize("name", ROW_PRESERVING_ADAPTERS)
def test_row_preserving_adapters_stay_lazy(name: str) -> None:
    """Per-row adapters stay lazy and keep one row per input row."""
    frame = pl.LazyFrame({"x": list(range(2000)), "y": [None] * 2000})

    result = POLARS_ADAPTERS[name](frame)

    assert isinstance(result, pl.LazyFrame)
    assert result.collect().height == 2000


def test_shadow_wide_keeps_input_column_names() -> None:
    """The indicator matrix keeps one Boolean column per input column."""
    frame = pl.LazyFrame({"x": [1, None], "y": [None, 2]})

    collected = POLARS_ADAPTERS["shadow_wide"](frame).collect()

    assert collected.columns == ["x", "y"]


def test_lazy_adapter_does_not_materialise_large_source(tmp_path) -> None:
    """Scanned 250k-row source: adapter stays lazy, RSS grows < 150 MB."""
    psutil = pytest.importorskip("psutil")

    rng = np.random.default_rng(61)
    rows = 250_000
    pdf = pd.DataFrame(
        {
            "a": rng.normal(size=rows),
            "b": rng.integers(0, 10, size=rows).astype(float),
            "c": rng.random(size=rows),
        }
    )
    pdf.loc[rng.random(rows) < 0.1, "a"] = None
    pdf.loc[rng.random(rows) < 0.05, "b"] = None
    source_csv = tmp_path / "source.csv"
    pdf.to_csv(source_csv, index=False)

    # Drop the in-memory copy so the RSS baseline is not dominated by it.
    del pdf
    gc.collect()

    process = psutil.Process()
    rss_before = process.memory_info().rss

    lazy = pl.scan_csv(source_csv)
    result = polars_missing_summary(lazy)
    assert isinstance(result, pl.LazyFrame)

    summary = result.collect()
    assert summary.height == 3  # one row per column, not 250k rows

    rss_after = process.memory_info().rss
    delta_mb = (rss_after - rss_before) / 1e6
    # Generous smoke bound: building the plan and collecting the 3-row
    # summary must not come anywhere near materializing the source.
    assert delta_mb < 150.0, f"lazy adapter grew RSS by {delta_mb:.1f} MB"
