"""Cross-backend parity fixtures for the native Polars and Arrow adapters.

Issue #61 requires numerical parity between the pandas path
(:mod:`missingly.diagnostics` / :mod:`missingly.naniar`) and the optional
backends on the same deterministic fixture data:

* integer counts must match exactly — both engines sum the same null
  predicate over the same values, so there is no floating-point surface;
* percentages are compared with ``PCT_REL_TOL`` because the two engines
  order the float64 arithmetic differently (Polars computes
  ``n * 100 / len``; pandas computes ``(n / len) * 100``), which can differ
  by at most a few float64 ulps.

The file also pins the pyarrow adapter because issue #61 names both
optional backends ("Polars/Arrow adapters"). Arrow tests skip independently
of the Polars tests.
"""

from __future__ import annotations

import pandas as pd
import pytest

from missingly.arrow_adapter import arrow_missing_summary
from missingly.diagnostics import miss_case_summary, miss_var_summary
from missingly.polars_adapter import (
    POLARS_ADAPTERS,
    polars_capabilities,
    polars_complete_cases,
    polars_miss_case,
    polars_missing_patterns,
    polars_missing_summary,
    polars_shadow_wide,
)

pl = pytest.importorskip("polars")

# Relative tolerance for percentage parity. Justification: both engines use
# float64, but they evaluate the percentage in a different order
# (``n * 100 / len`` vs ``(n / len) * 100``); a handful of ulps is the worst
# a correct implementation can produce, and 1e-9 is orders of magnitude
# above that while still catching real logic errors.
PCT_REL_TOL = 1e-9


def _fixture_dict() -> dict:
    """Small deterministic frame shared by the pandas and Polars paths."""
    return {
        "a": [1.0, None, 3.0, None, 5.0, 6.0],
        "b": [None, None, 2.0, 3.0, None, 6.0],
        "c": ["x", "y", None, "w", "w", None],
    }


def _pairs() -> tuple[pd.DataFrame, pl.DataFrame]:
    data = _fixture_dict()
    return pd.DataFrame(data), pl.DataFrame(data)


def test_missing_summary_matches_pandas_variable_summaries() -> None:
    """Per-column counts are exact; percentages match within tolerance."""
    pdf, plf = _pairs()
    polars_rows = {
        row["variable"]: row for row in polars_missing_summary(plf).to_dicts()
    }

    for row in miss_var_summary(pdf).to_dict("records"):
        variable = row["variable"]
        got = polars_rows[variable]
        assert got["n_missing"] == row["n_miss"]
        assert got["n_complete"] == len(pdf) - row["n_miss"]
        assert got["pct_missing"] == pytest.approx(row["pct_miss"], rel=PCT_REL_TOL)


def test_miss_case_matches_pandas_case_summaries() -> None:
    """Per-row counts are exact; percentages match within tolerance."""
    pdf, plf = _pairs()
    cases = polars_miss_case(plf).to_dicts()
    pandas_rows = miss_case_summary(pdf).to_dict("records")

    assert [row["case"] for row in cases] == list(range(len(pdf)))
    for got, want in zip(cases, pandas_rows):
        assert got["n_miss"] == want["n_miss"]
        assert got["pct_miss"] == pytest.approx(want["pct_miss"], rel=PCT_REL_TOL)


def test_complete_cases_matches_pandas_row_filter() -> None:
    """The complete-case count is an exact integer match."""
    pdf, plf = _pairs()
    got = polars_complete_cases(plf).to_dicts()[0]

    expected = int((pdf.isna().sum(axis=1) == 0).sum())
    assert got["n_complete_cases"] == expected
    assert got["n_rows"] == len(pdf)
    assert got["pct_complete_cases"] == pytest.approx(
        expected * 100.0 / len(pdf), rel=PCT_REL_TOL
    )


def test_missing_patterns_matches_pandas_combination_counts() -> None:
    """Pattern counts are exact and cover every input row."""
    pdf, plf = _pairs()

    def pattern_of(row: pd.Series) -> str:
        missing = [name for name in pdf.columns if row[name]]
        return "+".join(missing) if missing else "(complete)"

    expected = pdf.isna().apply(pattern_of, axis=1).value_counts()
    got = {
        row["pattern"]: row["n_rows"] for row in polars_missing_patterns(plf).to_dicts()
    }

    assert got == {str(key): int(value) for key, value in expected.items()}
    assert sum(got.values()) == len(pdf)


def test_shadow_wide_matches_pandas_isna() -> None:
    """The indicator matrix is an exact boolean match, column by column."""
    pdf, plf = _pairs()
    got = polars_shadow_wide(plf)

    assert got.columns == list(pdf.columns)
    for name in pdf.columns:
        assert got[name].to_list() == pdf[name].isna().tolist()


def test_lazy_results_match_eager_results() -> None:
    """Every adapter gives the same answer whether input is lazy or eager."""
    _, plf = _pairs()
    lazy = plf.lazy()

    for name, adapter in POLARS_ADAPTERS.items():
        eager = adapter(plf)
        assert isinstance(adapter(lazy), pl.LazyFrame), name
        assert adapter(lazy).collect().equals(eager), name


@pytest.mark.parametrize("name", sorted(POLARS_ADAPTERS))
def test_registry_adapters_reject_pandas_inputs(name: str) -> None:
    """No adapter silently copies a pandas frame into Polars."""
    with pytest.raises(TypeError, match="polars DataFrame or LazyFrame"):
        POLARS_ADAPTERS[name](pd.DataFrame({"x": [1.0, None]}))


def test_capabilities_registry_is_discoverable_without_calling_adapters() -> None:
    """The capability registry names every adapter and its result columns."""
    caps = polars_capabilities()

    assert sorted(caps) == sorted(POLARS_ADAPTERS)
    assert caps["missing_summary"]["function"] == "polars_missing_summary"
    assert caps["missing_patterns"]["result_columns"] == [
        "pattern",
        "n_rows",
        "pct_rows",
    ]
    assert caps["shadow_wide"]["modes"] == ("eager", "lazy")


def test_arrow_summary_matches_pandas_variable_summaries() -> None:
    """The Arrow adapter mirrors the Polars summary against pandas."""
    pa = pytest.importorskip("pyarrow")

    pdf, _ = _pairs()
    data = _fixture_dict()
    table = pa.table(
        {
            name: pa.array(values, type=pa.float64() if name != "c" else pa.string())
            for name, values in data.items()
        }
    )
    rows = arrow_missing_summary(table).to_pydict()

    assert rows["variable"] == list(pdf.columns)
    for variable, n_missing, n_complete, pct in zip(
        rows["variable"],
        rows["n_missing"],
        rows["n_complete"],
        rows["pct_missing"],
    ):
        want = miss_var_summary(pdf).set_index("variable").loc[variable]
        assert n_missing == int(want["n_miss"])
        assert n_complete == int(len(pdf) - want["n_miss"])
        assert pct == pytest.approx(float(want["pct_miss"]), rel=PCT_REL_TOL)


def test_arrow_summary_rejects_non_arrow_inputs() -> None:
    """The Arrow adapter rejects pandas rather than converting."""
    pytest.importorskip("pyarrow")
    with pytest.raises(TypeError, match=r"pyarrow\.Table"):
        arrow_missing_summary(pd.DataFrame({"x": [1.0, None]}))
