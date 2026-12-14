"""Contract tests for `impute_auto` (issue #132).

`impute_auto` is the package's explicit "just fill the gaps sensibly"
entry point: numeric columns receive a central tendency (median by
default, robust to outliers), every other dtype receives its most
frequent value. These tests pin the documented selection contract across
the dtype families, the error behaviour, the accessor mirrors, and the
guarantee that complete columns keep their exact dtype and values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import missingly  # noqa: F401 - importing the package registers df.miss
from missingly.exceptions import InsufficientDataError, InvalidStrategyError
from missingly.impute import impute_auto


# ---------------------------------------------------------------------------
# Numeric columns: central tendency
# ---------------------------------------------------------------------------


def test_float_column_gets_median_by_default():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0, 100.0]})
    result = impute_auto(df)
    # median of observed [1, 3, 100] is 3.0 — robust, unlike the mean (34.67).
    assert result["a"].tolist() == [1.0, 3.0, 3.0, 100.0]


def test_outlier_frame_separates_median_from_mean():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan, 1000.0]})
    # observed [1, 2, 3, 1000] -> median 2.5; mean 251.5 (outlier-sensitive)
    assert impute_auto(df)["a"].iloc[3] == 2.5
    assert impute_auto(df, strategy="mean")["a"].iloc[3] == 251.5  # mean


def test_strategy_mean_uses_column_mean():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
    result = impute_auto(df, strategy="mean")
    assert result["a"].tolist() == [1.0, 2.0, 3.0]


def test_integer_column_keeps_dtype_when_fills_integral():
    df = pd.DataFrame({"a": pd.array([1, None, 3], dtype="Int64")})
    result = impute_auto(df)
    assert str(result["a"].dtype) == "Int64"
    assert result["a"].tolist() == [1, 2, 3]


def test_float32_column_stays_float32():
    df = pd.DataFrame({"a": pd.array([1.0, np.nan, 3.0], dtype="float32")})
    result = impute_auto(df)
    assert str(result["a"].dtype) == "float32"


# ---------------------------------------------------------------------------
# Non-numeric columns: mode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("values", "dtype"),
    [
        (["a", None, "a", "b"], "object"),
        (pd.Categorical(["a", None, "a", "b"]), "category"),
        (pd.array([True, None, True, False], dtype="boolean"), "boolean"),
    ],
)
def test_non_numeric_dtypes_get_mode(values, dtype):
    series = pd.Series(values, dtype=dtype) if dtype != "object" else pd.Series(values)
    df = pd.DataFrame({"a": series, "keep": [1, 2, 3, 4]})
    result = impute_auto(df)
    filled = result.loc[1, "a"]
    expected = True if dtype == "boolean" else "a"
    assert filled == expected
    if dtype == "category":
        assert isinstance(result["a"].dtype, pd.CategoricalDtype)


def test_string_dtype_gets_mode():
    df = pd.DataFrame({"a": pd.array(["a", None, "a", "b"], dtype="string")})
    result = impute_auto(df)
    assert result.loc[1, "a"] == "a"


def test_datetime_naive_gets_mode():
    stamps = pd.Series(pd.to_datetime(["2024-01-01", None, "2024-01-01", "2024-01-02"]))
    df = pd.DataFrame({"t": stamps, "keep": [1, 2, 3, 4]})
    result = impute_auto(df)
    assert result.loc[1, "t"] == pd.Timestamp("2024-01-01")


def test_datetime_tz_aware_gets_mode():
    stamps = pd.Series(pd.to_datetime(["2024-01-01", None, "2024-01-01"], utc=True))
    df = pd.DataFrame({"t": stamps, "keep": [1, 2, 3]})
    result = impute_auto(df)
    assert result.loc[1, "t"] == pd.Timestamp("2024-01-01", tz="UTC")


def test_timedelta_gets_mode():
    deltas = pd.Series(pd.to_timedelta([1, None, 1, 2], unit="D"))
    df = pd.DataFrame({"d": deltas, "keep": [1, 2, 3, 4]})
    result = impute_auto(df)
    assert result.loc[1, "d"] == pd.Timedelta(days=1)


# ---------------------------------------------------------------------------
# Guarantees, errors, accessor mirrors
# ---------------------------------------------------------------------------


def test_complete_columns_keep_exact_dtype_and_values():
    df = pd.DataFrame(
        {
            "full_float": [1.0, 2.0, 3.0],
            "full_int": pd.array([1, 2, 3], dtype="Int64"),
            "full_cat": pd.Categorical(["a", "b", "a"]),
            "gappy": [1.0, np.nan, 3.0],
        }
    )
    result = impute_auto(df)
    assert result["full_float"].tolist() == [1.0, 2.0, 3.0]
    assert str(result["full_int"].dtype) == "Int64"
    assert result["full_int"].tolist() == [1, 2, 3]
    assert isinstance(result["full_cat"].dtype, pd.CategoricalDtype)
    assert result["full_cat"].tolist() == ["a", "b", "a"]


def test_input_frame_is_not_mutated():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
    snapshot = df.copy(deep=True)
    impute_auto(df)
    pd.testing.assert_frame_equal(df, snapshot)


def test_all_missing_column_raises_insufficient_data():
    df = pd.DataFrame({"a": [np.nan, np.nan]})
    with pytest.raises(InsufficientDataError):
        impute_auto(df)


def test_invalid_strategy_raises_invalid_strategy_error():
    df = pd.DataFrame({"a": [1.0, np.nan]})
    with pytest.raises(InvalidStrategyError):
        impute_auto(df, strategy="magic")


def test_non_dataframe_raises_type_error():
    with pytest.raises(TypeError):
        impute_auto([1, 2, 3])  # type: ignore[arg-type]


def test_empty_dataframe_raises_value_error():
    with pytest.raises(ValueError, match="must not be empty"):
        impute_auto(pd.DataFrame())


def test_accessor_impute_auto_method():
    df = pd.DataFrame({"num": [1.0, np.nan, 3.0], "cat": ["a", None, "a"]})
    result = df.miss.impute_auto()
    assert not result.isna().any().any()
    assert result["num"].tolist() == [1.0, 2.0, 3.0]
    assert result["cat"].tolist() == ["a", "a", "a"]


def test_accessor_impute_auto_with_strategy():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan, 1000.0]})
    assert df.miss.impute_auto(strategy="mean")["a"].iloc[3] == 251.5


def test_accessor_generic_impute_auto_strategy():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
    result = df.miss.impute("auto")
    assert result["a"].tolist() == [1.0, 2.0, 3.0]


def test_accessor_impute_auto_strategy_via_dedicated_method():
    """The generic ``impute("auto", strategy=...)`` path collides with the
    dispatcher's own ``strategy`` parameter, so the numeric strategy goes
    through the dedicated accessor method instead."""
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan, 1000.0]})
    assert df.miss.impute_auto(strategy="median")["a"].iloc[3] == 2.5
    assert df.miss.impute_auto(strategy="mean")["a"].iloc[3] == 251.5
