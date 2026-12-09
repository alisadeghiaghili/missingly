"""W-12: Little's MCAR test must keep distinct missing patterns distinct on wide frames.

``mcar_test`` encodes each row's missing pattern as an int64 bitmask
(``2 ** np.arange(d)``).  At 63+ columns the high powers wrap (``2**63`` becomes
negative, ``2**64`` and beyond become ``0``), so rows whose patterns differ only
in those high columns silently collapse to one pattern.  That undercounts
``missing_patterns`` and corrupts the chi-square statistic and degrees of
freedom — a silent wrong result for wide frames.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from missingly.diagnostics import mcar_test


def _wide_frame(n: int = 120, d: int = 66) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(n, d)), columns=[f"c{i}" for i in range(d)])
    # Two rows missing in exactly one *high* column each (powers 2**64, 2**65
    # wrap to 0 under int64), plus the all-present pattern => 3 distinct
    # patterns that the buggy encoding merges into one.
    df.iloc[0, d - 2] = np.nan
    df.iloc[1, d - 1] = np.nan
    return df


def test_mcar_test_counts_distinct_patterns_on_wide_frame():
    df = _wide_frame()
    result = mcar_test(df)
    # all-present, missing c64, missing c65 -> three distinct patterns.
    assert result["missing_patterns"] == 3


def test_mcar_test_wide_frame_p_value_is_finite():
    df = _wide_frame()
    result = mcar_test(df)
    # A sane chi-square/df/p-value rather than a degenerate merged-pattern result.
    assert result["df"] >= 0
    assert 0.0 <= result["p_value"] <= 1.0


def test_mcar_test_converges_on_large_scale_data():
    """W-12: the EM tolerance must be reachable on large-scale (dollar) data.

    Observed-data EM used a purely absolute convergence tolerance.  For
    large-magnitude parameters (income ~1e6, variance ~1e10) the float64 noise
    floor of the parameter change (~1e-6) sits above any small absolute tol, so
    EM spun to ``max_iter`` and ``mcar_test`` raised ``RuntimeError`` on
    ordinary dollar-scale data.  The effective tolerance is now raised to the
    noise floor so convergence stays reachable.
    """
    rng = np.random.default_rng(0)
    n, d = 120, 5
    data = rng.normal(loc=1e6, scale=1e5, size=(n, d))
    df = pd.DataFrame(data, columns=[f"c{i}" for i in range(d)])
    df.iloc[rng.choice(n, 25, replace=False), 0] = np.nan
    result = mcar_test(df)  # must converge, not raise RuntimeError
    assert 0.0 <= result["p_value"] <= 1.0
