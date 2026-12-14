"""Edge coverage for the weighted hot-deck matcher (issue #69).

Covers the all-donors-missing matcher skip, the zero-range numeric
matcher branch, and the large-frame runtime warning.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from missingly.config import config
from missingly.hotdeck import impute_hotdeck_weighted


def test_weighted_hotdeck_skips_matchers_all_donors_missing():
    """A matcher column whose donors are all missing contributes nothing."""
    frame = pd.DataFrame({"t": [1.0, np.nan, 3.0], "m": [np.nan, 5.0, np.nan]})
    result = impute_hotdeck_weighted(frame, n_donors=1, random_state=0)
    assert result["t"].notna().all()
    assert result["t"].iloc[1] in {1.0, 3.0}


def test_weighted_hotdeck_zero_range_matcher():
    """A constant numeric matcher contributes zero distance."""
    frame = pd.DataFrame({"t": [1.0, np.nan, 3.0], "m": [7.0, 7.0, 7.0]})
    result = impute_hotdeck_weighted(frame, n_donors=2, random_state=0)
    assert result["t"].notna().all()
    assert result["t"].iloc[1] in {1.0, 3.0}


def test_weighted_hotdeck_warns_on_large_frame(monkeypatch):
    """The runtime warning fires above the configured row threshold."""
    monkeypatch.setattr(config, "large_df_threshold", 2)
    frame = pd.DataFrame({"t": [1.0, np.nan, 3.0], "m": [4.0, 5.0, 6.0]})
    with pytest.warns(UserWarning, match="may be slow"):
        impute_hotdeck_weighted(frame, n_donors=1, random_state=0)
