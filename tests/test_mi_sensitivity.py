"""Tests for MNAR sensitivity workflows (issue #79).

The tipping-point tests use constructions whose true tipping delta is
computable in closed form (a shifted column mean is an affine function of
``delta``), so the bisection search is checked against an exact expectation
rather than a snapshot.  Everything here is deterministic and fast.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from missingly._mi_sensitivity import (
    apply_pattern_offsets,
    compute_missingness_patterns,
    delta_adjust_frame,
    pattern_mixture_sensitivity,
    run_delta_sensitivity,
    tipping_point,
)


def _mean_frame() -> pd.DataFrame:
    """Return a small complete frame whose column mean is 2.5."""
    return pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0]})


# ---------------------------------------------------------------------------
# Delta adjustment
# ---------------------------------------------------------------------------


def test_delta_adjust_frame_additive_shifts_observed_only():
    """Additive delta shifts observed cells and leaves NaN cells missing."""
    frame = pd.DataFrame({"y": [1.0, 2.0, np.nan, 4.0]})
    adjusted = delta_adjust_frame(frame, "y", 1.0)
    assert adjusted["y"].tolist()[0] == pytest.approx(2.0)
    assert adjusted["y"].tolist()[1] == pytest.approx(3.0)
    assert pd.isna(adjusted["y"].tolist()[2])
    assert adjusted["y"].tolist()[3] == pytest.approx(5.0)


def test_delta_adjust_frame_multiplicative():
    """Multiplicative delta scales observed cells."""
    frame = _mean_frame()
    adjusted = delta_adjust_frame(frame, "y", 2.0, multiplicative=True)
    assert adjusted["y"].tolist() == [2.0, 4.0, 6.0, 8.0]


def test_delta_adjust_frame_rows_subset():
    """A row mask restricts the adjustment to selected rows."""
    frame = _mean_frame()
    adjusted = delta_adjust_frame(frame, "y", 1.0, rows=[True, False, True, False])
    assert adjusted["y"].tolist() == [2.0, 2.0, 4.0, 4.0]


def test_delta_adjust_frame_does_not_mutate_input():
    """The input frame is never modified; a copy is returned."""
    frame = _mean_frame()
    before = frame["y"].tolist()
    delta_adjust_frame(frame, "y", 5.0)
    assert frame["y"].tolist() == before


def test_delta_adjust_frame_rejects_bad_column():
    """A missing column raises ValueError and a non-numeric one TypeError."""
    frame = _mean_frame()
    with pytest.raises(ValueError, match="not present"):
        delta_adjust_frame(frame, "missing", 1.0)
    text_frame = pd.DataFrame({"y": ["a", "b"]})
    with pytest.raises(TypeError, match="numeric"):
        delta_adjust_frame(text_frame, "y", 1.0)


def test_delta_adjust_frame_rejects_bad_row_mask():
    """A row mask whose length differs from the frame must fail."""
    frame = _mean_frame()
    with pytest.raises(ValueError, match="same length"):
        delta_adjust_frame(frame, "y", 1.0, rows=[True, False])


def test_run_delta_sensitivity_estimate_path():
    """For a column mean the estimate path is the affine map mean + delta."""
    frame = _mean_frame()
    result = run_delta_sensitivity(
        frame, lambda d: float(d["y"].mean()), column="y", deltas=[0.0, 1.0, 2.0]
    )
    assert np.allclose(result.deltas, [0.0, 1.0, 2.0])
    assert np.allclose(result.estimates, [2.5, 3.5, 4.5])


def test_run_delta_sensitivity_rejects_empty_deltas():
    """An empty delta grid must fail."""
    frame = _mean_frame()
    with pytest.raises(ValueError, match="non-empty"):
        run_delta_sensitivity(
            frame, lambda d: float(d["y"].mean()), column="y", deltas=[]
        )


# ---------------------------------------------------------------------------
# Tipping-point search
# ---------------------------------------------------------------------------


def test_tipping_point_additive_analytic():
    """mean + delta > 3.0 flips at delta = 0.5 (true value 2.5 + delta)."""
    frame = _mean_frame()
    result = tipping_point(
        frame,
        lambda d: float(d["y"].mean()),
        lambda est: est > 3.0,
        column="y",
        delta_lo=-2.0,
        delta_hi=2.0,
    )
    assert result.converged
    assert result.tipping_delta == pytest.approx(0.5, abs=1e-6)


def test_tipping_point_multiplicative_analytic():
    """mean * delta > 3.0 flips at delta = 1.2 (true value 2.5 * delta)."""
    frame = _mean_frame()
    result = tipping_point(
        frame,
        lambda d: float(d["y"].mean()),
        lambda est: est > 3.0,
        column="y",
        delta_lo=0.5,
        delta_hi=2.0,
        multiplicative=True,
    )
    assert result.converged
    assert result.tipping_delta == pytest.approx(1.2, abs=1e-6)


def test_tipping_point_no_flip_returns_none():
    """When the conclusion never flips inside the bracket, report None."""
    frame = _mean_frame()
    result = tipping_point(
        frame,
        lambda d: float(d["y"].mean()),
        lambda est: est > 100.0,
        column="y",
        delta_lo=-2.0,
        delta_hi=2.0,
    )
    assert not result.converged
    assert result.tipping_delta is None
    assert result.iterations == 0


def test_tipping_point_rejects_bad_bracket():
    """delta_lo >= delta_hi or a non-positive tolerance must fail."""
    frame = _mean_frame()

    def analyze(d):
        return float(d["y"].mean())

    def conclusion(est):
        return est > 3.0

    with pytest.raises(ValueError, match="strictly less"):
        tipping_point(
            frame, analyze, conclusion, column="y", delta_lo=2.0, delta_hi=-2.0
        )
    with pytest.raises(ValueError, match="tolerance must be positive"):
        tipping_point(
            frame,
            analyze,
            conclusion,
            column="y",
            delta_lo=-2.0,
            delta_hi=2.0,
            tolerance=0.0,
        )


# ---------------------------------------------------------------------------
# Pattern-mixture sensitivity
# ---------------------------------------------------------------------------


def _pattern_frame() -> pd.DataFrame:
    """Return a frame with three distinct missingness patterns."""
    return pd.DataFrame(
        {
            "x": [1.0, np.nan, 3.0],
            "z": [np.nan, 2.0, 3.0],
            "y": [10.0, 20.0, 30.0],
        }
    )


def test_compute_missingness_patterns():
    """Each row is labelled by the sorted tuple of its missing columns."""
    patterns = compute_missingness_patterns(_pattern_frame())
    assert list(patterns) == [("z",), ("x",), ()]


def test_apply_pattern_offsets_shifts_matching_patterns_only():
    """Only rows whose pattern is in the mapping receive the offset."""
    frame = _pattern_frame()
    adjusted = apply_pattern_offsets(frame, "y", {("z",): 100.0})
    assert adjusted["y"].tolist() == [110.0, 20.0, 30.0]


def test_apply_pattern_offsets_leaves_unmatched_unchanged():
    """Rows whose pattern is absent from the mapping are untouched."""
    frame = _pattern_frame()
    adjusted = apply_pattern_offsets(frame, "y", {("nonexistent",): 100.0})
    assert adjusted["y"].tolist() == [10.0, 20.0, 30.0]


def test_pattern_mixture_sensitivity_end_to_end():
    """Offsets of +100 on pattern ('z',) move the mean of y to 160/3."""
    frame = _pattern_frame()
    result = pattern_mixture_sensitivity(
        frame,
        lambda d: float(d["y"].mean()),
        column="y",
        pattern_offsets={("z",): 100.0},
    )
    assert result == pytest.approx(160.0 / 3.0)


def test_apply_pattern_offsets_rejects_bad_column():
    """A missing column must fail."""
    frame = _pattern_frame()
    with pytest.raises(ValueError, match="not present"):
        apply_pattern_offsets(frame, "missing", {("z",): 1.0})
