"""Mechanism edge coverage for the simulation helpers (issue #69).

Covers the raw-step guards that ``simulate_mixed`` reaches: invalid frac,
exhausted columns, unknown targets/predictors, and the missing-predictor
contract of the raw MAR helper.
"""

from __future__ import annotations

import pandas as pd
import pytest

from missingly.simulate import _simulate_mar_raw, simulate_mixed


def _frame():
    """Return a small complete numeric frame."""
    return pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0],
            "b": [5.0, 6.0, 7.0, 8.0],
        }
    )


def test_mixed_mcar_step_rejects_invalid_frac():
    """The raw MCAR step validates frac even inside a mixture."""
    with pytest.raises(ValueError, match="frac must be in"):
        simulate_mixed(
            _frame(),
            [{"mechanism": "mcar", "columns": ["a"], "frac": 1.5}],
            random_state=0,
        )


def test_mixed_mcar_step_skips_exhausted_columns():
    """A column already fully blanked is skipped without error."""
    result = simulate_mixed(
        _frame(),
        [
            {"mechanism": "mcar", "columns": ["a"], "frac": 0.9},
            {"mechanism": "mcar", "columns": ["a"], "frac": 0.5},
        ],
        random_state=0,
    )
    assert result["a"].isna().all()
    assert result["b"].notna().all()


def test_mixed_mar_step_rejects_unknown_target():
    """A MAR step naming a missing target column fails explicitly."""
    with pytest.raises(ValueError, match="target_col 'ghost' not found"):
        simulate_mixed(
            _frame(),
            [
                {
                    "mechanism": "mar",
                    "target_col": "ghost",
                    "predictor_col": "b",
                }
            ],
            random_state=0,
        )


def test_mar_raw_requires_predictor_col():
    """The raw MAR helper refuses a step without a driver column."""
    with pytest.raises(ValueError, match="requires a 'predictor_col'"):
        _simulate_mar_raw(_frame(), target_col="a")


def test_mixed_mar_step_rejects_unknown_predictor():
    """A MAR step naming a missing predictor column fails explicitly."""
    with pytest.raises(ValueError, match="predictor_col 'ghost' not found"):
        simulate_mixed(
            _frame(),
            [
                {
                    "mechanism": "mar",
                    "target_col": "a",
                    "predictor_col": "ghost",
                }
            ],
            random_state=0,
        )
