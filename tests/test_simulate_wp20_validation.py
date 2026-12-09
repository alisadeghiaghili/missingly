"""WP-20: validation guards for the simulate_* family.

These tests are the red phase of W-02 in
engineering-docs/missingly/docs/PLAN-2026-12-execution-worklist.md:

* ``simulate_mnar`` must reject incomplete input frames like its siblings.
* ``simulate_mixed`` must validate step specs (numeric driver/target,
  required keys, seed type) instead of silently degenerating or crashing
  with opaque errors.
"""

import numpy as np
import pandas as pd
import pytest

from missingly.exceptions import InvalidSeedError
from missingly.simulate import (
    simulate_mar,
    simulate_mcar,
    simulate_mixed,
    simulate_mnar,
)


def _complete_frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "x": rng.normal(size=40),
            "y": rng.normal(size=40),
            "flag": rng.integers(0, 2, size=40).astype(float),
        }
    )


# ---------------------------------------------------------------------------
# simulate_mnar completeness guard
# ---------------------------------------------------------------------------


def test_simulate_mnar_rejects_incomplete_frame():
    frame = _complete_frame()
    frame.loc[0, "y"] = np.nan
    with pytest.raises(ValueError, match="complete DataFrame"):
        simulate_mnar(frame, 0.2, target_col="y", random_state=0)


def test_simulate_mnar_guard_matches_sibling_behaviour():
    # simulate_mar and simulate_mcar already raise the same way; mnar must too.
    frame = _complete_frame()
    frame.loc[1, "x"] = np.nan
    with pytest.raises(ValueError, match="complete DataFrame"):
        simulate_mar(frame, 0.2, target_col="y", predictor_col="x")
    with pytest.raises(ValueError, match="complete DataFrame"):
        simulate_mcar(frame, 0.2)
    with pytest.raises(ValueError, match="complete DataFrame"):
        simulate_mnar(frame, 0.2, target_col="y")


# ---------------------------------------------------------------------------
# simulate_mixed step validation
# ---------------------------------------------------------------------------


def test_mixed_mar_step_with_string_predictor_raises():
    frame = _complete_frame()
    frame["cat"] = ["a", "b"] * 20
    with pytest.raises(ValueError, match="numeric"):
        simulate_mixed(
            frame,
            [
                {
                    "mechanism": "mar",
                    "frac": 0.2,
                    "target_col": "y",
                    "predictor_col": "cat",
                }
            ],
            random_state=0,
        )


def test_mixed_mnar_step_with_non_numeric_target_raises():
    frame = _complete_frame()
    frame["cat"] = ["a", "b"] * 20
    with pytest.raises(ValueError, match="numeric"):
        simulate_mixed(
            frame,
            [{"mechanism": "mnar", "frac": 0.2, "target_col": "cat"}],
            random_state=0,
        )


def test_mixed_mar_step_missing_predictor_col_raises_value_error():
    frame = _complete_frame()
    with pytest.raises(ValueError, match="predictor_col"):
        simulate_mixed(
            frame,
            [{"mechanism": "mar", "frac": 0.2, "target_col": "y"}],
            random_state=0,
        )


def test_mixed_step_missing_target_col_raises_value_error():
    frame = _complete_frame()
    with pytest.raises(ValueError, match="target_col"):
        simulate_mixed(
            frame,
            [{"mechanism": "mnar", "frac": 0.2, "predictor_col": "x"}],
            random_state=0,
        )


def test_mixed_step_unknown_column_raises_value_error():
    frame = _complete_frame()
    with pytest.raises(ValueError, match="not found"):
        simulate_mixed(
            frame,
            [{"mechanism": "mnar", "frac": 0.2, "target_col": "nope"}],
            random_state=0,
        )


def test_mixed_rejects_boolean_seed():
    frame = _complete_frame()
    with pytest.raises(InvalidSeedError):
        simulate_mixed(
            frame,
            [{"mechanism": "mcar", "frac": 0.2}],
            random_state=True,
        )


def test_mixed_rejects_generator_seed():
    frame = _complete_frame()
    with pytest.raises(InvalidSeedError):
        simulate_mixed(
            frame,
            [{"mechanism": "mcar", "frac": 0.2}],
            random_state=np.random.default_rng(0),
        )


def test_mixed_valid_run_still_works_and_is_reproducible():
    frame = _complete_frame()
    specs = [
        # columns=None: MCAR step skips the MAR driver 'x' automatically.
        {"mechanism": "mcar", "frac": 0.1},
        {"mechanism": "mar", "frac": 0.2, "target_col": "y", "predictor_col": "x"},
        {"mechanism": "mnar", "frac": 0.15, "target_col": "flag"},
    ]
    a = simulate_mixed(frame, specs, random_state=7)
    b = simulate_mixed(frame, specs, random_state=7)
    pd.testing.assert_frame_equal(a, b)
    assert a.isna().sum().sum() > 0


def test_mixed_mar_driver_protected_from_mnar_step():
    # Regression guard: a later MNAR step may not blank a MAR driver.
    frame = _complete_frame()
    with pytest.raises(ValueError, match="predictor_col"):
        simulate_mixed(
            frame,
            [
                {
                    "mechanism": "mar",
                    "frac": 0.2,
                    "target_col": "y",
                    "predictor_col": "flag",
                },
                {"mechanism": "mnar", "frac": 0.2, "target_col": "flag"},
            ],
            random_state=0,
        )
