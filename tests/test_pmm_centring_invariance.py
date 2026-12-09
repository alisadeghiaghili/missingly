"""W-05 / F-003: PMM imputation must be centring-invariant.

``impute_pmm`` fills missing values by copying observed donor values, so which
donor is chosen must not depend on an arbitrary affine re-parameterisation of
the predictor (e.g. centring it).  The audit flagged this as an *unverified*
critical (F-003); it is now reproduced and pinned here as the red test for the
fix.

The bug: the recipient score mixes a posterior-drawn slope with a *fixed*
intercept (``X_miss @ coef_draw + model.intercept_``), while donor scores are
point predictions.  Centring the predictor shifts the recipient score by the
random term ``mean @ (coef_ - coef_draw)``, changing donor selection and thus
the imputed values.
"""

import numpy as np
import pandas as pd
import pytest

from missingly.impute import impute_pmm

# F-003 is a confirmed critical (centring-dependent PMM).  These tests are the
# red phase of W-05; strict=True so that once the fix lands the XPASS forces
# removal of this marker.  Tracked in
# engineering-docs/missingly/docs/PLAN-2026-12-execution-worklist.md (W-05).
_F003 = pytest.mark.xfail(
    reason="F-003: PMM depends on predictor centring; fix tracked in W-05",
    strict=True,
)


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 60
    x = rng.normal(size=n) * 5 + 100  # large, non-zero mean
    y = 2.0 * x + rng.normal(scale=1.0, size=n)
    frame = pd.DataFrame({"x": x, "y": y})
    frame.loc[frame.sample(frac=0.2, random_state=1).index, "y"] = np.nan
    return frame


@_F003
def test_pmm_imputed_values_are_centring_invariant():
    base = _frame()
    centred = base.copy()
    centred["x"] = centred["x"] - centred["x"].mean()

    original = impute_pmm(base.copy(), max_iter=5, random_state=42)["y"]
    shifted = impute_pmm(centred, max_iter=5, random_state=42)["y"]

    missing = base["y"].isna()
    np.testing.assert_allclose(
        original[missing].to_numpy(),
        shifted[missing].to_numpy(),
        atol=1e-9,
        err_msg="PMM imputed values depend on predictor centring (F-003)",
    )


@_F003
def test_pmm_imputed_values_are_shift_invariant_for_predictor():
    # A constant shift (not just centring) must also leave the imputed values
    # unchanged, since they are copies of observed y.
    base = _frame()
    shifted_frame = base.copy()
    shifted_frame["x"] = shifted_frame["x"] + 1000.0

    before = impute_pmm(base.copy(), max_iter=5, random_state=7)["y"]
    after = impute_pmm(shifted_frame, max_iter=5, random_state=7)["y"]

    missing = base["y"].isna()
    np.testing.assert_allclose(
        before[missing].to_numpy(),
        after[missing].to_numpy(),
        atol=1e-9,
        err_msg="PMM imputed values depend on a constant predictor shift (F-003)",
    )
