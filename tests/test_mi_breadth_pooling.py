"""Closed-form and structural tests for MI inference breadth (issue #79).

Every numeric expectation in this module is hand-derived in the surrounding
comments from the formulas documented in :mod:`missingly._mi_inference`, so the
tests are an independent check on the implementation rather than a snapshot of
its output.  Distributional/coverage claims live in
``tests/test_mi_breadth_simulation.py``.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from missingly import (
    barnard_rubin_df,
    composite_imputation_diagnostic,
    d1_mi_vs_reference,
    d2_between_variability,
    d3_imputation_sensitivity,
    mi_joint_wald_test,
    mi_t_inference,
    pool_linear_contrast,
    pool_model_results,
    pool_predictions,
)
from missingly._mi_inference import FAMILY_POOLING_VALIDITY
from missingly.mi import pool_linear_regression_results, pool_scalar_estimates


# ---------------------------------------------------------------------------
# Barnard-Rubin small-sample degrees of freedom
# ---------------------------------------------------------------------------


def test_barnard_rubin_hand_computed_m2():
    """m=2, ubar=1, b=1  ->  nu = (2-1)*(1 + 1/((1+1/2)*1))**2 = (5/3)**2.

    Derivation: (1 + 1/m) = 3/2, so (1 + 1/m)*b = 3/2; ubar / (3/2) = 2/3;
    1 + 2/3 = 5/3; (m-1) = 1; nu = (5/3)**2 = 25/9.
    """
    assert barnard_rubin_df(1.0, 1.0, 2) == pytest.approx(25.0 / 9.0, rel=1e-12)


def test_barnard_rubin_hand_computed_m3():
    """m=3, ubar=0.5, b=0.5  ->  nu = 2*(1 + 0.5/((4/3)*0.5))**2 = 2*(7/4)**2.

    Derivation: (1 + 1/m) = 4/3, (4/3)*0.5 = 2/3, 0.5/(2/3) = 3/4,
    1 + 3/4 = 7/4, (7/4)**2 = 49/16, times (m-1)=2 gives 49/8.
    """
    assert barnard_rubin_df(0.5, 0.5, 3) == pytest.approx(49.0 / 8.0, rel=1e-12)


def test_barnard_rubin_matches_conformance_case():
    """Cross-check against the rational oracle in test_statistical_conformance.

    estimates=[1,2,3], variances=[0.25,0.5,0.75] give ubar=0.5, b=1 and the
    conformance test pins df = 121/32; the standalone df function must agree.
    """
    result = pool_scalar_estimates([1.0, 2.0, 3.0], [0.25, 0.5, 0.75])
    assert barnard_rubin_df(result["u_bar"], result["b"], 3) == pytest.approx(
        result["df"], rel=1e-12
    )
    assert result["df"] == pytest.approx(121.0 / 32.0, rel=1e-12)


def test_barnard_rubin_zero_between_is_infinite():
    """b == 0 (identical estimates) gives infinite df."""
    assert barnard_rubin_df(0.25, 0.0, 5) == float("inf")


def test_barnard_rubin_zero_within_is_m_minus_one():
    """ubar == 0 but b > 0 degenerates to df = m - 1."""
    assert barnard_rubin_df(0.0, 1.0, 5) == pytest.approx(4.0)


def test_barnard_rubin_rejects_bad_input():
    """Fewer than 2 imputations or negative variances must fail loudly."""
    with pytest.raises(ValueError, match="requires at least"):
        barnard_rubin_df(1.0, 1.0, 1)
    with pytest.raises(ValueError, match="non-negative"):
        barnard_rubin_df(-1.0, 1.0, 5)


# ---------------------------------------------------------------------------
# t-based inference
# ---------------------------------------------------------------------------


def test_mi_t_inference_p_value_one_at_null():
    """When the estimate equals the null, the statistic is 0 and p is 1."""
    result = mi_t_inference(2.0, 0.25, 0.25, 5, null=2.0)
    assert result.t_stat == pytest.approx(0.0)
    assert result.p_value == pytest.approx(1.0)


def test_mi_t_inference_ci_contains_estimate():
    """The confidence interval is centred on (and contains) the estimate."""
    result = mi_t_inference(2.0, 0.25, 0.25, 5)
    assert result.ci_low < result.q_bar < result.ci_high
    # The interval is symmetric about the pooled estimate.
    assert (result.ci_high - result.q_bar) == pytest.approx(
        result.q_bar - result.ci_low
    )


def test_mi_t_inference_wider_ci_with_more_between_variance():
    """Larger between-imputation variance b must widen the interval."""
    narrow = mi_t_inference(2.0, 0.25, 0.05, 5)
    wide = mi_t_inference(2.0, 0.25, 0.5, 5)
    assert (wide.ci_high - wide.ci_low) > (narrow.ci_high - narrow.ci_low)


def test_mi_t_inference_infinite_df_uses_normal():
    """b == 0 gives infinite df and a normal-quantile critical value."""
    result = mi_t_inference(0.0, 1.0, 0.0, 5)
    assert result.df == float("inf")
    # t_stat is 0 here, so the normal and t branches agree on p == 1.
    assert result.p_value == pytest.approx(1.0)


def test_mi_t_inference_rejects_bad_level():
    """A confidence level outside (0, 1) must fail."""
    with pytest.raises(ValueError, match="level must be"):
        mi_t_inference(2.0, 0.25, 0.25, 5, level=0.0)
    with pytest.raises(ValueError, match="level must be"):
        mi_t_inference(2.0, 0.25, 0.25, 5, level=1.0)


# ---------------------------------------------------------------------------
# Joint Wald-style test
# ---------------------------------------------------------------------------


def test_joint_wald_hand_computed():
    """q=[2,0], cov=diag(0.04,0.04), null=0  ->  W = 2^2/0.04 = 100."""
    q = np.array([2.0, 0.0])
    cov = np.array([[0.04, 0.0], [0.0, 0.04]])
    result = mi_joint_wald_test(q, cov)
    assert result.statistic == pytest.approx(100.0, rel=1e-12)
    assert result.df == 2
    assert result.p_value == pytest.approx(float(stats.chi2.sf(100.0, 2)), rel=1e-12)


def test_joint_wald_null_is_pooled():
    """Testing the pooled estimate against itself gives W = 0 and p = 1."""
    q = np.array([2.0, -1.0])
    cov = np.array([[0.04, 0.01], [0.01, 0.04]])
    result = mi_joint_wald_test(q, cov, null=q)
    assert result.statistic == pytest.approx(0.0, abs=1e-12)
    assert result.p_value == pytest.approx(1.0)


def test_joint_wald_rejects_non_pd_and_bad_shapes():
    """Non-positive-definite cov and shape mismatches must fail."""
    with pytest.raises(ValueError, match="positive definite"):
        mi_joint_wald_test(np.array([1.0]), np.array([[-1.0]]))
    with pytest.raises(ValueError, match="incompatible"):
        mi_joint_wald_test(np.array([1.0, 2.0]), np.array([[0.04]]))


# ---------------------------------------------------------------------------
# Typed pooling protocol
# ---------------------------------------------------------------------------


def test_pool_model_results_matches_underlying():
    """The typed wrapper agrees with pool_linear_regression_results."""
    coefs = np.array([[1.0, 2.0], [1.2, 1.8]])
    cov0 = np.array([[0.04, 0.0], [0.0, 0.04]])
    covs = np.stack([cov0, cov0])
    typed = pool_model_results(coefs, covs, family="linear")
    plain = pool_linear_regression_results(coefs, covs)
    assert np.allclose(typed.q_bar, plain["coef_"])
    assert np.allclose(typed.t, plain["cov_"])
    assert typed.m == 2
    assert typed.family == "linear"


def test_pool_model_results_components_hand_computed():
    """m=2 case: q_bar=[1.1,1.9], t=[[0.07,-0.03],[-0.03,0.07]].

    Derivation: coefs=[[1,2],[1.2,1.8]] -> q_bar=[1.1,1.9]; diffs=[[-0.1,0.1],
    [0.1,-0.1]]; B = mean(outer)*m/(m-1) = [[0.01,-0.01],[-0.01,0.01]]*2 =
    [[0.02,-0.02],[-0.02,0.02]]; U_bar = 0.04*I; T = U_bar + 1.5*B =
    [[0.07,-0.03],[-0.03,0.07]].
    """
    coefs = np.array([[1.0, 2.0], [1.2, 1.8]])
    cov0 = np.array([[0.04, 0.0], [0.0, 0.04]])
    typed = pool_model_results(coefs, np.stack([cov0, cov0]), family="glm")
    assert np.allclose(typed.q_bar, [1.1, 1.9])
    assert np.allclose(typed.ubar, cov0)
    assert np.allclose(typed.b, [[0.02, -0.02], [-0.02, 0.02]])
    assert np.allclose(typed.t, [[0.07, -0.03], [-0.03, 0.07]])
    assert np.allclose(typed.se, np.sqrt([0.07, 0.07]))


def test_pool_model_results_excluded_family_raises():
    """Statistically indefensible families must raise, not fake pooling."""
    coefs = np.array([[1.0, 2.0], [1.1, 1.9]])
    cov0 = np.array([[0.04, 0.0], [0.0, 0.04]])
    covs = np.stack([cov0, cov0])
    for family in ("ordinal", "multinomial", "mixed", "gee", "survival"):
        with pytest.raises(ValueError, match="defensible"):
            pool_model_results(coefs, covs, family=family)


def test_pool_model_results_unknown_family_raises():
    """A family absent from the validity table must raise."""
    coefs = np.array([[1.0, 2.0], [1.1, 1.9]])
    cov0 = np.array([[0.04, 0.0], [0.0, 0.04]])
    with pytest.raises(ValueError, match="unknown family"):
        pool_model_results(coefs, np.stack([cov0, cov0]), family="not_a_family")


def test_family_validity_table_is_complete_and_consistent():
    """All seven families are documented and the valid/excluded split is right."""
    expected = {"linear", "glm", "ordinal", "multinomial", "mixed", "gee", "survival"}
    assert set(FAMILY_POOLING_VALIDITY) == expected
    for family, note in FAMILY_POOLING_VALIDITY.items():
        assert note.startswith("valid") or note.startswith("excluded"), family
    assert FAMILY_POOLING_VALIDITY["linear"].startswith("valid")
    assert FAMILY_POOLING_VALIDITY["glm"].startswith("valid")
    for family in ("ordinal", "multinomial", "mixed", "gee", "survival"):
        assert FAMILY_POOLING_VALIDITY[family].startswith("excluded")


# ---------------------------------------------------------------------------
# Linear contrasts
# ---------------------------------------------------------------------------


def test_pool_linear_contrast_hand_computed():
    """coefs=[[1,2],[3,4]], cov=0.04*I, c=[0,1]  ->  q=3, u=0.04, b=2, t=3.04.

    Derivation: per-imputation contrast c'beta = 2 and 4 with variance
    c'Uc = 0.04 each; q_bar = 3; u_bar = 0.04; b = var([2,4], ddof=1) = 2;
    t = 0.04 + 1.5*2 = 3.04.
    """
    coefs = np.array([[1.0, 2.0], [3.0, 4.0]])
    cov = 0.04 * np.eye(2)
    result = pool_linear_contrast(coefs, np.stack([cov, cov]), np.array([0.0, 1.0]))
    assert result["q_bar"] == pytest.approx(3.0)
    assert result["u_bar"] == pytest.approx(0.04)
    assert result["b"] == pytest.approx(2.0)
    assert result["t"] == pytest.approx(3.04)


def test_pool_linear_contrast_covariance_aware():
    """The contrast variance must use c'Uc, not just the diagonal."""
    coefs = np.array([[1.0, 2.0], [1.0, 2.0]])
    cov_a = np.array([[0.04, 0.02], [0.02, 0.04]])
    c = np.array([1.0, 1.0])
    # c'[0.04 0.02; 0.02 0.04]c = 0.04+0.04+2*0.02 = 0.12
    result = pool_linear_contrast(coefs, np.stack([cov_a, cov_a]), c)
    assert result["u_bar"] == pytest.approx(0.12)


def test_pool_linear_contrast_matrix_returns_arrays():
    """A 2-D contrast yields per-contrast arrays plus the contrast matrix."""
    coefs = np.array([[1.0, 2.0], [3.0, 4.0]])
    cov = 0.04 * np.eye(2)
    contrasts = np.array([[0.0, 1.0], [1.0, 0.0]])
    result = pool_linear_contrast(coefs, np.stack([cov, cov]), contrasts)
    assert np.allclose(result["q_bar"], [3.0, 2.0])
    assert np.allclose(result["contrasts"], contrasts)


def test_pool_linear_contrast_rejects_width_mismatch():
    """A contrast whose width != p must fail."""
    coefs = np.array([[1.0, 2.0], [3.0, 4.0]])
    cov = 0.04 * np.eye(2)
    with pytest.raises(ValueError, match="does not match"):
        pool_linear_contrast(coefs, np.stack([cov, cov]), np.array([1.0]))


# ---------------------------------------------------------------------------
# Prediction pooling
# ---------------------------------------------------------------------------


def test_pool_predictions_hand_computed():
    """preds=[[1,2],[1.2,1.8]], diag cov 0.04  ->  mean=[1.1,1.9], var=[0.07,0.07].

    Derivation: mean = [1.1, 1.9]; between = var([1,1.2],ddof=1)=0.02 and
    var([2,1.8],ddof=1)=0.02; within = 0.04; total = 0.04 + 1.5*0.02 = 0.07.
    """
    preds = np.array([[1.0, 2.0], [1.2, 1.8]])
    covs = np.array([[0.04, 0.04], [0.04, 0.04]])
    result = pool_predictions(preds, covs)
    assert np.allclose(result["mean"], [1.1, 1.9])
    assert np.allclose(result["between_var"], [0.02, 0.02])
    assert np.allclose(result["var"], [0.07, 0.07])
    assert np.allclose(result["se"], np.sqrt(0.07))


def test_pool_predictions_without_covariances_uses_between_only():
    """When pred_covariances is None the total is just the between term."""
    preds = np.array([[1.0, 2.0], [1.2, 1.8]])
    result = pool_predictions(preds, None)
    assert np.allclose(result["var"], result["between_var"])


def test_pool_predictions_full_covariance_uses_diagonal():
    """A 3-D pred_covariances contributes the diagonal of its mean.

    Derivation: diagonal of cov0 = [0.04, 0.09]; between = [0.02, 0.02];
    total = [0.04 + 1.5*0.02, 0.09 + 1.5*0.02] = [0.07, 0.12].
    """
    preds = np.array([[1.0, 2.0], [1.2, 1.8]])
    cov0 = np.array([[0.04, 0.01], [0.01, 0.09]])
    result = pool_predictions(preds, np.stack([cov0, cov0]))
    assert np.allclose(result["var"], [0.07, 0.12])


def test_pool_predictions_rejects_bad_shapes():
    """Non-2-D predictions and incompatible covariances must fail."""
    with pytest.raises(ValueError, match="dimensions"):
        pool_predictions(np.array([1.0, 2.0]), None)
    with pytest.raises(ValueError, match="must have shape"):
        pool_predictions(np.array([[1.0], [1.2]]), np.array([[0.04, 0.04]]))


# ---------------------------------------------------------------------------
# D1 / D2 / D3 diagnostics
# ---------------------------------------------------------------------------


def test_d1_zero_when_estimate_matches_reference():
    """Identical MI and reference estimates give a zero D1 statistic."""
    q = np.array([2.0, -1.0])
    cov = np.array([[0.04, 0.0], [0.0, 0.04]])
    result = d1_mi_vs_reference(q, q, cov)
    assert result.statistic == pytest.approx(0.0, abs=1e-12)
    assert result.p_value == pytest.approx(1.0)


def test_d2_hand_computed_when_between_equals_within():
    """B == U gives D2 = m - 1 (trace of the identity over p, times m-1).

    Derivation: U^{-1} B = I, trace(I) = p, so D2 = (m-1)*p/p = m-1.
    """
    q = np.array([2.0, -1.0])
    u = np.array([[0.04, 0.0], [0.0, 0.04]])
    result = d2_between_variability(q, u, u, 5)
    assert result.statistic == pytest.approx(4.0)
    assert result.p_value is None


def test_d3_hand_computed_single_pair():
    """coefs=[[1],[1.2]], q_bar=[1.1], cov=[[0.04]]  ->  D3 = (2/1)*0.25 = 0.5.

    Derivation: each (q_i - q_bar)^2 / 0.04 = 0.01/0.04 = 0.25; the max is
    0.25; the m/(m-1) = 2 correction gives 0.5.
    """
    coefs = np.array([[1.0], [1.2]])
    result = d3_imputation_sensitivity(coefs, np.array([1.1]), np.array([[0.04]]))
    assert result.statistic == pytest.approx(0.5)
    assert result.p_value is None


def test_composite_diagnostic_returns_d2_d3_and_optional_d1():
    """The composite returns D2 and D3, adding D1 only with a reference."""
    coefs = np.array([[1.0, 2.0], [1.1, 1.9]])
    cov0 = np.array([[0.04, 0.0], [0.0, 0.04]])
    covs = np.stack([cov0, cov0])
    without = composite_imputation_diagnostic(coefs, covs)
    assert set(without) == {"D2", "D3"}
    with_ref = composite_imputation_diagnostic(
        coefs, covs, q_reference=np.array([1.0, 2.0])
    )
    assert set(with_ref) == {"D1", "D2", "D3"}
