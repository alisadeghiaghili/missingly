"""Coverage-oriented tests for the multiple-imputation modules (issue #69).

These tests exercise the reachable error paths, degenerate edge cases and
contract guards of the MI modules that the functional test suite does not
reach:

* :mod:`missingly._mi_io` — input-type guards, suffix/collision validation,
  round-trip consistency failures and provenance-manifest guards.
* :mod:`missingly.mi` — finiteness guards and the zero-within-variance
  degenerate branch of Rubin's scalar pooling rules.
* :mod:`missingly._mi_inference` — finiteness/positive-definiteness guards,
  shape-incompatibility errors, the typed ``PooledModelResult.joint_test``
  entry point and the Meng-Cox D1/D2/D3 diagnostic guards.
* :mod:`missingly.mi_contracts` — duplicate-index, empty/duplicate column and
  ``MIData``/``ImputationResult`` construction guards.
* :mod:`missingly._mi_sensitivity` — the DataFrame boundary guard.

All tests are deterministic, fast, and require no external tools or
simulation loops.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from missingly._mi_inference import (
    JointWaldResult,
    d1_mi_vs_reference,
    d2_between_variability,
    d3_imputation_sensitivity,
    mi_joint_wald_test,
    pool_linear_contrast,
    pool_model_results,
    pool_predictions,
)
from missingly._mi_io import (
    from_long_format,
    from_wide_format,
    mi_provenance,
    to_long_format,
    to_wide_format,
    validate_mi_roundtrip,
    verify_mi_provenance,
)
from missingly._mi_sensitivity import compute_missingness_patterns
from missingly.mi import pool_linear_regression_results, pool_scalar_estimates
from missingly.mi_contracts import (
    ImputationPlan,
    ImputationResult,
    MIData,
    MissingnessSchema,
)


# ---------------------------------------------------------------------------
# Shared fixtures-as-helpers (plain functions; deterministic, no randomness)
# ---------------------------------------------------------------------------


def _two_frames() -> list[pd.DataFrame]:
    """Return a minimal two-imputation MI object with numeric columns."""
    first = pd.DataFrame({"x": [1.0, 2.0]})
    second = pd.DataFrame({"x": [3.0, 4.0]})
    return [first, second]


def _contracts_frame() -> pd.DataFrame:
    """Return a small incomplete frame with an unambiguous index."""
    return pd.DataFrame({"age": [20.0, np.nan], "group": ["a", "b"]}, index=[10, 20])


def _completed_chain(age_second: float) -> pd.DataFrame:
    """Return a completed chain filling the missing ``age`` cell."""
    return pd.DataFrame(
        {"age": [20.0, age_second], "group": ["a", "b"]}, index=[10, 20]
    )


# ---------------------------------------------------------------------------
# missingly._mi_io — input-type guards
# ---------------------------------------------------------------------------


def test_mi_io_rejects_non_sequence_dfs() -> None:
    """Stacking/wide-export reject objects that are not sequences of frames."""
    with pytest.raises(TypeError, match="sequence of pandas DataFrames"):
        to_long_format(42)
    with pytest.raises(TypeError, match="sequence of pandas DataFrames"):
        to_wide_format({"x": [1.0]})


def test_mi_io_long_format_rejects_non_string_id_column() -> None:
    """The long-format identifier column name must be a string."""
    with pytest.raises(TypeError, match="id_column must be a string"):
        to_long_format(_two_frames(), id_column=7)


def test_mi_io_from_long_format_type_guards() -> None:
    """Splitting long format validates the frame type and the id-column type."""
    long_df = to_long_format(_two_frames())
    with pytest.raises(TypeError, match="long_df must be a pandas DataFrame"):
        from_long_format([1, 2])
    with pytest.raises(TypeError, match="id_column must be a string"):
        from_long_format(long_df, id_column=7)


def test_mi_io_wide_format_type_guards() -> None:
    """Wide export/import validate the template type and the frame type."""
    with pytest.raises(TypeError, match="suffix_template must be a string"):
        to_wide_format(_two_frames(), suffix_template=7)
    with pytest.raises(TypeError, match="wide_df must be a pandas DataFrame"):
        from_wide_format("not-a-frame", n_imputations=2)


def test_mi_io_wide_format_constant_suffix_template_collides() -> None:
    """A template without an ``{index}`` placeholder makes column names collide."""
    with pytest.raises(
        ValueError, match=r"generated wide column name 'x\.imp' collides"
    ):
        to_wide_format(_two_frames(), suffix_template=".imp")


def test_mi_io_from_wide_format_accepts_explicit_suffixes() -> None:
    """Explicit per-imputation suffixes reconstruct the original frames."""
    wide = to_wide_format(_two_frames())
    frames = from_wide_format(wide, suffixes=[".imp0", ".imp1"])
    assert [frame["x"].tolist() for frame in frames] == [[1.0, 2.0], [3.0, 4.0]]


def test_mi_io_from_wide_format_rejects_empty_suffix_selection() -> None:
    """At least one imputation suffix is required to split wide format."""
    wide = to_wide_format(_two_frames())
    with pytest.raises(ValueError, match="at least one imputation suffix"):
        from_wide_format(wide, n_imputations=0)
    with pytest.raises(ValueError, match="at least one imputation suffix"):
        from_wide_format(wide, suffixes=[])


# ---------------------------------------------------------------------------
# missingly._mi_io — round-trip consistency validation
# ---------------------------------------------------------------------------


def test_mi_io_roundtrip_detects_lost_imputations_for_empty_frames() -> None:
    """Frames with zero rows carry no identifier values, so the long round
    trip loses every imputation and the count check must catch it."""
    empty = pd.DataFrame({"x": pd.Series([], dtype=float)})
    with pytest.raises(
        ValueError, match="round-trip changed the number of imputations: 2 -> 0"
    ):
        validate_mi_roundtrip([empty, empty.copy()], kind="long")


def test_mi_io_roundtrip_wraps_comparison_failure(monkeypatch) -> None:
    """Well-formed MI objects always round-trip exactly, so the failure-wrapping
    branch is only reachable by injecting a failing comparator; the wrapper must
    surface it as a ``ValueError`` naming the affected imputation."""

    def always_mismatch(original, reconstructed) -> None:
        """Stub comparator: every frame comparison fails."""
        assert original.shape != reconstructed.shape, f"{original.shape}"

    monkeypatch.setattr(pd.testing, "assert_frame_equal", always_mismatch)
    with pytest.raises(ValueError, match="round-trip mismatch for imputation 0"):
        validate_mi_roundtrip(_two_frames(), kind="long")


# ---------------------------------------------------------------------------
# missingly._mi_io — provenance guards
# ---------------------------------------------------------------------------


def test_mi_provenance_rejects_non_string_operation() -> None:
    """The provenance operation name must be a string."""
    with pytest.raises(TypeError, match="operation must be a string"):
        mi_provenance(_two_frames(), 42)


def test_verify_mi_provenance_type_and_key_guards() -> None:
    """Verification requires a mapping manifest carrying the object digest."""
    frames = _two_frames()
    with pytest.raises(TypeError, match="manifest must be a mapping"):
        verify_mi_provenance(frames, ["not", "a", "mapping"])
    with pytest.raises(ValueError, match="manifest must contain 'mi_object_sha256'"):
        verify_mi_provenance(frames, {"operation": "impute_mice"})


# ---------------------------------------------------------------------------
# missingly.mi — Rubin scalar pooling guards and degenerate branch
# ---------------------------------------------------------------------------


def test_pool_scalar_estimates_rejects_non_finite_estimates() -> None:
    """Estimates containing NaN/inf are refused before pooling."""
    with pytest.raises(ValueError, match="estimates must contain only finite values"):
        pool_scalar_estimates([1.0, np.nan], [0.1, 0.1])


def test_pool_scalar_estimates_rejects_non_finite_variances() -> None:
    """Variances containing NaN/inf are refused before pooling."""
    with pytest.raises(ValueError, match="variances must contain only finite values"):
        pool_scalar_estimates([1.0, 2.0], [0.1, np.inf])


def test_pool_scalar_estimates_rejects_negative_variances() -> None:
    """Negative variances are statistically meaningless and refused."""
    with pytest.raises(ValueError, match="variances must be non-negative"):
        pool_scalar_estimates([1.0, 2.0], [0.1, -0.5])


def test_pool_scalar_estimates_zero_within_variance_degenerates() -> None:
    """Zero within-variance with differing estimates degenerates to r=inf,
    df=m-1, lambda=1 and fmi=1 (the u_bar == 0 branch)."""
    result = pool_scalar_estimates([1.0, 2.0], [0.0, 0.0])
    assert result["r"] == float("inf")
    assert result["df"] == 1.0
    assert result["lambda"] == 1.0
    assert result["fmi"] == 1.0


def test_pool_linear_regression_results_rejects_2d_covs() -> None:
    """Per-imputation covariances must be a 3-D (m, p, p) stack."""
    coefs = np.array([[1.0, 2.0], [1.2, 1.8]])
    with pytest.raises(ValueError, match="covs must be a 3-D array"):
        pool_linear_regression_results(coefs, np.zeros((2, 2)))


def test_pool_linear_regression_results_rejects_non_finite_coefs() -> None:
    """Coefficients containing NaN are refused before covariance pooling."""
    coefs = np.array([[1.0, 2.0], [1.2, np.nan]])
    cov0 = np.array([[0.04, 0.0], [0.0, 0.04]])
    with pytest.raises(ValueError, match="coefs must contain only finite values"):
        pool_linear_regression_results(coefs, np.stack([cov0, cov0]))


# ---------------------------------------------------------------------------
# missingly._mi_inference — finiteness and positive-definiteness guards
# ---------------------------------------------------------------------------


def test_joint_wald_test_rejects_non_finite_covariance() -> None:
    """A covariance matrix with non-finite entries is refused."""
    with pytest.raises(ValueError, match="cov must contain only finite values"):
        mi_joint_wald_test(np.array([2.0]), np.array([[np.nan]]))


def test_joint_wald_test_rejects_asymmetric_covariance() -> None:
    """An asymmetric covariance matrix is refused as not positive definite."""
    cov = np.array([[1.0, 2.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="cov must be symmetric"):
        mi_joint_wald_test(np.array([1.0, 2.0]), cov)


def test_joint_wald_test_rejects_mismatched_null_length() -> None:
    """The null vector must match the dimension of the coefficient vector."""
    cov = np.eye(2) * 0.04
    with pytest.raises(ValueError, match="null must match the length of q_bar"):
        mi_joint_wald_test(np.array([2.0, 3.0]), cov, null=np.array([1.0]))


def test_pooled_model_result_wald_test_entry_point() -> None:
    """The typed PooledModelResult.wald_test delegates to the joint Wald
    test, with and without an explicit null vector."""
    coefs = np.array([[1.0, 2.0], [1.2, 1.8]])
    cov0 = np.array([[0.04, 0.01], [0.01, 0.04]])
    pooled = pool_model_results(
        coefs,
        np.stack([cov0, cov0]),
        family="linear",
        parameter_names=("a", "b"),
    )
    joint = pooled.wald_test()
    assert isinstance(joint, JointWaldResult)
    assert joint.df == 2
    shifted = pooled.wald_test(null=np.array([1.1, 1.9]))
    assert shifted.statistic == pytest.approx(0.0, abs=1e-12)
    assert shifted.p_value == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# missingly._mi_inference — contrast and prediction shape guards
# ---------------------------------------------------------------------------


def test_pool_linear_contrast_rejects_inconsistent_covs_shape() -> None:
    """The covariance stack must match the coefficient dimensions."""
    coefs = np.array([[1.0, 2.0], [1.0, 2.0]])
    covs = np.zeros((2, 2, 3))
    with pytest.raises(ValueError, match="covs shape is inconsistent with coefs"):
        pool_linear_contrast(coefs, covs, np.array([0.0, 1.0]))


def test_pool_linear_contrast_rejects_wrong_contrast_width() -> None:
    """A stacked contrast matrix must have one column per coefficient."""
    coefs = np.array([[1.0, 2.0], [1.0, 2.0]])
    cov0 = np.array([[0.04, 0.0], [0.0, 0.04]])
    contrast = np.zeros((2, 3))
    with pytest.raises(ValueError, match="contrast width 3 does not match"):
        pool_linear_contrast(coefs, np.stack([cov0, cov0]), contrast)


def test_pool_predictions_rejects_full_covariance_shape_mismatch() -> None:
    """A full covariance stack must have shape (m, n, n)."""
    predictions = np.array([[1.0, 2.0, 3.0], [1.2, 1.8, 2.2]])
    covs = np.zeros((2, 3, 4))
    with pytest.raises(ValueError, match="full pred_covariances must have shape"):
        pool_predictions(predictions, covs)


def test_pool_predictions_rejects_non_matrix_covariances() -> None:
    """Prediction covariances must be 2-D (diagonal) or 3-D (full)."""
    predictions = np.array([[1.0, 2.0, 3.0], [1.2, 1.8, 2.2]])
    with pytest.raises(ValueError, match="pred_covariances must be 2-D"):
        pool_predictions(predictions, np.zeros(2))


# ---------------------------------------------------------------------------
# missingly._mi_inference — Meng-Cox D1/D2/D3 diagnostic guards
# ---------------------------------------------------------------------------


def test_d1_rejects_mismatched_reference_length() -> None:
    """q_reference must have the same length as q_bar."""
    with pytest.raises(ValueError, match="q_reference must match the length of q_bar"):
        d1_mi_vs_reference(np.array([2.0]), np.array([1.0, 2.0]), np.array([[0.04]]))


def test_d1_rejects_incompatible_total_covariance() -> None:
    """total_cov must be square with one dimension per coefficient."""
    with pytest.raises(ValueError, match="total_cov shape is incompatible with q_bar"):
        d1_mi_vs_reference(
            np.array([2.0, 3.0]), np.array([1.0, 2.0]), np.array([[0.04]])
        )


def test_d2_rejects_mismatched_covariance_shapes() -> None:
    """between_cov and within_cov must both be (p, p)."""
    with pytest.raises(
        ValueError, match="between_cov and within_cov must both have shape"
    ):
        d2_between_variability(
            np.array([1.0, 2.0]), np.array([[0.04]]), np.array([[0.04]]), 5
        )


def test_d3_rejects_mismatched_q_bar_width() -> None:
    """q_bar must have one entry per coefficient."""
    coefs = np.array([[1.0, 2.0], [1.1, 1.9]])
    cov = np.array([[0.04, 0.0], [0.0, 0.04]])
    with pytest.raises(ValueError, match="q_bar must match the coefficient width"):
        d3_imputation_sensitivity(coefs, np.array([1.0]), cov)


def test_d3_rejects_incompatible_total_covariance() -> None:
    """total_cov must be square with one dimension per coefficient."""
    coefs = np.array([[1.0, 2.0], [1.1, 1.9]])
    with pytest.raises(ValueError, match="total_cov shape is incompatible with coefs"):
        d3_imputation_sensitivity(coefs, np.array([1.0, 2.0]), np.zeros((3, 3)))


# ---------------------------------------------------------------------------
# missingly.mi_contracts — structural contract guards
# ---------------------------------------------------------------------------


def test_schema_validate_frame_rejects_duplicate_index_labels() -> None:
    """A candidate frame with ambiguous (duplicate) index labels is refused."""
    schema = MissingnessSchema.from_dataframe(_contracts_frame())
    duplicated = _contracts_frame()
    duplicated.index = pd.Index([10, 10])
    with pytest.raises(ValueError, match="must not have duplicate index labels"):
        schema.validate_frame(duplicated)


def test_schema_constructor_rejects_empty_or_duplicate_columns() -> None:
    """Column tuples must be non-empty and duplicate-free."""
    with pytest.raises(ValueError, match="columns must not be empty"):
        MissingnessSchema((), (), pd.Index([]), pd.DataFrame())
    mask = pd.DataFrame({"x": [False, False]}, index=[0, 1])
    with pytest.raises(ValueError, match="columns must not contain duplicates"):
        MissingnessSchema(("x", "x"), ("float64", "float64"), pd.Index([0, 1]), mask)


def test_mi_data_rejects_non_tuple_or_miscounted_imputations() -> None:
    """MIData requires a tuple with exactly one frame per planned imputation."""
    frame = _contracts_frame()
    schema = MissingnessSchema.from_dataframe(frame)
    plan = ImputationPlan({"age": "pmm"}, 2, 5, (101, 202))
    chains = [_completed_chain(30.0), _completed_chain(31.0)]
    with pytest.raises(ValueError, match="imputations must be a tuple"):
        MIData(frame, schema, plan, chains)
    with pytest.raises(ValueError, match="imputations must be a tuple"):
        MIData(frame, schema, plan, (_completed_chain(30.0),))


def test_imputation_result_rejects_non_mi_data() -> None:
    """ImputationResult requires a MIData boundary object."""
    with pytest.raises(TypeError, match="data must be MIData"):
        ImputationResult(object())


# ---------------------------------------------------------------------------
# missingly._mi_sensitivity — DataFrame boundary guard
# ---------------------------------------------------------------------------


def test_sensitivity_frame_guard_rejects_non_dataframe() -> None:
    """Pattern diagnostics refuse inputs that are not pandas DataFrames."""
    with pytest.raises(TypeError, match="frame must be a pandas DataFrame"):
        compute_missingness_patterns("not-a-frame")
