"""Engine-mechanics tests for the FCS engine (issue #71).

These tests pin the execution-control contracts of
:func:`missingly._fcs.impute_fcs`: where-mask semantics (observed cells are
never touched), visit sequence, predictor matrix, bounds, convergence flag
and warning, seed determinism, ``n_imputations`` independence, the typed
``return_result`` contract, and the degenerate-dtype paths.  Statistical
recovery of the conditional models is tested in ``test_fcs_contracts.py``;
simulation-study evidence lives in ``test_fcs_simulation.py``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import missingly
from missingly._fcs import impute_fcs
from missingly.diagnostics import mice_convergence
from missingly.exceptions import (
    ConfigurationError,
    ImputationError,
    InsufficientDataError,
    InvalidSeedError,
    UnsupportedDtypeError,
)
from missingly.mice import _chain_seeds


def _mixed_frame(n: int = 150, seed: int = 0, missing_frac: float = 0.2):
    """Return a mixed-dtype frame with MCAR missing cells in four columns."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = 1.5 * x + rng.normal(scale=1.0, size=n)
    b = np.where(x > 0, "yes", "no").astype(object)
    g = pd.Categorical(
        np.where(x < -0.5, "low", np.where(x < 0.5, "mid", "high")),
        categories=["low", "mid", "high"],
        ordered=True,
    )
    cat = rng.choice(["red", "green", "blue"], n).astype(object)
    frame = pd.DataFrame({"x": x, "y": y, "b": b, "g": g, "cat": cat})
    for column in ("x", "y", "b", "g", "cat"):
        frame.loc[rng.random(n) < missing_frac, column] = np.nan
    return frame


# ---------------------------------------------------------------------------
# Where-mask / observed-cell preservation
# ---------------------------------------------------------------------------


def test_observed_cells_are_never_modified():
    """Every observed cell keeps its exact value and dtype, per column."""
    df = _mixed_frame(seed=3)
    result = impute_fcs(df, max_iter=3, random_state=0)
    observed = ~df.isna()
    for column in df.columns:
        left = result.loc[observed[column], column]
        right = df.loc[observed[column], column]
        pd.testing.assert_series_equal(left, right, check_names=False)
    assert not result.isna().any().any()
    assert (result.dtypes == df.dtypes).all()


def test_where_mask_restricts_imputation_and_keeps_cells_missing():
    """``where=False`` cells stay missing; enabled cells are still filled."""
    df = _mixed_frame(seed=4)
    where = df.isna().copy()
    where.loc[where["y"], "y"] = False  # keep every y missing cell missing
    result = impute_fcs(df, max_iter=2, random_state=0, where=where)
    assert result["y"].isna().sum() == df["y"].isna().sum()
    assert result.loc[~df["y"].isna(), "y"].equals(df.loc[~df["y"].isna(), "y"])
    # Other columns were still imputed.
    assert not result["x"].isna().any()
    assert not result["cat"].isna().any()


def test_where_cannot_enlarge_the_missing_set():
    """Requesting imputation of an observed cell is rejected."""
    df = _mixed_frame(seed=5)
    where = df.isna().copy()
    observed_row = int(np.flatnonzero(~df["x"].isna())[0])
    where.loc[observed_row, "x"] = True
    with pytest.raises(ValueError, match="observed cells"):
        impute_fcs(df, max_iter=2, random_state=0, where=where)


def test_where_misaligned_mask_rejected():
    """A ``where`` mask with the wrong shape or dtype is rejected."""
    df = _mixed_frame(n=20, seed=6)
    wrong_shape = pd.DataFrame(True, index=range(5), columns=df.columns)
    with pytest.raises(ValueError, match="align"):
        impute_fcs(df, max_iter=2, random_state=0, where=wrong_shape)
    non_bool = df.isna().astype(object)
    with pytest.raises(TypeError, match="boolean"):
        impute_fcs(df, max_iter=2, random_state=0, where=non_bool)


# ---------------------------------------------------------------------------
# Visit sequence
# ---------------------------------------------------------------------------


def test_visit_sequence_validation():
    """Unknown, duplicated, or incomplete visit sequences are rejected."""
    df = _mixed_frame(n=60, seed=7)
    targets = ["x", "y", "b", "g", "cat"]
    with pytest.raises(ValueError, match="unknown columns"):
        impute_fcs(df, max_iter=2, visit_sequence=["nope", *targets])
    with pytest.raises(ValueError, match="exactly once"):
        impute_fcs(df, max_iter=2, visit_sequence=[*targets, "x"])
    with pytest.raises(ValueError, match="exactly once"):
        impute_fcs(df, max_iter=2, visit_sequence=targets[:-1])


def test_visit_sequence_order_changes_dependent_output():
    """Reversing the visit order changes the imputed values of dependent data."""
    rng = np.random.default_rng(11)
    n = 80
    x = rng.normal(size=n)
    y = 2.0 * x + rng.normal(scale=0.3, size=n)
    df = pd.DataFrame({"x": x, "y": y})
    df.loc[rng.choice(n, 12, replace=False), "x"] = np.nan
    df.loc[rng.choice(n, 12, replace=False), "y"] = np.nan
    forward = impute_fcs(df, max_iter=3, random_state=1, visit_sequence=["x", "y"])
    backward = impute_fcs(df, max_iter=3, random_state=1, visit_sequence=["y", "x"])
    assert not forward.equals(backward)


# ---------------------------------------------------------------------------
# Predictor matrix
# ---------------------------------------------------------------------------


def test_predictor_matrix_validation():
    """Squares, diagonals and value domains follow the impute_mice contract."""
    df = _mixed_frame(n=60, seed=8)
    cols = list(df.columns)
    # np.eye builds the diagonal-True matrix directly; np.fill_diagonal on
    # ``matrix.values`` breaks on stacks where .values is read-only (pandas 3.x
    # copy-on-write), and the in-place write is not needed anyway.
    matrix = pd.DataFrame(np.eye(len(cols), dtype=bool), index=cols, columns=cols)
    with pytest.raises(ValueError, match="diagonal"):
        impute_fcs(df, max_iter=2, predictor_matrix=matrix)
    matrix = pd.DataFrame(0.5, index=cols, columns=cols)
    with pytest.raises(ValueError, match="boolean or 0/1"):
        impute_fcs(df, max_iter=2, predictor_matrix=matrix)
    matrix = pd.DataFrame(False, index=cols[:-1], columns=cols[:-1])
    with pytest.raises(ValueError, match="exactly match"):
        impute_fcs(df, max_iter=2, predictor_matrix=matrix)


def test_predictor_matrix_restricts_predictors():
    """A user matrix changes the conditional models and the output."""
    df = _mixed_frame(n=120, seed=9)
    cols = list(df.columns)
    # y may only use x as a predictor (drop y's dependence on b/g/cat/x noise).
    matrix = pd.DataFrame(False, index=cols, columns=cols)
    matrix.loc["y", "x"] = True
    restricted = impute_fcs(df, max_iter=2, random_state=0, predictor_matrix=matrix)
    unrestricted = impute_fcs(df, max_iter=2, random_state=0)
    assert not restricted["y"].equals(unrestricted["y"])
    # Observed cells are still untouched.
    observed = ~df.isna()
    pd.testing.assert_series_equal(
        restricted.loc[observed["y"], "y"],
        df.loc[observed["y"], "y"],
        check_names=False,
    )


def test_predictor_matrix_all_zero_row_uses_observed_pool():
    """A target with no predictors is resampled from its observed values."""
    df = _mixed_frame(n=100, seed=10)
    cols = list(df.columns)
    matrix = pd.DataFrame(False, index=cols, columns=cols)
    result = impute_fcs(df, max_iter=1, random_state=0, predictor_matrix=matrix)
    pool = set(df["y"].dropna().to_numpy())
    imputed = result.loc[df["y"].isna(), "y"].to_numpy()
    assert all(value in pool for value in imputed)


# ---------------------------------------------------------------------------
# Bounds
# ---------------------------------------------------------------------------


def test_bounds_clip_only_imputed_numeric_values():
    """Bounds restrict imputed cells; observed cells outside bounds stay."""
    rng = np.random.default_rng(12)
    n = 200
    x = rng.normal(size=n)
    y = 5.0 * x + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame({"x": x, "y": y})
    df.loc[rng.random(n) < 0.25, "y"] = np.nan
    result = impute_fcs(df, max_iter=2, random_state=0, bounds={"y": (-1.0, 1.0)})
    imputed = result.loc[df["y"].isna(), "y"]
    assert imputed.between(-1.0, 1.0).all()
    observed = df.loc[~df["y"].isna(), "y"]
    pd.testing.assert_series_equal(
        result.loc[~df["y"].isna(), "y"], observed, check_names=False
    )


def test_bounds_reject_categorical_columns():
    """Bounds on a categorical target are rejected."""
    df = _mixed_frame(n=60, seed=13)
    with pytest.raises(ValueError, match="numeric"):
        impute_fcs(df, max_iter=2, bounds={"b": (0.0, 1.0)})


def test_boolean_bounds_warn_and_are_ignored():
    """Boolean-column bounds follow the impute_mice FutureWarning convention."""
    df = _mixed_frame(n=60, seed=14)
    flags = [True, False, None, True] + [True] * 56
    df["flag"] = pd.Series(pd.array(flags, dtype="boolean"), index=df.index)
    with pytest.warns(FutureWarning, match="boolean"):
        result = impute_fcs(df, max_iter=2, bounds={"flag": (0.0, 1.0)})
    assert not result["flag"].isna().any()


# ---------------------------------------------------------------------------
# Seeding and multiple imputations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "seed",
    [
        0,
        np.int64(3),
        2**40,
        np.random.default_rng(1),
        np.random.RandomState(1),
        None,
    ],
    ids=["int", "np.int64", "2**40", "Generator", "RandomState", "None"],
)
def test_every_seed_type_runs(seed):
    """The package seed contract is honoured by the FCS engine."""
    df = _mixed_frame(n=60, seed=15)
    result = impute_fcs(df, max_iter=2, random_state=seed)
    assert not result.isna().any().any()


@pytest.mark.parametrize("bad_seed", [-1, 1.5, "a"], ids=repr)
def test_invalid_seeds_raise(bad_seed):
    """Invalid seeds raise the package seed error (also a builtin pair)."""
    df = _mixed_frame(n=40, seed=16)
    with pytest.raises(InvalidSeedError):
        impute_fcs(df, max_iter=2, random_state=bad_seed)
    with pytest.raises(ConfigurationError):
        impute_fcs(df, max_iter=2, random_state=bad_seed)


def test_same_seed_is_deterministic_and_different_seeds_differ():
    """Identical seeds reproduce byte-identical frames; other seeds differ."""
    df = _mixed_frame(n=100, seed=17)
    first = impute_fcs(df, max_iter=3, random_state=5)
    second = impute_fcs(df, max_iter=3, random_state=5)
    third = impute_fcs(df, max_iter=3, random_state=6)
    pd.testing.assert_frame_equal(first, second)
    assert not first.equals(third)


def test_chain_seeds_follow_the_mice_spawn_convention():
    """``return_result`` records the same per-chain seeds as impute_mice."""
    df = _mixed_frame(n=60, seed=18)
    typed = impute_fcs(
        df, max_iter=2, random_state=9, n_imputations=3, return_result=True
    )
    assert typed.data.plan.seed_sequence == _chain_seeds(9, 3)


def test_n_imputations_returns_independent_chains():
    """Multiple chains differ pairwise and each preserves observed cells."""
    df = _mixed_frame(n=100, seed=19)
    chains = impute_fcs(df, max_iter=2, random_state=2, n_imputations=3)
    assert isinstance(chains, list)
    assert len(chains) == 3
    assert not chains[0].equals(chains[1])
    assert not chains[1].equals(chains[2])
    observed = ~df.isna()
    for frame in chains:
        for column in df.columns:
            pd.testing.assert_series_equal(
                frame.loc[observed[column], column],
                df.loc[observed[column], column],
                check_names=False,
            )


def test_single_imputation_returns_a_bare_frame():
    """``n_imputations=1`` returns one DataFrame, not a list."""
    df = _mixed_frame(n=60, seed=20)
    result = impute_fcs(df, max_iter=2, random_state=0)
    assert isinstance(result, pd.DataFrame)


# ---------------------------------------------------------------------------
# Convergence
# ---------------------------------------------------------------------------


def test_convergence_fires_on_well_behaved_data():
    """A clean, large chain converges early and reports it via return_result."""
    rng = np.random.default_rng(21)
    n = 600
    x = rng.normal(size=n)
    y = 2.0 * x + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame({"x": x, "y": y})
    df.loc[rng.random(n) < 0.3, "y"] = np.nan
    typed = impute_fcs(
        df,
        max_iter=30,
        random_state=0,
        return_result=True,
        convergence_tol=1e-2,
        convergence_patience=2,
    )
    assert typed.validation["all_chains_converged"] is True
    assert typed.validation["convergence_assessed"] is True
    trace_length = len(typed.histories[0]["y"])
    assert trace_length < 30


def test_non_convergence_warns_and_is_reported():
    """max_iter below patience+1 cannot converge: warn and report False."""
    df = _mixed_frame(n=80, seed=22)
    with pytest.warns(UserWarning, match="did not satisfy the convergence"):
        typed = impute_fcs(
            df,
            max_iter=2,
            random_state=0,
            convergence_patience=2,
            return_result=True,
        )
    assert typed.validation["all_chains_converged"] is False
    assert any("Chain 0" in text for text in typed.warnings)


def test_strict_tolerance_on_mixed_data_does_not_converge():
    """A tolerance below the mixed-data noise floor never fires.

    Simulated mixed FCS chains keep fluctuating by ~1e-3..1e-2 per sweep even
    when settled (draw noise propagates through imputed predictor cells), so a
    1e-6 tolerance runs the full max_iter and reports non-convergence.
    """
    df = _mixed_frame(n=200, seed=32)
    with pytest.warns(UserWarning, match="did not satisfy the convergence"):
        typed = impute_fcs(
            df,
            max_iter=8,
            random_state=0,
            convergence_tol=1e-6,
            return_result=True,
        )
    assert typed.validation["all_chains_converged"] is False
    assert len(typed.histories[0]["y"]) == 8


def test_histories_are_mice_convergence_compatible():
    """return_history traces feed diagnostics.mice_convergence unchanged."""
    df = _mixed_frame(n=100, seed=23)
    frames, histories = impute_fcs(
        df, max_iter=4, random_state=0, n_imputations=2, return_history=True
    )
    assert len(frames) == 2
    assert len(histories) == 2
    for history in histories:
        assert set(history) == {"x", "y", "b", "g", "cat"}
        assert all(len(trace) == 4 for trace in history.values())
    report = mice_convergence(histories)
    assert report["n_chains"] == 2
    assert "y" in report["rhat"]


# ---------------------------------------------------------------------------
# return_result contract
# ---------------------------------------------------------------------------


def test_return_result_records_contracts_and_validations():
    """The typed result carries methods, seeds, bounds and validation flags."""
    df = _mixed_frame(n=100, seed=24)
    typed = impute_fcs(
        df,
        max_iter=3,
        random_state=0,
        bounds={"y": (-100.0, 100.0)},
        return_result=True,
    )
    methods = typed.data.plan.methods
    assert methods["y"] == "bayesian_ridge"
    assert methods["b"] == "logit"
    assert methods["cat"] == "multinomial"
    assert methods["g"] == "ordered"
    assert methods["x"] == "bayesian_ridge"
    assert typed.data.plan.constraints["y"] == "bounds=[-100.0, 100.0]"
    assert typed.data.plan.provenance["engine"] == "impute_fcs"
    assert typed.validation["structural_missingness_retained"] is False
    assert isinstance(typed.histories[0]["y"], tuple)


def test_return_result_and_return_history_are_exclusive():
    """Combining the two return modes is rejected."""
    df = _mixed_frame(n=40, seed=25)
    with pytest.raises(ValueError, match="cannot be combined"):
        impute_fcs(df, max_iter=2, return_result=True, return_history=True)


# ---------------------------------------------------------------------------
# methods override
# ---------------------------------------------------------------------------


def test_methods_override_selects_pmm():
    """An explicit PMM method imputes from the observed donor pool."""
    df = _mixed_frame(n=120, seed=26)
    result = impute_fcs(df, max_iter=2, random_state=0, methods={"y": "pmm"})
    pool = set(df["y"].dropna().to_numpy())
    imputed = result.loc[df["y"].isna(), "y"].to_numpy()
    assert all(value in pool for value in imputed)


def test_methods_override_auto_matches_default():
    """``"auto"`` produces exactly the default output."""
    df = _mixed_frame(n=80, seed=27)
    default = impute_fcs(df, max_iter=2, random_state=0)
    explicit = impute_fcs(df, max_iter=2, random_state=0, methods={"y": "auto"})
    pd.testing.assert_frame_equal(default, explicit)


def test_methods_reject_unknown_incompatible_and_non_target():
    """Method validation errors name the offending column or method."""
    df = _mixed_frame(n=60, seed=28)
    with pytest.raises(ValueError, match="unknown"):
        impute_fcs(df, max_iter=2, methods={"y": "quantile"})
    with pytest.raises(ValueError, match="numeric"):
        impute_fcs(df, max_iter=2, methods={"b": "pmm"})
    with pytest.raises(ValueError, match="logit"):
        impute_fcs(df, max_iter=2, methods={"y": "logit"})
    with pytest.raises(ValueError, match="not imputation targets"):
        impute_fcs(df, max_iter=2, methods={"x_complete": "pmm"})
    complete = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [1.0, np.nan, 3.0]})
    with pytest.raises(ValueError, match="not imputation targets"):
        impute_fcs(complete, max_iter=2, methods={"a": "pmm"})


def test_pmm_is_centring_invariant():
    """PMM via the engine follows the impute_pmm shared-draw convention."""
    rng = np.random.default_rng(29)
    n = 80
    x = rng.normal(size=n) * 5 + 100
    y = 2.0 * x + rng.normal(scale=1.0, size=n)
    df = pd.DataFrame({"x": x, "y": y})
    df.loc[rng.choice(n, 15, replace=False), "y"] = np.nan
    centred = df.copy()
    centred["x"] = centred["x"] - centred["x"].mean()
    original = impute_fcs(df, max_iter=3, random_state=42, methods={"y": "pmm"})
    shifted = impute_fcs(centred, max_iter=3, random_state=42, methods={"y": "pmm"})
    missing = df["y"].isna()
    np.testing.assert_allclose(
        original.loc[missing, "y"].to_numpy(),
        shifted.loc[missing, "y"].to_numpy(),
        atol=1e-9,
        err_msg="FCS PMM values depend on predictor centring",
    )


# ---------------------------------------------------------------------------
# Degenerate inputs and dtype boundaries
# ---------------------------------------------------------------------------


def test_frame_without_missingness_is_returned_unchanged():
    """A complete frame is copied back without running any chain."""
    complete = pd.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"]})
    result = impute_fcs(complete, random_state=0)
    pd.testing.assert_frame_equal(result, complete)


def test_target_without_observed_values_raises():
    """A fully missing target cannot be modelled."""
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [np.nan, np.nan, np.nan]})
    with pytest.raises(InsufficientDataError):
        impute_fcs(df, max_iter=2)


def test_incomplete_opaque_target_raises():
    """Datetime targets are not modelled by the FCS engine."""
    df = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0],
            "t": pd.to_datetime(["2024-01-01", None, "2024-01-03"]),
        }
    )
    with pytest.raises(UnsupportedDtypeError):
        impute_fcs(df, max_iter=2)


def test_complete_opaque_column_passes_through():
    """A complete datetime column is returned unchanged and unmodelled."""
    times = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "t": times})
    result = impute_fcs(df, max_iter=2, random_state=0)
    pd.testing.assert_series_equal(result["t"], df["t"], check_names=False)
    assert not result["a"].isna().any()


def test_constant_categorical_target_fills_that_level():
    """A single observed level needs no model; every cell gets that level."""
    df = pd.DataFrame({"g": ["only", "only", None, None], "x": [1.0, 2.0, 3.0, 4.0]})
    result = impute_fcs(df, max_iter=2, random_state=0)
    assert (result["g"] == "only").all()


def test_single_column_frame_resamples_observed_pool():
    """One column means no predictors: values come from the observed pool."""
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan, np.nan, 4.0]})
    result = impute_fcs(df, max_iter=1, random_state=0)
    pool = {1.0, 2.0, 3.0, 4.0}
    assert set(result["a"].to_numpy()) <= pool


def test_integer_columns_round_on_restore():
    """Nullable integer targets come back integral in their original dtype."""
    df = pd.DataFrame(
        {
            "n": pd.array([1, None, 3, 4, 6], dtype="Int64"),
            "x": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    result = impute_fcs(df, max_iter=2, random_state=0)
    assert str(result["n"].dtype) == "Int64"
    assert result["n"].notna().all()


# ---------------------------------------------------------------------------
# Strict mode and model-failure fallback
# ---------------------------------------------------------------------------


def test_strict_mode_raises_on_model_failure(monkeypatch):
    """A failing conditional model raises under ``strict_mode=True``."""

    class FailingEstimator:
        """BayesianRidge stand-in whose fit always raises."""

        def fit(self, *_args, **_kwargs):
            """Raise instead of fitting."""
            message = "synthetic failure"
            raise ValueError(message)

    monkeypatch.setattr(missingly._fcs, "BayesianRidge", FailingEstimator)
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [1.0, np.nan, 3.0, 4.0]})
    with pytest.raises(ImputationError, match="impute_fcs"):
        impute_fcs(df, max_iter=2, strict_mode=True)


def test_non_strict_model_failure_falls_back_to_mean(monkeypatch):
    """Without strict mode a failing model warns and fills the column mean."""

    class FailingEstimator:
        """BayesianRidge stand-in whose fit always raises."""

        def fit(self, *_args, **_kwargs):
            """Raise instead of fitting."""
            message = "synthetic failure"
            raise ValueError(message)

    monkeypatch.setattr(missingly._fcs, "BayesianRidge", FailingEstimator)
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [1.0, np.nan, 3.0, 4.0]})
    with pytest.warns(UserWarning, match="falling back"):
        result = impute_fcs(df, max_iter=2, strict_mode=False)
    # Mean of observed y is (1+3+4)/3 = 8/3; every imputed cell equals it.
    np.testing.assert_allclose(result.loc[df["y"].isna(), "y"], 8.0 / 3.0)


def test_argument_validation():
    """Counts and tolerances are validated before any work happens."""
    df = _mixed_frame(n=40, seed=30)
    with pytest.raises(ValueError, match="max_iter"):
        impute_fcs(df, max_iter=0)
    with pytest.raises(ValueError, match="n_imputations"):
        impute_fcs(df, n_imputations=0)
    with pytest.raises(ValueError, match="convergence_patience"):
        impute_fcs(df, convergence_patience=0)
    with pytest.raises(ValueError, match="n_nearest_donors"):
        impute_fcs(df, n_nearest_donors=0)
    for bad_tol in (0, -1.0, "a", True, np.nan, np.inf):
        with pytest.raises(ValueError, match="convergence_tol"):
            impute_fcs(df, convergence_tol=bad_tol)
    with pytest.raises(ConfigurationError):
        impute_fcs(df, strict_mode=1)


def test_combined_controls_smoke():
    """All execution controls together still fill and preserve the frame."""
    df = _mixed_frame(n=100, seed=31)
    cols = list(df.columns)
    # All-columns-except-self predictor matrix; built from ~np.eye directly so
    # no in-place write touches a possibly read-only .values array.
    matrix = pd.DataFrame(~np.eye(len(cols), dtype=bool), index=cols, columns=cols)
    where = df.isna().copy()
    where.loc[where["x"], "x"] = False
    result = impute_fcs(
        df,
        max_iter=3,
        random_state=0,
        visit_sequence=["y", "b", "g", "cat"],
        predictor_matrix=matrix,
        where=where,
        bounds={"y": (-1e6, 1e6)},
    )
    assert result["x"].isna().sum() == df["x"].isna().sum()
    assert not result["y"].isna().any()
    observed = ~df.isna()
    for column in df.columns:
        pd.testing.assert_series_equal(
            result.loc[observed[column], column],
            df.loc[observed[column], column],
            check_names=False,
        )


def test_engine_is_exported_from_the_public_api():
    """``impute_fcs`` is a public, callable member of the package namespace."""
    assert "impute_fcs" in missingly.__all__
    assert missingly.impute_fcs is impute_fcs
    assert callable(missingly.impute_fcs)


def test_no_unexpected_warnings_on_clean_run():
    """A well-behaved run emits neither convergence nor fallback warnings."""
    df = _mixed_frame(n=300, seed=32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = impute_fcs(df, max_iter=15, random_state=0)
    assert not result.isna().any().any()
    messages = [str(warning.message) for warning in caught]
    assert not any("falling back" in message for message in messages)
    assert not any("did not satisfy" in message for message in messages)
