"""Coverage tests for remaining reachable branches in missingly.diagnostics.

Issue #69 raises executable-line coverage; this module exercises the
error branches, sentinel handling, and convergence-diagnostics edge cases
of :mod:`missingly.diagnostics` that the original suite does not reach:

* ``miss_case_summary`` with sentinel values, ``miss_scan_count`` with a
  scalar search value and with a sentinel whose ``__eq__`` raises,
* the numeric guards of :func:`mcar_test` (argument validation, singular
  covariance blocks during EM and during the chi-square accumulation),
* the outcome-length guard of :func:`missingness_association_test`,
* the zero-within-variance branch of :func:`_gelman_rubin_rhat`,
* the single-chain and malformed-history branches of
  :func:`mice_convergence`, and the multi-variable / NaN-R-hat panel of
  :func:`plot_mice_convergence`.

Python 3.9 compatible; headless matplotlib (Agg) only.
"""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from missingly.diagnostics import (
    _em_mle_estimation,
    _gelman_rubin_rhat,
    _mcar_chi_square,
    mar_mnar_test,
    mcar_test,
    miss_case_summary,
    miss_scan_count,
    mice_convergence,
    missingness_association_test,
    plot_mice_convergence,
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


class _ExplodingSentinel:
    """Sentinel whose equality check always raises ``TypeError``.

    Pandas element-wise comparison propagates this error, which is the
    documented trigger for the defensive ``except TypeError`` branches in
    :func:`miss_scan_count` and the ``except Exception`` fallback in the
    nullity helper used by the visualisation layer.
    """

    def __eq__(self, other: object) -> bool:
        raise TypeError

    def __hash__(self) -> int:
        return 0


def _simple_frame() -> pd.DataFrame:
    """Small numeric frame with a missing value per column."""
    return pd.DataFrame(
        {
            "a": [1.0, np.nan, 3.0, 4.0],
            "b": [np.nan, 2.0, np.nan, 4.0],
        }
    )


@pytest.fixture(autouse=True)
def _close_figures():
    """Keep pyplot state clean across tests."""
    yield
    plt.close("all")


# ---------------------------------------------------------------------------
# Summary-statistics branches
# ---------------------------------------------------------------------------


class TestSummaryBranches:
    def test_miss_case_summary_with_sentinels(self):
        """``missing_values`` selects the sentinel-aware row-count branch."""
        frame = pd.DataFrame({"a": [1.0, -99.0, 3.0], "b": [-99.0, 2.0, 3.0]})
        result = miss_case_summary(frame, missing_values=[-99.0])
        assert result["n_miss"].tolist() == [1, 1, 0]
        assert result.loc[0, "pct_miss"] == pytest.approx(50.0)

    def test_miss_scan_count_scalar_search(self):
        """A non-list ``search`` value is normalised to a one-element list."""
        frame = pd.DataFrame({"a": [-99.0, 1.0], "b": [2.0, -99.0]})
        result = miss_scan_count(frame, search=-99.0)
        assert result["n"].tolist() == [1, 1]
        assert set(result["variable"]) == {"a", "b"}

    def test_miss_scan_count_unchparable_sentinel_counts_zero(self):
        """A sentinel whose ``__eq__`` raises yields a zero count, not an error."""
        frame = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
        result = miss_scan_count(frame, search=[_ExplodingSentinel()])
        assert result.empty
        assert list(result.columns) == ["variable", "value", "n"]


# ---------------------------------------------------------------------------
# mcar_test numeric guards
# ---------------------------------------------------------------------------


class TestMcarGuards:
    def test_em_rejects_entirely_missing_column(self):
        """The EM estimator refuses a column with no observed values."""
        data = np.array([[1.0, np.nan], [2.0, np.nan], [3.0, np.nan]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with pytest.raises(ValueError, match="entirely missing"):
                _em_mle_estimation(data)

    def test_em_raises_on_singular_observed_block(self):
        """Without a ridge, a singular observed covariance block is reported."""
        data = np.array(
            [
                [1.0, 2.0, np.nan],
                [2.0, 4.0, np.nan],
                [3.0, 6.0, 1.0],
            ]
        )
        with pytest.raises(
            ValueError, match="could not invert an observed covariance block"
        ):
            _em_mle_estimation(data, ridge=0.0)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"max_iter": 0}, "max_iter must be at least 1"),
            ({"tol": 0.0}, "tol must be positive"),
            ({"ridge": -1.0}, "ridge must be non-negative"),
        ],
    )
    def test_mcar_argument_validation(self, kwargs, message):
        """Each numeric argument guard raises before any computation."""
        with pytest.raises(ValueError, match=message):
            mcar_test(_simple_frame(), **kwargs)

    def test_chi_square_raises_on_singular_pattern_block(self):
        """A singular pattern covariance block is reported, not a LinAlgError."""
        datasets = {1: pd.DataFrame({"a": [1.0, 2.0], "b": [2.0, 4.0]})}
        mu_hat = np.array([1.5, 3.0])
        sigma_hat = np.array([[1.0, 2.0], [2.0, 4.0]])
        with pytest.raises(
            ValueError, match="could not invert a pattern covariance block"
        ):
            _mcar_chi_square(datasets, mu_hat, sigma_hat, 1, ridge=0.0)


# ---------------------------------------------------------------------------
# missingness_association_test guard
# ---------------------------------------------------------------------------


class TestAssociationTestGuards:
    def test_outcome_length_mismatch(self):
        """``outcome`` must match the number of rows of ``X``."""
        frame = pd.DataFrame({"x": [1.0, np.nan, 3.0]})
        with pytest.raises(ValueError, match="same length"):
            missingness_association_test(frame, [0.0, 1.0])

    def test_mar_mnar_wrapper_still_delegates(self):
        """The deprecated wrapper forwards to the association screen."""
        frame = pd.DataFrame({"x": [1.0, np.nan, 3.0], "y": [2.0, 3.0, np.nan]})
        with pytest.warns(FutureWarning):
            result = mar_mnar_test(frame, [0.0, 1.0, 1.0])
        assert all(len(row) == 3 for row in result)


# ---------------------------------------------------------------------------
# MICE convergence diagnostics branches
# ---------------------------------------------------------------------------


class TestMiceConvergenceBranches:
    def test_rhat_zero_within_variance_is_nan(self):
        """Constant-but-distinct chains give W = 0, so R-hat is undefined."""
        traces = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
        assert np.isnan(_gelman_rubin_rhat(traces))

    def test_variable_with_single_chain_is_skipped(self):
        """A variable present in only one usable chain is dropped."""
        histories = [
            {"a": [1.0, 2.0], "b": [1.0, 2.0]},
            {"a": [3.0, 4.0]},
        ]
        result = mice_convergence(histories)
        assert set(result["rhat"]) == {"a"}
        assert "b" not in result["trace_data"]

    def test_malformed_history_values_are_ignored(self):
        """Scalar or single-iteration history entries are not eligible."""
        histories = [
            {"a": [1.0, 2.0], "bad_scalar": 5.0, "bad_short": [1.0]},
            {"a": [3.0, 4.0]},
        ]
        result = mice_convergence(histories)
        assert set(result["rhat"]) == {"a"}
        assert result["n_chains"] == 2

    def test_plot_mice_convergence_multi_variable_mixed_rhat(self):
        """Two panels render; a NaN R-hat is labelled red/nan."""
        convergence_result = {
            "rhat": {"a": 1.01, "b": float("nan")},
            "trace_data": {
                "a": {"chain_0": [1.0, 1.2], "chain_1": [1.1, 1.15]},
                "b": {"chain_0": [2.0, 2.1]},
            },
            "converged_by_variable": {"a": True, "b": False},
            "converged": False,
            "n_chains": 2,
            "n_iter_used": {"a": 2, "b": 2},
        }
        plot_mice_convergence(convergence_result, figsize=(6, 2))
        numbers = plt.get_fignums()
        assert numbers, "expected a figure to be created"
        axes = plt.figure(numbers[0]).axes
        assert len(axes) == 2
