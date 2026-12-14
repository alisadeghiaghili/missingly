"""Simulation (level/coverage) tests for MI inference breadth (issue #79).

These are the distributional checks that the closed-form tests in
``tests/test_mi_breadth_pooling.py`` cannot provide: under a MAR mechanism
with a correctly specified imputation model, the Barnard-Rubin t-test should
achieve approximately nominal coverage, and the D1 diagnostic should behave
approximately like a chi-square statistic.

The simulation is seeded and therefore deterministic.  It is deliberately
small (n=50, m=5) to keep the suite fast; the observed coverage at m=5 is
slightly below the nominal 0.95 level, which is the expected small-sample
behaviour of Rubin-type rules (coverage moves toward nominal as the number of
imputations grows -- a separate m=10 probe measured ~0.92).  The assertions
use a band wide enough to accommodate Monte-Carlo noise and the finite-m
effect while still failing loudly if the machinery is broken.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from missingly._mi_inference import mi_t_inference
from missingly.impute import impute_mice

_TRUE_SLOPE = 2.0


def _run_mar_simulation(n_rep: int) -> dict[str, Any]:
    """Run a small MAR multiple-imputation simulation.

    Parameters
    ----------
    n_rep : int
        Number of independent replicates.

    Returns
    -------
    dict
        Aggregated ``coverage`` (fraction of 95% confidence intervals that
        contain the true slope), ``d1_mean`` (mean D1 diagnostic) and
        ``n_rep``.
    """
    covered = 0
    d1_stats = []
    for rep in range(n_rep):
        rng = np.random.default_rng(1000 + rep)
        x = rng.uniform(0.0, 10.0, 50)
        y = _TRUE_SLOPE * x + rng.normal(0.0, 1.0, 50)
        # MAR: the probability that y is missing depends on the observed x.
        p_miss = 0.2 + 0.02 * x
        y_obs = y.copy()
        y_obs[rng.random(50) < p_miss] = np.nan
        frame = pd.DataFrame({"x": x, "y": y_obs})
        completed = impute_mice(frame, n_imputations=5, max_iter=5, random_state=rep)
        estimates = []
        variances = []
        for dataset in completed:
            model = LinearRegression().fit(dataset[["x"]], dataset["y"])
            resid = dataset["y"] - model.predict(dataset[["x"]])
            ss_x = float(((dataset["x"] - dataset["x"].mean()) ** 2).sum())
            sigma2 = float(np.var(resid, ddof=2))
            estimates.append(float(model.coef_[0]))
            variances.append(max(sigma2 / ss_x, 1e-10))
        q_bar = float(np.mean(estimates))
        u_bar = float(np.mean(variances))
        b = float(np.var(estimates, ddof=1))
        result = mi_t_inference(q_bar, u_bar, b, 5)
        if result.ci_low <= _TRUE_SLOPE <= result.ci_high:
            covered += 1
        total = u_bar + (1.0 + 1.0 / 5) * b
        d1_stats.append((q_bar - _TRUE_SLOPE) ** 2 / total if total > 0 else 0.0)
    return {
        "coverage": covered / n_rep,
        "d1_mean": float(np.mean(d1_stats)),
        "n_rep": n_rep,
    }


@pytest.fixture(scope="module")
def mar_results() -> dict[str, Any]:
    """Run the MAR simulation once and share it across this module's tests."""
    return _run_mar_simulation(n_rep=50)


def test_barnard_rubin_coverage_approximately_nominal(mar_results: dict[str, Any]):
    """The adjusted t-test coverage is in a reasonable band around nominal.

    Observed coverage at m=5 is ~0.90 for the nominal 0.95 level; the band
    [0.80, 0.99] accommodates Monte-Carlo noise and the known finite-m
    under-coverage while rejecting a broken implementation (which would give
    coverage far outside this range).
    """
    coverage = mar_results["coverage"]
    assert 0.80 <= coverage <= 0.99, f"coverage {coverage:.3f} outside band"


def test_d1_level_approximately_chi_square(mar_results: dict[str, Any]):
    """The D1 diagnostic has a mean near the chi-square(1) expectation of 1.

    Under the null (correct model), ``(q_bar - theta)**2 / T`` is
    approximately chi-square(1) with mean 1; the band [0.4, 2.2] accommodates
    Monte-Carlo noise (SE ~ 0.2 at 50 replicates) and the slight variance
    under-estimation observed in the pooling machinery.
    """
    d1_mean = mar_results["d1_mean"]
    assert 0.4 <= d1_mean <= 2.2, f"D1 mean {d1_mean:.3f} outside band"
