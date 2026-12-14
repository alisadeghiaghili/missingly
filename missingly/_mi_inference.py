"""Inference breadth for multiple imputation: small-sample df, joint tests,
typed pooling, contrasts and prediction pooling.

This module extends the Rubin pooling primitives in :mod:`missingly.mi` with
the inferential machinery needed to turn a list of completed datasets (or a
list of per-imputation estimates) into defensible small-sample inference.
It is deliberately independent of any particular imputation engine: every
function consumes plain arrays (coefficients + covariances, or scalar
estimates + variances), so it works with :func:`missingly.impute.impute_mice`
today and with a future FCS engine that returns the same
``list[pd.DataFrame]`` contract.

Statistical content
-------------------
1. **Barnard-Rubin small-sample degrees of freedom.**  The m-adjusted
   degrees-of-freedom formula of Rubin (1987), discussed for small *m* in
   Barnard and Rubin (1999), is exposed as a standalone function
   (:func:`barnard_rubin_df`) together with a t-based inference helper
   (:func:`mi_t_inference`) returning the statistic, adjusted df, two-sided
   p-value and confidence interval.

2. **Joint Wald-style test.**  :func:`mi_joint_wald_test` combines the pooled
   coefficient vector with the pooled total covariance into a single
   chi-square statistic for a joint null hypothesis.

3. **D1/D2/D3-style diagnostics** (Meng and Cox 1992 framework).  The three
   statistics compare (D1) the MI estimate with an observed-data reference
   estimate, (D2) the between-imputation variability with the
   within-imputation variability, and (D3) the influence of a single
   imputation.  Exact small-sample reference distributions are not available
   in closed form for general *m* and *p*; the reference distributions used
   here are documented in each docstring and were checked by seeded
   simulation (see ``tests/test_mi_breadth_pooling.py``).  A joint
   D1/D2/D3 decision rule is **not** standard;
   :func:`composite_imputation_diagnostic` returns a documented composite
   diagnostic instead of inventing one.

4. **Typed pooling protocol.**  :class:`PooledModelResult` is a typed result
   object and :func:`pool_model_results` is a typed wrapper around the
   covariance-aware pooling in :func:`missingly.mi.pool_linear_regression_results`.
   :data:`FAMILY_POOLING_VALIDITY` documents, per estimator family, whether
   coefficient+covariance pooling is statistically defensible.

5. **Contrasts and predictions.**  :func:`pool_linear_contrast` pools a linear
   contrast with covariance-aware variance, and :func:`pool_predictions`
   averages predictions across imputations with a covariance-aware total
   variance.

References
----------
* Rubin, D. B. (1987). *Multiple Imputation for Nonresponse in Surveys*.
  Wiley.  Equations (3.1)-(3.6) (pooling rules and the m-adjusted df).
* van Buuren, S. (2018). *Flexible Imputation of Missing Data* (2nd ed.).
  CRC/Chapman & Hall.  Section 2.4 (multivariate Rubin's rules).
* Barnard, J. and Rubin, D. B. (1999).  Small-sample discussion of the
  degrees of freedom used for multiple-imputation inference (attribution as
  given for issue #79; the formula implemented here is Rubin's (1987)
  m-adjusted df).
* Meng, X.-L. and Cox, D. (1992).  The D1/D2/D3 suite for assessing the
  compatibility of imputation-based inference (attribution as given for issue
  #79).  The statistics implemented here are documented practical adaptations
  to pooled per-imputation estimates; their small-sample reference
  distributions are checked by simulation, not reproduced from the original
  paper (which is not available in this environment).

Verification status
-------------------
Closed-form identities are checked in the test suite against hand-derived
arithmetic.  Coverage/level claims for the adjusted t-test and the D-style
diagnostics are checked by seeded Monte-Carlo simulation.  Cross-tool (for
example R ``mice`` or ``mitml``) parity is **PENDING**: no reference tool is
available in this environment, so no parity or superiority claim is made.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

from .mi import pool_linear_regression_results, pool_scalar_estimates

__all__ = [
    "FAMILY_POOLING_VALIDITY",
    "DDiagnostic",
    "JointWaldResult",
    "MiTInference",
    "PooledModelResult",
    "barnard_rubin_df",
    "composite_imputation_diagnostic",
    "d1_mi_vs_reference",
    "d2_between_variability",
    "d3_imputation_sensitivity",
    "mi_joint_wald_test",
    "mi_t_inference",
    "pool_linear_contrast",
    "pool_model_results",
    "pool_predictions",
]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Minimum number of imputations required before Rubin pooling is defined.
_MIN_IMPUTATIONS = 2

#: Number of dimensions of a diagonal prediction-variance array (m, n).
_NDIM_DIAG = 2

#: Number of dimensions of a full prediction-covariance array (m, n, n).
_NDIM_FULL = 3


# ---------------------------------------------------------------------------
# Per-family pooling validity
# ---------------------------------------------------------------------------

#: Documents, per estimator family, whether coefficient+covariance pooling
#: (Rubin's multivariate rules) is statistically defensible.  ``"valid"`` means
#: the family shares a common parameterization across imputations so that
#: averaging coefficients and combining covariances with Rubin's rules is
#: appropriate.  ``"excluded"`` means the family is **not** pooled with these
#: rules and the reason is stated; faking pooling for an excluded family would
#: be statistically meaningless.  Values are free-text notes for humans.
FAMILY_POOLING_VALIDITY: dict[str, str] = {
    "linear": (
        "valid - OLS/linear-regression coefficients share a common "
        "parameterization; Rubin's multivariate rules apply directly."
    ),
    "glm": (
        "valid - GLM families (logistic, Poisson, identity-Gaussian, ...) "
        "with a common link and a fixed design give per-imputation "
        "coefficient vectors and covariance matrices that can be pooled "
        "with Rubin's rules, provided the parameterization is identical "
        "across imputations and convergence is achieved in every dataset."
    ),
    "ordinal": (
        "excluded - ordinal (proportional-odds) models have threshold/cut-"
        "point parameters whose identifiability depends on the imputed data; "
        "naive coefficient averaging is not generally defensible. Pool only "
        "after re-parameterizing to a common reference category and verifying "
        "identical cut-point structure, which is out of scope here."
    ),
    "multinomial": (
        "excluded - multinomial logit coefficients are identified only up to "
        "a reference category; pooling requires a canonical re-parameterization. "
        "Documented as excluded rather than faked."
    ),
    "mixed": (
        "excluded - linear mixed models add random-effect variance components "
        "and correlated within-cluster errors; the effective degrees of "
        "freedom and the covariance structure are not captured by "
        "per-dataset fixed coefficients alone. Pooling the fixed effects can "
        "be considered under a common covariance model, but is not asserted "
        "here."
    ),
    "gee": (
        "excluded - GEE estimators rely on a working correlation and a "
        "sandwich variance that is not the sampling covariance of a single "
        "likelihood; Rubin's rules on the sandwich matrices are not generally "
        "valid. Documented as excluded."
    ),
    "survival": (
        "excluded - Cox proportional-hazards coefficients are tied to the "
        "baseline hazard and risk-set structure, which change with imputed "
        "event/censoring times; coefficient+covariance pooling is not "
        "asserted here without a shared baseline specification."
    ),
}

#: Families for which :func:`pool_model_results` will accept pooling.
_POOLABLE_FAMILIES: tuple[str, ...] = ("linear", "glm")


# ---------------------------------------------------------------------------
# Private validation helpers
# ---------------------------------------------------------------------------


def _require_ndim(array: np.ndarray, ndim: int, name: str) -> None:
    """Raise unless ``array`` has exactly ``ndim`` dimensions.

    Parameters
    ----------
    array : numpy.ndarray
        Array whose dimensionality is checked.
    ndim : int
        Required number of dimensions.
    name : str
        Argument name used in the error message.

    Raises
    ------
    ValueError
        If the dimensionality does not match *ndim*.
    """
    if array.ndim != ndim:
        msg = f"{name} must have {ndim} dimensions; got ndim={array.ndim}."
        raise ValueError(msg)


def _require_imputations(m: int, name: str) -> None:
    """Raise unless at least :data:`_MIN_IMPUTATIONS` are available.

    Parameters
    ----------
    m : int
        Number of imputations.
    name : str
        Argument name used in the error message.

    Raises
    ------
    ValueError
        If fewer than the minimum required imputations are present.
    """
    if m < _MIN_IMPUTATIONS:
        msg = f"{name} requires at least {_MIN_IMPUTATIONS} imputations; got {m}."
        raise ValueError(msg)


def _as_finite_float_array(values: Any, name: str) -> np.ndarray:
    """Return *values* as a float array and reject non-finite entries.

    Parameters
    ----------
    values : array-like
        Input converted with ``dtype=float``.
    name : str
        Argument name used in the error message.

    Returns
    -------
    numpy.ndarray
        The converted array.

    Raises
    ------
    ValueError
        If any entry is not finite.
    """
    arr = np.asarray(values, dtype=float)
    if not np.isfinite(arr).all():
        msg = f"{name} must contain only finite values."
        raise ValueError(msg)
    return arr


def _assert_positive_definite(mat: np.ndarray, name: str) -> None:
    """Raise unless ``mat`` is symmetric positive definite.

    Parameters
    ----------
    mat : numpy.ndarray
        Square matrix to validate.
    name : str
        Argument name used in the error message.

    Raises
    ------
    ValueError
        If the matrix is not symmetric or has a negative eigenvalue beyond a
        small numerical tolerance.
    """
    if not np.allclose(mat, mat.T, rtol=1e-10, atol=1e-12):
        msg = f"{name} must be symmetric."
        raise ValueError(msg)
    scale = max(float(np.max(np.abs(mat))), 1.0)
    tolerance = -1e-10 * scale
    eigenvalues = np.linalg.eigvalsh(mat)
    if float(np.min(eigenvalues)) < tolerance:
        msg = f"{name} must be positive definite."
        raise ValueError(msg)


def _rubin_df_scalar(ubar: float, b: float, m: int) -> float:
    """Rubin (1987) degrees of freedom for one scalar parameter.

    Parameters
    ----------
    ubar : float
        Within-imputation variance (non-negative).
    b : float
        Between-imputation variance (non-negative).
    m : int
        Number of imputations.

    Returns
    -------
    float
        ``inf`` when ``b == 0``; ``m - 1`` when ``ubar == 0`` but ``b > 0``;
        otherwise ``(m - 1) * (1 + ubar / ((1 + 1/m) * b)) ** 2``.

    Raises
    ------
    ValueError
        If ``m`` is below the minimum or a variance is negative.
    """
    _require_imputations(m, "degrees of freedom")
    if ubar < 0 or b < 0:
        msg = "variances must be non-negative."
        raise ValueError(msg)
    if b == 0.0:
        return float("inf")
    if ubar == 0.0:
        return float(m - 1)
    return float((m - 1) * (1.0 + ubar / ((1.0 + 1.0 / m) * b)) ** 2)


# ---------------------------------------------------------------------------
# Barnard-Rubin small-sample degrees of freedom
# ---------------------------------------------------------------------------


def barnard_rubin_df(ubar: float, b: float, m: int) -> float:
    """Barnard-Rubin small-sample degrees of freedom for a scalar estimate.

    Computes the m-adjusted degrees-of-freedom formula of Rubin (1987),
    equation (3.5), which is the small-sample df used for the MI t-test and
    discussed for small *m* by Barnard and Rubin (1999)::

        nu = (m - 1) * (1 + ubar / ((1 + 1/m) * b)) ** 2

    The formula reduces the complete-data degrees of freedom in two ways: the
    factor ``(m - 1)`` reflects that the between-imputation variance ``b`` is
    estimated from only *m* draws, and the bracketed factor inflates df when
    the within-imputation variance ``ubar`` is large relative to the
    between-imputation variance ``b`` (little extra uncertainty from missing
    data) and shrinks it when ``b`` dominates (much missing information).

    Parameters
    ----------
    ubar : float
        Within-imputation variance (mean of the *m* per-imputation sampling
        variances).  Must be non-negative.
    b : float
        Between-imputation variance (sample variance, ``ddof=1``, of the *m*
        point estimates).  Must be non-negative.
    m : int
        Number of imputations.  Must be at least 2.

    Returns
    -------
    float
        The adjusted degrees of freedom.  Returns ``inf`` when ``b == 0``
        (identical estimates across imputations) and ``m - 1`` when
        ``ubar == 0`` but ``b > 0``.

    Raises
    ------
    ValueError
        If ``m`` is below the minimum or either variance is negative.

    Notes
    -----
    This is the standard m-adjusted df; it is *not* a Kenward-Roger or
    Satterthwaite correction.  Coverage of the resulting t-test under MAR is
    checked by simulation in the test suite rather than assumed.

    Examples
    --------
    Hand-computed case: ``m = 2``, ``ubar = 1``, ``b = 1`` gives
    ``nu = (2 - 1) * (1 + 1 / ((1 + 1/2) * 1)) ** 2 = (1 + 2/3) ** 2 =
    (5/3) ** 2 = 25/9``:

    >>> import math
    >>> math.isclose(barnard_rubin_df(1.0, 1.0, 2), 25.0 / 9.0)
    True

    Identical estimates (``b == 0``) give infinite df:

    >>> barnard_rubin_df(0.25, 0.0, 5)
    inf
    """
    return _rubin_df_scalar(float(ubar), float(b), int(m))


@dataclass(frozen=True)
class MiTInference:
    """Result of a t-based multiple-imputation inference for one parameter.

    Parameters
    ----------
    q_bar : float
        Pooled point estimate.
    se : float
        Pooled standard error, ``sqrt(T)`` with ``T = ubar + (1 + 1/m) * b``.
    df : float
        Barnard-Rubin adjusted degrees of freedom.
    t_stat : float
        Statistic ``(q_bar - null) / se``.
    p_value : float
        Two-sided p-value from the ``t(df)`` reference distribution (or the
        normal distribution when ``df`` is infinite).
    ci_low : float
        Lower bound of the ``level`` confidence interval.
    ci_high : float
        Upper bound of the ``level`` confidence interval.
    level : float
        Confidence level used for the interval (default 0.95).

    Examples
    --------
    >>> result = mi_t_inference(2.0, 0.25, 0.25, 5)
    >>> result.q_bar
    2.0
    >>> result.df > 0
    True
    """

    q_bar: float
    se: float
    df: float
    t_stat: float
    p_value: float
    ci_low: float
    ci_high: float
    level: float = 0.95


def mi_t_inference(
    q_bar: float,
    ubar: float,
    b: float,
    m: int,
    null: float = 0.0,
    level: float = 0.95,
) -> MiTInference:
    """t-based multiple-imputation inference for a single scalar parameter.

    Combines the pooled estimate with the Barnard-Rubin adjusted degrees of
    freedom to produce a statistic, two-sided p-value and confidence interval
    following Rubin (1987): the reference distribution of
    ``(q_bar - null) / sqrt(T)`` is approximated by ``t(nu)``.

    Parameters
    ----------
    q_bar : float
        Pooled point estimate (mean of the *m* per-imputation estimates).
    ubar : float
        Within-imputation variance (non-negative).
    b : float
        Between-imputation variance (non-negative).
    m : int
        Number of imputations (>= 2).
    null : float, default 0.0
        Null value for the two-sided hypothesis test.
    level : float, default 0.95
        Confidence level for the returned interval, in ``(0, 1)``.

    Returns
    -------
    MiTInference
        Object carrying the estimate, standard error, adjusted df, statistic,
        p-value and confidence interval.

    Raises
    ------
    ValueError
        If ``m`` is below the minimum, a variance is negative, or ``level`` is
        outside ``(0, 1)``.

    Examples
    --------
    >>> result = mi_t_inference(2.0, 0.25, 0.25, 5)
    >>> result.q_bar
    2.0
    >>> result.df > 0
    True
    >>> 0.0 <= result.p_value <= 1.0
    True
    """
    if not (0.0 < level < 1.0):
        msg = "level must be in the open interval (0, 1)."
        raise ValueError(msg)
    ubar = float(ubar)
    b = float(b)
    m = int(m)
    df = _rubin_df_scalar(ubar, b, m)
    t_total = ubar + (1.0 + 1.0 / m) * b
    se = float(np.sqrt(t_total))
    t_stat = float((float(q_bar) - null) / se) if se > 0 else 0.0
    if np.isinf(df):
        p_value = float(2.0 * stats.norm.sf(abs(t_stat)))
        crit = float(stats.norm.ppf(1.0 - (1.0 - level) / 2.0))
    else:
        p_value = float(2.0 * stats.t.sf(abs(t_stat), df))
        crit = float(stats.t.ppf(1.0 - (1.0 - level) / 2.0, df))
    return MiTInference(
        q_bar=float(q_bar),
        se=se,
        df=df,
        t_stat=t_stat,
        p_value=p_value,
        ci_low=float(q_bar - crit * se),
        ci_high=float(q_bar + crit * se),
        level=float(level),
    )


# ---------------------------------------------------------------------------
# Joint Wald-style test
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JointWaldResult:
    """Result of a joint Wald-style test over pooled coefficients.

    Parameters
    ----------
    statistic : float
        Wald statistic ``(q_bar - null)' cov^{-1} (q_bar - null)``.
    df : int
        Number of jointly tested parameters.
    p_value : float
        p-value from the ``chi-square(df)`` reference distribution.

    Examples
    --------
    >>> import numpy as np
    >>> result = mi_joint_wald_test(np.array([2.0]), np.array([[0.04]]))
    >>> result.df
    1
    """

    statistic: float
    df: int
    p_value: float


def mi_joint_wald_test(
    q_bar: np.ndarray,
    cov: np.ndarray,
    null: np.ndarray | None = None,
) -> JointWaldResult:
    """Joint Wald-style test for the pooled coefficient vector.

    Combines the pooled coefficient vector with the pooled total covariance
    into a single statistic for the joint null ``H0: beta = null``::

        W = (q_bar - null)' cov^{-1} (q_bar - null)  ~  chi-square(p)

    under the null and standard regularity conditions.  This is the
    multivariate analogue of the scalar MI t-test and is the statistically
    defensible way to test several coefficients at once after Rubin pooling.

    Parameters
    ----------
    q_bar : numpy.ndarray of shape (p,)
        Pooled coefficient vector (for example ``PooledModelResult.q_bar``).
    cov : numpy.ndarray of shape (p, p)
        Pooled total covariance matrix (for example the ``"cov_"`` output of
        :func:`missingly.mi.pool_linear_regression_results`).  Must be
        symmetric positive definite.
    null : numpy.ndarray of shape (p,), optional
        Null hypothesis values.  Defaults to a zero vector.

    Returns
    -------
    JointWaldResult
        Object carrying the statistic, its df (``p``) and the chi-square
        p-value.

    Raises
    ------
    ValueError
        If *q_bar* and *cov* are shape-incompatible, *cov* is not symmetric
        positive definite, or *null* has the wrong shape.

    Examples
    --------
    >>> import numpy as np
    >>> q = np.array([2.0, 0.0])
    >>> cov = np.array([[0.04, 0.0], [0.0, 0.04]])
    >>> result = mi_joint_wald_test(q, cov, null=np.array([2.0, 0.0]))
    >>> result.statistic
    0.0
    >>> result.p_value
    1.0
    """
    q = np.asarray(q_bar, dtype=float).reshape(-1)
    cov_mat = _as_finite_float_array(cov, "cov")
    p = q.shape[0]
    if cov_mat.shape != (p, p):
        msg = f"cov shape {cov_mat.shape} is incompatible with q_bar of length {p}."
        raise ValueError(msg)
    _assert_positive_definite(cov_mat, "cov")
    if null is None:
        null_vec = np.zeros(p)
    else:
        null_vec = np.asarray(null, dtype=float).reshape(-1)
        if null_vec.shape[0] != p:
            msg = "null must match the length of q_bar."
            raise ValueError(msg)
    diff = q - null_vec
    solution = np.linalg.solve(cov_mat, diff)
    statistic = float(diff @ solution)
    p_value = float(stats.chi2.sf(statistic, df=p))
    return JointWaldResult(statistic=statistic, df=p, p_value=p_value)


# ---------------------------------------------------------------------------
# Typed pooling protocol
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PooledModelResult:
    """Typed result of pooling per-imputation model estimates.

    Wraps the covariance-aware Rubin pooling of
    :func:`missingly.mi.pool_linear_regression_results` in a typed object that
    records the estimator family and, optionally, parameter names.

    Parameters
    ----------
    q_bar : numpy.ndarray of shape (p,)
        Pooled coefficient vector (element-wise mean across imputations).
    t : numpy.ndarray of shape (p, p)
        Pooled total covariance matrix ``U_bar + (1 + 1/m) * B``.
    ubar : numpy.ndarray of shape (p, p)
        Within-imputation covariance ``U_bar`` (mean of per-imputation
        covariances).
    b : numpy.ndarray of shape (p, p)
        Between-imputation covariance ``B`` (``ddof=1`` sample covariance of
        the coefficient vectors).
    df : numpy.ndarray of shape (p,)
        Per-parameter Barnard-Rubin adjusted degrees of freedom.
    m : int
        Number of imputations pooled.
    family : str
        Estimator-family tag (a key of :data:`FAMILY_POOLING_VALIDITY`).
    parameter_names : tuple of str, optional
        Names of the pooled parameters, if known.

    Examples
    --------
    >>> import numpy as np
    >>> coefs = np.array([[1.0, 2.0], [1.2, 1.8]])
    >>> cov0 = np.array([[0.04, 0.0], [0.0, 0.04]])
    >>> result = pool_model_results(
    ...     coefs, np.stack([cov0, cov0]), family="linear")
    >>> result.q_bar
    array([1.1, 1.9])
    >>> result.family
    'linear'
    """

    q_bar: np.ndarray
    t: np.ndarray
    ubar: np.ndarray
    b: np.ndarray
    df: np.ndarray
    m: int
    family: str
    parameter_names: tuple[str, ...] | None = None

    @property
    def se(self) -> np.ndarray:
        """Pooled standard errors (square roots of the diagonal of ``t``)."""
        return np.sqrt(np.maximum(np.diag(self.t), 0.0))

    def wald_test(self, null: np.ndarray | None = None) -> JointWaldResult:
        """Joint Wald-style test for the pooled coefficients.

        Parameters
        ----------
        null : numpy.ndarray of shape (p,), optional
            Null hypothesis values; defaults to zero.

        Returns
        -------
        JointWaldResult
            The joint test result.
        """
        return mi_joint_wald_test(self.q_bar, self.t, null=null)


def pool_model_results(
    coefs: np.ndarray,
    covs: np.ndarray,
    family: str = "linear",
    parameter_names: Sequence[str] | None = None,
) -> PooledModelResult:
    """Typed, covariance-aware pooling of per-imputation model estimates.

    A typed wrapper around :func:`missingly.mi.pool_linear_regression_results`
    that returns a :class:`PooledModelResult` and records the estimator
    family.  Pooling is only asserted for families listed as ``"valid"`` in
    :data:`FAMILY_POOLING_VALIDITY` (currently ``"linear"`` and ``"glm"``);
    other families raise so that statistically indefensible pooling is not
    produced silently.

    Parameters
    ----------
    coefs : numpy.ndarray of shape (m, p)
        Per-imputation coefficient vectors.
    covs : numpy.ndarray of shape (m, p, p)
        Per-imputation sampling covariance matrices.
    family : str, default "linear"
        Estimator-family tag; must be a key of
        :data:`FAMILY_POOLING_VALIDITY` and marked ``"valid"``.
    parameter_names : sequence of str, optional
        Names for the pooled parameters.

    Returns
    -------
    PooledModelResult
        Typed pooled result with ``q_bar``, ``t``, ``ubar``, ``b``, ``df``,
        ``m`` and ``family``.

    Raises
    ------
    ValueError
        If *family* is unknown or not poolable, or if *coefs*/*covs* are
        invalid (delegated to the underlying pooling function).

    Examples
    --------
    >>> import numpy as np
    >>> coefs = np.array([[1.0, 2.0], [1.1, 1.9]])
    >>> cov0 = np.array([[0.04, 0.01], [0.01, 0.04]])
    >>> result = pool_model_results(
    ...     coefs, np.stack([cov0, cov0]), family="glm")
    >>> result.family
    'glm'
    >>> result.df.shape
    (2,)
    """
    if family not in FAMILY_POOLING_VALIDITY:
        msg = (
            f"unknown family {family!r}; expected one of "
            f"{sorted(FAMILY_POOLING_VALIDITY)}."
        )
        raise ValueError(msg)
    if family not in _POOLABLE_FAMILIES:
        msg = (
            f"coefficient+covariance pooling is not statistically defensible "
            f"for family {family!r}. See FAMILY_POOLING_VALIDITY for the "
            f"per-family notes."
        )
        raise ValueError(msg)
    coefs_arr = _as_finite_float_array(coefs, "coefs")
    covs_arr = _as_finite_float_array(covs, "covs")
    _require_ndim(coefs_arr, 2, "coefs")
    _require_ndim(covs_arr, 3, "covs")
    m = coefs_arr.shape[0]
    _require_imputations(m, "pool_model_results")
    pooled = pool_linear_regression_results(coefs_arr, covs_arr)

    u_bar = covs_arr.mean(axis=0)
    coef_bar = coefs_arr.mean(axis=0)
    diffs = coefs_arr - coef_bar
    b_mat = (diffs[:, :, None] * diffs[:, None, :]).mean(axis=0) * m / (m - 1)

    names = tuple(parameter_names) if parameter_names is not None else None
    return PooledModelResult(
        q_bar=pooled["coef_"],
        t=pooled["cov_"],
        ubar=u_bar,
        b=b_mat,
        df=pooled["df_"],
        m=m,
        family=family,
        parameter_names=names,
    )


# ---------------------------------------------------------------------------
# Contrasts and predictions
# ---------------------------------------------------------------------------


def pool_linear_contrast(
    coefs: np.ndarray,
    covs: np.ndarray,
    contrast: np.ndarray,
) -> dict[str, Any]:
    """Pool a linear contrast across imputations.

    For each imputation *i* the contrast estimate is ``c' beta_i`` with
    sampling variance ``c' U_i c``.  These scalars are then combined with
    :func:`missingly.mi.pool_scalar_estimates`, which applies Rubin's scalar
    rules.  This is covariance-aware: the between- and within-imputation
    contributions to the contrast variance both flow through ``c``.

    Parameters
    ----------
    coefs : numpy.ndarray of shape (m, p)
        Per-imputation coefficient vectors.
    covs : numpy.ndarray of shape (m, p, p)
        Per-imputation sampling covariance matrices.
    contrast : numpy.ndarray of shape (p,) or (k, p)
        One contrast vector, or *k* stacked contrast rows.  Each row defines a
        linear combination ``c' beta``.

    Returns
    -------
    dict
        If *contrast* is 1-D, the dict from
        :func:`missingly.mi.pool_scalar_estimates` (keys ``"q_bar"``,
        ``"u_bar"``, ``"b"``, ``"t"``, ``"df"``, ``"r"``, ``"lambda"``,
        ``"fmi"``) with scalar values.  If *contrast* is 2-D with *k* rows, a
        dict whose scalar keys map to length-*k* arrays, plus ``"contrasts"``
        (the contrast matrix actually used).

    Raises
    ------
    ValueError
        If *coefs*/*covs* are invalid or *contrast* has an incompatible width.

    Examples
    --------
    >>> import numpy as np
    >>> coefs = np.array([[1.0, 2.0], [1.0, 2.0]])
    >>> cov0 = np.array([[0.04, 0.0], [0.0, 0.04]])
    >>> result = pool_linear_contrast(
    ...     coefs, np.stack([cov0, cov0]), np.array([0.0, 1.0]))
    >>> result["q_bar"]
    2.0
    >>> result["u_bar"]
    0.04
    """
    coefs_arr = _as_finite_float_array(coefs, "coefs")
    covs_arr = _as_finite_float_array(covs, "covs")
    contrast_arr = np.asarray(contrast, dtype=float)
    _require_ndim(coefs_arr, 2, "coefs")
    _require_ndim(covs_arr, 3, "covs")
    m, p = coefs_arr.shape
    _require_imputations(m, "pool_linear_contrast")
    if covs_arr.shape != (m, p, p):
        msg = "covs shape is inconsistent with coefs."
        raise ValueError(msg)
    if contrast_arr.ndim == 1:
        if contrast_arr.shape[0] != p:
            msg = (
                f"contrast length {contrast_arr.shape[0]} does not match "
                f"coefficient dimension {p}."
            )
            raise ValueError(msg)
        contrast_mat = contrast_arr.reshape(1, -1)
        single = True
    else:
        _require_ndim(contrast_arr, 2, "contrast")
        if contrast_arr.shape[1] != p:
            msg = (
                f"contrast width {contrast_arr.shape[1]} does not match "
                f"coefficient dimension {p}."
            )
            raise ValueError(msg)
        contrast_mat = contrast_arr
        single = False

    estimates = coefs_arr @ contrast_mat.T
    # variances[i, k] = c_k' U_i c_k (quadratic form for imputation i and
    # contrast row k); p and q are the summed parameter indices.
    variances = np.einsum("kp,mpq,kq->mk", contrast_mat, covs_arr, contrast_mat)

    if single:
        return dict(
            pool_scalar_estimates(estimates[:, 0].tolist(), variances[:, 0].tolist())
        )

    keys = ("q_bar", "u_bar", "b", "t", "df", "r", "lambda", "fmi")
    pooled: dict[str, Any] = {key: np.empty(contrast_mat.shape[0]) for key in keys}
    for j in range(contrast_mat.shape[0]):
        scalar = pool_scalar_estimates(
            estimates[:, j].tolist(), variances[:, j].tolist()
        )
        for key in keys:
            pooled[key][j] = scalar[key]
    pooled["contrasts"] = contrast_mat
    return pooled


def pool_predictions(
    predictions: np.ndarray,
    pred_covariances: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Average predictions across imputations with covariance-aware variance.

    For *m* imputations let ``mu_i`` be the vector of predicted values and
    ``Sigma_i`` the corresponding prediction covariance (often diagonal).  The
    pooled prediction is the element-wise mean and the pooled total variance
    combines the mean within-imputation prediction variance with the
    between-imputation variability of the predictions::

        T_pred = mean_i(Sigma_i) + (1 + 1/m) * var_i(mu_i)   (ddof=1)

    For a **linear** predictor ``mu_i = X beta_i`` this is exactly
    covariance-aware pooling via ``c' beta`` with ``c = X_row``.  For a
    **nonlinear** marginal effect the predictions are still averaged, but
    ``Sigma_i`` must be supplied by the caller (for example a delta-method
    variance); when it is ``None`` only the between-imputation term is
    returned and the result is documented as an approximation.

    Parameters
    ----------
    predictions : numpy.ndarray of shape (m, n)
        Per-imputation predicted values for *n* targets (rows = imputations).
    pred_covariances : numpy.ndarray, optional
        Per-imputation prediction variances.  A 2-D array of shape ``(m, n)``
        is treated as diagonal variances; a 3-D array of shape ``(m, n, n)``
        is treated as full covariances (its diagonal contributes).  If
        ``None``, only the between-imputation term is used.

    Returns
    -------
    dict
        ``"mean"``: pooled prediction vector of shape ``(n,)``.
        ``"var"``: pooled total variance of shape ``(n,)``.
        ``"se"``: pooled standard errors of shape ``(n,)``.
        ``"between_var"``: between-imputation variance of shape ``(n,)``.

    Raises
    ------
    ValueError
        If *predictions* is not 2-D, fewer than 2 imputations are present, or
        *pred_covariances* is shape-incompatible.

    Examples
    --------
    >>> import numpy as np
    >>> preds = np.array([[1.0, 2.0], [1.2, 1.8]])
    >>> covs = np.array([[0.04, 0.04], [0.04, 0.04]])
    >>> result = pool_predictions(preds, covs)
    >>> result["mean"]
    array([1.1, 1.9])
    >>> bool(np.all(result["se"] > 0))
    True
    """
    preds = _as_finite_float_array(predictions, "predictions")
    _require_ndim(preds, 2, "predictions")
    m, n = preds.shape
    _require_imputations(m, "pool_predictions")

    mean_pred = preds.mean(axis=0)
    between = np.var(preds, axis=0, ddof=1)

    if pred_covariances is None:
        total = between
    else:
        cov_arr = _as_finite_float_array(pred_covariances, "pred_covariances")
        if cov_arr.ndim == _NDIM_DIAG:
            if cov_arr.shape != (m, n):
                msg = (
                    "diagonal pred_covariances must have shape "
                    f"{(m, n)}; got {cov_arr.shape}."
                )
                raise ValueError(msg)
            within = cov_arr.mean(axis=0)
        elif cov_arr.ndim == _NDIM_FULL:
            if cov_arr.shape != (m, n, n):
                msg = (
                    "full pred_covariances must have shape "
                    f"{(m, n, n)}; got {cov_arr.shape}."
                )
                raise ValueError(msg)
            within = np.diag(cov_arr.mean(axis=0))
        else:
            msg = "pred_covariances must be 2-D (diagonal) or 3-D (full)."
            raise ValueError(msg)
        total = within + (1.0 + 1.0 / m) * between

    return {
        "mean": mean_pred,
        "var": total,
        "se": np.sqrt(np.maximum(total, 0.0)),
        "between_var": between,
    }


# ---------------------------------------------------------------------------
# D1 / D2 / D3-style diagnostics (Meng & Cox 1992 framework)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DDiagnostic:
    """Result of one D-style imputation diagnostic.

    Parameters
    ----------
    name : str
        Diagnostic identifier (``"D1"``, ``"D2"`` or ``"D3"``).
    statistic : float
        Computed diagnostic statistic.
    reference : str
        Human-readable description of the reference distribution used.
    p_value : float or None
        p-value under the documented reference distribution, or ``None`` when
        no closed-form reference is available.

    Examples
    --------
    >>> import numpy as np
    >>> result = d1_mi_vs_reference(np.array([2.0]), np.array([2.0]),
    ...                             np.array([[0.04]]))
    >>> result.name
    'D1'
    """

    name: str
    statistic: float
    reference: str
    p_value: float | None = None


def d1_mi_vs_reference(
    q_bar: np.ndarray,
    q_reference: np.ndarray,
    total_cov: np.ndarray,
) -> DDiagnostic:
    """D1-style diagnostic: MI estimate versus an observed-data reference.

    Compares the pooled MI estimate ``q_bar`` with a reference estimate
    ``q_reference`` obtained from the observed (incomplete) data, for example a
    complete-case or observed-data maximum-likelihood fit.  Under a correct
    imputation model and MAR the two estimates should agree; a large
    discrepancy flags incompatibility between the imputation model and the
    observed data.

    The statistic is the squared Mahalanobis distance of the difference under
    the pooled total covariance::

        D1 = (q_bar - q_reference)' total_cov^{-1} (q_bar - q_reference)

    Reference distribution: ``chi-square(p)`` is used as an **approximation**
    (the exact small-sample distribution of the difference of two estimates is
    not a standard chi-square); this is documented rather than asserted.

    Parameters
    ----------
    q_bar : numpy.ndarray of shape (p,)
        Pooled MI estimate.
    q_reference : numpy.ndarray of shape (p,)
        Observed-data reference estimate (same parameterization as *q_bar*).
    total_cov : numpy.ndarray of shape (p, p)
        Pooled total covariance matrix of the MI estimate.

    Returns
    -------
    DDiagnostic
        Diagnostic carrying the statistic and an approximate chi-square
        p-value.

    Raises
    ------
    ValueError
        If the inputs are shape-incompatible or *total_cov* is not positive
        definite.

    Examples
    --------
    >>> import numpy as np
    >>> q = np.array([2.0])
    >>> result = d1_mi_vs_reference(q, q, np.array([[0.04]]))
    >>> result.statistic
    0.0
    """
    q = np.asarray(q_bar, dtype=float).reshape(-1)
    q_ref = np.asarray(q_reference, dtype=float).reshape(-1)
    cov_mat = _as_finite_float_array(total_cov, "total_cov")
    p = q.shape[0]
    if q_ref.shape[0] != p:
        msg = "q_reference must match the length of q_bar."
        raise ValueError(msg)
    if cov_mat.shape != (p, p):
        msg = "total_cov shape is incompatible with q_bar."
        raise ValueError(msg)
    _assert_positive_definite(cov_mat, "total_cov")
    diff = q - q_ref
    statistic = float(diff @ np.linalg.solve(cov_mat, diff))
    p_value = float(stats.chi2.sf(statistic, df=p))
    return DDiagnostic(
        name="D1",
        statistic=statistic,
        reference="chi-square(p) approximation",
        p_value=p_value,
    )


def d2_between_variability(
    q_bar: np.ndarray,
    between_cov: np.ndarray,
    within_cov: np.ndarray,
    m: int,
) -> DDiagnostic:
    """D2-style diagnostic: between- vs within-imputation variability.

    Compares the between-imputation covariance ``between_cov`` (B) with the
    within-imputation covariance ``within_cov`` (U_bar).  Under a proper
    imputation model the between-imputation variability should be consistent
    with the sampling variability; an unusually large B relative to U_bar
    signals that the imputation model injects excess variability.

    The statistic standardizes the trace of ``U_bar^{-1} B`` by the number of
    parameters::

        D2 = (m - 1) * trace(U_bar^{-1} B) / p

    Reference distribution: under the null that B and U_bar estimate the same
    underlying scale, ``(m - 1) * trace(U_bar^{-1} B)`` is approximated by a
    scaled chi-square; the exact distribution depends on *m* and *p* and is
    not available in closed form, so ``p_value`` is ``None`` and the statistic
    is intended for comparison across models/datasets rather than as a strict
    test.  This limitation is documented rather than hidden.

    Parameters
    ----------
    q_bar : numpy.ndarray of shape (p,)
        Pooled MI estimate (used only to determine *p*).
    between_cov : numpy.ndarray of shape (p, p)
        Between-imputation covariance B.
    within_cov : numpy.ndarray of shape (p, p)
        Within-imputation covariance U_bar (must be positive definite).
    m : int
        Number of imputations.

    Returns
    -------
    DDiagnostic
        Diagnostic carrying the statistic; ``p_value`` is ``None``.

    Raises
    ------
    ValueError
        If the inputs are shape-incompatible, *within_cov* is not positive
        definite, or fewer than 2 imputations are present.

    Examples
    --------
    >>> import numpy as np
    >>> q = np.array([2.0])
    >>> b = np.array([[0.04]])
    >>> u = np.array([[0.04]])
    >>> result = d2_between_variability(q, b, u, 5)
    >>> bool(result.statistic > 0)
    True
    """
    q = np.asarray(q_bar, dtype=float).reshape(-1)
    b_mat = _as_finite_float_array(between_cov, "between_cov")
    u_mat = _as_finite_float_array(within_cov, "within_cov")
    p = q.shape[0]
    if b_mat.shape != (p, p) or u_mat.shape != (p, p):
        msg = "between_cov and within_cov must both have shape (p, p)."
        raise ValueError(msg)
    _assert_positive_definite(u_mat, "within_cov")
    _require_imputations(int(m), "d2_between_variability")
    u_inv_b = np.linalg.solve(u_mat, b_mat)
    statistic = float((m - 1) * np.trace(u_inv_b) / p)
    return DDiagnostic(
        name="D2",
        statistic=statistic,
        reference="no closed-form reference; compare across models",
        p_value=None,
    )


def d3_imputation_sensitivity(
    coefs: np.ndarray,
    q_bar: np.ndarray,
    total_cov: np.ndarray,
) -> DDiagnostic:
    """D3-style diagnostic: sensitivity to a single imputation.

    Measures how much any one imputation's estimate deviates from the pooled
    estimate, relative to the pooled total covariance.  A large value indicates
    that the pooled result is driven (or unstable) because of individual
    imputations, i.e. sensitivity to the imputation model.

    The statistic is the maximum over imputations of the scaled squared
    Mahalanobis distance::

        D3 = max_i (m / (m - 1)) * (q_i - q_bar)' total_cov^{-1} (q_i - q_bar)

    The ``m / (m - 1)`` factor corrects for the fact that ``q_bar`` already
    contains ``q_i`` (under independence, ``q_i - q_bar`` has variance
    ``(m - 1)/m`` of the total).  Reference distribution: the maximum of *m*
    dependent approximately-chi-square(p) terms; no closed-form reference is
    available, so ``p_value`` is ``None`` and the statistic is a comparative
    diagnostic.

    Parameters
    ----------
    coefs : numpy.ndarray of shape (m, p)
        Per-imputation coefficient vectors.
    q_bar : numpy.ndarray of shape (p,)
        Pooled MI estimate.
    total_cov : numpy.ndarray of shape (p, p)
        Pooled total covariance matrix.

    Returns
    -------
    DDiagnostic
        Diagnostic carrying the statistic; ``p_value`` is ``None``.

    Raises
    ------
    ValueError
        If the inputs are shape-incompatible, *total_cov* is not positive
        definite, or fewer than 2 imputations are present.

    Examples
    --------
    >>> import numpy as np
    >>> coefs = np.array([[1.0], [1.2]])
    >>> q_bar = np.array([1.1])
    >>> result = d3_imputation_sensitivity(coefs, q_bar, np.array([[0.04]]))
    >>> bool(result.statistic >= 0)
    True
    """
    coefs_arr = _as_finite_float_array(coefs, "coefs")
    _require_ndim(coefs_arr, 2, "coefs")
    q = np.asarray(q_bar, dtype=float).reshape(-1)
    cov_mat = _as_finite_float_array(total_cov, "total_cov")
    m, p = coefs_arr.shape
    if q.shape[0] != p:
        msg = "q_bar must match the coefficient width."
        raise ValueError(msg)
    if cov_mat.shape != (p, p):
        msg = "total_cov shape is incompatible with coefs."
        raise ValueError(msg)
    _assert_positive_definite(cov_mat, "total_cov")
    _require_imputations(m, "d3_imputation_sensitivity")
    cov_inv = np.linalg.inv(cov_mat)
    distances = []
    for i in range(m):
        diff = coefs_arr[i] - q
        distances.append(float(diff @ cov_inv @ diff))
    statistic = float((m / (m - 1)) * max(distances))
    return DDiagnostic(
        name="D3",
        statistic=statistic,
        reference="max of m dependent approx. chi-square(p); no closed form",
        p_value=None,
    )


def composite_imputation_diagnostic(
    coefs: np.ndarray,
    covs: np.ndarray,
    q_reference: np.ndarray | None = None,
) -> dict[str, DDiagnostic]:
    """Composite D1/D2/D3-style diagnostic (documented, not a standard rule).

    A single "joint D1/D2/D3 decision rule" is **not** a standard inferential
    procedure in the multiple-imputation literature, and this function does not
    invent one.  Instead it returns the three documented diagnostics together
    so that a user can inspect them jointly.  When *q_reference* is supplied,
    the D1 diagnostic is included; otherwise only D2 and D3 are returned.

    Parameters
    ----------
    coefs : numpy.ndarray of shape (m, p)
        Per-imputation coefficient vectors.
    covs : numpy.ndarray of shape (m, p, p)
        Per-imputation sampling covariance matrices.
    q_reference : numpy.ndarray of shape (p,), optional
        Observed-data reference estimate enabling the D1 diagnostic.

    Returns
    -------
    dict of str to DDiagnostic
        Mapping with keys ``"D2"`` and ``"D3"`` (and ``"D1"`` when
        *q_reference* is given).  Each value is a :class:`DDiagnostic`.

    Raises
    ------
    ValueError
        If *coefs*/*covs* are invalid.

    Examples
    --------
    >>> import numpy as np
    >>> coefs = np.array([[1.0, 2.0], [1.1, 1.9]])
    >>> cov0 = np.array([[0.04, 0.0], [0.0, 0.04]])
    >>> result = composite_imputation_diagnostic(
    ...     coefs, np.stack([cov0, cov0]))
    >>> sorted(result)
    ['D2', 'D3']
    """
    pooled = pool_model_results(coefs, covs, family="linear")
    results: dict[str, DDiagnostic] = {}
    results["D2"] = d2_between_variability(
        pooled.q_bar, pooled.b, pooled.ubar, pooled.m
    )
    results["D3"] = d3_imputation_sensitivity(coefs, pooled.q_bar, pooled.t)
    if q_reference is not None:
        results["D1"] = d1_mi_vs_reference(pooled.q_bar, q_reference, pooled.t)
    return results
