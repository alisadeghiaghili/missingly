"""Fully conditional specification (FCS) multiple-imputation engine (issue #71).

This module holds a statistically motivated FCS engine, :func:`impute_fcs`,
that replaces the *approximations* used by :func:`~missingly.mice.impute_mice`
for categorical targets with explicit conditional-model contracts per target
type.  ``impute_mice`` is deliberately untouched: its golden-fixture behaviour
is pinned by ``tests/golden`` and must not move.

Conditional-model contracts
---------------------------
Each incomplete target column is modelled by one of the following kernels,
assigned automatically from the target's observed data or requested explicitly
through ``methods``:

``bayesian_ridge``
    Numeric targets (``int`` / ``float`` / nullable numeric dtypes).  One
    posterior draw from a scikit-learn ``BayesianRidge`` fit on the observed
    rows, i.e. ``predictive_mean + predictive_std * N(0, 1)`` — the same
    kernel ``impute_mice`` uses for numeric columns.  Method id
    ``"bayesian_ridge"``.
``logit``
    Categorical targets with exactly two observed levels (including ``bool``
    and ``boolean``).  A maximum-likelihood logistic regression:
    ``statsmodels`` ``Logit`` (unpenalised MLE, so coefficients are
    recoverable); on fit failure a scikit-learn ``LogisticRegression``
    (``lbfgs``, deterministic) is used and a :class:`UserWarning` names the
    column unless ``strict_mode=True``.  Imputed cells are Bernoulli draws
    from the fitted probabilities.  Method id ``"logit"``.
``multinomial``
    Unordered categorical targets with three or more observed levels.
    ``statsmodels`` ``MNLogit`` (reference-category multinomial logit MLE);
    fallback ``sklearn`` ``LogisticRegression(multi_class="multinomial",
    C=1e4)`` — a weakly penalised multinomial logit, effectively the MLE.
    Imputed cells are draws from the fitted category probabilities.
    Method id ``"multinomial"``.
``ordered``
    Ordered categorical targets (``pd.CategoricalDtype`` with
    ``ordered=True``) with two or more observed levels.  A proportional-odds
    model: ``statsmodels`` ``OrderedModel(distr="logit")`` fitted by BFGS;
    fallback ``sklearn`` multinomial logistic regression (the same fallback
    ``impute_polr`` documents).  Imputed cells are draws from the fitted
    category probabilities.  Method id ``"ordered"``.
``pmm``
    Numeric targets, predictive mean matching following the Type-1 shared-draw
    convention of :func:`~missingly.impute.impute_pmm`: recipients and donors
    are scored with the *same* ``BayesianRidge`` coefficient posterior draw,
    the ``n_nearest_donors`` closest donors are ordered canonically (distance,
    then index), and one is chosen uniformly at random per recipient.  The
    implementation is the shared :func:`missingly.impute._pmm_impute_column`
    helper, so donor selection is identical to ``impute_pmm``.
    Method id ``"pmm"``.

Degenerate cases (documented behaviour, not separate method ids):

* A target with no predictors (single-column frame or a ``predictor_matrix``
  row of all zeros) is resampled uniformly from its observed values — numeric
  — or from the empirical category distribution — categorical.
* A categorical target with a single observed level is filled with that level
  (there is nothing to learn); the method id is ``"constant"``.
* A conditional model whose fit or prediction raises falls back to the
  observed column mean (numeric) / modal code (categorical) with a
  :class:`UserWarning`, or raises :class:`~missingly.exceptions.ImputationError`
  when ``strict_mode=True`` — the same convention as :mod:`missingly.mice`.

FCS machinery
-------------
* **Visit sequence**: every sweep updates the incomplete targets in
  ``visit_sequence`` (default: column order, left to right).
* **Predictor matrix**: every other column by default; a boolean/0-1 matrix
  (validated exactly like ``impute_mice``'s) selects predictors per target.
  Complete opaque columns (datetime, timedelta, mixed object) are neither
  modelled nor used as predictors.
* **Bounds**: inclusive numeric bounds clip only newly imputed numeric values,
  after each draw — the same policy as ``impute_mice``.
* **Where mask**: an aligned boolean mask may only *restrict* the originally
  missing cells; observed cells are never touched (pinned by tests), and cells
  excluded by ``where`` stay missing in the output.
* **Iteration control**: chains run at most ``max_iter`` sweeps.  Convergence
  is assessed on the change of each target's *expected* imputed value (the
  conditional predictive mean — the deterministic component of the draw;
  Bernoulli/multinomial/posterior noise in individual draws is not treated as
  non-convergence).  A chain converges when that maximum absolute change is
  below ``convergence_tol`` for ``convergence_patience`` consecutive sweeps,
  and the chain then stops early.  Non-converged chains emit a
  :class:`UserWarning` and are reported through ``return_result``.  The
  default tolerance is an advisory heuristic calibrated on simulations: a
  settled mixed-data FCS chain still fluctuates by roughly 0.005-0.07 per
  sweep because draw noise propagates through the imputed predictor cells,
  a clean numeric chain settles near 1e-3, and a chaotic chain moves by O(1).
  For a rigorous between-chain assessment, run
  :func:`missingly.diagnostics.mice_convergence` (Gelman-Rubin R-hat) on the
  returned histories with ``n_imputations >= 2``.
* **Seeding**: ``random_state`` follows the package seed contract
  (:func:`missingly._validation.as_base_seed`); per-chain seeds come from
  ``numpy.random.SeedSequence(base_seed).spawn(n_imputations)`` exactly as in
  :func:`missingly.mice._chain_seeds`, and every stochastic draw inside a chain
  comes from that chain's single ``numpy.random.Generator``.
* **Multiple imputations**: ``n_imputations`` independent chains return Rubin-
  compatible completed DataFrames; pooling stays in :mod:`missingly.mi`.

Lint note
---------
The three ``import statsmodels`` statements are function-local on purpose:
statsmodels is a core dependency, but importing it lazily keeps
``import missingly`` light (the same rationale as
``missingly._model_impute._load_ordered_model_backend``).  The ``noqa:
TRY003`` markers cover deliberately long, user-facing validation messages —
the package's existing modules carry the same class of message as recorded
baseline debt.

This engine does **not** claim cross-tool parity with R ``mice``; see
``docs/source/fcs_engine.rst`` for what is and is not verified.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import BayesianRidge, LogisticRegression

from missingly._dtypes import (
    _normalize_missing,
    _restore_categorical_dtype,
    classify_frame,
    is_numeric_kind,
    normalize_frame,
    restore_dtypes,
)
from missingly._impute_helpers import _resolve_strict_mode, _warn_if_large
from missingly._model_impute import _fill_feature_matrix
from missingly._validation import (
    as_base_seed,
    validate_dataframe,
    validate_positive_int,
)
from missingly.exceptions import ImputationError
from missingly.mi_contracts import (
    ImputationPlan,
    ImputationResult,
    MIData,
    MissingnessSchema,
)
from missingly.impute import _pmm_impute_column
from missingly.mice import (
    _chain_seeds,
    _clip_pred_to_bounds,
    _require_observed_targets,
    _resolve_bounds,
    _resolve_imputation_mask,
    _validate_predictor_matrix,
    _validate_visit_sequence,
)

__all__ = ["impute_fcs"]

#: Method identifiers a caller may request through ``methods`` (plus ``"auto"``).
FCS_METHODS = ("bayesian_ridge", "logit", "multinomial", "ordered", "pmm")

#: Method ids recorded in an :class:`~missingly.mi_contracts.ImputationPlan`.
_METHOD_PASSTHROUGH = "passthrough"
_METHOD_CONSTANT = "constant"

#: Weak L2 strength for the sklearn multinomial-logit fallback (effectively MLE).
_FALLBACK_MULTINOMIAL_C = 1e4

# Observed-level counts that select (and validate) the conditional model.
_BINARY_LEVELS = 2
_MIN_MULTINOMIAL_LEVELS = 3

# Exceptions that a statsmodels/sklearn conditional-model failure may raise.
# Deliberately narrow: anything else propagates instead of being swallowed.
# (:class:`~missingly.exceptions.ImputationError` is not in this tuple, so a
# strict-mode re-raise can never be caught here.)
_MODEL_FAILURES = (ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError)

#: Human-readable requirement text used by ``_check_method_compatible``.
_METHOD_REQUIREMENT_TEXT = {
    "bayesian_ridge": "a numeric target",
    "pmm": "a numeric target",
    "logit": (f"a categorical target with exactly {_BINARY_LEVELS} observed levels"),
    "multinomial": (
        f"a categorical target with at least {_MIN_MULTINOMIAL_LEVELS} observed levels"
    ),
    "ordered": (f"a categorical target with at least {_BINARY_LEVELS} observed levels"),
}


@contextlib.contextmanager
def _quiet_statsmodels() -> Any:
    """Silence statsmodels fit warnings inside a ``with`` block.

    ``statsmodels`` emits ``ConvergenceWarning`` / ``HessianInversionWarning``
    for conditionally fitted models that the engine treats as ordinary fit
    failures (falling back or warning through the package's own convention).
    The context manager keeps those library warnings from drowning the
    package's own diagnostics; it is scoped to the fit call only.

    Examples
    --------
    >>> import warnings
    >>> with _quiet_statsmodels():
    ...     warnings.warn("suppressed", UserWarning)  # doctest: +SKIP
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


@dataclass(frozen=True)
class _ChainContext:
    """Pre-computed, chain-invariant execution state for one ``impute_fcs`` call.

    Attributes
    ----------
    work : pandas.DataFrame
        ``float64`` working frame: numeric columns as ``float64``, categorical
        columns as integer category codes (``NaN`` where missing).
    normalized : object
        The :class:`~missingly._dtypes.NormalizedFrame` of the input, needed to
        restore dtypes after the chains finish.
    imputation_mask : pandas.DataFrame
        Boolean mask of the cells this call must fill (``where`` already
        applied), restricted to the modelled columns.
    methods : dict
        Resolved per-target conditional method id.
    feature_indices : dict
        Per-column list of working-frame column positions used as predictors.
    visit_sequence : list
        Target columns to update in each sweep, in order.
    max_iter : int
        Maximum number of full sweeps per chain.
    bounds : dict | None
        Inclusive numeric bounds per target column.
    n_nearest_donors : int
        Donor-pool size for the ``pmm`` kernel.
    convergence_tol : float
        Maximum allowed absolute change of a target's expected imputed value
        between consecutive sweeps for a sweep to count as stable.
    convergence_patience : int
        Number of consecutive stable sweeps required to declare convergence.
    strict_mode : bool
        Raise instead of falling back when a conditional model fails.
    cats_by_col : dict
        Per categorical column, its observed category list (code order).
    """

    work: pd.DataFrame
    normalized: Any
    imputation_mask: pd.DataFrame
    methods: dict
    feature_indices: dict
    visit_sequence: list
    max_iter: int
    bounds: dict | None
    n_nearest_donors: int
    convergence_tol: float
    convergence_patience: int
    strict_mode: bool
    cats_by_col: dict


def _is_numeric_series(series: pd.Series) -> bool:
    """Return whether *series* has a numeric (integer or float) dtype.

    Parameters
    ----------
    series : pandas.Series
        Column to inspect.

    Returns
    -------
    bool
        ``True`` for integer and floating dtypes.
    """
    return pd.api.types.is_numeric_dtype(series)


def _encode_categorical(series: pd.Series) -> tuple[list, np.ndarray]:
    """Encode one categorical column to integer codes over its observed categories.

    The category order is the declared order for ``pd.CategoricalDtype``
    columns (unobserved categories dropped, order preserved) and the sorted
    unique order for ``object`` / ``string`` / ``boolean`` columns.  Missing
    cells encode to ``NaN``.

    Parameters
    ----------
    series : pandas.Series
        One non-numeric column of the modelled frame.

    Returns
    -------
    categories : list
        Observed category values in code order.
    codes : numpy.ndarray
        ``float64`` codes; ``NaN`` for missing cells.

    Examples
    --------
    >>> cats, codes = _encode_categorical(pd.Series(["b", None, "a", "b"]))
    >>> cats, codes.tolist()
    (['a', 'b'], [1.0, nan, 0.0, 1.0])
    """
    observed = series[series.notna()]
    dtype = series.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        present = set(observed.tolist())
        categories = [category for category in dtype.categories if category in present]
    else:
        categories = list(pd.Categorical(observed).categories)
    code_of = {category: index for index, category in enumerate(categories)}
    codes = np.empty(len(series), dtype=np.float64)
    values = series.to_numpy(dtype=object)
    for position, value in enumerate(values):
        if pd.isna(value):
            codes[position] = np.nan
        else:
            codes[position] = code_of[value]
    return categories, codes


def _categorical_draws(proba: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw one category per row from row-wise category probabilities.

    Parameters
    ----------
    proba : numpy.ndarray, shape (n, k)
        Non-negative row-stochastic probability matrix.
    rng : numpy.random.Generator
        Chain generator for the uniform draws.

    Returns
    -------
    numpy.ndarray
        ``float64`` codes in ``0..k-1``, one per row.

    Examples
    --------
    >>> draws = _categorical_draws(
    ...     np.array([[1.0, 0.0]]), np.random.default_rng(0)
    ... )
    >>> draws.tolist()
    [0.0]
    """
    u = np.asarray(rng.random(proba.shape[0]), dtype=np.float64)
    cdf = np.cumsum(proba, axis=1)
    indices = (u[:, None] > cdf).sum(axis=1)
    return np.clip(indices, 0, proba.shape[1] - 1).astype(np.float64)


def _binary_proba(
    x_obs: np.ndarray, y_obs: np.ndarray, x_miss: np.ndarray
) -> np.ndarray:
    """Fitted Bernoulli probabilities for the binary conditional model.

    Parameters
    ----------
    x_obs : numpy.ndarray, shape (n_obs, p)
        Predictor rows of the observed target cells.
    y_obs : numpy.ndarray, shape (n_obs,)
        Target codes in ``{0, 1}``.
    x_miss : numpy.ndarray, shape (n_miss, p)
        Predictor rows to score.

    Returns
    -------
    numpy.ndarray
        ``P(y == 1 | x)`` for the missing rows.
    """
    try:
        # Lazy import keeps ``import missingly`` light (see module docstring).
        import statsmodels.api as sm  # noqa: PLC0415

        with _quiet_statsmodels():
            fitted = sm.Logit(y_obs.astype(np.float64), sm.add_constant(x_obs)).fit(
                disp=False
            )
            return np.asarray(fitted.predict(sm.add_constant(x_miss)), dtype=np.float64)
    except _MODEL_FAILURES:
        pass
    fallback = LogisticRegression(max_iter=1000)
    fallback.fit(x_obs, y_obs)
    proba = np.asarray(fallback.predict_proba(x_miss), dtype=np.float64)
    return proba[:, 1]


def _multinomial_proba(
    x_obs: np.ndarray, codes_obs: np.ndarray, x_miss: np.ndarray
) -> np.ndarray:
    """Fitted category probabilities for the multinomial conditional model.

    Parameters
    ----------
    x_obs : numpy.ndarray, shape (n_obs, p)
        Predictor rows of the observed target cells.
    codes_obs : numpy.ndarray, shape (n_obs,)
        Integer target codes in ``0..k-1``.
    x_miss : numpy.ndarray, shape (n_miss, p)
        Predictor rows to score.

    Returns
    -------
    numpy.ndarray
        Row-stochastic ``(n_miss, k)`` probability matrix.
    """
    codes = codes_obs.astype(np.int64)
    try:
        # Lazy import keeps ``import missingly`` light (see module docstring).
        from statsmodels.discrete.discrete_model import (  # noqa: PLC0415
            MNLogit,
        )

        # statsmodels discrete models add no intercept automatically, so the
        # reference-category logits would be forced through the origin without
        # an explicit constant column.
        design_obs = np.hstack([np.ones((x_obs.shape[0], 1)), x_obs])
        design_miss = np.hstack([np.ones((x_miss.shape[0], 1)), x_miss])
        with _quiet_statsmodels():
            fitted = MNLogit(codes, design_obs).fit(disp=False)
            return np.asarray(fitted.predict(design_miss), dtype=np.float64)
    except _MODEL_FAILURES:
        pass
    fallback = LogisticRegression(
        multi_class="multinomial", C=_FALLBACK_MULTINOMIAL_C, max_iter=1000
    )
    fallback.fit(x_obs, codes)
    proba = np.asarray(fallback.predict_proba(x_miss), dtype=np.float64)
    # Reorder predict_proba columns (sklearn class order) into code order 0..k-1.
    order = [
        int(np.flatnonzero(fallback.classes_ == code)[0])
        for code in range(proba.shape[1])
    ]
    return proba[:, order]


def _ordered_proba(
    x_obs: np.ndarray, codes_obs: np.ndarray, x_miss: np.ndarray
) -> np.ndarray:
    """Fitted category probabilities for the proportional-odds model.

    Parameters
    ----------
    x_obs : numpy.ndarray, shape (n_obs, p)
        Predictor rows of the observed target cells.
    codes_obs : numpy.ndarray, shape (n_obs,)
        Integer target codes in category order, ``0..k-1``.
    x_miss : numpy.ndarray, shape (n_miss, p)
        Predictor rows to score.

    Returns
    -------
    numpy.ndarray
        Row-stochastic ``(n_miss, k)`` probability matrix.
    """
    codes = codes_obs.astype(np.int64)
    proba: np.ndarray | None = None
    try:
        # Lazy import keeps ``import missingly`` light (see module docstring).
        from statsmodels.miscmodels.ordinal_model import (  # noqa: PLC0415
            OrderedModel,
        )

        with _quiet_statsmodels():
            fitted = OrderedModel(codes, x_obs, distr="logit").fit(
                method="bfgs", disp=False, maxiter=500
            )
            candidate = np.asarray(fitted.predict(x_miss), dtype=np.float64)
        if candidate.shape[1] == len(np.unique(codes)):
            proba = candidate
    except _MODEL_FAILURES:
        proba = None
    if proba is None:
        return _multinomial_proba(x_obs, codes_obs, x_miss)
    return proba


def _model_failure(
    col: str, exc: Exception, strict_mode: bool, fallback: np.ndarray
) -> np.ndarray:
    """Handle a conditional-model failure inside the FCS loop.

    Mirrors :func:`missingly.mice._mice_model_failure`: under ``strict_mode``
    raise :class:`~missingly.exceptions.ImputationError`; otherwise warn and
    return *fallback*.

    Parameters
    ----------
    col : str
        Target column whose conditional model failed.
    exc : Exception
        The caught fit/predict failure.
    strict_mode : bool
        Raise instead of falling back when true.
    fallback : numpy.ndarray
        Replacement draws used when not strict.

    Returns
    -------
    numpy.ndarray
        *fallback*; never returns when strict.

    Raises
    ------
    ImputationError
        If ``strict_mode`` is true.

    Warns
    -----
    UserWarning
        If ``strict_mode`` is false, naming the affected column.
    """
    if strict_mode:
        raise ImputationError(column=col, strategy="impute_fcs", original=exc) from exc
    warnings.warn(
        f"Conditional model for column {col!r} failed to fit or "
        f"predict ({exc}); falling back to the observed column "
        "mean/mode. Set strict_mode=True to raise instead.",
        UserWarning,
        # _model_failure -> _conditional_draw -> _run_fcs_chain -> _run_chains
        # -> impute_fcs -> caller.
        stacklevel=6,
    )
    return fallback


def _no_predictor_draw(
    z: pd.DataFrame,
    col: str,
    mask: pd.Series,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw for a target with no predictors: resample the observed pool.

    Numeric targets resample observed values uniformly; categorical targets
    draw from the empirical category distribution.  The expected value is the
    observed mean, which keeps the convergence criterion well defined.

    Parameters
    ----------
    z : pandas.DataFrame
        Current chain state (working frame).
    col : str
        Target column label.
    mask : pandas.Series
        Boolean mask of the cells to draw.
    rng : numpy.random.Generator
        The chain generator.

    Returns
    -------
    tuple of numpy.ndarray
        ``(draws, expected)``.

    Examples
    --------
    >>> frame = pd.DataFrame({"x": [1.0, 2.0, np.nan]})
    >>> mask = frame["x"].isna()
    >>> draws, expected = _no_predictor_draw(
    ...     frame, "x", mask, np.random.default_rng(0)
    ... )
    >>> bool(np.isin(draws, [1.0, 2.0]).all()) and float(expected[0]) == 1.5
    True
    """
    observed = z.loc[~mask, col].to_numpy(dtype=np.float64)
    n_missing = int(mask.sum())
    if _is_numeric_series(z[col]):
        draws = rng.choice(observed, size=n_missing, replace=True)
    else:
        counts = np.bincount(observed.astype(np.int64))
        probabilities = counts / counts.sum()
        tiled = np.tile(probabilities[None, :], (n_missing, 1))
        draws = _categorical_draws(tiled, rng)
    expected = np.full(n_missing, float(np.mean(observed)))
    return draws, expected


def _conditional_draw(
    method: str,
    col: str,
    z: pd.DataFrame,
    mask: pd.Series,
    feature_cols: list,
    rng: np.random.Generator,
    bounds: dict | None,
    strict_mode: bool,
    n_nearest_donors: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run one target column's conditional model and return draws + expectations.

    Parameters
    ----------
    method : str
        Resolved method id for *col*.
    col : str
        Target column label.
    z : pandas.DataFrame
        Current chain state (working frame), not modified here.
    mask : pandas.Series
        Boolean mask of the cells of *col* to draw.
    feature_cols : list
        Predictor column labels available to this target.
    rng : numpy.random.Generator
        The chain generator; all stochasticity comes from it.
    bounds : dict | None
        Inclusive numeric bounds (numeric targets only).
    strict_mode : bool
        Raise instead of falling back on model failure.
    n_nearest_donors : int
        Donor-pool size for the ``pmm`` method.

    Returns
    -------
    draws : numpy.ndarray
        One imputed value per masked cell, in working units.
    expected : numpy.ndarray
        Per-row expected imputed value (conditional predictive mean, or the
        draw mean for resampling-based kernels).  Used by the convergence
        criterion.
    """
    observed = ~mask
    y_obs = z.loc[observed, col].to_numpy(dtype=np.float64)
    n_missing = int(mask.sum())

    if not feature_cols:
        return _no_predictor_draw(z, col, mask, rng)

    x_obs = z.loc[observed, feature_cols].to_numpy(dtype=np.float64)
    x_miss = z.loc[mask, feature_cols].to_numpy(dtype=np.float64)
    x_obs, x_miss = _fill_feature_matrix(x_obs, x_miss)

    try:
        if method == "bayesian_ridge":
            estimator = BayesianRidge().fit(x_obs, y_obs)
            mean, std = estimator.predict(x_miss, return_std=True)
            draws = rng.normal(
                np.asarray(mean, dtype=np.float64),
                np.asarray(std, dtype=np.float64),
            )
            expected = np.asarray(mean, dtype=np.float64)
        elif method == "pmm":
            sub = z[[*feature_cols, col]].copy()
            _pmm_impute_column(sub, col, mask, feature_cols, rng, n_nearest_donors)
            draws = sub.loc[mask, col].to_numpy(dtype=np.float64)
            expected = np.full(n_missing, float(np.mean(draws)))
        elif method == "logit":
            proba = _binary_proba(x_obs, y_obs, x_miss)
            draws = (rng.random(n_missing) < proba).astype(np.float64)
            expected = proba
        elif method == "multinomial":
            proba = _multinomial_proba(x_obs, y_obs, x_miss)
            draws = _categorical_draws(proba, rng)
            expected = proba @ np.arange(proba.shape[1])
        elif method == "ordered":
            proba = _ordered_proba(x_obs, y_obs, x_miss)
            draws = _categorical_draws(proba, rng)
            expected = proba @ np.arange(proba.shape[1])
        elif method == _METHOD_CONSTANT:
            counts = np.bincount(y_obs.astype(np.int64))
            draws = np.full(n_missing, float(counts.argmax()))
            expected = draws.copy()
        else:  # pragma: no cover - methods are resolved before the loop
            # Long message is user-facing; see module docstring lint note.
            raise ValueError(f"unknown FCS method {method!r}")  # noqa: TRY003
    except _MODEL_FAILURES as exc:
        if _is_numeric_series(z[col]):
            fallback = np.full(n_missing, float(np.mean(y_obs)))
        else:
            counts = np.bincount(y_obs.astype(np.int64))
            fallback = np.full(n_missing, float(counts.argmax()))
        draws = _model_failure(col, exc, strict_mode, fallback)
        expected = np.full(n_missing, float(np.mean(draws)))

    if method in ("bayesian_ridge", "pmm") and bounds is not None:
        draws = _clip_pred_to_bounds(draws, bounds, col)
    return draws, expected


def _run_fcs_chain(
    context: _ChainContext, rng: np.random.Generator
) -> tuple[pd.DataFrame, dict, bool]:
    """Run one FCS chain to convergence or ``max_iter`` sweeps.

    Parameters
    ----------
    context : _ChainContext
        Chain-invariant execution state.
    rng : numpy.random.Generator
        This chain's generator (its only source of randomness).

    Returns
    -------
    z : pandas.DataFrame
        Completed working frame.
    history : dict
        ``{col: [mean(draws)_iter_1, ...]}`` — compatible with
        :func:`missingly.diagnostics.mice_convergence`.
    converged : bool
        Whether the convergence criterion fired.
    """
    z = context.work.copy()
    history: dict = {col: [] for col in context.visit_sequence}
    expected_history: dict = {col: [] for col in context.visit_sequence}

    # Initialise missing cells with column means (same convention as mice.py).
    for col in context.visit_sequence:
        mask = context.imputation_mask[col]
        observed_mean = float(np.nanmean(z.loc[~mask, col].to_numpy()))
        z.loc[mask, col] = observed_mean

    converged = False
    previous: np.ndarray | None = None
    stable = 0
    for _ in range(context.max_iter):
        for col in context.visit_sequence:
            mask = context.imputation_mask[col]
            feature_cols = [z.columns[index] for index in context.feature_indices[col]]
            draws, expected = _conditional_draw(
                method=context.methods[col],
                col=col,
                z=z,
                mask=mask,
                feature_cols=feature_cols,
                rng=rng,
                bounds=context.bounds,
                strict_mode=context.strict_mode,
                n_nearest_donors=context.n_nearest_donors,
            )
            z.loc[mask, col] = draws
            history[col].append(float(np.mean(draws)))
            expected_history[col].append(float(np.mean(expected)))

        current = np.array(
            [expected_history[col][-1] for col in context.visit_sequence]
        )
        if previous is not None:
            delta = float(np.max(np.abs(current - previous)))
            stable = stable + 1 if delta < context.convergence_tol else 0
            if stable >= context.convergence_patience:
                converged = True
                break
        previous = current
    return z, history, converged


def _decode_chain(
    z: pd.DataFrame, context: _ChainContext, index: pd.Index
) -> pd.DataFrame:
    """Map a completed working frame back to the original dtypes.

    Parameters
    ----------
    z : pandas.DataFrame
        Completed working frame (numeric ``float64``, categorical codes).
    context : _ChainContext
        Execution state holding ``cats_by_col`` and ``normalized``.
    index : pandas.Index
        The original frame index (equals ``z.index``).

    Returns
    -------
    pandas.DataFrame
        Decoded frame in modelled-column order, ready for
        :func:`~missingly._dtypes.restore_dtypes`.

    Examples
    --------
    >>> frame = pd.DataFrame({"g": ["a", None]}, index=[0, 1])
    >>> from missingly._dtypes import normalize_frame
    >>> normalized = normalize_frame(frame, "fcs")
    >>> work = normalized.frame.copy()
    >>> work["g"] = [0.0, 0.0]
    >>> context = _ChainContext(
    ...     work=work, normalized=normalized, imputation_mask=work.isna(),
    ...     methods={}, feature_indices={}, visit_sequence=[], max_iter=1,
    ...     bounds=None, n_nearest_donors=5, convergence_tol=1e-4,
    ...     convergence_patience=2, strict_mode=False, cats_by_col={"g": ["a"]},
    ... )
    >>> _decode_chain(work, context, frame.index)["g"].tolist()
    ['a', 'a']
    """
    decoded = z.copy()
    for col, categories in context.cats_by_col.items():
        codes = np.clip(np.rint(decoded[col].to_numpy()), 0, len(categories) - 1)
        labels = np.array([categories[int(code)] for code in codes], dtype=object)
        decoded[col] = _restore_categorical_dtype(
            pd.Series(labels, index=index, name=col),
            context.normalized.frame[col].dtype,
        )
    return decoded


def _feature_indices(columns: pd.Index, predictor_matrix: pd.DataFrame | None) -> dict:
    """Map every column label to its predictor column positions.

    Parameters
    ----------
    columns : pandas.Index
        Working-frame column labels.
    predictor_matrix : pandas.DataFrame | None
        Validated boolean/0-1 matrix or ``None`` for "all other columns".

    Returns
    -------
    dict
        ``{column: [positions]}`` for every column label.

    Examples
    --------
    >>> cols = pd.Index(["a", "b", "c"])
    >>> _feature_indices(cols, None)["a"]
    [1, 2]
    """
    indices: dict = {}
    for position, column in enumerate(columns):
        if predictor_matrix is None:
            indices[column] = [k for k in range(len(columns)) if k != position]
        else:
            indices[column] = np.flatnonzero(
                predictor_matrix.loc[column, columns].to_numpy(dtype=bool)
            ).tolist()
    return indices


def _auto_method(numeric: bool, levels: int, ordered: bool) -> str:
    """Return the automatic conditional method for one target column.

    Parameters
    ----------
    numeric : bool
        Whether the target has a numeric kind.
    levels : int
        Number of observed levels (categories for categorical targets).
    ordered : bool
        Whether a categorical target is an ordered ``pd.CategoricalDtype``.

    Returns
    -------
    str
        Method id (or ``"constant"`` for a single observed level).

    Examples
    --------
    >>> _auto_method(True, 1, False)
    'bayesian_ridge'
    >>> _auto_method(False, 2, False)
    'logit'
    >>> _auto_method(False, 3, True)
    'ordered'
    >>> _auto_method(False, 3, False)
    'multinomial'
    >>> _auto_method(False, 1, False)
    'constant'
    """
    if numeric:
        return "bayesian_ridge"
    if levels <= 1:
        return _METHOD_CONSTANT
    if levels == _BINARY_LEVELS:
        return "logit"
    if ordered:
        return "ordered"
    return "multinomial"


def _check_method_compatible(
    col: Hashable, method: str, numeric: bool, levels: int
) -> None:
    """Raise ``ValueError`` when *method* does not fit target *col*.

    Parameters
    ----------
    col : hashable
        Target column label.
    method : str
        Requested method id.
    numeric : bool
        Whether the target has a numeric kind.
    levels : int
        Number of observed levels.

    Raises
    ------
    ValueError
        On any target/model mismatch (the message names both).

    Examples
    --------
    >>> _check_method_compatible("x", "pmm", False, 5)
    Traceback (most recent call last):
        ...
    ValueError: methods['x']='pmm' requires a numeric target; 'x' is 5-level categorical
    """
    fits = {
        "bayesian_ridge": numeric,
        "pmm": numeric,
        "logit": not numeric and levels == _BINARY_LEVELS,
        "multinomial": not numeric and levels >= _MIN_MULTINOMIAL_LEVELS,
        "ordered": not numeric and levels >= _BINARY_LEVELS,
    }.get(method, True)
    if not fits:
        actual = "numeric" if numeric else f"{levels}-level categorical"
        requirement = _METHOD_REQUIREMENT_TEXT[method]
        # Long message is user-facing; see module docstring lint note.
        message = (
            f"methods[{col!r}]={method!r} requires {requirement}; {col!r} is {actual}"
        )
        raise ValueError(message)


def _resolve_methods(
    numeric_by_col: Mapping,
    levels_by_col: Mapping,
    ordered_by_col: Mapping,
    missing_targets: list,
    methods_override: Mapping | None,
) -> dict:
    """Resolve the per-target conditional method contract.

    Parameters
    ----------
    numeric_by_col : mapping
        ``{column: bool}`` — whether each column is numeric.
    levels_by_col : mapping
        ``{column: int}`` — observed category count per categorical column.
    ordered_by_col : mapping
        ``{column: bool}`` — whether a categorical column is ordered.
    missing_targets : list
        Columns with at least one cell enabled for imputation.
    methods_override : mapping | None
        Caller-supplied per-column method requests (``"auto"`` allowed).

    Returns
    -------
    dict
        ``{column: method_id}`` for every missing target.

    Raises
    ------
    ValueError
        If a requested column is not an imputation target, or a requested
        method is unknown or incompatible with the target's data.

    Examples
    --------
    >>> _resolve_methods({"x": True}, {}, {}, ["x"], None)
    {'x': 'bayesian_ridge'}
    >>> _resolve_methods({"g": False}, {"g": 2}, {"g": False}, ["g"], None)
    {'g': 'logit'}
    """
    resolved: dict = {}
    override = dict(methods_override or {})
    unknown_columns = sorted(
        str(column) for column in set(override) - set(missing_targets)
    )
    if unknown_columns:
        # Long message is user-facing; see module docstring lint note.
        message = (
            "methods references columns that are not imputation targets: "
            f"{unknown_columns}"
        )
        raise ValueError(message)
    for col in missing_targets:
        numeric = bool(numeric_by_col.get(col, False))
        levels = int(levels_by_col.get(col, 0))
        ordered = bool(ordered_by_col.get(col, False))
        requested = override.get(col, "auto")
        if not isinstance(requested, str):
            # Long message is user-facing; see module docstring lint note.
            raise TypeError(  # noqa: TRY003
                f"methods[{col!r}] must be a string"
            )
        if requested == "auto":
            requested = _auto_method(numeric, levels, ordered)
        elif requested not in FCS_METHODS:
            # Long message is user-facing; see module docstring lint note.
            message = (
                f"methods[{col!r}]={requested!r} is unknown; "
                f"expected 'auto' or one of {list(FCS_METHODS)}"
            )
            raise ValueError(message)
        _check_method_compatible(col, requested, numeric, levels)
        resolved[col] = requested
    return resolved


def _check_constant_targets(
    methods: dict, work: pd.DataFrame, imputation_mask: pd.DataFrame
) -> None:
    """Rewrite classifier methods to ``constant`` for single-level targets.

    A categorical target whose observed values form a single level carries no
    information for a classifier; the engine fills every masked cell with that
    level instead (documented degenerate behaviour).  Numeric methods and
    ``"constant"`` entries are left untouched.

    Parameters
    ----------
    methods : dict
        Resolved methods, updated in place.
    work : pandas.DataFrame
        Working frame with categorical codes.
    imputation_mask : pandas.DataFrame
        Cells to fill, indexed by column.

    Examples
    --------
    >>> import pandas as pd
    >>> work = pd.DataFrame({"g": [0.0, 0.0]})
    >>> mask = pd.DataFrame({"g": [False, True]})
    >>> methods = {"g": "logit"}
    >>> _check_constant_targets(methods, work, mask)
    >>> methods["g"]
    'constant'
    """
    for col, method in methods.items():
        if method in ("logit", "multinomial", "ordered"):
            observed = work.loc[~imputation_mask[col], col].to_numpy()
            if observed.size == 0 or len(np.unique(observed)) <= 1:
                methods[col] = _METHOD_CONSTANT


def _build_work_frame(
    df_norm: pd.DataFrame, normalized: Any
) -> tuple[pd.DataFrame, dict, dict, dict, dict]:
    """Build the float working frame and the per-column contract inputs.

    Parameters
    ----------
    df_norm : pandas.DataFrame
        Normalised input frame (missing values already ``NaN``).
    normalized : object
        :class:`~missingly._dtypes.NormalizedFrame` of the same input.

    Returns
    -------
    work : pandas.DataFrame
        ``float64`` working frame; categorical columns hold integer codes.
    numeric_by_col : dict
        ``{column: bool}`` numeric-kind flags.
    levels_by_col : dict
        ``{column: int}`` observed category counts (categorical columns).
    ordered_by_col : dict
        ``{column: bool}`` ordered-categorical flags.
    cats_by_col : dict
        ``{column: list}`` observed categories in code order.
    """
    kinds = classify_frame(df_norm)
    numeric_by_col: dict = {}
    levels_by_col: dict = {}
    ordered_by_col: dict = {}
    cats_by_col: dict = {}
    work = normalized.frame.copy()
    for column in normalized.frame.columns:
        numeric_by_col[column] = is_numeric_kind(kinds[column])
        if not numeric_by_col[column]:
            categories, codes = _encode_categorical(normalized.frame[column])
            cats_by_col[column] = categories
            levels_by_col[column] = len(categories)
            work[column] = codes
        dtype = df_norm[column].dtype
        ordered_by_col[column] = bool(
            isinstance(dtype, pd.CategoricalDtype) and dtype.ordered
        )
    return work, numeric_by_col, levels_by_col, ordered_by_col, cats_by_col


def _build_chain_context(
    df_norm: pd.DataFrame,
    imputation_mask: pd.DataFrame,
    missing_targets: list,
    visit_sequence: list | None,
    predictor_matrix: pd.DataFrame | None,
    bounds: dict | None,
    methods_override: Mapping | None,
    max_iter: int,
    n_nearest_donors: int,
    convergence_tol: float,
    convergence_patience: int,
    effective_strict: bool,
) -> tuple[_ChainContext, dict]:
    """Normalise, encode and resolve everything the chain loop needs.

    Parameters
    ----------
    df_norm : pandas.DataFrame
        Normalised input frame.
    imputation_mask : pandas.DataFrame
        Cells to fill (``where`` already applied).
    missing_targets : list
        Target column labels.
    visit_sequence : list | None
        Caller's visit order, if any.
    predictor_matrix : pandas.DataFrame | None
        Validated caller matrix, if any.
    bounds : dict | None
        Resolved numeric bounds, if any.
    methods_override : mapping | None
        Caller's per-column method requests, if any.
    max_iter : int
        Sweep cap.
    n_nearest_donors : int
        PMM donor-pool size.
    convergence_tol : float
        Convergence tolerance.
    convergence_patience : int
        Convergence patience.
    effective_strict : bool
        Resolved strict-mode flag.

    Returns
    -------
    context : _ChainContext
        Chain-invariant execution state.
    methods : dict
        Resolved per-target method ids.
    """
    normalized = normalize_frame(df_norm, "impute_fcs", targets=missing_targets)
    _require_observed_targets(missing_targets, df_norm.isna())
    (
        work,
        numeric_by_col,
        levels_by_col,
        ordered_by_col,
        cats_by_col,
    ) = _build_work_frame(df_norm, normalized)
    methods = _resolve_methods(
        numeric_by_col, levels_by_col, ordered_by_col, missing_targets, methods_override
    )
    visit_order = (
        list(missing_targets) if visit_sequence is None else list(visit_sequence)
    )
    feature_indices = _feature_indices(work.columns, predictor_matrix)
    _check_constant_targets(methods, work, imputation_mask.loc[:, work.columns])
    context = _ChainContext(
        work=work,
        normalized=normalized,
        imputation_mask=imputation_mask.loc[:, work.columns],
        methods=methods,
        feature_indices=feature_indices,
        visit_sequence=visit_order,
        max_iter=max_iter,
        bounds=bounds,
        n_nearest_donors=int(n_nearest_donors),
        convergence_tol=float(convergence_tol),
        convergence_patience=int(convergence_patience),
        strict_mode=effective_strict,
        cats_by_col=cats_by_col,
    )
    return context, methods


def _warn_non_converged(converged_flags: list, context: _ChainContext) -> None:
    """Emit the non-convergence :class:`UserWarning` for one call's chains.

    Parameters
    ----------
    converged_flags : list of bool
        Per-chain convergence outcomes.
    context : _ChainContext
        Execution state carrying the criterion settings named in the warning.

    Warns
    -----
    UserWarning
        If any chain did not converge, naming the chain indices.
    """
    non_converged = [
        position for position, flag in enumerate(converged_flags) if not flag
    ]
    if non_converged:
        warnings.warn(
            f"impute_fcs: chain(s) {non_converged} did not satisfy the "
            "convergence criterion (max change in expected imputed value < "
            f"{context.convergence_tol} for "
            f"{context.convergence_patience} consecutive sweeps) within "
            f"max_iter={context.max_iter} sweeps; their completed values may "
            "not reflect a stationary distribution. Increase max_iter or "
            "inspect the return_history traces.",
            UserWarning,
            stacklevel=4,
        )


def _run_chains(
    context: _ChainContext,
    chain_seeds: tuple,
    df_norm: pd.DataFrame,
    retained_missing_mask: pd.DataFrame,
) -> tuple[list, list, list]:
    """Run every chain, decode, restore dtypes and re-apply retained missing.

    Parameters
    ----------
    context : _ChainContext
        Chain-invariant execution state.
    chain_seeds : tuple of int
        One independent seed per chain.
    df_norm : pandas.DataFrame
        Normalised input frame (index source for decoded frames).
    retained_missing_mask : pandas.DataFrame
        Originally missing cells deliberately left missing.

    Returns
    -------
    frames : list of pandas.DataFrame
        Completed frames, one per chain.
    histories : list of dict
        Per-chain ``{column: [per-iteration mean of drawn values]}``.
    converged_flags : list of bool
        Per-chain convergence outcomes.
    """
    frames: list = []
    histories: list = []
    converged_flags: list = []
    for seed in chain_seeds:
        z, history, converged = _run_fcs_chain(context, np.random.default_rng(seed))
        decoded = _decode_chain(z, context, df_norm.index)
        result = restore_dtypes(decoded, context.normalized, input_order=True)
        if retained_missing_mask.any(axis=None):
            result = result.mask(retained_missing_mask.loc[:, result.columns])
        frames.append(result)
        histories.append(history)
        converged_flags.append(converged)
    _warn_non_converged(converged_flags, context)
    return frames, histories, converged_flags


@dataclass(frozen=True)
class _RunMeta:
    """Execution metadata carried into the typed-result builder.

    Attributes
    ----------
    imputation_mask : pandas.DataFrame
        Cells this call must fill (``where`` already applied).
    retained_missing_mask : pandas.DataFrame
        Originally missing cells deliberately left missing.
    where : pandas.DataFrame | None
        The caller's ``where`` mask, if any.
    methods : dict
        Resolved per-target method ids.
    n_imputations : int
        Number of chains.
    max_iter : int
        Sweep cap.
    chain_seeds : tuple of int
        Per-chain seeds.
    bounds : dict | None
        Resolved numeric bounds.
    visit_sequence : list | None
        Caller's visit order, if any.
    predictor_matrix : pandas.DataFrame | None
        Caller's predictor matrix, if any.
    convergence_tol : float
        Convergence tolerance (provenance text).
    convergence_patience : int
        Convergence patience (provenance text).
    """

    imputation_mask: pd.DataFrame
    retained_missing_mask: pd.DataFrame
    where: pd.DataFrame | None
    methods: dict
    n_imputations: int
    max_iter: int
    chain_seeds: tuple
    bounds: dict | None
    visit_sequence: list | None
    predictor_matrix: pd.DataFrame | None
    convergence_tol: float
    convergence_patience: int


def _build_fcs_result(
    df: pd.DataFrame,
    frames: list,
    histories: list,
    converged_flags: list,
    meta: _RunMeta,
) -> ImputationResult:
    """Assemble the immutable :class:`ImputationResult` for ``return_result``.

    Parameters
    ----------
    df : pandas.DataFrame
        Original incomplete input.
    frames : list of pandas.DataFrame
        Completed chains, one per imputation.
    histories : list of dict
        Per-chain ``{column: [per-iteration mean of drawn values]}``.
    converged_flags : list of bool
        Per-chain convergence outcome.
    meta : _RunMeta
        Execution metadata (masks, resolved methods, seeds, controls).

    Returns
    -------
    ImputationResult
        Validated result object; ``MIData``'s own post-init enforces the
        observed-cell and completed-cell invariants.
    """
    schema = MissingnessSchema.from_dataframe(df, imputation_mask=meta.imputation_mask)
    plan_methods = {
        column: meta.methods.get(column, _METHOD_PASSTHROUGH) for column in df.columns
    }
    constraints = {
        column: f"bounds=[{lower}, {upper}]"
        for column, (lower, upper) in (meta.bounds or {}).items()
    }
    provenance: dict = {
        "engine": "impute_fcs",
        "convergence_criterion": (
            "max|change in expected imputed value| < "
            f"{meta.convergence_tol} for {meta.convergence_patience} "
            "consecutive sweeps"
        ),
        "visit_sequence": (
            [str(column) for column in meta.visit_sequence]
            if meta.visit_sequence is not None
            else "column_order"
        ),
        "predictor_matrix": (
            "all_other_columns" if meta.predictor_matrix is None else "user_supplied"
        ),
    }
    if meta.where is not None:
        provenance["where_mask"] = "original_missing_subset"
    plan = ImputationPlan(
        methods=plan_methods,
        n_imputations=meta.n_imputations,
        max_iter=meta.max_iter,
        seed_sequence=meta.chain_seeds,
        constraints=constraints,
        provenance=provenance,
    )
    data = MIData(df.copy(deep=True), schema, plan, tuple(frames))
    contract_histories = tuple(
        {
            column: tuple(float(value) for value in trace)
            for column, trace in history.items()
        }
        for history in histories
    )
    warnings_text = [
        f"Chain {position} did not satisfy the convergence criterion within "
        f"max_iter={meta.max_iter} sweeps; its completed values may not "
        "reflect a stationary distribution."
        for position, converged in enumerate(converged_flags)
        if not converged
    ]
    return ImputationResult(
        data=data,
        histories=contract_histories,
        warnings=tuple(warnings_text),
        validation={
            "convergence_assessed": True,
            "all_chains_converged": bool(all(converged_flags)),
            "structural_missingness_retained": bool(
                meta.retained_missing_mask.any(axis=None)
            ),
        },
    )


def _validate_convergence_tol(convergence_tol: Any) -> None:
    """Raise ``ValueError`` unless *convergence_tol* is a positive finite number.

    Parameters
    ----------
    convergence_tol : object
        Candidate tolerance value.

    Raises
    ------
    ValueError
        If the value is not a real number, is not finite, or is not positive.

    Examples
    --------
    >>> _validate_convergence_tol(1e-4)
    >>> _validate_convergence_tol(0)
    Traceback (most recent call last):
        ...
    ValueError: convergence_tol must be a positive finite number
    """
    if (
        isinstance(convergence_tol, bool)
        or not isinstance(convergence_tol, (int, float, np.integer, np.floating))
        or not np.isfinite(convergence_tol)
        or convergence_tol <= 0
    ):
        # Long message is user-facing; see module docstring lint note.
        raise ValueError(  # noqa: TRY003
            "convergence_tol must be a positive finite number"
        )


# The flat public signature mirrors impute_mice's execution controls plus the
# FCS-specific method/convergence/donor knobs; folding them into option objects
# would hide the most-used arguments.
def impute_fcs(  # noqa: PLR0913
    df: pd.DataFrame,
    *,
    max_iter: int = 10,
    random_state: Any = 0,
    n_imputations: int = 1,
    methods: Mapping | None = None,
    visit_sequence: list | None = None,
    predictor_matrix: pd.DataFrame | None = None,
    where: pd.DataFrame | None = None,
    bounds: dict | None = None,
    strict_mode: bool | None = None,
    convergence_tol: float = 5e-2,
    convergence_patience: int = 2,
    n_nearest_donors: int = 5,
    return_history: bool = False,
    return_result: bool = False,
) -> pd.DataFrame | list | tuple | ImputationResult:
    # The public surface mirrors impute_mice plus FCS-specific controls; the
    # parameter list is intentionally flat for discoverability.
    """Impute missing values with a fully conditional specification (FCS) engine.

    Unlike :func:`~missingly.impute.impute_mice` — which approximates
    categorical targets with an ordinal-encoded Bayesian ridge — every target
    here gets its own documented conditional model: Bayesian-ridge posterior
    draws for numeric targets, logistic regression for two-level targets,
    multinomial logit for unordered multi-level targets, proportional-odds
    (ordered logit) for ordered categorical targets, and Type-1 shared-draw
    predictive mean matching on request.  The module docstring of
    :mod:`missingly._fcs` holds the full contracts;
    ``docs/source/fcs_engine.rst`` holds the verification status.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame with missing values.  Observed cells are never
        modified; cells enabled for imputation are always filled.
    max_iter : int, default 10
        Maximum number of full FCS sweeps per chain.
    random_state : int, numpy integer, Generator, RandomState or None, default 0
        Base random seed following the package seed contract.  Per-chain seeds
        are derived with ``numpy.random.SeedSequence(base_seed).spawn``,
        exactly as :func:`~missingly.impute.impute_mice` does.
    n_imputations : int, default 1
        Number of independent chains (completed DataFrames).  Returns a single
        DataFrame when 1, a list when > 1 — Rubin-compatible input for the
        pooling helpers in :mod:`missingly.mi`.
    methods : mapping of column label to str, optional
        Per-target conditional-method override.  Keys must be imputation
        targets; values are ``"auto"`` (default), ``"bayesian_ridge"``,
        ``"logit"``, ``"multinomial"``, ``"ordered"`` or ``"pmm"``.  A method
        incompatible with the target's data raises ``ValueError``.
    visit_sequence : list of column labels, optional
        Ordered targets updated in every sweep.  ``None`` uses column order.
    predictor_matrix : pandas.DataFrame, optional
        Square boolean or 0/1 matrix indexed and columned by ``df.columns``
        whose diagonal is zero (validated exactly like ``impute_mice``'s).
        ``None`` uses every other modelled column as predictor.
    where : pandas.DataFrame, optional
        Boolean mask aligned to ``df``; ``True`` permits imputing an originally
        missing cell.  May only restrict, never enlarge, the missing set.
    bounds : dict of column label to (lower, upper), optional
        Inclusive numeric bounds applied only to newly imputed numeric values.
    strict_mode : bool or None, default None
        ``True`` raises :class:`~missingly.exceptions.ImputationError` when a
        conditional model cannot fit or predict; ``False`` falls back to the
        observed column mean/mode with a :class:`UserWarning`; ``None`` uses
        :attr:`missingly.config.strict_mode`.
    convergence_tol : float, default 5e-2
        A sweep counts as stable when the maximum absolute change of any
        target's *expected* imputed value (conditional predictive mean) versus
        the previous sweep is below this.  The stochastic draws' own noise is
        deliberately not part of the criterion.  This is an absolute, advisory
        heuristic calibrated on simulations (issue #71): a settled mixed-data
        FCS chain still fluctuates by about 0.005-0.07 per sweep because draw
        noise propagates through the imputed predictor cells, a clean numeric
        chain settles near 1e-3, and a chaotic chain moves by O(1).  The
        default therefore accepts the mixed-data noise floor; tighten it (or
        raise ``convergence_patience``) for stricter stopping.  For a rigorous
        between-chain assessment run :func:`missingly.diagnostics.mice_convergence`
        (Gelman-Rubin R-hat) on the returned histories.
    convergence_patience : int, default 2
        Consecutive stable sweeps required before a chain stops early as
        converged.
    n_nearest_donors : int, default 5
        Donor-pool size for the ``"pmm"`` method (same meaning as
        :func:`~missingly.impute.impute_pmm`'s ``n_nearest_donors``).
    return_history : bool, default False
        Also return per-iteration traces.  With ``n_imputations == 1`` the
        return is ``(imputed_df, history)``; with more chains,
        ``(list_of_dfs, list_of_histories)``.  Each history maps a target
        column to the per-iteration mean of its drawn imputed values, i.e. the
        trace format consumed by :func:`~missingly.diagnostics.mice_convergence`.
    return_result : bool, default False
        Return an immutable :class:`~missingly.mi_contracts.ImputationResult`
        with the missingness schema, plan (per-target method ids, chain seeds,
        bounds), completed datasets, histories and convergence validation
        flags.  Mutually exclusive with ``return_history``.

    Returns
    -------
    pandas.DataFrame or list of pandas.DataFrame or tuple or ImputationResult
        Completed frame(s) as described by ``n_imputations`` and the
        ``return_*`` flags.

    Raises
    ------
    InvalidSeedError
        If ``random_state`` is not an accepted seed type.
    ConfigurationError
        If ``strict_mode`` is not exactly ``True`` or ``False``.
    ImputationError
        If ``strict_mode=True`` and a conditional model cannot fit or predict.
    InsufficientDataError
        If an imputation target has no observed values.
    UnsupportedDtypeError
        If a datetime, timedelta or mixed-type ``object`` column has missing
        values (the engine models none of them; complete ones pass through).
    TypeError
        If *df* is not a :class:`pandas.DataFrame`, or an execution control
        has the wrong type.
    ValueError
        If *df* is empty, *n_imputations*/*max_iter* are not positive, an
        execution control is malformed, or ``methods`` is incompatible with
        its columns.

    Warns
    -----
    UserWarning
        When a chain does not converge within ``max_iter`` sweeps, naming the
        chain indices; also for conditional-model fallbacks when
        ``strict_mode=False``.
    FutureWarning
        If ``random_state`` is a boolean; it is treated as ``1`` or ``0``.

    See Also
    --------
    missingly.impute.impute_mice : the legacy chained-equations approximation.
    missingly.mi.pool_scalar_estimates : Rubin pooling for the completed data.

    Notes
    -----
    **Dtype handling.** Numeric columns (including nullable ``Int64`` /
    ``Float64`` and ``float32``) are modelled as ``float64`` and written back
    in their original dtype; imputed cells of an integer column are rounded to
    the nearest integer (ties to even).  ``bool``, ``boolean``, ``category``,
    ``string`` and ``object`` columns keep their dtype.  Datetime, timedelta
    and mixed-type ``object`` columns are never modelled: a complete one is
    returned unchanged and is not used as a predictor; an incomplete one
    raises :class:`~missingly.exceptions.UnsupportedDtypeError`.

    **Cross-tool status.** This engine is *not* verified against R ``mice``;
    no parity claim is made (issue #71, see the docs page).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> df = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0],
    ...                    "b": [np.nan, 2.0, 3.0, 4.0]})
    >>> result = impute_fcs(df, max_iter=2, random_state=0)
    >>> bool(result["a"].isna().any())
    False

    >>> completed = impute_fcs(df, n_imputations=2, random_state=0)
    >>> len(completed)
    2

    >>> typed = impute_fcs(df, max_iter=2, random_state=0, return_result=True)
    >>> typed.data.plan.methods["a"]
    'bayesian_ridge'
    >>> typed.validation["convergence_assessed"]
    True
    """
    validate_dataframe(df, param="df")
    validate_positive_int(max_iter, param="max_iter")
    validate_positive_int(n_imputations, param="n_imputations")
    validate_positive_int(convergence_patience, param="convergence_patience")
    validate_positive_int(n_nearest_donors, param="n_nearest_donors")
    _validate_convergence_tol(convergence_tol)
    effective_strict = _resolve_strict_mode(strict_mode)
    n_imputations = int(n_imputations)
    max_iter = int(max_iter)
    if return_history and return_result:
        # Long message is user-facing; see module docstring lint note.
        raise ValueError(  # noqa: TRY003
            "return_result cannot be combined with return_history"
        )

    _warn_if_large(df, "impute_fcs")
    df_norm = _normalize_missing(df)
    original_missing_mask = df_norm.isna()
    imputation_mask = _resolve_imputation_mask(where, df_norm, original_missing_mask)
    retained_missing_mask = original_missing_mask & ~imputation_mask
    missing_targets = [
        column for column in df_norm.columns if imputation_mask[column].any()
    ]
    if visit_sequence is not None:
        _validate_visit_sequence(visit_sequence, df_norm.columns, missing_targets)
    predictor_matrix = _validate_predictor_matrix(predictor_matrix, df_norm.columns)
    bounds = _resolve_bounds(bounds, df_norm)

    base_seed = as_base_seed(random_state)
    chain_seeds = _chain_seeds(base_seed, n_imputations)

    resolved_methods: dict = {}
    if missing_targets:
        context, resolved_methods = _build_chain_context(
            df_norm,
            imputation_mask,
            missing_targets,
            visit_sequence,
            predictor_matrix,
            bounds,
            methods,
            max_iter,
            n_nearest_donors,
            convergence_tol,
            convergence_patience,
            effective_strict,
        )
        frames, histories, converged_flags = _run_chains(
            context, chain_seeds, df_norm, retained_missing_mask
        )
    else:
        # Nothing to impute: return copies without running any chain.
        frames = [df.copy(deep=True) for _ in range(n_imputations)]
        histories = [{} for _ in range(n_imputations)]
        converged_flags = [True] * n_imputations

    meta = _RunMeta(
        imputation_mask=imputation_mask,
        retained_missing_mask=retained_missing_mask,
        where=where,
        methods=resolved_methods,
        n_imputations=n_imputations,
        max_iter=max_iter,
        chain_seeds=chain_seeds,
        bounds=bounds,
        visit_sequence=visit_sequence,
        predictor_matrix=predictor_matrix,
        convergence_tol=float(convergence_tol),
        convergence_patience=int(convergence_patience),
    )
    if return_result:
        return _build_fcs_result(df, frames, histories, converged_flags, meta)
    if return_history:
        if n_imputations > 1:
            return frames, histories
        return frames[0], histories[0]
    if n_imputations == 1:
        return frames[0]
    return frames
