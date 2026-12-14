"""The MICE (Multiple Imputation by Chained Equations) engine.

This module holds the fully-manual FCS implementation behind
:func:`~missingly.impute.impute_mice`: per-iteration history capture, chain
seed derivation, conditional-model contract reporting, and the public
``impute_mice`` entry point.  It is imported by :mod:`missingly.impute` for
re-export, so the shared public API does not move.
"""

from __future__ import annotations

import numbers
import warnings
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge

from missingly._dtypes import (
    _LEGACY_ENCODED,
    _normalize_missing,
    ColumnKind,
    classify_column,
    column_mode,
    fill_missing,
    is_numeric_kind,
    normalize_frame,
    restore_dtypes,
)
from missingly._impute_helpers import (
    _decode,
    _resolve_strict_mode,
    _split_encode,
    _warn_if_large,
)
from missingly._validation import (
    as_base_seed,
    as_generator,
    as_sklearn_seed,
    validate_dataframe,
    validate_positive_int,
)
from missingly.exceptions import ImputationError, InsufficientDataError
from missingly.mi_contracts import (
    ImputationPlan,
    ImputationResult,
    MIData,
    MissingnessSchema,
)


def _mice_model_failure(
    col: str,
    exc: Exception,
    strict_mode: bool,
    fallback: np.ndarray,
) -> np.ndarray:
    """Handle a conditional-model failure in the manual MICE loop.

    Parameters
    ----------
    col : str
        Target column whose conditional model failed.
    exc : Exception
        The caught fit/predict failure.
    strict_mode : bool
        When true, raise :class:`~missingly.exceptions.ImputationError`;
        otherwise warn and return *fallback*.
    fallback : np.ndarray
        Mean-filled replacement values used when not strict.

    Returns
    -------
    np.ndarray
        *fallback* when not strict; never returns when strict.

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
        raise ImputationError(column=col, strategy="mice", original=exc) from exc
    warnings.warn(
        f"Conditional model for column {col!r} failed to fit or "
        f"predict ({exc}); falling back to the observed column "
        "mean. Set strict_mode=True to raise instead.",
        UserWarning,
        stacklevel=3,
    )
    return fallback


def _initialize_missing_with_means(values: np.ndarray) -> None:
    """Fill missing cells of *values* in place with per-column means.

    Mirrors the sklearn ``IterativeImputer`` initialisation: columns that
    are entirely missing receive ``0.0``.
    """
    for j in range(values.shape[1]):
        col_missing = np.isnan(values[:, j])
        if col_missing.any():
            col_mean = np.nanmean(values[:, j])
            values[col_missing, j] = col_mean if not np.isnan(col_mean) else 0.0


def _target_feature_indices(
    cols: list,
    col: str,
    j: int,
    predictor_matrix: pd.DataFrame | None,
) -> list:
    """Return the feature column indices for the target *col* at index *j*.

    Without a predictor matrix every other column is a feature; with one,
    the target's row of the matrix selects the features.
    """
    if predictor_matrix is None:
        return [k for k in range(len(cols)) if k != j]
    return np.flatnonzero(
        predictor_matrix.loc[col, cols].to_numpy(dtype=bool)
    ).tolist()


def _clip_pred_to_bounds(
    preds: np.ndarray,
    bounds: dict[str, tuple[float, float]] | None,
    col: str,
) -> np.ndarray:
    """Clip predictions to the target column's inclusive bounds, if any."""
    if bounds is not None and col in bounds:
        lower, upper = bounds[col]
        preds = np.clip(preds, lower, upper)
    return preds


def _run_mice_with_history(
    df_work: pd.DataFrame,
    missing_mask_df: pd.DataFrame,
    base_estimator,
    max_iter: int,
    seed: int,
    use_sample_posterior: bool,
    visit_sequence: Optional[list[str]] = None,
    predictor_matrix: Optional[pd.DataFrame] = None,
    bounds: Optional[dict[str, tuple[float, float]]] = None,
    strict_mode: bool = False,
) -> tuple[np.ndarray, dict[str, list[float]]]:
    """Run MICE manually iteration-by-iteration to capture per-iteration means.

    sklearn's ``IterativeImputer`` does not expose intermediate states after
    each iteration.  This function replicates the imputation order ("roman"
    = left-to-right) manually so that we can snapshot the imputed means at
    the end of every full sweep.

    Parameters
    ----------
    df_work : pd.DataFrame
        Ordinal-encoded, numeric-only working DataFrame.
    missing_mask_df : pd.DataFrame
        Boolean DataFrame; True where a value was originally missing.
    base_estimator : sklearn estimator
        Regressor to use for each column.
    max_iter : int
        Number of full sweeps.
    seed : int
        Random seed passed to the estimator where applicable.
    use_sample_posterior : bool
        Whether the estimator supports ``sample_posterior`` (BayesianRidge).
    visit_sequence : list of str, optional
        Ordered incomplete target columns to update in each sweep. ``None``
        preserves the default left-to-right order.
    predictor_matrix : pandas.DataFrame, optional
        Square validated 0/1 or boolean matrix whose target rows select feature
        columns. ``None`` uses every non-target column.
    bounds : dict of str to tuple of float, optional
        Inclusive lower and upper bounds applied only to newly imputed numeric
        target values.
    strict_mode : bool, default False
        When true, a conditional model that cannot fit or predict raises
        :class:`~missingly.exceptions.ImputationError`; when false it falls
        back to the observed column mean and emits a :class:`UserWarning`.

    Returns
    -------
    imputed_array : np.ndarray
        Final imputed values, same shape as ``df_work``.
    history : dict[str, list[float]]
        ``{col: [mean_iter1, mean_iter2, ...]}``.  Only columns that had
        missing values are included.
    """
    rng = as_generator(seed)
    cols = list(df_work.columns)
    # Initialise missing cells with column means (same as sklearn default)
    X = df_work.values.astype(float).copy()
    _initialize_missing_with_means(X)

    history: dict[str, list[float]] = {}

    visit_cols = visit_sequence if visit_sequence is not None else cols
    for _ in range(max_iter):
        for col in visit_cols:
            j = cols.index(col)
            orig_missing = missing_mask_df[col].values
            if not orig_missing.any():
                continue

            feature_idx = _target_feature_indices(cols, col, j, predictor_matrix)
            X_train = X[~orig_missing][:, feature_idx]
            y_train = X[~orig_missing, j]
            X_pred_rows = X[orig_missing][:, feature_idx]

            est = clone(base_estimator)
            # Seed estimators that accept random_state
            if hasattr(est, "random_state"):
                est.set_params(random_state=int(rng.integers(0, 2**31)))
            try:
                est.fit(X_train, y_train)
                if use_sample_posterior:
                    predictive_mean, predictive_std = est.predict(
                        X_pred_rows, return_std=True
                    )
                    preds = rng.normal(predictive_mean, predictive_std)
                else:
                    preds = est.predict(X_pred_rows)
            except (ValueError, np.linalg.LinAlgError, NotFittedError) as exc:
                preds = _mice_model_failure(
                    col,
                    exc,
                    strict_mode,
                    np.full(orig_missing.sum(), float(np.mean(y_train))),
                )

            preds = _clip_pred_to_bounds(preds, bounds, col)
            X[orig_missing, j] = preds
            history.setdefault(col, []).append(float(np.mean(preds)))

    return X, history


def _drop_boolean_bounds(
    df: pd.DataFrame,
    bounds: dict[str, tuple[float, float]],
) -> dict[str, tuple[float, float]]:
    """Validate the columns named in ``bounds`` and drop boolean ones with a warning.

    Parameters
    ----------
    df : pd.DataFrame
        Frame the bounds refer to.
    bounds : dict
        Column to ``(lower, upper)`` interval.

    Returns
    -------
    dict
        *bounds* without boolean columns.

    Raises
    ------
    ValueError
        If a bounded column is neither numeric nor boolean.

    Examples
    --------
    >>> frame = pd.DataFrame({"x": [1.0], "f": [True]})
    >>> import warnings
    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore")
    ...     _drop_boolean_bounds(frame, {"x": (0.0, 2.0), "f": (0.0, 1.0)})
    {'x': (0.0, 2.0)}
    """
    kept = {}
    for column, interval in bounds.items():
        kind = classify_column(df[column])
        if kind is ColumnKind.BOOLEAN:
            warnings.warn(
                f"impute_mice: bounds for boolean column {column!r} are ignored and will "
                "raise ValueError in a future release; bounds only apply to numeric columns.",
                FutureWarning,
                stacklevel=3,
            )
        elif not is_numeric_kind(kind):
            raise ValueError(f"bounds column {column!r} must be numeric")
        else:
            kept[column] = interval
    return kept


def _fill_categorical_gaps(
    result: pd.DataFrame,
    cat_cols: list,
    reference: pd.DataFrame,
) -> pd.DataFrame:
    """Fill categorical cells that decoding left missing with the observed mode.

    Parameters
    ----------
    result : pd.DataFrame
        Decoded imputation result; modified in place and returned.
    cat_cols : list
        Categorical column labels.
    reference : pd.DataFrame
        Frame whose observed values define each column's mode.

    Returns
    -------
    pd.DataFrame
        *result* with every gap in ``cat_cols`` filled where *reference* has
        at least one observed value.

    Examples
    --------
    >>> decoded = pd.DataFrame({"g": ["a", np.nan]})
    >>> _fill_categorical_gaps(decoded, ["g"], pd.DataFrame({"g": ["b", "b"]}))["g"].tolist()
    ['a', 'b']
    """
    for col in cat_cols:
        observed = reference[col].dropna()
        if result[col].isna().any() and len(observed) > 0:
            result[col] = fill_missing(result[col], column_mode(observed))
    return result


def _chain_seeds(base_seed: int, n_chains: int) -> tuple[int, ...]:
    """Derive one independent integer seed per MICE chain.

    The seeds come from ``numpy.random.SeedSequence(base_seed).spawn(n_chains)``,
    so chains of one call are statistically independent and the chains of calls
    with consecutive base seeds do not share a stream.  The result depends only
    on ``base_seed`` and the chain index: chain *k* gets the same seed whatever
    ``n_chains`` is.

    Parameters
    ----------
    base_seed : int
        Non-negative base seed, see :func:`~missingly._validation.as_base_seed`.
    n_chains : int
        Number of chains (positive).

    Returns
    -------
    tuple of int
        ``n_chains`` distinct 64-bit seeds, one per chain.

    Examples
    --------
    >>> seeds = _chain_seeds(0, 3)
    >>> len(seeds), len(set(seeds)), seeds == _chain_seeds(0, 5)[:3]
    (3, 3, True)
    """
    children = np.random.SeedSequence(base_seed).spawn(n_chains)
    return tuple(int(child.generate_state(1, dtype=np.uint64)[0]) for child in children)


def _mice_impute_array(
    df_work: pd.DataFrame,
    missing_mask_df: pd.DataFrame,
    estimator,
    max_iter: int,
    seed: int,
    manual_loop: bool,
    visit_sequence: Optional[list[str]],
    predictor_matrix: Optional[pd.DataFrame],
    bounds: Optional[dict[str, tuple[float, float]]],
    strict_mode: bool,
) -> tuple[np.ndarray, dict[str, list[float]]]:
    """Run one MICE chain on the encoded, all-float working frame.

    Parameters
    ----------
    df_work : pd.DataFrame
        Numeric working frame produced by :func:`_split_encode`.
    missing_mask_df : pd.DataFrame
        Cells eligible for imputation, aligned to ``df_work``.
    estimator : sklearn estimator or None
        Caller-supplied regressor, or ``None`` for posterior-sampling
        ``BayesianRidge``.
    max_iter : int
        Number of sweeps.
    seed : int
        Chain seed.
    manual_loop : bool
        Use :func:`_run_mice_with_history` (history and execution controls)
        instead of sklearn's ``IterativeImputer``.
    visit_sequence, predictor_matrix, bounds
        Execution controls forwarded to the manual loop.
    strict_mode : bool
        Resolved strict-mode flag forwarded to the manual loop; when true a
        conditional-model failure raises instead of falling back.

    Returns
    -------
    imputed_array : np.ndarray
        Completed values, same shape as ``df_work``.
    history : dict
        Per-iteration imputed means; empty on the sklearn path.
    """
    if estimator is None:
        base_estimator = BayesianRidge()
        use_posterior = True
    else:
        base_estimator = estimator
        use_posterior = False
    if manual_loop:
        return _run_mice_with_history(
            df_work=df_work,
            missing_mask_df=missing_mask_df,
            base_estimator=base_estimator,
            max_iter=max_iter,
            seed=seed,
            use_sample_posterior=use_posterior,
            visit_sequence=visit_sequence,
            predictor_matrix=predictor_matrix,
            bounds=bounds,
            strict_mode=strict_mode,
        )
    imputer = IterativeImputer(
        estimator=base_estimator,
        max_iter=max_iter,
        random_state=as_sklearn_seed(seed),
        imputation_order="roman",
        sample_posterior=use_posterior,
    )
    return imputer.fit_transform(df_work), {}


def _mice_conditional_model_contract(
    df: pd.DataFrame,
    estimator: object,
) -> tuple[dict[str, str], str, Optional[str]]:
    """Describe the conditional-model family recorded in a typed MICE result.

    Parameters
    ----------
    df : pandas.DataFrame
        Normalized input frame whose dtypes determine target families.
    estimator : object
        Caller-supplied estimator, or ``None`` for the default Bayesian ridge
        approximation.

    Returns
    -------
    methods : dict of str to str
        Per-target method identifiers suitable for :class:`ImputationPlan`.
    provenance : str
        Stable summary of the conditional-model contract.
    limitation : str or None
        Explicit limitation warning when categorical targets undergo ordinal
        encoding before either the default or caller-supplied estimator.

    Examples
    --------
    >>> methods, provenance, limitation = _mice_conditional_model_contract(
    ...     pd.DataFrame({"value": [1.0], "group": ["a"]}), None
    ... )
    >>> methods["value"]
    'bayesian_ridge_numeric'
    >>> "ordinal_encoded" in methods["group"] and limitation is not None
    True
    """
    numeric_columns = set(df.select_dtypes(include=[np.number]).columns)
    has_categorical = len(numeric_columns) != len(df.columns)
    if estimator is not None:
        methods = {
            column: (
                "custom_estimator_numeric"
                if column in numeric_columns
                else "ordinal_encoded_custom_estimator_approximation"
            )
            for column in df.columns
        }
        categorical_contract = (
            "ordinal_encoded_custom_estimator_approximation"
            if has_categorical
            else "not_applicable"
        )
        limitation = (
            "Categorical targets use ordinal encoding before the caller-supplied "
            "estimator; this is not a validated multinomial or ordinal FCS kernel."
            if has_categorical
            else None
        )
        return (
            methods,
            "numeric=caller_supplied_custom_estimator; "
            f"categorical={categorical_contract}",
            limitation,
        )

    methods = {
        column: (
            "bayesian_ridge_numeric"
            if column in numeric_columns
            else "ordinal_encoded_bayesian_ridge_approximation"
        )
        for column in df.columns
    }
    categorical_contract = (
        "ordinal_encoded_bayesian_ridge_approximation"
        if has_categorical
        else "not_applicable"
    )
    limitation = (
        "Categorical targets use ordinal encoding before the default Bayesian ridge "
        "estimator; this is not a validated multinomial or ordinal FCS kernel."
        if has_categorical
        else None
    )
    return (
        methods,
        "numeric=bayesian_ridge_posterior; "
        f"categorical={categorical_contract}",
        limitation,
    )


def _is_real_number(value: Any) -> bool:
    """Return True for real numbers that are not booleans (numpy or Python)."""
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


def _validate_visit_sequence(
    visit_sequence: Any,
    columns: pd.Index,
    missing_targets: list,
) -> None:
    """Check that *visit_sequence* lists every missing target exactly once.

    Column labels may be any hashable value present in *columns*.
    """
    if not isinstance(visit_sequence, list):
        raise TypeError("visit_sequence must be a list of column names")
    known = set(columns)
    unknown = [column for column in visit_sequence if column not in known]
    if unknown:
        raise ValueError(f"visit_sequence contains unknown columns: {unknown}")
    if len(visit_sequence) != len(set(visit_sequence)) or set(visit_sequence) != set(missing_targets):
        raise ValueError("visit_sequence must contain every missing target exactly once")


def _validate_bounds_intervals(bounds: dict[Any, Any]) -> None:
    """Check that every bounds entry is a finite ``(lower, upper)`` pair of real numbers."""
    for interval in bounds.values():
        if not isinstance(interval, tuple) or len(interval) != 2:
            raise TypeError("each bounds interval must be a (lower, upper) tuple")
        lower, upper = interval
        if not all(_is_real_number(value) and np.isfinite(value) for value in interval):
            raise ValueError("bounds must contain finite numeric limits")
        if lower > upper:
            raise ValueError("bounds lower limit must not exceed upper limit")


def _resolve_imputation_mask(
    where: pd.DataFrame | None,
    df_norm: pd.DataFrame,
    original_missing_mask: pd.DataFrame,
) -> pd.DataFrame:
    """Validate the ``where`` execution control and return the imputation mask.

    ``None`` permits imputation of every originally missing cell; an aligned
    boolean mask may only restrict that set, never enlarge it.
    """
    if where is None:
        return original_missing_mask.copy()
    if not isinstance(where, pd.DataFrame):
        raise TypeError("where must be a pandas DataFrame")
    if not where.index.equals(df_norm.index) or tuple(where.columns) != tuple(df_norm.columns):
        raise ValueError("where must align exactly with df index and columns")
    if not all(pd.api.types.is_bool_dtype(dtype) for dtype in where.dtypes):
        raise TypeError("where must contain only boolean columns")
    if where.isna().to_numpy().any():
        raise ValueError("where must not contain missing values")
    if (where & ~original_missing_mask).any(axis=None):
        raise ValueError("where cannot request imputation of observed cells")
    return original_missing_mask & where


def _validate_predictor_matrix(
    predictor_matrix: pd.DataFrame | None,
    columns: pd.Index,
) -> pd.DataFrame | None:
    """Validate the ``predictor_matrix`` execution control.

    Returns ``None`` when no matrix was supplied; otherwise the boolean-cast
    matrix — a square 0/1 or boolean frame indexed and columned by *columns*
    whose diagonal contains only zeros.
    """
    if predictor_matrix is None:
        return None
    if not isinstance(predictor_matrix, pd.DataFrame):
        raise TypeError("predictor_matrix must be a pandas DataFrame")
    expected_labels = tuple(columns)
    if tuple(predictor_matrix.index) != expected_labels or tuple(predictor_matrix.columns) != expected_labels:
        raise ValueError("predictor_matrix labels must exactly match df.columns")
    values = predictor_matrix.to_numpy()
    if pd.isna(values).any() or not np.isin(values, [False, True, 0, 1]).all():
        raise ValueError("predictor_matrix values must be boolean or 0/1")
    if np.any(np.diag(values.astype(bool))):
        raise ValueError("predictor_matrix diagonal must contain only zero values")
    return predictor_matrix.astype(bool)


def _resolve_bounds(
    bounds: dict[str, tuple[float, float]] | None,
    df_norm: pd.DataFrame,
) -> dict[str, tuple[float, float]] | None:
    """Validate the ``bounds`` control and drop non-numeric target columns.

    Returns ``None`` when no bounds were supplied; otherwise the cleaned
    mapping after boolean-column bounds have been dropped and the remaining
    intervals have been checked by :func:`_validate_bounds_intervals`.
    """
    if bounds is None:
        return None
    if not isinstance(bounds, dict):
        raise TypeError("bounds must be a dictionary of column intervals")
    unknown_bounds = sorted(set(bounds) - set(df_norm.columns))
    if unknown_bounds:
        raise ValueError(f"bounds contains unknown columns: {unknown_bounds}")
    cleaned = _drop_boolean_bounds(df_norm, bounds)
    _validate_bounds_intervals(cleaned)
    return cleaned


def _require_observed_targets(
    missing_targets: list,
    original_missing_mask: pd.DataFrame,
) -> None:
    """Raise :class:`InsufficientDataError` for targets without observed values."""
    for column in missing_targets:
        n_observed = int((~original_missing_mask[column]).sum())
        if n_observed == 0:
            raise InsufficientDataError(
                column=column,
                n_observed=0,
                n_required=1,
            )


def _build_imputation_result(
    df: pd.DataFrame,
    df_norm: pd.DataFrame,
    results: list,
    imputation_mask: pd.DataFrame,
    retained_missing_mask: pd.DataFrame,
    where: pd.DataFrame | None,
    estimator,
    n_imputations: int,
    max_iter: int,
    chain_seeds: tuple,
) -> ImputationResult:
    """Assemble the immutable :class:`ImputationResult` for ``return_result``.

    *results* is the list of ``(frame, history)`` pairs produced by one
    :func:`impute_mice` chain run.
    """
    frames, histories = zip(*results)
    methods, conditional_contract, limitation = _mice_conditional_model_contract(
        df_norm,
        estimator,
    )
    schema = MissingnessSchema.from_dataframe(
        df,
        imputation_mask=imputation_mask,
    )
    provenance = {
        "engine": "impute_mice",
        "history": "per_iteration_mean",
        "conditional_model_contract": conditional_contract,
    }
    if where is not None:
        provenance["where_mask"] = "original_missing_subset"
    plan = ImputationPlan(
        methods=methods,
        n_imputations=n_imputations,
        max_iter=max_iter,
        seed_sequence=chain_seeds,
        provenance=provenance,
    )
    data = MIData(df.copy(deep=True), schema, plan, tuple(frames))
    contract_histories = tuple(
        {column: tuple(float(value) for value in trace) for column, trace in history.items()}
        for history in histories
    )
    warnings = [
        "Convergence has not been assessed. Run mice_convergence on the "
        "returned histories before interpreting chain stability.",
    ]
    if limitation is not None:
        warnings.append(limitation)
    return ImputationResult(
        data=data,
        histories=contract_histories,
        warnings=tuple(warnings),
        validation={
            "structural_validation_passed": True,
            "convergence_assessed": False,
            "structural_missingness_retained": bool(
                retained_missing_mask.any(axis=None)
            ),
        },
    )


def impute_mice(
    df: pd.DataFrame,
    max_iter: int = 10,
    random_state: int = 0,
    estimator=None,
    n_imputations: int = 1,
    return_history: bool = False,
    return_result: bool = False,
    visit_sequence: Optional[list[str]] = None,
    predictor_matrix: Optional[pd.DataFrame] = None,
    where: Optional[pd.DataFrame] = None,
    bounds: Optional[dict[str, tuple[float, float]]] = None,
    strict_mode: bool | None = None,
) -> Union[
    pd.DataFrame,
    list[pd.DataFrame],
    tuple[pd.DataFrame, dict[str, list[float]]],
    tuple[list[pd.DataFrame], list[dict[str, list[float]]]],
    ImputationResult,
]:
    """Impute missing values using MICE (Multiple Imputation by Chained Equations).

    When ``n_imputations > 1`` runs independent chains each with a distinct
    random seed so the returned DataFrames differ from one another.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with missing values.
    max_iter : int, default 10
        Maximum number of MICE imputation iterations per chain.
    random_state : int, numpy integer, Generator, RandomState or None, default 0
        Base random seed.  The base is the integer seed itself, or one integer
        drawn from a Generator, RandomState or ``None``; per-chain seeds are
        derived from it as described in Notes.
        Accepts ``None``, a non-negative integer of any size (Python or numpy),
        a ``numpy.random.Generator`` or a ``numpy.random.RandomState``; any other
        value raises :class:`~missingly.exceptions.InvalidSeedError`.  A boolean
        is deprecated: it gives a :class:`FutureWarning` and acts as ``1`` or ``0``.
    estimator : sklearn estimator or None, default None
        Regression estimator used per column.  Defaults to
        ``BayesianRidge()`` with posterior sampling enabled.
    n_imputations : int, default 1
        Number of independently imputed DataFrames to generate.
        Returns a single DataFrame when 1, a list when > 1.
    return_history : bool, default False
        If True, also return per-iteration imputed means for each variable
        that had missing values.  Used by :func:`~missingly.diagnostics.mice_convergence`
        for trace plots and Gelman-Rubin R-hat computation.

        When ``n_imputations == 1`` and ``return_history=True`` the return
        value is ``(imputed_df, history)`` where *history* is
        ``dict[str, list[float]]`` mapping column name to a list of
        per-iteration mean imputed values.

        When ``n_imputations > 1`` and ``return_history=True`` the return
        value is ``(list_of_dfs, list_of_histories)``.

        With the default Bayesian ridge estimator, each chain uses posterior
        predictive draws. Histories therefore preserve between-chain
        stochasticity and are suitable for diagnostic use; they are still not
        proof that the imputation model or missing-data assumptions are valid.

        .. note::
            ``return_history=True`` (like ``return_result=True``) captures
            per-iteration means by running the manual iteration-by-iteration
            FCS loop rather than the default engine.  These are independent
            implementations, so a fixed ``random_state`` does **not** guarantee
            identical imputed values between ``impute_mice(df, random_state=s)``
            and ``impute_mice(df, random_state=s, return_history=True)[0]``.
            When reproducibility across call styles matters, use one style
            consistently.
    return_result : bool, default False
        Return an immutable :class:`~missingly.mi_contracts.ImputationResult`
        containing the original mask, chain seeds, completed datasets, and
        per-iteration histories. This opt-in mode is mutually exclusive with
        ``return_history`` because the result object already includes history.
        Its schema records the eligible imputation mask, so intentionally
        retained structural missing cells remain valid in completed chains. The
        plan records each default target as numeric Bayesian ridge or an
        ordinal-encoded categorical approximation. With a caller-supplied
        estimator, the plan instead records numeric custom-estimator targets
        and categorical targets that were ordinal-encoded before that
        estimator. Categorical target handling is not a validated
        multinomial or ordinal FCS kernel in either case.
    visit_sequence : list of column labels, optional
        Exact ordered set of columns with original missing values to update in
        every FCS sweep. ``None`` uses the legacy left-to-right order.
    predictor_matrix : pandas.DataFrame, optional
        Square boolean or 0/1 matrix indexed and columned by ``df.columns``.
        A ``True`` / ``1`` entry at ``[target, predictor]`` enables that
        predictor in the target's conditional model. The diagonal must be zero.
    where : pandas.DataFrame, optional
        Boolean mask aligned exactly to ``df``. ``True`` permits imputation of
        an originally missing cell; ``False`` retains it as missing. It must
        not contain missing values. Over-imputation of originally observed
        cells is rejected. With
        ``return_result=True``, retained cells are recorded as structural
        missingness rather than treated as incomplete chain output.
    bounds : dict of column label to tuple of real number, optional
        Inclusive numeric bounds per target column. Bounds are applied only to
        newly imputed values and must use finite ascending limits.
    strict_mode : bool or None, default None
        If ``True``, a conditional model that cannot fit or predict raises
        :class:`~missingly.exceptions.ImputationError` instead of falling back
        to the observed column mean. If ``False``, the fallback is used and a
        :class:`UserWarning` names the affected column. ``None`` uses
        :attr:`missingly.config.strict_mode`. This governs the manual FCS loop
        (``return_history`` / ``return_result`` / execution controls); the
        default sklearn ``IterativeImputer`` path propagates estimator
        failures in every case. Values must be exactly ``True`` or ``False``.

    Returns
    -------
    pd.DataFrame, list of pd.DataFrame, or ImputationResult
        Imputed copy (or list of *m* copies) of *df*.  When
        ``return_history=True`` a tuple is returned instead — see above.

    Raises
    ------
    InvalidSeedError
        If ``random_state`` is not an accepted seed type.
    ConfigurationError
        If ``strict_mode`` is not exactly ``True`` or ``False``.
    ImputationError
        If ``strict_mode`` is enabled and a conditional model in the manual
        FCS loop cannot fit or predict.
    TypeError
        If *df* is not a :class:`pandas.DataFrame`.
    ValueError
        If *df* is empty, *n_imputations* < 1, or an execution-control
        argument is malformed. ``where`` masks must be aligned, two-valued,
        and may enable only originally missing cells.
    InsufficientDataError
        If an enabled target column has no observed values from which an
        imputation model can learn.
    UnsupportedDtypeError
        If a datetime, timedelta or mixed-type ``object`` column has missing
        values.

    Warns
    -----
    FutureWarning
        If ``random_state`` is a boolean; it is treated as ``1`` or ``0``.

    Notes
    -----
    **Dtype handling.** Numeric columns, including nullable ``Int64`` /
    ``Float64`` and ``float32``, are modelled as ``float64`` and written back
    in their original dtype; imputed cells of an integer column are rounded
    to the nearest integer (ties to even).  Columns without missing values are
    returned exactly as given.  ``bool``, ``boolean``, ``category``,
    ``string`` and ``object`` columns are imputed as categories and keep their
    dtype.  Datetime (naive or time-zone aware), timedelta and mixed-type
    ``object`` columns are not modelled: a complete one is returned unchanged
    (after the modelled columns) and is not used as a predictor, an incomplete
    one raises :class:`~missingly.exceptions.UnsupportedDtypeError`.  An
    incomplete datetime column, which earlier releases imputed as a nominal
    category, only emits a ``FutureWarning`` for now and keeps that behaviour.

    ``bounds`` may only name numeric (integer or float) columns; boolean
    columns are rejected.  With ``return_result=True`` the completed frames
    follow the original column order and dtypes exactly.

    Examples
    --------
    >>> import pandas as pd, numpy as np
    >>> df = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0]})
    >>> result = impute_mice(df, max_iter=2, random_state=0)
    >>> bool(result["a"].isna().any())
    False

    >>> imputed, history = impute_mice(df, max_iter=5, return_history=True)
    >>> len(history["a"])  # one entry per iteration
    5

    >>> typed = impute_mice(df, n_imputations=2, return_result=True)
    >>> typed.data.n_imputations
    2
    >>> typed.data.plan.methods["a"]
    'bayesian_ridge_numeric'
    """
    validate_dataframe(df, param="df")
    validate_positive_int(n_imputations, param="n_imputations")
    validate_positive_int(max_iter, param="max_iter")
    effective_strict = _resolve_strict_mode(strict_mode)
    n_imputations = int(n_imputations)
    max_iter = int(max_iter)
    base_seed = as_base_seed(random_state)
    chain_seeds = _chain_seeds(base_seed, n_imputations)
    if return_history and return_result:
        raise ValueError("return_result cannot be combined with return_history")

    _warn_if_large(df, "impute_mice")
    df_norm = _normalize_missing(df)
    original_missing_mask = df_norm.isna()
    imputation_mask = _resolve_imputation_mask(where, df_norm, original_missing_mask)
    retained_missing_mask = original_missing_mask & ~imputation_mask
    missing_targets = [column for column in df_norm.columns if imputation_mask[column].any()]
    if visit_sequence is not None:
        _validate_visit_sequence(visit_sequence, df_norm.columns, missing_targets)
    predictor_matrix = _validate_predictor_matrix(predictor_matrix, df_norm.columns)
    bounds = _resolve_bounds(bounds, df_norm)

    normalized = normalize_frame(
        df_norm, "mice", targets=missing_targets, deprecated=_LEGACY_ENCODED
    )
    _require_observed_targets(missing_targets, original_missing_mask)

    def _single_chain(
        seed: int,
    ) -> Union[pd.DataFrame, tuple[pd.DataFrame, dict[str, list[float]]]]:
        df_work, cat_cols, _, encoder, cat_dtypes = _split_encode(normalized.frame)
        capture_history = return_history or return_result
        # The manual loop records history and honours the execution controls;
        # a frame without modelled columns has nothing for sklearn to fit.
        manual_loop = (
            capture_history
            or df_work.shape[1] == 0
            or any(
                option is not None
                for option in (visit_sequence, predictor_matrix, where, bounds)
            )
        )
        imputed_array, history = _mice_impute_array(
            df_work,
            imputation_mask.loc[:, df_work.columns],
            estimator,
            max_iter,
            seed,
            manual_loop,
            visit_sequence,
            predictor_matrix,
            bounds,
            effective_strict,
        )
        df_imputed = pd.DataFrame(
            imputed_array, index=df_norm.index, columns=df_work.columns
        )
        decoded = _fill_categorical_gaps(
            _decode(df_imputed, cat_cols, encoder, cat_dtypes), cat_cols, df_norm
        )
        result = restore_dtypes(decoded, normalized, input_order=True)
        if return_result:
            result = result.loc[:, list(df_norm.columns)]
        if retained_missing_mask.any(axis=None):
            result = result.mask(retained_missing_mask.loc[:, result.columns])
        if capture_history:
            return result, history
        return result

    if return_result:
        results = [_single_chain(seed) for seed in chain_seeds]
        return _build_imputation_result(
            df,
            df_norm,
            results,
            imputation_mask,
            retained_missing_mask,
            where,
            estimator,
            n_imputations,
            max_iter,
            chain_seeds,
        )

    if n_imputations == 1:
        return _single_chain(chain_seeds[0])

    results = [_single_chain(seed) for seed in chain_seeds]
    if return_history:
        dfs, histories = zip(*results)
        return list(dfs), list(histories)
    return list(results)
