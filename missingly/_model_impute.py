"""Model-based imputers: conditional regression and ensemble strategies.

This module holds the imputation strategies that fit a scikit-learn (or,
for :func:`impute_polr`, statsmodels) estimator on the observed rows of
each target column:

* :func:`impute_logreg` — binary logistic regression;
* :func:`impute_polyreg` — multinomial logistic regression;
* :func:`impute_polr` — ordinal logistic regression (statsmodels
  ``OrderedModel`` with a multinomial logistic fallback);
* :func:`impute_rf` — random forest;
* :func:`impute_gb` — gradient boosting.

The public API lives in :mod:`missingly.impute`, which re-exports every
name defined here so the historical ``missingly.impute`` import paths keep
working.  This module is an implementation detail; import the imputers from
:mod:`missingly` or :mod:`missingly.impute`.

Shared helpers
--------------
* :func:`_encode_feature_pair` / :func:`_encode_features` encode observed
  and missing feature rows in one shared code space.
* :func:`_fill_feature_matrix` fills residual NaN feature cells with column
  means derived from the observed rows (GradientBoosting rejects NaN).
* :func:`_temporal_target_codes` maps datetime/timedelta targets to integer
  codes so raw temporal labels never reach an estimator (issue #128).
* :func:`_assign_labels` writes predicted labels back while respecting
  extension dtypes.
* :func:`_warn_unsupported_incomplete` names the incomplete columns a
  conditional imputer leaves unimputed (finding F-104).
* :func:`_impute_column_by_column` is the shared column-by-column loop used
  by the random-forest and gradient-boosting strategies.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.exceptions import NotFittedError
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression

from missingly._dtypes import (
    _LEGACY_CONDITIONAL,
    _LEGACY_ENCODED,
    _fill_nan_with_col_means,
    _normalize_missing,
    ensure_supported,
    normalize_frame,
    restore_dtypes,
)
from missingly.exceptions import ImputationError, InsufficientDataError
from missingly._impute_helpers import (
    _decode,
    _resolve_strict_mode,
    _split_encode,
    _warn_if_large,
)
from missingly._validation import (
    as_generator,
    as_sklearn_seed,
    validate_dataframe,
    validate_positive_int,
)

logger = logging.getLogger(__name__)


def _assign_labels(
    result: pd.DataFrame,
    mask: pd.Series,
    col: str,
    labels: np.ndarray,
) -> None:
    """Write predicted class labels into the masked cells of one column.

    Extension dtypes (``boolean``, ``Int64``, ``string``, ``category``) reject
    raw NumPy labels such as ``0.0`` / ``1.0``; the labels are therefore cast
    to the column dtype first.

    Parameters
    ----------
    result : pd.DataFrame
        Frame updated in place.
    mask : pd.Series
        Boolean mask of the cells to fill.
    col : str
        Column to write.
    labels : np.ndarray
        One label per ``True`` entry of *mask*.

    Examples
    --------
    >>> frame = pd.DataFrame({"flag": pd.array([True, None], dtype="boolean")})
    >>> _assign_labels(frame, frame["flag"].isna(), "flag", np.array([0.0]))
    >>> frame["flag"].tolist()
    [True, False]
    """
    dtype = result[col].dtype
    if isinstance(dtype, pd.api.extensions.ExtensionDtype):
        labels = pd.Series(labels).astype(dtype).array
    result.loc[mask, col] = labels


def _temporal_target_codes(
    y_obs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Encode a temporal target to sorted category codes for estimators.

    The deprecated nominal-category path of the conditional imputers can
    leave a ``datetime64``/``timedelta64`` target in the modelled frame.
    Raw temporal labels must not reach ``LogisticRegression``: scikit-learn
    1.10 probes the encoded uniques with ``is_scalar_nan`` and crashes on
    ``numpy.timedelta64`` because ``isinstance(np.timedelta64,
    numbers.Real)`` is ``True`` (issue #128). Sorting to integer codes is
    exactly what ``LabelEncoder`` does internally, so the fitted model —
    and the imputed output on older scikit-learn — is unchanged.

    Parameters
    ----------
    y_obs : np.ndarray
        Observed (non-missing) target values of one column.

    Returns
    -------
    tuple
        ``(codes, uniques)`` when ``y_obs.dtype.kind`` is ``"M"`` or
        ``"m"`` (``datetime64``/``timedelta64``); otherwise ``(y_obs, None)``
        so non-temporal targets keep their previous behaviour.

    Examples
    --------
    >>> import numpy as np
    >>> y = np.array([np.timedelta64(2, "D"), np.timedelta64(1, "D")])
    >>> codes, uniques = _temporal_target_codes(y)
    >>> codes.tolist()
    [1, 0]
    >>> bool((uniques[codes] == y).all())
    True
    >>> _temporal_target_codes(np.array(["a", "b"]))
    (array(['a', 'b'], dtype='<U1'), None)
    """
    if y_obs.dtype.kind not in ("M", "m"):
        return y_obs, None
    uniques = np.unique(y_obs)
    return np.searchsorted(uniques, y_obs), uniques


def _missing_to_nan(column: np.ndarray) -> np.ndarray:
    """Replace every missing scalar (``None``, ``pd.NA``, ``NaT``) in an object column by ``nan``.

    Parameters
    ----------
    column : np.ndarray
        One feature column; non-object arrays are returned unchanged.

    Returns
    -------
    np.ndarray
        Column in which ``float(value)`` is defined for every missing cell.

    Examples
    --------
    >>> _missing_to_nan(np.array([1, pd.NA], dtype=object)).tolist()
    [1, nan]
    """
    if column.dtype != object:
        return column
    missing = pd.isna(column)
    if not missing.any():
        return column
    cleaned = column.copy()
    cleaned[missing] = np.nan
    return cleaned


def _encode_features(X: np.ndarray) -> np.ndarray:
    """Encode a 2-D object/mixed array to float, replacing non-numeric with ordinal codes.

    Each column is processed independently:
    * Numeric-castable columns are kept as-is after float conversion; missing
      scalars such as ``pd.NA`` in nullable numeric columns count as missing,
      not as a reason to label-encode the column.
    * String/object columns are label-encoded to integer codes (0-based),
      with NaN preserved as ``np.nan``.

    Parameters
    ----------
    X : np.ndarray
        Raw feature matrix of shape ``(n_samples, n_features)``.

    Returns
    -------
    np.ndarray of float64
        Encoded matrix safe to pass to sklearn estimators that require
        a numeric input.
    """
    n_samples, n_features = X.shape
    X_out = np.empty((n_samples, n_features), dtype=np.float64)
    for j in range(n_features):
        col = _missing_to_nan(X[:, j])
        try:
            X_out[:, j] = col.astype(np.float64)
        except (ValueError, TypeError):
            # Object/string column — label-encode, NaN stays NaN
            unique_vals = [v for v in col if v is not None and not _is_nan_scalar(v)]
            unique_vals = sorted(set(unique_vals), key=str)
            mapping = {v: float(i) for i, v in enumerate(unique_vals)}
            X_out[:, j] = np.array(
                [mapping.get(v, np.nan) if not _is_nan_scalar(v) else np.nan for v in col],
                dtype=np.float64,
            )
    return X_out


def _encode_feature_pair(
    X_observed: np.ndarray,
    X_missing: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode observed and incomplete feature rows in one shared code space.

    Conditional categorical imputers fit on ``X_observed`` and predict on
    ``X_missing``.  Encoding the two arrays independently changes the numeric
    coordinate assigned to a category that occurs in only one subset.  This
    helper derives every per-column mapping once from their union, then splits
    the encoded rows back into their original groups.

    Parameters
    ----------
    X_observed : np.ndarray
        Raw feature rows associated with observed target values, with shape
        ``(n_observed, n_features)``.
    X_missing : np.ndarray
        Raw feature rows associated with missing target values, with shape
        ``(n_missing, n_features)``.

    Returns
    -------
    tuple of np.ndarray
        ``(X_observed_encoded, X_missing_encoded)`` in one shared float64
        coordinate system.

    Raises
    ------
    ValueError
        If the arrays do not have the same number of feature columns.

    Examples
    --------
    >>> observed = np.array([["a"], ["e"]], dtype=object)
    >>> missing = np.array([["e"]], dtype=object)
    >>> X_observed, X_missing = _encode_feature_pair(observed, missing)
    >>> X_observed[1, 0] == X_missing[0, 0]
    np.True_
    """
    if X_observed.ndim != 2 or X_missing.ndim != 2:
        raise ValueError("Feature arrays must both be two-dimensional.")
    if X_observed.shape[1] != X_missing.shape[1]:
        raise ValueError("Feature arrays must have the same number of columns.")

    n_observed = X_observed.shape[0]
    encoded = _encode_features(np.concatenate([X_observed, X_missing], axis=0))
    return encoded[:n_observed], encoded[n_observed:]


def _ordinal_target_categories(series: pd.Series) -> List:
    """Return the category order used by an ordinal conditional model.

    Parameters
    ----------
    series : pd.Series
        Observed and missing values of one ordinal target.  An ordered pandas
        categorical supplies its declared substantive order; all other dtypes
        use deterministic lexical ordering for backward compatibility.

    Returns
    -------
    list
        Ordered target categories, excluding missing values.

    Examples
    --------
    >>> values = pd.Series(pd.Categorical(["low", "high"], categories=["low", "high"], ordered=True))
    >>> _ordinal_target_categories(values)
    ['low', 'high']
    """
    if isinstance(series.dtype, pd.CategoricalDtype) and series.dtype.ordered:
        return series.cat.categories.tolist()
    return sorted(series.dropna().unique(), key=str)


def _is_nan_scalar(v) -> bool:
    """Return whether a scalar represents a missing value.

    Parameters
    ----------
    v : object
        Scalar candidate to inspect.

    Returns
    -------
    bool
        ``True`` for Python ``None``, ``numpy.nan``, ``pandas.NA``, and other
        scalar values recognised as missing by :func:`pandas.isna`.

    Examples
    --------
    >>> _is_nan_scalar(pd.NA)
    True
    >>> _is_nan_scalar("observed")
    False
    """
    try:
        is_missing = pd.isna(v)
        return bool(is_missing) if np.isscalar(is_missing) else False
    except (TypeError, ValueError):
        return False


def _fill_feature_matrix(
    X_obs: np.ndarray,
    X_miss: np.ndarray,
) -> tuple:
    """Fill NaN in feature matrices with column means derived from X_obs.

    Parameters
    ----------
    X_obs : np.ndarray
        Feature matrix for observed rows.
    X_miss : np.ndarray
        Feature matrix for rows to predict.

    Returns
    -------
    tuple of (np.ndarray, np.ndarray)
        ``(X_obs_clean, X_miss_clean)`` with no NaN values.

    Examples
    --------
    >>> observed = np.array([[np.nan], [np.nan]])
    >>> _, incomplete = _fill_feature_matrix(observed, np.array([[np.nan]]))
    >>> incomplete.tolist()
    [[0.0]]
    """
    X_obs_clean = X_obs.copy()
    X_miss_clean = X_miss.copy()
    for j in range(X_obs_clean.shape[1]):
        observed_column = X_obs_clean[:, j]
        if np.isnan(observed_column).all():
            col_mean = 0.0
        else:
            col_mean = np.nanmean(observed_column)
        X_obs_clean[np.isnan(X_obs_clean[:, j]), j] = col_mean
        X_miss_clean[np.isnan(X_miss_clean[:, j]), j] = col_mean
    return X_obs_clean, X_miss_clean


def _impute_column_by_column(
    df: pd.DataFrame,
    regressor,
    classifier,
    random_state: Optional[int],
    strategy_name: str,
    max_iter: int = 1,
    fill_feature_nan: bool = False,
    strict_mode: Optional[bool] = None,
) -> pd.DataFrame:
    """Column-by-column imputation used by RF and GB imputers.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame (Python ``None`` already normalised to ``NaN``).
        Numeric columns are modelled as ``float64`` and restored to their
        original dtype afterwards; datetime, timedelta and mixed-type object
        columns are passed through (see :mod:`missingly._dtypes`).
    regressor : sklearn estimator
        Estimator used for numeric columns.
    classifier : sklearn estimator
        Estimator used for categorical columns.
    random_state : int or None
        Random seed (informational; estimators are already initialised).
    strategy_name : str
        Human-readable strategy name used in exception messages.
    max_iter : int, default 1
        Number of imputation passes.
    fill_feature_nan : bool, default False
        If True, fill NaN in the feature matrix with column means before
        fitting.  Required for GradientBoosting which rejects NaN inputs.
    strict_mode : bool or None, default None
        If True, raise :class:`~missingly.exceptions.ImputationError` on
        estimator failure instead of falling back to the column mean/mode.
        If None, falls back to :attr:`missingly.config.strict_mode`. Values
        must be exactly ``True`` or ``False``.

    Returns
    -------
    pd.DataFrame
        Imputed copy of *df*.

    Raises
    ------
    ConfigurationError
        If ``strict_mode`` or the selected package default is not a boolean.
    UnsupportedDtypeError
        If a datetime, timedelta or mixed-type object column has missing
        values.
    """
    effective_strict = _resolve_strict_mode(strict_mode)

    normalized = normalize_frame(df, strategy_name, deprecated=_LEGACY_ENCODED)
    df_work, cat_cols, _, encoder, cat_dtypes = _split_encode(normalized.frame)
    all_cols = list(df_work.columns)
    df_result = df_work.copy()

    for _ in range(max_iter):
        for col in all_cols:
            missing_mask = df_work[col].isna()
            if not missing_mask.any():
                continue

            feature_cols = [c for c in all_cols if c != col]
            X_full = df_result[feature_cols].values
            y_full = df_result[col].values

            observed_mask = ~np.isnan(y_full)
            n_observed = observed_mask.sum()

            if n_observed == 0:
                logger.info(
                    "Column %r has no observed values; skipping imputation.", col
                )
                raise InsufficientDataError(
                    column=col, n_observed=0, n_required=1
                )

            X_train = X_full[observed_mask]
            y_train = y_full[observed_mask]
            X_pred = X_full[missing_mask.values]

            if fill_feature_nan:
                X_train = _fill_nan_with_col_means(X_train)
                X_pred = _fill_nan_with_col_means(X_pred)

            est = classifier if col in cat_cols else regressor

            try:
                est.fit(X_train, y_train)
                preds = est.predict(X_pred)
            except (ValueError, np.linalg.LinAlgError, NotFittedError) as exc:
                if effective_strict:
                    raise ImputationError(
                        column=col, strategy=strategy_name, original=exc
                    ) from exc
                if col in cat_cols:
                    valid_codes = y_train[~np.isnan(y_train)].astype(int)
                    valid_codes = valid_codes[valid_codes >= 0]
                    fallback = float(np.bincount(valid_codes).argmax()) if len(valid_codes) > 0 else 0.0
                    logger.info(
                        "Categorical fallback for %r (strategy=%r): mode code %d. "
                        "Set strict_mode=True to raise instead.",
                        col, strategy_name, int(fallback),
                    )
                else:
                    fallback = float(np.nanmean(y_train))
                    logger.info(
                        "Numeric fallback for %r (strategy=%r): mean %.4f. "
                        "Set strict_mode=True to raise instead.",
                        col, strategy_name, fallback,
                    )
                preds = fallback * np.ones(X_pred.shape[0])

            df_result.loc[missing_mask, col] = preds

    decoded = _decode(df_result, cat_cols, encoder, cat_dtypes)
    return restore_dtypes(decoded, normalized, input_order=True)


def _warn_unsupported_incomplete(
    df_norm: pd.DataFrame,
    targets: list[str],
    strategy: str,
) -> None:
    """Warn about incomplete columns a conditional imputer leaves unimputed.

    ``impute_logreg`` / ``impute_polyreg`` / ``impute_polr`` model only their
    narrow target types; every other column is used as a predictor and
    returned as-is.  Earlier releases did this silently (finding F-104), so a
    caller could receive a frame that still contained NaN without knowing it.
    This helper emits a :class:`UserWarning` naming the columns left
    unimputed and pointing to imputers that complete the whole frame.  It
    deliberately does not raise: completing non-target columns is another
    imputer's job, and refusing the frame would break the single-target
    contract these tools are designed around.

    Parameters
    ----------
    df_norm : pd.DataFrame
        Normalised input frame (missing values already ``NaN``).
    targets : list of column labels
        Columns this imputer models; other incomplete columns are warned about.
    strategy : str
        Imputer name used in the warning message.

    Warns
    -----
    UserWarning
        If any incomplete column is not in ``targets``.

    Examples
    --------
    >>> import pandas as pd, numpy as np, warnings
    >>> frame = pd.DataFrame({"b": [1.0, np.nan], "n": [1.0, 2.0]})
    >>> frame.loc[1, "n"] = np.nan
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     _warn_unsupported_incomplete(frame, ["b"], "logreg")
    >>> any("logreg" in str(w.message) for w in caught)
    True
    """
    target_set = set(targets)
    unsupported = [
        col
        for col in df_norm.columns
        if bool(df_norm[col].isna().any()) and col not in target_set
    ]
    if not unsupported:
        return
    listed = ", ".join(repr(col) for col in unsupported)
    warnings.warn(
        f"{strategy} imputes only its supported target columns and uses the "
        f"rest as predictors; missing values in {listed} are returned "
        "unimputed. Impute them first (for example impute_mean, impute_knn, "
        "or impute_mice), or use an imputer that completes every column.",
        UserWarning,
        stacklevel=3,
    )


def impute_logreg(
    df: pd.DataFrame,
    max_iter: int = 10,
    random_state: int = 0,
    strict_mode: Optional[bool] = None,
) -> pd.DataFrame:
    """Impute missing values using Logistic Regression (for binary variables).

    This experimental chained-equations approximation fits a logistic
    regression model for each binary variable with missing values, then samples
    from the predicted Bernoulli probability.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with missing values.
    max_iter : int, default 10
        Maximum number of MICE iterations.
    random_state : int, numpy integer, Generator, RandomState or None, default 0
        Random seed for reproducibility.
        Accepts ``None``, a non-negative integer of any size (Python or numpy),
        a ``numpy.random.Generator`` or a ``numpy.random.RandomState``; any other
        value raises :class:`~missingly.exceptions.InvalidSeedError`.  A boolean
        is deprecated: it gives a :class:`FutureWarning` and acts as ``1`` or ``0``.
    strict_mode : bool or None, default None
        If ``True``, raise :class:`~missingly.exceptions.ImputationError`
        when a binary conditional model cannot fit or predict. If ``False``,
        fill with the observed mode and emit a :class:`UserWarning`. If
        ``None``, use :attr:`missingly.config.strict_mode`. Values must be
        exactly ``True`` or ``False``.

    Returns
    -------
    pd.DataFrame
        Imputed copy of *df*.

    Raises
    ------
    InvalidSeedError
        If ``random_state`` is not an accepted seed type.
    TypeError
        If *df* is not a :class:`pandas.DataFrame`.
    ValueError
        If *df* is empty.
    ImputationError
        If the conditional estimator fails and ``strict_mode=True``.
    ConfigurationError
        If ``strict_mode`` or the selected package default is not a boolean.
    UnsupportedDtypeError
        If a datetime, timedelta or mixed-type ``object`` column has missing
        values.

    Warns
    -----
    FutureWarning
        If ``random_state`` is a boolean; it is treated as ``1`` or ``0``.

    Notes
    -----
    This method is best suited for binary variables (0/1 or two-level
    categorical). For categorical variables with more than 2 levels,
    use ``impute_polyreg`` instead.

    **Dtype handling.** Only columns that are imputed as categories are
    targets.  A datetime, timedelta or mixed-type ``object`` target with
    missing values raises :class:`~missingly.exceptions.UnsupportedDtypeError`;
    predicted labels are cast to the column dtype (``boolean``, ``Int64``,
    ``string``, ``category``).  Nullable numeric predictors are encoded by
    value, not by rank.  Incomplete columns outside these targets are used as
    predictors and returned unimputed; each is named in a :class:`UserWarning`
    (finding F-104) so the result is never silently incomplete.  Use
    ``impute_mice``, ``impute_knn`` or ``impute_mean`` to complete every column.

    Examples
    --------
    >>> import pandas as pd, numpy as np
    >>> df = pd.DataFrame({"a": [1.0, np.nan, 0.0, 1.0, 0.0]})
    >>> result = impute_logreg(df, random_state=0)
    >>> bool(result["a"].isna().any())
    False
    """
    validate_dataframe(df, param="df")
    validate_positive_int(max_iter, param="max_iter")
    sklearn_seed = as_sklearn_seed(random_state)
    rng = as_generator(random_state)

    effective_strict = _resolve_strict_mode(strict_mode)
    _warn_if_large(df, "impute_logreg")
    df_norm = _normalize_missing(df)

    result = df_norm.copy()

    binary_cols = [
        col for col in df_norm.columns
        if len(df_norm[col].dropna().unique()) == 2
    ]
    _warn_unsupported_incomplete(df_norm, binary_cols, "logreg")
    ensure_supported(
        df_norm, "logreg", binary_cols, deprecated=_LEGACY_CONDITIONAL, deprecated_tz=False
    )
    missing_masks = {col: df_norm[col].isna() for col in binary_cols}

    for _ in range(max_iter):
        for col in binary_cols:
            missing_mask = missing_masks[col]
            if not missing_mask.any():
                continue

            feature_cols = [c for c in df_norm.columns if c != col]
            if not feature_cols:
                result.loc[missing_mask, col] = result[col].mode().iloc[0]
                continue

            observed_mask = ~missing_mask
            X_obs_raw = result.loc[observed_mask, feature_cols].values
            X_miss_raw = result.loc[missing_mask, feature_cols].values
            X_obs_enc, X_miss_enc = _encode_feature_pair(X_obs_raw, X_miss_raw)
            X_obs_clean, X_miss_clean = _fill_feature_matrix(X_obs_enc, X_miss_enc)

            y_obs = result.loc[observed_mask, col].values
            y_fit, y_uniques = _temporal_target_codes(y_obs)

            model = LogisticRegression(random_state=sklearn_seed, max_iter=1000)
            try:
                model.fit(X_obs_clean, y_fit)
                y_pred_proba = model.predict_proba(X_miss_clean)[:, 1]
                imputed = np.where(
                    y_pred_proba > rng.random(len(y_pred_proba)),
                    model.classes_[1],
                    model.classes_[0],
                )
                if y_uniques is not None:
                    imputed = y_uniques[imputed]
                _assign_labels(result, missing_mask, col, imputed)
            except (ValueError, np.linalg.LinAlgError, NotFittedError) as exc:
                if effective_strict:
                    raise ImputationError(
                        column=col, strategy="logreg", original=exc
                    ) from exc
                fallback = result[col].mode().iloc[0]
                warnings.warn(
                    f"impute_logreg: column {col!r} model failed "
                    f"({type(exc).__name__}: {exc}). "
                    f"Falling back to mode={fallback!r}. Set strict_mode=True to raise.",
                    UserWarning,
                    stacklevel=2,
                )
                result.loc[missing_mask, col] = fallback

    return result


def _nominal_target_columns(df_norm: pd.DataFrame) -> list:
    """Columns with at least three observed values that are not numeric.

    These are the nominal-category targets modelled by the conditional
    categorical imputers (``polyreg`` / ``polr``).
    """
    return [
        col for col in df_norm.columns
        if (
            len(df_norm[col].dropna().unique()) >= 3
            and not pd.api.types.is_numeric_dtype(df_norm[col])
        )
    ]


def impute_polyreg(
    df: pd.DataFrame,
    max_iter: int = 10,
    random_state: int = 0,
    strict_mode: Optional[bool] = None,
) -> pd.DataFrame:
    """Impute missing values using Multinomial Logistic Regression.

    This experimental chained-equations approximation fits a multinomial
    logistic regression model for each categorical variable with more than
    two levels.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with missing values.
    max_iter : int, default 10
        Maximum number of MICE iterations.
    random_state : int, numpy integer, Generator, RandomState or None, default 0
        Random seed for reproducibility.
        Accepts ``None``, a non-negative integer of any size (Python or numpy),
        a ``numpy.random.Generator`` or a ``numpy.random.RandomState``; any other
        value raises :class:`~missingly.exceptions.InvalidSeedError`.  A boolean
        is deprecated: it gives a :class:`FutureWarning` and acts as ``1`` or ``0``.
    strict_mode : bool or None, default None
        If ``True``, raise :class:`~missingly.exceptions.ImputationError`
        when a multinomial conditional model cannot fit or predict. If
        ``False``, fill with the observed mode and emit a
        :class:`UserWarning`. If ``None``, use
        :attr:`missingly.config.strict_mode`. Values must be exactly ``True``
        or ``False``.

    Returns
    -------
    pd.DataFrame
        Imputed copy of *df*.

    Raises
    ------
    InvalidSeedError
        If ``random_state`` is not an accepted seed type.
    TypeError
        If *df* is not a :class:`pandas.DataFrame`.
    ValueError
        If *df* is empty.
    ImputationError
        If the conditional estimator fails and ``strict_mode=True``.
    ConfigurationError
        If ``strict_mode`` or the selected package default is not a boolean.
    UnsupportedDtypeError
        If a datetime, timedelta or mixed-type ``object`` column has missing
        values.

    Warns
    -----
    FutureWarning
        If ``random_state`` is a boolean; it is treated as ``1`` or ``0``.

    Notes
    -----
    Best suited for nominal categorical variables with 3+ levels.
    For binary variables use ``impute_logreg``.

    **Dtype handling.** Only columns that are imputed as categories are
    targets.  A datetime, timedelta or mixed-type ``object`` target with
    missing values raises :class:`~missingly.exceptions.UnsupportedDtypeError`;
    predicted labels are cast to the column dtype (``boolean``, ``Int64``,
    ``string``, ``category``).  Nullable numeric predictors are encoded by
    value, not by rank.  Incomplete columns outside these targets are used as
    predictors and returned unimputed; each is named in a :class:`UserWarning`
    (finding F-104) so the result is never silently incomplete.  Use
    ``impute_mice``, ``impute_knn`` or ``impute_mean`` to complete every column.

    Examples
    --------
    >>> import pandas as pd, numpy as np
    >>> df = pd.DataFrame({"color": ["red", np.nan, "blue", "green", "red"]})
    >>> result = impute_polyreg(df, random_state=0)
    >>> bool(result["color"].isna().any())
    False
    """
    validate_dataframe(df, param="df")
    validate_positive_int(max_iter, param="max_iter")
    sklearn_seed = as_sklearn_seed(random_state)

    effective_strict = _resolve_strict_mode(strict_mode)
    _warn_if_large(df, "impute_polyreg")
    df_norm = _normalize_missing(df)

    result = df_norm.copy()

    cat_cols = _nominal_target_columns(df_norm)
    _warn_unsupported_incomplete(df_norm, cat_cols, "polyreg")
    ensure_supported(
        df_norm, "polyreg", cat_cols, deprecated=_LEGACY_CONDITIONAL, deprecated_tz=False
    )
    missing_masks = {col: df_norm[col].isna() for col in cat_cols}

    for _ in range(max_iter):
        for col in cat_cols:
            missing_mask = missing_masks[col]
            if not missing_mask.any():
                continue

            feature_cols = [c for c in df_norm.columns if c != col]
            if not feature_cols:
                result.loc[missing_mask, col] = result[col].mode().iloc[0]
                continue

            observed_mask = ~missing_mask
            X_obs_raw = result.loc[observed_mask, feature_cols].values
            X_miss_raw = result.loc[missing_mask, feature_cols].values
            X_obs_enc, X_miss_enc = _encode_feature_pair(X_obs_raw, X_miss_raw)
            X_obs_clean, X_miss_clean = _fill_feature_matrix(X_obs_enc, X_miss_enc)

            y_obs = result.loc[observed_mask, col].values
            y_fit, y_uniques = _temporal_target_codes(y_obs)

            model = LogisticRegression(random_state=sklearn_seed, max_iter=1000)
            try:
                model.fit(X_obs_clean, y_fit)
                y_pred = model.predict(X_miss_clean)
                if y_uniques is not None:
                    y_pred = y_uniques[y_pred]
                _assign_labels(result, missing_mask, col, y_pred)
            except (ValueError, np.linalg.LinAlgError, NotFittedError) as exc:
                if effective_strict:
                    raise ImputationError(
                        column=col, strategy="polyreg", original=exc
                    ) from exc
                fallback = result[col].mode().iloc[0]
                warnings.warn(
                    f"impute_polyreg: column {col!r} model failed "
                    f"({type(exc).__name__}: {exc}). "
                    f"Falling back to mode={fallback!r}. "
                    "Set strict_mode=True to raise.",
                    UserWarning,
                    stacklevel=2,
                )
                result.loc[missing_mask, col] = fallback

    return result


def _load_ordered_model_backend(requires_ordered_model: bool) -> Any:
    """Import the optional statsmodels ordinal-model backend.

    Returns the ``OrderedModel`` class when it is required and importable,
    otherwise ``None``; a missing backend warns once and polr falls back to
    multinomial logistic regression for all columns.
    """
    if not requires_ordered_model:
        return None
    try:
        from statsmodels.miscmodels.ordinal_model import (
            OrderedModel as _OrderedModel,
        )
    except ImportError:
        warnings.warn(
            "impute_polr: statsmodels not found. Falling back to multinomial "
            "logistic regression for all columns. Install statsmodels for proper "
            "ordinal logistic regression: pip install statsmodels",
            UserWarning,
            stacklevel=3,
        )
        return None
    return _OrderedModel


def _polr_ordered_fill(
    result: pd.DataFrame,
    missing_mask: pd.Series,
    col: str,
    x_obs_clean: np.ndarray,
    x_miss_clean: np.ndarray,
    y_obs: np.ndarray,
    categories: list,
    ordered_model: Any,
    effective_strict: bool,
) -> bool:
    """Fit the statsmodels ordinal model for one column; True on success.

    On a supported estimator failure, raises under ``strict_mode`` and
    otherwise warns and returns ``False`` so the caller can run the
    multinomial fallback.
    """
    try:
        # Matching by value (not by hash) also covers datetime64 / Timestamp
        # labels, whose NumPy and pandas scalars do not hash alike.
        y_obs_codes: NDArray[np.int64] = np.asarray(
            pd.Categorical(y_obs, categories=categories).codes, dtype=np.int64
        )
        ord_model = ordered_model(y_obs_codes, x_obs_clean, distr="logit")
        fit_result = ord_model.fit(method="bfgs", disp=False)
        proba = fit_result.predict(x_miss_clean)
        if hasattr(proba, "values"):
            proba = proba.values
        proba = np.asarray(proba)
        best_idx = np.argmax(proba, axis=1)
        y_pred = np.array(categories)[best_idx]
        _assign_labels(result, missing_mask, col, y_pred)
    except (ValueError, np.linalg.LinAlgError, NotFittedError) as exc:
        if effective_strict:
            raise ImputationError(
                column=col, strategy="polr", original=exc
            ) from exc
        warnings.warn(
            f"impute_polr: OrderedModel failed for column {col!r} "
            f"({type(exc).__name__}: {exc}). "
            "Falling back to multinomial logistic regression.",
            UserWarning,
            stacklevel=3,
        )
        return False
    return True


def _polr_multinomial_fill(
    result: pd.DataFrame,
    missing_mask: pd.Series,
    col: str,
    x_obs_clean: np.ndarray,
    x_miss_clean: np.ndarray,
    y_obs: np.ndarray,
    sklearn_seed: int | None,
    effective_strict: bool,
) -> None:
    """Run the multinomial logistic fallback for one polr column.

    When that model also fails, raises under ``strict_mode`` and otherwise
    warns and fills the observed mode.
    """
    y_fit, y_uniques = _temporal_target_codes(y_obs)
    model = LogisticRegression(random_state=sklearn_seed, max_iter=1000)
    try:
        model.fit(x_obs_clean, y_fit)
        y_pred = model.predict(x_miss_clean)
        if y_uniques is not None:
            y_pred = y_uniques[y_pred]
        _assign_labels(result, missing_mask, col, y_pred)
    except (ValueError, np.linalg.LinAlgError, NotFittedError) as exc:
        if effective_strict:
            raise ImputationError(
                column=col, strategy="polr", original=exc
            ) from exc
        fallback = result[col].mode().iloc[0]
        warnings.warn(
            f"impute_polr: multinomial fallback also failed for "
            f"column {col!r} "
            f"({type(exc).__name__}: {exc}). "
            f"Using mode={fallback!r}. Set strict_mode=True to raise.",
            UserWarning,
            stacklevel=3,
        )
        result.loc[missing_mask, col] = fallback


def impute_polr(
    df: pd.DataFrame,
    max_iter: int = 10,
    random_state: int = 0,
    strict_mode: Optional[bool] = None,
) -> pd.DataFrame:
    """Impute missing values using Ordinal Logistic Regression.

    This experimental chained-equations approximation fits an ordinal logistic
    regression model for each ordered categorical variable.
    Falls back to multinomial logistic regression when statsmodels is
    unavailable or the ordinal model fails to converge.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with missing values.
    max_iter : int, default 10
        Maximum number of MICE iterations.
    random_state : int, numpy integer, Generator, RandomState or None, default 0
        Random seed for reproducibility.
        Accepts ``None``, a non-negative integer of any size (Python or numpy),
        a ``numpy.random.Generator`` or a ``numpy.random.RandomState``; any other
        value raises :class:`~missingly.exceptions.InvalidSeedError`.  A boolean
        is deprecated: it gives a :class:`FutureWarning` and acts as ``1`` or ``0``.
    strict_mode : bool or None, default None
        If ``True``, raise :class:`~missingly.exceptions.ImputationError`
        when an ordinal or multinomial conditional model cannot fit or
        predict. If ``False``, use the documented fallback sequence and emit
        a :class:`UserWarning`. If ``None``, use
        :attr:`missingly.config.strict_mode`. Values must be exactly ``True``
        or ``False``.

    Returns
    -------
    pd.DataFrame
        Imputed copy of *df*.

    Raises
    ------
    InvalidSeedError
        If ``random_state`` is not an accepted seed type.
    TypeError
        If *df* is not a :class:`pandas.DataFrame`.
    ValueError
        If *df* is empty.
    ImputationError
        If a conditional estimator fails and ``strict_mode=True``.
    ConfigurationError
        If ``strict_mode`` or the selected package default is not a boolean.
    UnsupportedDtypeError
        If a datetime, timedelta or mixed-type ``object`` column has missing
        values.

    Warns
    -----
    FutureWarning
        If ``random_state`` is a boolean; it is treated as ``1`` or ``0``.

    Notes
    -----
    Best suited for ordinal categorical variables (natural ordering).
    For nominal categoricals use ``impute_polyreg`` instead.

    Uses ``statsmodels.miscmodels.ordinal_model.OrderedModel`` when
    available.  If statsmodels is not installed or the model fails to
    converge, falls back to sklearn multinomial logistic regression with
    an audible ``UserWarning``. A one-column target has no predictors, so it
    uses its observed mode directly without importing a model backend.
    That valid baseline is retained when ``strict_mode=True`` because no
    conditional estimator has failed.

    **Dtype handling.** Only columns that are imputed as categories are
    targets.  A datetime, timedelta or mixed-type ``object`` target with
    missing values raises :class:`~missingly.exceptions.UnsupportedDtypeError`;
    predicted labels are cast to the column dtype (``boolean``, ``Int64``,
    ``string``, ``category``).  Nullable numeric predictors are encoded by
    value, not by rank.  Incomplete columns outside these targets are used as
    predictors and returned unimputed; each is named in a :class:`UserWarning`
    (finding F-104) so the result is never silently incomplete.  Use
    ``impute_mice``, ``impute_knn`` or ``impute_mean`` to complete every column.

    Examples
    --------
    >>> import pandas as pd, numpy as np
    >>> df = pd.DataFrame({"grade": ["A", np.nan, "B", "C", "A"]})
    >>> result = impute_polr(df, random_state=0)
    >>> bool(result["grade"].isna().any())
    False
    """
    validate_dataframe(df, param="df")
    validate_positive_int(max_iter, param="max_iter")
    sklearn_seed = as_sklearn_seed(random_state)

    effective_strict = _resolve_strict_mode(strict_mode)
    _warn_if_large(df, "impute_polr")
    df_norm = _normalize_missing(df)

    result = df_norm.copy()

    cat_cols = _nominal_target_columns(df_norm)
    _warn_unsupported_incomplete(df_norm, cat_cols, "polr")
    ensure_supported(
        df_norm, "polr", cat_cols, deprecated=_LEGACY_CONDITIONAL, deprecated_tz=False
    )
    missing_masks = {col: df_norm[col].isna() for col in cat_cols}

    requires_ordered_model = any(
        mask.any() and len(df_norm.columns) > 1
        for mask in missing_masks.values()
    )
    ordered_model_cls = _load_ordered_model_backend(requires_ordered_model)

    for _ in range(max_iter):
        for col in cat_cols:
            missing_mask = missing_masks[col]
            if not missing_mask.any():
                continue

            feature_cols = [c for c in df_norm.columns if c != col]
            if not feature_cols:
                result.loc[missing_mask, col] = result[col].mode().iloc[0]
                continue

            observed_mask = ~missing_mask
            X_obs_raw = result.loc[observed_mask, feature_cols].values
            X_miss_raw = result.loc[missing_mask, feature_cols].values
            X_obs_enc, X_miss_enc = _encode_feature_pair(X_obs_raw, X_miss_raw)
            X_obs_clean, X_miss_clean = _fill_feature_matrix(X_obs_enc, X_miss_enc)

            y_obs = result.loc[observed_mask, col].values
            categories = _ordinal_target_categories(df_norm[col])

            imputed_ok = False
            if ordered_model_cls is not None:
                imputed_ok = _polr_ordered_fill(
                    result, missing_mask, col, X_obs_clean, X_miss_clean,
                    y_obs, categories, ordered_model_cls, effective_strict,
                )
            if not imputed_ok:
                _polr_multinomial_fill(
                    result, missing_mask, col, X_obs_clean, X_miss_clean,
                    y_obs, sklearn_seed, effective_strict,
                )

    return result


def impute_rf(
    df: pd.DataFrame,
    max_iter: int = 1,
    random_state: int = 0,
    strict_mode: Optional[bool] = None,
    **rf_kwargs,
) -> pd.DataFrame:
    """Impute missing values using Random Forest.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    max_iter : int, default 1
        Number of imputation passes over all columns.
    random_state : int, numpy integer, Generator, RandomState or None, default 0
        Random seed passed to the Random Forest estimators.
        Accepts ``None``, a non-negative integer of any size (Python or numpy),
        a ``numpy.random.Generator`` or a ``numpy.random.RandomState``; any other
        value raises :class:`~missingly.exceptions.InvalidSeedError`.  A boolean
        is deprecated: it gives a :class:`FutureWarning` and acts as ``1`` or ``0``.
    strict_mode : bool or None, default None
        If True, raise :class:`~missingly.exceptions.ImputationError` on
        estimator failure instead of falling back to the column mean/mode.
        If None, uses the global :attr:`missingly.config.strict_mode` setting.
        Values must be exactly ``True`` or ``False``.
    **rf_kwargs
        Additional keyword arguments forwarded to
        :class:`~sklearn.ensemble.RandomForestRegressor` and
        :class:`~sklearn.ensemble.RandomForestClassifier`.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with missing values imputed via Random Forest.

    Raises
    ------
    InvalidSeedError
        If ``random_state`` is not an accepted seed type.
    TypeError
        If *df* is not a :class:`pandas.DataFrame`.
    ValueError
        If *df* is empty.
    ImputationError
        If an estimator fails and ``strict_mode=True``.
    InsufficientDataError
        If a column has no observed values.
    ConfigurationError
        If ``strict_mode`` or the selected package default is not a boolean.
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

    Examples
    --------
    >>> import pandas as pd, numpy as np
    >>> df = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0, 5.0]})
    >>> result = impute_rf(df, random_state=0)
    >>> bool(result["a"].isna().any())
    False
    """
    validate_dataframe(df, param="df")
    validate_positive_int(max_iter, param="max_iter")
    sklearn_seed = as_sklearn_seed(random_state)
    _warn_if_large(df, "impute_rf")
    df = _normalize_missing(df)
    regressor = RandomForestRegressor(random_state=sklearn_seed, **rf_kwargs)
    classifier = RandomForestClassifier(random_state=sklearn_seed, **rf_kwargs)
    return _impute_column_by_column(
        df,
        regressor=regressor,
        classifier=classifier,
        random_state=sklearn_seed,
        strategy_name="rf",
        max_iter=max_iter,
        fill_feature_nan=False,
        strict_mode=strict_mode,
    )


def impute_gb(
    df: pd.DataFrame,
    max_iter: int = 1,
    random_state: int = 0,
    strict_mode: Optional[bool] = None,
    **gb_kwargs,
) -> pd.DataFrame:
    """Impute missing values using Gradient Boosting.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    max_iter : int, default 1
        Number of imputation passes over all columns.
    random_state : int, numpy integer, Generator, RandomState or None, default 0
        Random seed passed to the Gradient Boosting estimators.
        Accepts ``None``, a non-negative integer of any size (Python or numpy),
        a ``numpy.random.Generator`` or a ``numpy.random.RandomState``; any other
        value raises :class:`~missingly.exceptions.InvalidSeedError`.  A boolean
        is deprecated: it gives a :class:`FutureWarning` and acts as ``1`` or ``0``.
    strict_mode : bool or None, default None
        If True, raise :class:`~missingly.exceptions.ImputationError` on
        estimator failure instead of falling back to the column mean/mode.
        If None, uses the global :attr:`missingly.config.strict_mode` setting.
        Values must be exactly ``True`` or ``False``.
    **gb_kwargs
        Additional keyword arguments forwarded to
        :class:`~sklearn.ensemble.GradientBoostingRegressor` and
        :class:`~sklearn.ensemble.GradientBoostingClassifier`.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with missing values imputed via Gradient Boosting.

    Raises
    ------
    InvalidSeedError
        If ``random_state`` is not an accepted seed type.
    TypeError
        If *df* is not a :class:`pandas.DataFrame`.
    ValueError
        If *df* is empty.
    ImputationError
        If an estimator fails and ``strict_mode=True``.
    InsufficientDataError
        If a column has no observed values.
    ConfigurationError
        If ``strict_mode`` or the selected package default is not a boolean.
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

    Examples
    --------
    >>> import pandas as pd, numpy as np
    >>> df = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0, 5.0]})
    >>> result = impute_gb(df, random_state=0)
    >>> bool(result["a"].isna().any())
    False
    """
    validate_dataframe(df, param="df")
    validate_positive_int(max_iter, param="max_iter")
    sklearn_seed = as_sklearn_seed(random_state)
    _warn_if_large(df, "impute_gb")
    df = _normalize_missing(df)
    regressor = GradientBoostingRegressor(random_state=sklearn_seed, **gb_kwargs)
    classifier = GradientBoostingClassifier(random_state=sklearn_seed, **gb_kwargs)
    return _impute_column_by_column(
        df,
        regressor=regressor,
        classifier=classifier,
        random_state=sklearn_seed,
        strategy_name="gb",
        max_iter=max_iter,
        fill_feature_nan=True,
        strict_mode=strict_mode,
    )
