"""Imputation utilities for missing data.

This module provides two layers of imputation API:

1. **Stateless functions** (``impute_mean``, ``impute_median``, etc.)
   Accept a DataFrame, fit on that same DataFrame, and return a filled
   copy.  Convenient for exploration, but they re-fit on every call so
   they must **not** be used across train/test splits (data leakage).

2. **FittedImputer** (``make_imputer`` factory)
   A lightweight ``fit`` / ``transform`` / ``fit_transform`` wrapper
   that stores per-column fill values (mean, median, or mode) computed
   on training data and applies them to unseen data.  Supports only
   ``{mean, median, mode}`` — strategies whose fit-state is a simple
   scalar per column.  For model-based strategies (knn, mice, rf, gb)
   use :class:`~missingly.transformer.MissinglyImputer` instead.

Key design decisions
--------------------
* Python ``None`` in object-dtype columns is normalised to ``np.nan``
  before any sklearn estimator sees the data.
* Numeric columns in ML-based imputers use the provided regressor.
* Categorical columns use a classifier, avoiding the error of treating
  category codes as continuous values.
* ``GradientBoostingRegressor`` / ``GradientBoostingClassifier`` do not
  accept NaN in feature matrices.  Any remaining NaN in the feature
  side is filled with column means computed from the training rows.

Dtype handling
--------------
Every imputer routes its input through one internal normalisation layer
(:mod:`missingly._dtypes`).  Numeric columns, including nullable ``Int64`` /
``Float64`` and ``float32``, are modelled as ``float64`` and restored to their
original dtype (integer columns are rounded to the nearest integer by the
model-based imputers; mean and median keep a nullable integer dtype only when
the fill value is integral).  Columns without missing values are returned
unchanged.  Boolean and categorical columns keep their dtype.  Datetime,
timedelta and mixed-type ``object`` columns are mode-filled by
``impute_mean`` / ``impute_median`` / ``impute_mode`` / ``impute_pmm`` and
:class:`FittedImputer`, and raise
:class:`~missingly.exceptions.UnsupportedDtypeError` in the model-based
imputers when they contain missing values (complete ones pass through).

Error handling
--------------
All public functions validate their inputs eagerly and raise specific
:mod:`missingly.exceptions` exceptions on failure. No exception is swallowed
silently. When ``strict_mode=True`` (see :mod:`missingly.config` or the
global :data:`missingly.config.strict_mode` setting), ``impute_logreg``,
``impute_polyreg``, ``impute_polr``, ``impute_rf``, and ``impute_gb`` raise
:class:`~missingly.exceptions.ImputationError` rather than falling back to a
column mean or mode.

Large-data warnings
-------------------
Functions that are O(n²) or slow on large DataFrames emit a
``UserWarning`` when the input exceeds the configured
``large_df_threshold`` (default 50 000 rows; configure via
:attr:`missingly.config.large_df_threshold`).
"""

from __future__ import annotations

import logging
import numbers
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import clone
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge, LogisticRegression
from sklearn.preprocessing import OrdinalEncoder
from sklearn.exceptions import NotFittedError

from missingly._dtypes import (
    _LEGACY_ENCODED,
    _fill_nan_with_col_means,
    _normalize_missing,
    _restore_categorical_dtype,
    ColumnKind,
    classify_column,
    classify_frame,
    column_mode,
    ensure_supported,
    fill_missing,
    fill_with_statistic,
    is_numeric_kind,
    normalize_frame,
    restore_dtypes,
    restore_numeric,
    to_float_array,
)
from missingly.exceptions import (
    ConfigurationError,
    ImputationError,
    InsufficientDataError,
    InvalidStrategyError,
)
from missingly.mi_contracts import ImputationPlan, ImputationResult, MIData, MissingnessSchema
from missingly._validation import (
    as_base_seed,
    as_generator,
    as_sklearn_seed,
    validate_dataframe,
    validate_positive_int,
    validate_strategy,
)
from missingly._impute_helpers import (
    _decode,
    _resolve_strict_mode,
    _split_encode,
    _warn_if_large,
)
# The MICE engine now lives in missingly.mice; these names are re-exported so
# the historical ``missingly.impute`` import paths keep working.
from missingly.mice import _fill_categorical_gaps, impute_mice  # noqa: F401
from missingly.config import config as _config

logger = logging.getLogger(__name__)

_SUPPORTED_STRATEGIES = frozenset({
    "mean", "median", "mode", "knn", "mice", "rf", "gb",
    "pmm", "logreg", "polyreg", "polr",
})
_SUPPORTED_KNN_METRICS = frozenset({"euclidean", "mixed"})
# Strategies whose fit-state is a per-column scalar — the only ones FittedImputer supports.
_SIMPLE_FIT_STRATEGIES = frozenset({"mean", "median", "mode"})
_LEGACY_CONDITIONAL = frozenset({ColumnKind.DATETIME, ColumnKind.TIMEDELTA, ColumnKind.MIXED})


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _warn_if_knn_heavy_categorical(df: pd.DataFrame, n_neighbors: int) -> None:
    """Warn when KNN is applied to a DataFrame dominated by categorical columns."""
    n_cat = len(df.select_dtypes(exclude=[np.number]).columns)
    n_num = len(df.select_dtypes(include=[np.number]).columns)
    if n_cat > n_num and n_neighbors > _config.knn_cat_neighbors_threshold:
        warnings.warn(
            f"KNN imputation may be unreliable: the DataFrame has {n_cat} categorical "
            f"column(s) but only {n_num} numeric column(s), and n_neighbors={n_neighbors} "
            f"(> {_config.knn_cat_neighbors_threshold}). "
            "Euclidean distance over ordinal-encoded categoricals is not statistically "
            "sound. Consider impute_rf(), impute_gb(), or impute_mice() for "
            "heavy-categorical datasets.",
            UserWarning,
            stacklevel=3,
        )


def _require_observed(df: pd.DataFrame, columns: Optional[List] = None) -> None:
    """Raise when a column that must be imputed has no observed value at all.

    Parameters
    ----------
    df : pd.DataFrame
        Frame to inspect (missing values already normalised).
    columns : list, optional
        Columns to check; defaults to every column.

    Raises
    ------
    InsufficientDataError
        For the first checked column whose cells are all missing.

    Examples
    --------
    >>> _require_observed(pd.DataFrame({"a": [1.0, np.nan]}))
    >>> _require_observed(pd.DataFrame({"a": [np.nan]}))
    Traceback (most recent call last):
        ...
    missingly.exceptions.InsufficientDataError: Column 'a' has 0 observed value(s), but at least 1 is required.
    """
    for column in df.columns if columns is None else columns:
        if df[column].isna().all():
            raise InsufficientDataError(column=column, n_observed=0, n_required=1)


def _impute_central(
    df: pd.DataFrame,
    strategy: str,
    numeric_only: bool,
) -> pd.DataFrame:
    """Shared implementation of :func:`impute_mean` and :func:`impute_median`.

    Parameters
    ----------
    df : pd.DataFrame
        Validated input frame.
    strategy : {"mean", "median"}
        Statistic used for numeric columns.
    numeric_only : bool
        Leave non-numeric columns untouched when ``True``.

    Returns
    -------
    pd.DataFrame
        Imputed copy.  Only columns with missing values are rewritten, so
        complete columns keep their exact dtype and values.

    Raises
    ------
    InsufficientDataError
        If an incomplete column to be imputed has no observed value.

    Examples
    --------
    >>> _impute_central(pd.DataFrame({"a": [1.0, np.nan, 3.0]}), "mean", False)["a"].tolist()
    [1.0, 2.0, 3.0]
    """
    df = _normalize_missing(df)
    kinds = classify_frame(df)
    incomplete = [column for column in df.columns if df[column].isna().any()]
    numeric = [column for column in incomplete if is_numeric_kind(kinds[column])]
    others = [] if numeric_only else [c for c in incomplete if c not in numeric]
    _require_observed(df, numeric + others)

    result = df.copy()
    for column, filled in _central_fill_numeric(df, kinds, numeric, strategy).items():
        result[column] = filled
    for column in others:
        result[column] = fill_missing(df[column], column_mode(df[column], kinds[column]))
    return result


def _central_fill_numeric(
    df: pd.DataFrame,
    kinds: Dict,
    columns: List,
    strategy: str,
) -> Dict:
    """Fill numeric columns with their mean or median, restoring each dtype.

    Parameters
    ----------
    df : pd.DataFrame
        Frame holding the incomplete numeric *columns*.
    kinds : dict
        Column kinds from :func:`classify_frame`.
    columns : list
        Incomplete numeric columns, each with at least one observed value.
    strategy : {"mean", "median"}
        Statistic passed to :class:`~sklearn.impute.SimpleImputer`.

    Returns
    -------
    dict
        Column label to filled :class:`pandas.Series` (empty when *columns* is
        empty).

    Examples
    --------
    >>> frame = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
    >>> _central_fill_numeric(frame, classify_frame(frame), ["a"], "mean")["a"].tolist()
    [1.0, 2.0, 3.0]
    """
    if not columns:
        return {}
    # Column-major layout keeps the per-column summation order (and hence the
    # last bit of every mean) identical to a frame-based fit.
    matrix = np.asfortranarray(
        np.column_stack([to_float_array(df[column]) for column in columns])
    )
    filled = SimpleImputer(strategy=strategy).fit_transform(matrix)
    return {
        column: restore_numeric(
            df[column],
            pd.Series(filled[:, position], index=df.index),
            kinds[column],
            round_integers=False,
        )
        for position, column in enumerate(columns)
    }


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


# ---------------------------------------------------------------------------
# Public imputation functions
# ---------------------------------------------------------------------------


def impute_mean(
    df: pd.DataFrame,
    numeric_only: bool = False,
) -> pd.DataFrame:
    """Impute missing values with column means.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    numeric_only : bool, default False
        If True, only numeric columns are imputed; non-numeric columns
        are left unchanged.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with missing values replaced by column means.

    Raises
    ------
    TypeError
        If *df* is not a :class:`pandas.DataFrame`.
    ValueError
        If *df* is empty.
    InsufficientDataError
        If a column that would be imputed has no observed value.

    Notes
    -----
    **Dtype handling.** Numeric columns (``int*``, ``float*``, nullable
    ``Int*`` / ``Float*``) receive the mean; every other column
    (``bool``, ``boolean``, ``category``, ``string``, ``object``, datetime,
    timedelta) receives its most frequent value, so these dtypes never cause an
    error.  Only columns with missing values are rewritten; complete columns
    keep their exact dtype and values.  The mean is not rounded: a nullable
    integer column keeps its dtype when every fill value is integral and
    becomes ``Float64`` otherwise.  A ``float32`` column stays ``float32``.

    Examples
    --------
    >>> import pandas as pd, numpy as np
    >>> df = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
    >>> impute_mean(df)
         a
    0  1.0
    1  2.0
    2  3.0
    """
    validate_dataframe(df, param="df")
    return _impute_central(df, "mean", numeric_only)


def impute_median(
    df: pd.DataFrame,
    numeric_only: bool = False,
) -> pd.DataFrame:
    """Impute missing values with column medians.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    numeric_only : bool, default False
        If True, only numeric columns are imputed.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with missing values replaced by column medians.

    Raises
    ------
    TypeError
        If *df* is not a :class:`pandas.DataFrame`.
    ValueError
        If *df* is empty.
    InsufficientDataError
        If a column that would be imputed has no observed value.

    Notes
    -----
    **Dtype handling.** Numeric columns (``int*``, ``float*``, nullable
    ``Int*`` / ``Float*``) receive the median; every other column
    (``bool``, ``boolean``, ``category``, ``string``, ``object``, datetime,
    timedelta) receives its most frequent value, so these dtypes never cause an
    error.  Only columns with missing values are rewritten; complete columns
    keep their exact dtype and values.  The median is not rounded: a nullable
    integer column keeps its dtype when every fill value is integral and
    becomes ``Float64`` otherwise.  A ``float32`` column stays ``float32``.

    Examples
    --------
    >>> import pandas as pd, numpy as np
    >>> df = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
    >>> impute_median(df)
         a
    0  1.0
    1  2.0
    2  3.0
    """
    validate_dataframe(df, param="df")
    return _impute_central(df, "median", numeric_only)


def impute_mode(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Impute missing values with column modes (most frequent values).

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with missing values replaced by column modes.

    Raises
    ------
    TypeError
        If *df* is not a :class:`pandas.DataFrame`.
    ValueError
        If *df* is empty.
    InsufficientDataError
        If a column requiring imputation has no observed values.

    Notes
    -----
    **Dtype handling.** Every dtype is supported, including datetime (naive
    or time-zone aware), timedelta, ``boolean``, ``string``, ``category`` and
    mixed-type ``object`` columns; the column dtype is preserved.  Ties are
    broken by the smallest value, or by first occurrence for mixed-type
    ``object`` columns, which cannot be sorted.

    Examples
    --------
    >>> import pandas as pd, numpy as np
    >>> df = pd.DataFrame({"city": ["Berlin", np.nan, "Berlin"]})
    >>> impute_mode(df)["city"].tolist()
    ['Berlin', 'Berlin', 'Berlin']
    """
    validate_dataframe(df, param="df")
    df_norm = _normalize_missing(df)
    result = df_norm.copy()
    for col in result.columns:
        missing_mask = result[col].isna()
        if not missing_mask.any():
            continue
        if missing_mask.all():
            raise InsufficientDataError(column=col, n_observed=0, n_required=1)
        result[col] = fill_missing(result[col], column_mode(result[col]))
    return result


def impute_knn(
    df: pd.DataFrame,
    n_neighbors: int = 5,
    metric: str = "euclidean",
) -> pd.DataFrame:
    """Impute missing values using k-Nearest Neighbours.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    n_neighbors : int, default 5
        Number of nearest neighbours to use.
    metric : {"euclidean", "mixed"}, default "euclidean"
        Distance metric to use.

        * ``"euclidean"`` — Ordinal-encode categorical columns and apply
          sklearn's :class:`~sklearn.impute.KNNImputer` with Euclidean
          distance.  Fast and works well for purely numeric data.
        * ``"mixed"`` — Use Gower distance which handles numeric and
          categorical columns natively.  Statistically sounder for
          heavy-categorical datasets, but O(n²).  Not recommended for
          ``n > 10 000``.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with missing values imputed via KNN.

    Raises
    ------
    TypeError
        If *df* is not a :class:`pandas.DataFrame`.
    ValueError
        If *df* is empty.
    InvalidStrategyError
        If *metric* is not one of the supported values.
    TypeError
        If *n_neighbors* is not a positive integer.
    UnsupportedDtypeError
        If a datetime, timedelta or mixed-type ``object`` column has missing
        values.
    InsufficientDataError
        If a column has no observed value.

    Notes
    -----
    **Chain seeds.** The seed of chain *k* is taken from
    ``numpy.random.SeedSequence(base_seed).spawn(n_imputations)[k]``, so chains
    of one call are independent and calls with consecutive base seeds do not
    share a chain stream.  Chain *k* gets the same seed whatever
    ``n_imputations`` is, and a single chain equals the first chain of a
    multi-chain call.  The derived seeds are recorded in
    ``result.data.plan.seed_sequence`` with ``return_result=True``.  Results for
    a given ``random_state`` differ from releases that counted seeds as
    ``base_seed + k``.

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
    >>> df = pd.DataFrame({"age": [25.0, np.nan, 35.0, 40.0]})
    >>> result = impute_knn(df, n_neighbors=2)
    >>> round(float(result.loc[1, "age"]), 1)
    33.3
    """
    validate_dataframe(df, param="df")
    validate_positive_int(n_neighbors, param="n_neighbors")
    validate_strategy(
        metric,
        _SUPPORTED_KNN_METRICS,
        param="metric",
        example="euclidean",
    )

    _warn_if_large(df, "impute_knn")
    df = _normalize_missing(df)

    if metric == "mixed":
        return _impute_knn_gower(df, n_neighbors=n_neighbors)

    normalized = normalize_frame(df, "knn", deprecated=_LEGACY_ENCODED)
    _require_observed(normalized.frame)
    if normalized.frame.shape[1] == 0:
        return df.copy()
    _warn_if_knn_heavy_categorical(normalized.frame, n_neighbors)
    df_work, cat_cols, _, encoder, cat_dtypes = _split_encode(normalized.frame)
    imputer = KNNImputer(n_neighbors=n_neighbors)
    imputed_array = imputer.fit_transform(df_work)
    df_imputed = pd.DataFrame(
        imputed_array, index=df.index, columns=df_work.columns
    )
    decoded = _decode(df_imputed, cat_cols, encoder, cat_dtypes)
    return restore_dtypes(decoded, normalized, input_order=True)


def impute_pmm(
    df: pd.DataFrame,
    max_iter: int = 10,
    random_state: int = 0,
    n_nearest_donors: int = 5,
) -> pd.DataFrame:
    """Impute missing values using Predictive Mean Matching (PMM).

    PMM is the most commonly used method in R's mice package. It works by:

    1. Fitting a predictive model for each variable with missing values.
    2. Using the model to predict values for missing observations.
    3. Finding the closest observed values (donors) to each predicted value.
    4. Randomly selecting one donor as the imputed value.

    This preserves the distribution of the observed data better than direct
    regression imputation. When a numeric target has no numeric predictors,
    PMM uses a reproducible random hot-deck draw from its observed values.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with missing values.
    max_iter : int, default 10
        Maximum number of MICE iterations per chain.
    random_state : int, numpy integer, Generator, RandomState or None, default 0
        Random seed for reproducibility.
        Accepts ``None``, a non-negative integer of any size (Python or numpy),
        a ``numpy.random.Generator`` or a ``numpy.random.RandomState``; any other
        value raises :class:`~missingly.exceptions.InvalidSeedError`.  A boolean
        is deprecated: it gives a :class:`FutureWarning` and acts as ``1`` or ``0``.
    n_nearest_donors : int, default 5
        Number of nearest observed values to consider as donors for each
        missing value. Larger values increase randomness.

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
    InsufficientDataError
        If a column requiring imputation has no observed donor values.

    Warns
    -----
    FutureWarning
        If ``random_state`` is a boolean; it is treated as ``1`` or ``0``.

    Examples
    --------
    >>> import pandas as pd, numpy as np
    >>> df = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0, 5.0]})
    >>> result = impute_pmm(df, random_state=0)
    >>> bool(result["a"].isna().any())
    False

    Notes
    -----
    This is an experimental, single-dataset chained-equations approximation.
    It uses type-1 PMM matching with a shared posterior draw: recipients and
    donors are scored with the same draw from the BayesianRidge coefficient
    posterior (as in R's mice), so donor selection is invariant to affine
    reparameterisations of the predictors such as centring.  Use a validated
    multiple-imputation workflow and sensitivity analysis for publication-
    critical inference.

    **Dtype handling.** Numeric columns, including nullable ``Int64`` /
    ``Float64`` and ``float32``, are modelled as ``float64``; donor values are
    observed values, so the original dtype is restored exactly.  Every
    non-numeric column (``bool``, ``boolean``, ``category``, ``string``,
    ``object``, datetime, timedelta) is filled with its most frequent value
    and keeps its dtype.
    """
    validate_dataframe(df, param="df")
    validate_positive_int(max_iter, param="max_iter")
    validate_positive_int(n_nearest_donors, param="n_nearest_donors")
    rng = as_generator(random_state)

    _warn_if_large(df, "impute_pmm")
    df_norm = _normalize_missing(df)
    _require_observed(df_norm, [c for c in df_norm.columns if df_norm[c].isna().any()])

    kinds = classify_frame(df_norm)
    num_cols = [col for col in df_norm.columns if is_numeric_kind(kinds[col])]
    if not num_cols:
        return impute_mode(df)

    # Numeric columns (including nullable ones) are modelled as float64 / NaN.
    work = pd.DataFrame(
        {col: to_float_array(df_norm[col]) for col in num_cols}, index=df_norm.index
    )
    missing_masks = {col: df_norm[col].isna() for col in num_cols}

    for _ in range(max_iter):
        _pmm_sweep(work, num_cols, missing_masks, rng, n_nearest_donors)
    return _pmm_finalize(df_norm, work, kinds)


def _pmm_sweep(
    work: pd.DataFrame,
    num_cols: List[str],
    missing_masks: Dict[str, pd.Series],
    rng: np.random.Generator,
    n_nearest_donors: int,
) -> None:
    """Update every incomplete numeric column once, in place.

    Parameters
    ----------
    work : pd.DataFrame
        ``float64`` working frame of the numeric columns.
    num_cols : list of str
        Numeric columns, in update order.
    missing_masks : dict of str to pd.Series
        Originally missing cells per numeric column.
    rng : np.random.Generator
        Random source.
    n_nearest_donors : int
        Size of the donor pool per missing cell.

    Examples
    --------
    >>> work = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [2.0, 4.0, 6.0, 8.0]})
    >>> masks = {"a": pd.Series([False, True, False, False]), "b": pd.Series([False] * 4)}
    >>> _pmm_sweep(work, ["a", "b"], masks, np.random.default_rng(0), 2)
    >>> bool(work["a"].isna().any())
    False
    """
    for col in num_cols:
        if missing_masks[col].any():
            _pmm_impute_column(work, col, missing_masks[col], num_cols, rng, n_nearest_donors)


def _pmm_finalize(
    df_norm: pd.DataFrame,
    work: pd.DataFrame,
    kinds: Dict,
) -> pd.DataFrame:
    """Write the PMM result back into the original dtypes.

    Parameters
    ----------
    df_norm : pd.DataFrame
        Input frame (missing values normalised).
    work : pd.DataFrame
        Completed ``float64`` numeric columns.
    kinds : dict
        Column kinds from :func:`classify_frame`.

    Returns
    -------
    pd.DataFrame
        Copy of *df_norm* whose incomplete numeric columns come from *work*
        (original dtype restored) and whose other incomplete columns are
        filled with their most frequent value.

    Examples
    --------
    >>> source = pd.DataFrame({"a": [1.0, np.nan], "g": ["x", None]})
    >>> done = pd.DataFrame({"a": [1.0, 1.0]})
    >>> _pmm_finalize(source, done, classify_frame(source)).values.tolist()
    [[1.0, 'x'], [1.0, 'x']]
    """
    result = df_norm.copy()
    for col in df_norm.columns:
        if not df_norm[col].isna().any():
            continue
        if col in work.columns:
            result[col] = restore_numeric(df_norm[col], work[col], kinds[col])
        else:
            result[col] = fill_missing(df_norm[col], column_mode(df_norm[col], kinds[col]))
    return result


def _pmm_impute_column(
    work: pd.DataFrame,
    col: str,
    missing_mask: pd.Series,
    num_cols: List[str],
    rng: np.random.Generator,
    n_nearest_donors: int,
) -> None:
    """Run one predictive-mean-matching update of a numeric column, in place.

    Parameters
    ----------
    work : pd.DataFrame
        ``float64`` working frame of the numeric columns; ``work[col]`` is
        updated in place at the originally missing positions.
    col : str
        Target column.
    missing_mask : pd.Series
        Boolean mask of the originally missing cells of ``col``.
    num_cols : list of str
        All numeric columns; every one except *col* is a predictor.
    rng : np.random.Generator
        Random source for the coefficient draw and the donor choice.
    n_nearest_donors : int
        Size of the donor pool per missing cell.

    Examples
    --------
    >>> work = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0], "b": [2.0, 4.0, 6.0, 8.0, 10.0]})
    >>> mask = pd.Series([False, False, True, False, False])
    >>> _pmm_impute_column(work, "a", mask, ["a", "b"], np.random.default_rng(0), 2)
    >>> bool(work["a"].isna().any())
    False
    """
    feature_cols = [c for c in num_cols if c != col]
    if not feature_cols:
        observed_values = work.loc[~missing_mask, col].to_numpy()
        work.loc[missing_mask, col] = rng.choice(
            observed_values,
            size=int(missing_mask.sum()),
            replace=True,
        )
        return

    observed_mask = ~missing_mask
    X_obs = work.loc[observed_mask, feature_cols].to_numpy()
    y_obs = work.loc[observed_mask, col].to_numpy()
    X_miss = work.loc[missing_mask, feature_cols].to_numpy()

    X_obs_clean, X_miss_clean = _fill_feature_matrix(X_obs, X_miss)

    model = BayesianRidge()
    model.fit(X_obs_clean, y_obs)
    coefficient_draw = rng.multivariate_normal(model.coef_, model.sigma_)
    recipient_scores = X_miss_clean @ coefficient_draw + model.intercept_
    donor_scores = X_obs_clean @ coefficient_draw + model.intercept_

    # Type-1 PMM: score recipients and donors with the *same* posterior
    # draw (the R mice convention), then copy the matched donor's observed
    # y.  The intercept cancels in the distance, so donor selection is
    # invariant to affine reparameterisations of the predictors (centring,
    # constant shifts).  Mixing a drawn recipient score with point-
    # prediction donor scores (the pre-F-003 behaviour) made donor choice
    # depend on the predictors' origin.
    distances = np.abs(
        donor_scores[np.newaxis, :] - recipient_scores[:, np.newaxis]
    )
    k = min(n_nearest_donors, len(y_obs))
    donor_idx = np.argpartition(distances, k - 1, axis=1)[:, :k]
    rand_col = rng.integers(0, k, size=len(recipient_scores))
    chosen_idx = donor_idx[np.arange(len(recipient_scores)), rand_col]
    imputed_vals = y_obs[chosen_idx]

    miss_indices = missing_mask[missing_mask].index
    work.loc[miss_indices, col] = imputed_vals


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

    Examples
    --------
    >>> import pandas as pd, numpy as np
    >>> df = pd.DataFrame({"a": [1.0, np.nan, 0.0, 1.0, 0.0]})
    >>> result = impute_logreg(df, random_state=0)
    >>> bool(result["a"].isna().any())
    False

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

    Examples
    --------
    >>> import pandas as pd, numpy as np
    >>> df = pd.DataFrame({"color": ["red", np.nan, "blue", "green", "red"]})
    >>> result = impute_polyreg(df, random_state=0)
    >>> bool(result["color"].isna().any())
    False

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
    """
    validate_dataframe(df, param="df")
    validate_positive_int(max_iter, param="max_iter")
    sklearn_seed = as_sklearn_seed(random_state)

    effective_strict = _resolve_strict_mode(strict_mode)
    _warn_if_large(df, "impute_polyreg")
    df_norm = _normalize_missing(df)

    result = df_norm.copy()

    cat_cols = [
        col for col in df_norm.columns
        if (
            len(df_norm[col].dropna().unique()) >= 3
            and not pd.api.types.is_numeric_dtype(df_norm[col])
        )
    ]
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

    Examples
    --------
    >>> import pandas as pd, numpy as np
    >>> df = pd.DataFrame({"grade": ["A", np.nan, "B", "C", "A"]})
    >>> result = impute_polr(df, random_state=0)
    >>> bool(result["grade"].isna().any())
    False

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
    """
    validate_dataframe(df, param="df")
    validate_positive_int(max_iter, param="max_iter")
    sklearn_seed = as_sklearn_seed(random_state)

    effective_strict = _resolve_strict_mode(strict_mode)
    _warn_if_large(df, "impute_polr")
    df_norm = _normalize_missing(df)

    result = df_norm.copy()

    cat_cols = [
        col for col in df_norm.columns
        if (
            len(df_norm[col].dropna().unique()) >= 3
            and not pd.api.types.is_numeric_dtype(df_norm[col])
        )
    ]
    _warn_unsupported_incomplete(df_norm, cat_cols, "polr")
    ensure_supported(
        df_norm, "polr", cat_cols, deprecated=_LEGACY_CONDITIONAL, deprecated_tz=False
    )
    missing_masks = {col: df_norm[col].isna() for col in cat_cols}

    requires_ordered_model = any(
        mask.any() and len(df_norm.columns) > 1
        for mask in missing_masks.values()
    )
    _HAS_STATSMODELS = False
    if requires_ordered_model:
        try:
            from statsmodels.miscmodels.ordinal_model import (
                OrderedModel as _OrderedModel,
            )

            _HAS_STATSMODELS = True
        except ImportError:
            warnings.warn(
                "impute_polr: statsmodels not found. Falling back to multinomial "
                "logistic regression for all columns. Install statsmodels for proper "
                "ordinal logistic regression: pip install statsmodels",
                UserWarning,
                stacklevel=2,
            )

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
            if _HAS_STATSMODELS:
                try:
                    # Matching by value (not by hash) also covers datetime64 / Timestamp
                    # labels, whose NumPy and pandas scalars do not hash alike.
                    y_obs_codes: NDArray[np.int64] = np.asarray(
                        pd.Categorical(y_obs, categories=categories).codes, dtype=np.int64
                    )
                    ord_model = _OrderedModel(y_obs_codes, X_obs_clean, distr="logit")
                    fit_result = ord_model.fit(method="bfgs", disp=False)
                    proba = fit_result.predict(X_miss_clean)
                    if hasattr(proba, "values"):
                        proba = proba.values
                    proba = np.asarray(proba)
                    best_idx = np.argmax(proba, axis=1)
                    y_pred = np.array(categories)[best_idx]
                    _assign_labels(result, missing_mask, col, y_pred)
                    imputed_ok = True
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
                        stacklevel=2,
                    )

            if not imputed_ok:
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
                            column=col, strategy="polr", original=exc
                        ) from exc
                    fallback = result[col].mode().iloc[0]
                    warnings.warn(
                        f"impute_polr: multinomial fallback also failed for "
                        f"column {col!r} "
                        f"({type(exc).__name__}: {exc}). "
                        f"Using mode={fallback!r}. Set strict_mode=True to raise.",
                        UserWarning,
                        stacklevel=2,
                    )
                    result.loc[missing_mask, col] = fallback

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


# ---------------------------------------------------------------------------
# KNN Gower helper (referenced by transformer.py)
# ---------------------------------------------------------------------------

def _impute_knn_gower(
    df: pd.DataFrame,
    n_neighbors: int = 5,
) -> pd.DataFrame:
    """Impute using Gower distance for mixed numeric/categorical data.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame (already normalised) to impute.
    n_neighbors : int, default 5
        Number of nearest neighbours.

    Returns
    -------
    pd.DataFrame
        Imputed copy of *df*.
    """
    from missingly._distance import gower_distance

    normalized = normalize_frame(df, "knn", deprecated=_LEGACY_CONDITIONAL)
    frame = normalized.frame
    _require_observed(frame)
    if frame.shape[1] == 0:
        return df.copy()
    categorical = [c for c in frame.columns if not is_numeric_kind(normalized.kinds[c])]
    dist_matrix = gower_distance(frame, cat_cols=categorical)

    result = frame.copy()
    for col in frame.columns:
        if frame[col].isna().any():
            result[col] = _gower_fill_column(
                frame[col], dist_matrix, n_neighbors, normalized.kinds[col]
            )
    return restore_dtypes(result, normalized, input_order=True)


def _gower_fill_column(
    series: pd.Series,
    dist_matrix: np.ndarray,
    n_neighbors: int,
    kind: ColumnKind,
) -> pd.Series:
    """Fill one incomplete column from its Gower-nearest observed donors.

    Parameters
    ----------
    series : pd.Series
        Modelled column (``float64`` for numeric kinds, original dtype
        otherwise) with at least one observed and one missing cell.
    dist_matrix : np.ndarray
        Pairwise Gower distances between all rows.
    n_neighbors : int
        Number of donors per missing cell.
    kind : ColumnKind
        Kind of the column.  Numeric columns receive the donor mean; boolean
        and categorical columns the donor mode.

    Returns
    -------
    pd.Series
        Filled column with the same dtype as *series*.

    Examples
    --------
    >>> column = pd.Series([1.0, np.nan, 3.0])
    >>> distances = np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]], dtype=float)
    >>> _gower_fill_column(column, distances, 2, ColumnKind.FLOAT).tolist()
    [1.0, 2.0, 3.0]
    """
    missing = series.isna().to_numpy()
    missing_idx = np.flatnonzero(missing)
    observed_idx = np.flatnonzero(~missing)
    k = min(n_neighbors, len(observed_idx))
    numeric = is_numeric_kind(kind)
    fills = []
    for i in missing_idx:
        nn_idx = observed_idx[np.argsort(dist_matrix[i, observed_idx])[:k]]
        donors = series.iloc[nn_idx]
        fills.append(donors.mean() if numeric else column_mode(donors, kind))
    filled = series.copy()
    filled.iloc[missing_idx] = fills
    return filled


# ---------------------------------------------------------------------------
# FittedImputer — fit on train, transform on test (simple strategies only)
# ---------------------------------------------------------------------------

def _learn_fill_value(strategy: str, observed: pd.Series) -> Tuple[Any, bool]:
    """Learn the scalar fill value of one training column.

    Parameters
    ----------
    strategy : {"mean", "median", "mode"}
        Fill strategy of the imputer.
    observed : pd.Series
        Non-missing training values of the column (never empty).

    Returns
    -------
    value : object
        The mean or median (a ``float``) for numeric columns under
        ``"mean"`` / ``"median"``, otherwise the mode.
    is_statistic : bool
        ``True`` when *value* is a real-valued statistic rather than an
        observed value.  Boolean, datetime, timedelta, categorical and string
        columns always use their mode, exactly as :func:`impute_mean` does.

    Examples
    --------
    >>> _learn_fill_value("mean", pd.Series([1, 2], dtype="Int64"))
    (1.5, True)
    >>> _learn_fill_value("mean", pd.Series([True, True, False]))
    (np.True_, False)
    """
    kind = classify_column(observed)
    if strategy != "mode" and is_numeric_kind(kind):
        values = to_float_array(observed)
        statistic = np.nanmedian(values) if strategy == "median" else np.nanmean(values)
        return float(statistic), True
    return column_mode(observed, kind), False


class FittedImputer:
    """Lightweight fit/transform imputer for simple strategies.

    Learns per-column fill values (mean, median, or mode) from a training
    DataFrame and applies them to any subsequent DataFrame.  This prevents
    data leakage when imputing test data inside a cross-validation loop. Input
    schemas use unique labels; transform accepts a reordering of those labels.

    .. note::
        Only ``{mean, median, mode}`` are supported — strategies whose
        fit-state is a scalar per column.  For model-based strategies
        (``knn``, ``mice``, ``rf``, ``gb``) use
        :class:`~missingly.transformer.MissinglyImputer` instead, which
        implements the full sklearn ``BaseEstimator`` / ``TransformerMixin``
        contract including ``get_params`` / ``set_params`` / ``clone``.

    Parameters
    ----------
    strategy : {"mean", "median", "mode"}
        Fill strategy to use.

    Raises
    ------
    InvalidStrategyError
        If *strategy* is not one of ``{"mean", "median", "mode"}``.

    Notes
    -----
    **Dtype handling.** The fill rule matches :func:`impute_mean` /
    :func:`impute_median`: numeric columns (including nullable ``Int64`` /
    ``Float64`` and ``float32``) use the learned mean or median, every other
    column (``bool``, ``boolean``, ``category``, ``string``, ``object``,
    datetime, timedelta) uses its learned mode.  A nullable integer column
    keeps its dtype when the fill is integral and becomes ``Float64``
    otherwise; complete columns are never rewritten.

    Examples
    --------
    >>> import pandas as pd, numpy as np
    >>> from missingly.impute import make_imputer
    >>> train = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan]})
    >>> test  = pd.DataFrame({"a": [np.nan, 5.0]})
    >>> imp = make_imputer("median").fit(train)
    >>> imp.transform(test)
         a
    0  2.0
    1  5.0
    """

    def __init__(self, strategy: str = "mean") -> None:
        if strategy not in _SIMPLE_FIT_STRATEGIES:
            raise InvalidStrategyError(
                param="strategy",
                got=strategy,
                allowed=sorted(_SIMPLE_FIT_STRATEGIES),
            )
        self.strategy = strategy
        self._fit_df: Optional[pd.DataFrame] = None
        self._is_fitted: bool = False

    def __repr__(self) -> str:
        """Return a human-readable string representation.

        Returns
        -------
        str
            Shows the strategy and whether the imputer has been fitted.

        Examples
        --------
        >>> imp = FittedImputer(strategy="mean")
        >>> repr(imp)
        "FittedImputer(strategy='mean', fitted=False)"
        >>> _ = imp.fit(pd.DataFrame({"a": [1.0, 2.0]}))
        >>> repr(imp)
        "FittedImputer(strategy='mean', fitted=True)"
        """
        fitted_status = self._is_fitted
        return f"FittedImputer(strategy={self.strategy!r}, fitted={fitted_status})"

    def fit(self, df: pd.DataFrame) -> "FittedImputer":
        """Learn fill values from *df*.

        Parameters
        ----------
        df : pd.DataFrame
            Training data.  Only non-missing values are used.

        Returns
        -------
        FittedImputer
            self (for method chaining).

        Raises
        ------
        TypeError
            If ``df`` is not a :class:`pandas.DataFrame`.
        ValueError
            If ``df`` is empty or has duplicate column labels.
        InsufficientDataError
            If a training column has no observed value from which to learn a fill.

        Examples
        --------
        >>> train = pd.DataFrame({"score": [1.0, np.nan, 3.0]})
        >>> imputer = FittedImputer("mean").fit(train)
        >>> imputer._is_fitted
        True
        """
        validate_dataframe(df, param="df")
        if not df.columns.is_unique:
            raise ValueError("fit df columns must be unique")
        df_norm = _normalize_missing(df)
        for col in df_norm.columns:
            n_observed = int(df_norm[col].notna().sum())
            if n_observed == 0:
                raise InsufficientDataError(
                    column=col,
                    n_observed=0,
                    n_required=1,
                )
        self._fit_df = df_norm.copy()
        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply learned fill values to *df*.

        Parameters
        ----------
        df : pd.DataFrame
            Data to impute.  Must have the same columns as the training
            DataFrame passed to ``fit``.

        Returns
        -------
        pd.DataFrame
            Imputed copy of *df*.

        Raises
        ------
        RuntimeError
            If ``transform`` is called before ``fit``.
        TypeError
            If ``df`` is not a :class:`pandas.DataFrame`.
        ValueError
            If ``df`` is empty, has duplicate labels, or its columns do not
            match the training schema.

        Examples
        --------
        >>> train = pd.DataFrame({"score": [1.0, 3.0]})
        >>> test = pd.DataFrame({"score": [np.nan, 5.0]})
        >>> FittedImputer("mean").fit(train).transform(test)["score"].tolist()
        [2.0, 5.0]
        """
        if not self._is_fitted or self._fit_df is None:
            raise RuntimeError(
                "FittedImputer must be fitted before calling transform. "
                "Call .fit(train_df) first."
            )
        validate_dataframe(df, param="df")
        if not df.columns.is_unique:
            raise ValueError("transform df columns must be unique")
        df = _normalize_missing(df)
        training_columns = tuple(self._fit_df.columns)
        input_columns = tuple(df.columns)
        missing_columns = [col for col in training_columns if col not in input_columns]
        unexpected_columns = [
            col for col in input_columns if col not in training_columns
        ]
        if missing_columns or unexpected_columns:
            raise ValueError(
                "transform df columns must match the training columns; "
                f"missing={missing_columns}, unexpected={unexpected_columns}"
            )
        result = df.copy()

        for col in df.columns:
            if not result[col].isna().any():
                continue
            fill_value, is_statistic = _learn_fill_value(
                self.strategy, self._fit_df[col].dropna()
            )
            result[col] = (
                fill_with_statistic(result[col], fill_value)
                if is_statistic
                else fill_missing(result[col], fill_value)
            )

        return result

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit on *df* then transform *df*.

        Parameters
        ----------
        df : pd.DataFrame
            Data to fit and impute.

        Returns
        -------
        pd.DataFrame
            Imputed copy of *df* using fill values learned from *df* itself.

        Examples
        --------
        >>> df = pd.DataFrame({"score": [1.0, np.nan, 3.0]})
        >>> FittedImputer("median").fit_transform(df)["score"].tolist()
        [1.0, 2.0, 3.0]
        """
        return self.fit(df).transform(df)


def make_imputer(strategy: str = "mean") -> FittedImputer:
    """Factory function that returns a :class:`FittedImputer`.

    Only simple strategies are supported: ``{mean, median, mode}``.
    For model-based strategies use
    :class:`~missingly.transformer.MissinglyImputer`.

    Parameters
    ----------
    strategy : {"mean", "median", "mode"}, default "mean"
        Fill strategy.

    Returns
    -------
    FittedImputer

    Raises
    ------
    InvalidStrategyError
        If *strategy* is not one of the supported values.

    Examples
    --------
    >>> imp = make_imputer("median")
    >>> type(imp).__name__
    'FittedImputer'
    """
    return FittedImputer(strategy=strategy)
