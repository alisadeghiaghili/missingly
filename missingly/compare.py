"""Imputation comparison utilities.

This module provides two complementary benchmarking functions:

:func:`compare_imputations`
    **Quick exploration tool.**  Requires a *complete* DataFrame, masks a
    fraction of values, imputes, and measures reconstruction RMSE /
    accuracy.  Fast and deterministic, but answers the wrong question for
    production use: it measures how well an imputer *reconstructs masked
    values* rather than how well the downstream model *generalises*.

:func:`cv_compare_imputations`
    **Production-quality benchmark.**  Accepts a DataFrame with *real*
    missing values and a supervised target vector.  For each CV fold it
    fits the imputer on the training split (no leakage), transforms both
    splits, and scores the downstream estimator.  Returns per-imputer
    mean and std of the cross-validated score so you can select the
    imputer that yields the best model — not the best RMSE on masked
    cells.

Compatibility
-------------
Requires Python 3.9+ and pandas 2.1+.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.base import clone, is_classifier
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold

from . import impute as _impute_module
from .exceptions import MissinglyError
from .transformer import MissinglyImputer


def _method_name(method) -> str:
    """Return a display name for an imputation callable.

    Falls back to ``repr`` for lambdas and ``functools.partial`` objects
    that don't carry a plain ``__name__``.
    """
    name = getattr(method, "__name__", None)
    if name and name != "<lambda>":
        return name
    # functools.partial exposes .func
    inner = getattr(method, "func", None)
    if inner is not None:
        return getattr(inner, "__name__", repr(inner))
    return repr(method)


def _mask_columns(
    df_clean: pd.DataFrame,
    cols: list,
    mask_frac: float,
    random_state: int,
) -> tuple[pd.DataFrame, dict]:
    """Copy *df_clean* with *mask_frac* of rows masked in every listed column.

    Returns the masked copy together with the per-column row positions.
    Positions are sampled, not index labels: with a duplicated index a
    label-based ``.loc`` mask would blank every row sharing a sampled
    label, over-masking and misaligning the truth vector (W-09).
    """
    rng = np.random.default_rng(seed=random_state)
    masks: dict = {}
    df_missing = df_clean.copy()
    for col in cols:
        n_mask = max(1, int(len(df_clean) * mask_frac))
        masks[col] = rng.choice(len(df_clean), size=n_mask, replace=False)
        df_missing.iloc[masks[col], df_missing.columns.get_loc(col)] = np.nan
    return df_missing, masks


def _score_method(
    df_clean: pd.DataFrame,
    df_imputed: pd.DataFrame,
    numeric_cols: list,
    cat_cols: list,
    masks: dict,
) -> dict:
    """Measure reconstruction RMSE (numeric) and accuracy (categorical)."""
    row: dict = {}

    if numeric_cols:
        rmse_vals = []
        for col in numeric_cols:
            pos = masks[col]
            true_vals = df_clean[col].iloc[pos].values.astype(float)
            pred_vals = df_imputed[col].iloc[pos].values.astype(float)
            rmse_vals.append(
                np.sqrt(mean_squared_error(true_vals, pred_vals))
            )
        row["RMSE"] = float(np.mean(rmse_vals))

    if cat_cols:
        acc_vals = []
        for col in cat_cols:
            pos = masks[col]
            true_vals = df_clean[col].iloc[pos].values
            pred_vals = df_imputed[col].iloc[pos].values
            acc_vals.append(accuracy_score(true_vals, pred_vals))
        row["Accuracy"] = float(np.mean(acc_vals))

    return row


def _finalise_scored(
    result_df: pd.DataFrame,
    numeric_cols: list,
    cat_cols: list,
) -> pd.DataFrame:
    """Sort the comparison table by its final metric.

    Mixed numeric/categorical tables get the normalised composite
    ``Score`` (lower is better); single-type tables sort by ``RMSE`` or
    ``Accuracy``.  Failed rows keep NaN and sort last.
    """
    if numeric_cols and cat_cols:
        rmse_col = result_df["RMSE"]
        acc_col = result_df["Accuracy"]
        valid = rmse_col.notna() & acc_col.notna()
        rmse_valid = rmse_col[valid]

        # Always initialise norm_rmse with a safe default (NaN for failed
        # rows, 0.0 when normalisation is impossible) so the variable is
        # guaranteed to exist regardless of which branch executes.
        norm_rmse = pd.Series(np.nan, index=result_df.index, dtype=float)

        if len(rmse_valid) == 0:
            # All methods failed — keep Score as NaN so they sort last.
            result_df["Score"] = np.nan
            return result_df.sort_values(by="Score", na_position="last")

        if rmse_valid.max() > rmse_valid.min():
            # Standard min-max normalisation, applied only to the full column
            # so failed rows (NaN) stay NaN rather than getting a bogus 0.5.
            norm_rmse = (rmse_col - rmse_valid.min()) / (
                rmse_valid.max() - rmse_valid.min()
            )
        else:
            # All successful methods produced identical RMSE — treat as 0.
            norm_rmse.loc[valid] = 0.0

        # For successful rows: composite score in [0, 1] (lower is better).
        # Failed rows keep NaN and are pushed to the bottom by na_position.
        result_df["Score"] = (norm_rmse + (1.0 - acc_col)) / 2.0
        return result_df.sort_values(by="Score", na_position="last")
    elif numeric_cols:
        return result_df.sort_values(by="RMSE", na_position="last")
    else:
        return result_df.sort_values(
            by="Accuracy", ascending=False, na_position="last"
        )


def compare_imputations(
    df: pd.DataFrame,
    methods: Optional[List] = None,
    mask_frac: float = 0.20,
    random_state: int = 42,
    missing_values: Optional[List] = None,
) -> pd.DataFrame:
    """Compare imputation methods by masking a complete DataFrame and measuring reconstruction.

    Artificially masks a fraction of values in each column, applies each
    imputation method, and evaluates reconstruction accuracy.

    .. note::
        This function answers *\u201cwhich imputer best reconstructs masked
        values?\u201d*, **not** *\u201cwhich imputer gives the best downstream
        model?\u201d*.  For the latter use :func:`cv_compare_imputations`.

    Scoring:

    * **Numeric columns** \u2192 RMSE (lower is better).
    * **Categorical columns** \u2192 accuracy (higher is better).
    * **Mixed** \u2192 normalised composite ``Score`` (lower is better).

    Parameters
    ----------
    df : pd.DataFrame
        A **complete** DataFrame (no missing values after sentinel
        replacement) with at least one column.  Mixed numeric/categorical
        dtypes are supported.
    methods : list of callables, optional
        Imputation functions to compare.  Each must accept a DataFrame
        and return a fully-imputed DataFrame.  Defaults to all seven
        built-in methods: mean, median, mode, knn, mice, rf, gb.
    mask_frac : float, optional
        Fraction of values to mask per column (default 0.20).  Must be
        in (0, 1).
    random_state : int, optional
        Random seed for reproducible masking.  Default 42.
    missing_values : list, optional
        Sentinel values (e.g. ``[-99, "N/A"]``) to treat as missing
        *before* checking completeness.  They are replaced with
        ``np.nan`` in a copy of *df*.

    Returns
    -------
    pd.DataFrame
        DataFrame indexed by method name, sorted ascending by ``Score``
        (or ``RMSE`` / ``Accuracy`` when only one column type exists).
        Methods that raise an exception during imputation are assigned
        ``NaN`` scores and flagged with an ``Error`` column.

    Raises
    ------
    ValueError
        If *df* still has missing values after sentinel replacement.
    ValueError
        If *mask_frac* is not in (0, 1).

    Examples
    --------
    >>> import pandas as pd, numpy as np
    >>> df = pd.DataFrame({'age': [25, 30, 35, 40], 'city': ['A','B','A','B']})
    >>> compare_imputations(df)
    """
    if not (0.0 < mask_frac < 1.0):
        raise ValueError(f"mask_frac must be in (0, 1); got {mask_frac!r}")

    # Replace sentinels first, then validate completeness
    df_clean = df.copy()
    if missing_values is not None:
        df_clean = df_clean.replace(missing_values, np.nan)

    if df_clean.isnull().any().any():
        raise ValueError(
            "compare_imputations requires a complete DataFrame (no missing values). "
            "Call df.dropna() or pass the sentinel list via missing_values=, "
            "or use cv_compare_imputations() for data with real missing values."
        )

    if methods is None:
        methods = [
            _impute_module.impute_mean,
            _impute_module.impute_median,
            _impute_module.impute_mode,
            _impute_module.impute_knn,
            _impute_module.impute_mice,
            _impute_module.impute_rf,
            _impute_module.impute_gb,
        ]

    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df_clean.select_dtypes(exclude=[np.number]).columns.tolist()

    if not numeric_cols and not cat_cols:
        raise ValueError("DataFrame has no columns to evaluate.")

    df_missing, masks = _mask_columns(
        df_clean, numeric_cols + cat_cols, mask_frac, random_state
    )

    results: dict = {}
    errors: dict = {}

    for method in methods:
        name = _method_name(method)
        try:
            df_imputed = method(df_missing)
        except (ValueError, TypeError, RuntimeError, MemoryError,
                np.linalg.LinAlgError, MissinglyError) as exc:
            errors[name] = str(exc)
            row: dict = {}
            if numeric_cols:
                row["RMSE"] = float("nan")
            if cat_cols:
                row["Accuracy"] = float("nan")
            results[name] = row
            continue

        results[name] = _score_method(
            df_clean, df_imputed, numeric_cols, cat_cols, masks
        )

    result_df = pd.DataFrame.from_dict(results, orient="index")

    if errors:
        result_df["Error"] = pd.Series(errors)

    return _finalise_scored(result_df, numeric_cols, cat_cols)


def cv_compare_imputations(
    X: pd.DataFrame,
    y,
    estimator,
    strategies: Optional[List[str]] = None,
    n_splits: int = 5,
    scoring=None,
    random_state: int = 42,
    imputer_kwargs: Optional[dict] = None,
) -> pd.DataFrame:
    """Compare imputation strategies via cross-validated downstream model score.

    This is the **correct** way to choose an imputer for production.  For
    each fold of a K-Fold CV:

    1. Fit the imputer on *X_train* only (no leakage).
    2. Transform *X_train* and *X_test* using those fitted parameters.
    3. Fit the downstream *estimator* on imputed *X_train*.
    4. Score on imputed *X_test*.

    The final result is the mean and standard deviation of the CV scores
    across all folds, giving a direct comparison of how each imputation
    strategy affects model generalisation.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix, may contain real missing values.  The imputer is
        fit on each training fold and applied to the test fold.
    y : array-like
        Target vector.  Must have the same length as *X*.
    estimator : sklearn estimator
        Any fitted sklearn estimator with a ``predict`` (and optionally
        ``predict_proba``) method.  A fresh clone is used for each fold.
    strategies : list of str, optional
        List of imputation strategy names to compare.  Each must be one
        of the strategies supported by :class:`~missingly.transformer.MissinglyImputer`:
        ``"mean"``, ``"median"``, ``"mode"``, ``"knn"``, ``"mice"``,
        ``"rf"``, ``"gb"``, ``"pmm"``, ``"logreg"``, ``"polyreg"``, ``"polr"``.
        Defaults to ``["mean", "median", "mode", "knn", "mice"]``.
    n_splits : int, optional
        Number of CV folds.  Default 5.
    scoring : callable, optional
        A function ``scoring(estimator, X, y) -> float``.  Defaults to
        ``estimator.score`` (accuracy for classifiers, R\u00b2 for regressors).
    random_state : int, optional
        Random seed for KFold shuffling.  Default 42.
    imputer_kwargs : dict, optional
        Dict mapping strategy name to keyword arguments forwarded to
        :class:`~missingly.transformer.MissinglyImputer`.  E.g.
        ``{"knn": {"n_neighbors": 3}}``.

    Returns
    -------
    pd.DataFrame
        Indexed by strategy name, with columns:

        * ``mean_score`` \u2014 mean CV score across folds.
        * ``std_score``  \u2014 standard deviation of CV scores.

        Sorted descending by ``mean_score``.

    Raises
    ------
    ValueError
        If *strategies* contains an unrecognised strategy name.
    ValueError
        If *X* and *y* have different lengths.

    Examples
    --------
    >>> import pandas as pd, numpy as np
    >>> from sklearn.linear_model import LogisticRegression
    >>> from missingly.compare import cv_compare_imputations
    >>>
    >>> rng = np.random.default_rng(0)
    >>> X = pd.DataFrame({'a': rng.normal(size=100), 'b': rng.normal(size=100)})
    >>> X.loc[rng.choice(100, 20, replace=False), 'a'] = np.nan
    >>> y = rng.integers(0, 2, size=100)
    >>>
    >>> results = cv_compare_imputations(
    ...     X, y,
    ...     estimator=LogisticRegression(),
    ...     strategies=['mean', 'knn', 'pmm'],
    ...     n_splits=3,
    ... )
    >>> print(results)
    """
    _VALID = frozenset(
        {"mean", "median", "mode", "knn", "mice", "rf", "gb",
         "pmm", "logreg", "polyreg", "polr"}
    )

    if strategies is None:
        strategies = ["mean", "median", "mode", "knn", "mice"]

    unknown = set(strategies) - _VALID
    if unknown:
        raise ValueError(
            f"Unknown strategies: {sorted(unknown)}. "
            f"Valid options: {sorted(_VALID)}."
        )

    y = np.asarray(y)
    if len(X) != len(y):
        raise ValueError(
            f"X and y must have the same length; got {len(X)} and {len(y)}."
        )

    imputer_kwargs = imputer_kwargs or {}

    try:
        _is_clf = is_classifier(estimator)
    except AttributeError:
        _is_clf = False

    if _is_clf:
        kf = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
        split_iter = kf.split(X, y)
    else:
        kf = KFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
        split_iter = kf.split(X)

    folds = list(split_iter)
    X_arr = X.reset_index(drop=True)
    y_arr = y

    results: dict = {}
    for strategy in strategies:
        kwargs = imputer_kwargs.get(strategy, {})
        fold_scores: list = []

        for train_idx, test_idx in folds:
            X_tr = X_arr.iloc[train_idx].copy()
            X_te = X_arr.iloc[test_idx].copy()
            y_tr = y_arr[train_idx]
            y_te = y_arr[test_idx]

            imp = MissinglyImputer(strategy=strategy, **kwargs)
            imp.fit(X_tr)
            X_tr_imp = imp.transform(X_tr)
            X_te_imp = imp.transform(X_te)

            est = clone(estimator)
            est.fit(X_tr_imp, y_tr)

            if scoring is not None:
                fold_scores.append(float(scoring(est, X_te_imp, y_te)))
            else:
                fold_scores.append(float(est.score(X_te_imp, y_te)))

        results[strategy] = {
            "mean_score": float(np.mean(fold_scores)),
            "std_score": float(np.std(fold_scores)),
        }

    result_df = pd.DataFrame.from_dict(results, orient="index")
    return result_df.sort_values(by="mean_score", ascending=False)
