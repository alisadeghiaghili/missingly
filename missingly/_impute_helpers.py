"""Private helpers shared by the missing-data imputation engines.

These functions are used both by :mod:`missingly.impute` and by
:mod:`missingly.mice`.  They live in their own module so the MICE engine can be
imported without creating an import cycle between the two imputation modules.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

from missingly._dtypes import _restore_categorical_dtype
from missingly.config import config as _config
from missingly.exceptions import ConfigurationError


def _resolve_strict_mode(strict_mode: Optional[bool]) -> bool:
    """Resolve and validate a strict-mode override or package default.

    Parameters
    ----------
    strict_mode : bool or None
        Per-call strict-mode override. ``None`` selects
        :attr:`missingly.config.strict_mode`.

    Returns
    -------
    bool
        The validated strict-mode value used for the current imputation call.

    Raises
    ------
    ConfigurationError
        If the override or selected package default is not exactly ``True``
        or ``False``. Integers such as ``1`` are rejected.

    Examples
    --------
    >>> _resolve_strict_mode(False)
    False
    """
    if strict_mode is None:
        value = _config.strict_mode
        parameter = "missingly.config.strict_mode"
    else:
        value = strict_mode
        parameter = "strict_mode"

    if type(value) is not bool:
        raise ConfigurationError(
            param=parameter,
            got=value,
            reason="must be exactly True or False",
        )
    return value


def _warn_if_large(df: pd.DataFrame, method_name: str) -> None:
    """Emit a UserWarning when *df* exceeds the large-DataFrame threshold."""
    if len(df) > _config.large_df_threshold:
        warnings.warn(
            f"{method_name}: DataFrame has {len(df):,} rows which may result in "
            f"very long runtimes or high memory usage. "
            f"Consider sampling your data or using impute_mean / impute_median "
            f"for large datasets.",
            UserWarning,
            stacklevel=3,
        )


def _split_encode(
    df: pd.DataFrame,
):
    """Ordinal-encode categorical columns; return parts needed to reconstruct.

    Parameters
    ----------
    df : pd.DataFrame
        Data whose categorical columns are ordinal-encoded. Nullable extension
        missing values are normalized to ``np.nan`` for sklearn compatibility.

    Returns
    -------
    tuple
        ``(df_work, cat_cols, num_cols, encoder, cat_dtypes)``

    Examples
    --------
    >>> frame = pd.DataFrame({"number": [1.0, 2.0], "label": ["a", None]})
    >>> encoded, cat_cols, _, _, _ = _split_encode(frame)
    >>> cat_cols
    ['label']
    >>> encoded.shape
    (2, 2)
    """
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_dtypes = {c: df[c].dtype for c in cat_cols}

    if not cat_cols:
        return df, cat_cols, num_cols, None, cat_dtypes

    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=np.nan,
        encoded_missing_value=np.nan,
    )
    categorical_values = df.loc[:, cat_cols].astype(object)
    categorical_values = categorical_values.where(categorical_values.notna(), np.nan)
    cat_encoded = encoder.fit_transform(categorical_values)
    df_work = df[num_cols].copy()
    for i, col in enumerate(cat_cols):
        df_work[col] = cat_encoded[:, i]
    return df_work, cat_cols, num_cols, encoder, cat_dtypes


def _decode(
    df_imputed: pd.DataFrame,
    cat_cols: list,
    encoder,
    cat_dtypes: dict,
) -> pd.DataFrame:
    """Inverse-transform ordinal-encoded columns back to their original dtype.

    Parameters
    ----------
    df_imputed : pd.DataFrame
        Numeric imputation result containing encoded categorical columns.
    cat_cols : list of str
        Categorical column names in the order used to fit ``encoder``.
    encoder : sklearn.preprocessing.OrdinalEncoder or None
        Fitted encoder returned by :func:`_split_encode`.
    cat_dtypes : dict of str to dtype
        Original dtypes keyed by categorical column name.

    Returns
    -------
    pd.DataFrame
        Decoded frame with categorical extension dtypes restored where possible.

    Examples
    --------
    >>> source = pd.DataFrame({"label": ["a", None]})
    >>> encoded, columns, _, encoder, dtypes = _split_encode(source)
    >>> _decode(encoded.fillna(0.0), columns, encoder, dtypes)["label"].tolist()
    ['a', 'a']
    """
    if not cat_cols or encoder is None:
        return df_imputed

    cat_array = df_imputed[cat_cols].values.astype(float)
    result = df_imputed.copy()

    for i, col in enumerate(cat_cols):
        n_cats = len(encoder.categories_[i])
        col_vals = cat_array[:, i].copy()

        nan_mask = np.isnan(col_vals)
        if nan_mask.any():
            valid = col_vals[~nan_mask]
            if len(valid) > 0:
                fallback = float(
                    np.bincount(
                        np.round(np.clip(valid, 0, n_cats - 1)).astype(int)
                    ).argmax()
                )
            else:
                fallback = 0.0
            col_vals[nan_mask] = fallback

        col_vals = np.clip(np.round(col_vals), 0, n_cats - 1).astype(int)
        decoded_col = encoder.categories_[i][col_vals]

        result[col] = _restore_categorical_dtype(
            pd.Series(decoded_col, index=result.index),
            cat_dtypes[col],
        )

    return result
