"""Deterministic provenance utilities for missing-data analyses.

The functions in this module create content-derived identifiers without
persisting the caller's raw records.  They deliberately include pandas dtype,
index, and categorical metadata because those properties can change the
meaning or result of an imputation workflow even when printed values look the
same.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import date, datetime, time
from decimal import Decimal
import hashlib
import json
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from missingly._version import __version__

__all__ = ["analysis_provenance", "dataframe_fingerprint"]

_SCHEMA_VERSION = 1


def _encode_numpy_scalar(value: Any) -> Any:
    """Normalise a numpy scalar to its Python form, then canonicalise it."""
    return _canonical_json(value.item())


def _encode_passthrough(value: Any) -> Any:
    """Return None, bool, int, or str values unchanged."""
    return value


def _encode_float(value: Any) -> Any:
    """Canonicalise floats, giving nan and the infinities stable markers."""
    if np.isnan(value):
        return {"__float__": "nan"}
    if np.isposinf(value):
        return {"__float__": "+inf"}
    if np.isneginf(value):
        return {"__float__": "-inf"}
    return value


def _encode_decimal(value: Any) -> Any:
    """Keep Decimal precision by hashing its exact string form."""
    return {"__decimal__": str(value)}


def _encode_timestamp(value: Any) -> Any:
    """Canonicalise a pandas Timestamp via its ISO-8601 form."""
    return {"__timestamp__": value.isoformat()}


def _encode_timedelta(value: Any) -> Any:
    """Canonicalise a pandas Timedelta via its ISO-8601 form."""
    return {"__timedelta__": value.isoformat()}


def _encode_datetime(value: Any) -> Any:
    """Canonicalise a datetime via its ISO-8601 form."""
    return {"__datetime__": value.isoformat()}


def _encode_date(value: Any) -> Any:
    """Canonicalise a date via its ISO-8601 form."""
    return {"__date__": value.isoformat()}


def _encode_time(value: Any) -> Any:
    """Canonicalise a time via its ISO-8601 form."""
    return {"__time__": value.isoformat()}


def _encode_bytes(value: Any) -> Any:
    """Canonicalise bytes via their hex form."""
    return {"__bytes_hex__": value.hex()}


def _encode_interval(value: Any) -> Any:
    """Canonicalise a pandas Interval, recursing into its bounds."""
    return {
        "__interval__": {
            "left": _canonical_json(value.left),
            "right": _canonical_json(value.right),
            "closed": value.closed,
        }
    }


def _encode_mapping(value: Any) -> Any:
    """Canonicalise a mapping; string keys sort into a plain dict."""
    if all(isinstance(key, str) for key in value):
        return {key: _canonical_json(value[key]) for key in sorted(value)}
    pairs = [
        [_canonical_json(key), _canonical_json(item)]
        for key, item in value.items()
    ]
    pairs.sort(key=_stable_json)
    return {"__mapping__": pairs}


def _encode_tuple(value: Any) -> Any:
    """Canonicalise a tuple, including subclasses such as namedtuples."""
    return {"__tuple__": [_canonical_json(item) for item in value]}


def _encode_list(value: Any) -> Any:
    """Canonicalise a list element by element."""
    return [_canonical_json(item) for item in value]


def _encode_set(value: Any) -> Any:
    """Canonicalise a set or frozenset order-independently."""
    items = [_canonical_json(item) for item in value]
    items.sort(key=_stable_json)
    return {"__set__": items}


# Ordered (predicate, encoder) pairs tried in priority order by
# _canonical_json. The order encodes the subclass hierarchy: numpy scalars
# first, then pd.Timestamp before datetime and datetime before date. Values
# that match no predicate fall through to the pd.isna catch-all below.
_CANONICAL_ENCODERS: tuple[
    tuple[Callable[[Any], bool], Callable[[Any], Any]], ...
] = (
    (lambda v: isinstance(v, np.generic), _encode_numpy_scalar),
    (lambda v: v is None or isinstance(v, (bool, int, str)), _encode_passthrough),
    (lambda v: isinstance(v, float), _encode_float),
    (lambda v: isinstance(v, Decimal), _encode_decimal),
    (lambda v: isinstance(v, pd.Timestamp), _encode_timestamp),
    (lambda v: isinstance(v, pd.Timedelta), _encode_timedelta),
    (lambda v: isinstance(v, datetime), _encode_datetime),
    (lambda v: isinstance(v, date), _encode_date),
    (lambda v: isinstance(v, time), _encode_time),
    (lambda v: isinstance(v, bytes), _encode_bytes),
    (lambda v: isinstance(v, pd.Interval), _encode_interval),
    (lambda v: isinstance(v, Mapping), _encode_mapping),
    (lambda v: isinstance(v, tuple), _encode_tuple),
    (lambda v: isinstance(v, list), _encode_list),
    (lambda v: isinstance(v, (set, frozenset)), _encode_set),
)


def _canonical_json(value: Any) -> Any:
    """Convert a supported value to an unambiguous JSON-compatible form."""
    if value is pd.NA or value is pd.NaT:
        return {"__missing__": True}
    for matches, encode in _CANONICAL_ENCODERS:
        if matches(value):
            return encode(value)

    # Catch-all for NA-ish values (e.g. 0-d object arrays) that matched no
    # encoder above: pd.isna collapses them to the missing marker.
    try:
        is_missing = pd.isna(value)
    except (TypeError, ValueError):
        is_missing = False
    if isinstance(is_missing, (bool, np.bool_)) and bool(is_missing):
        return {"__missing__": True}

    raise TypeError(
        "Unsupported provenance value of type "
        f"{type(value).__module__}.{type(value).__qualname__}. "
        "Convert it to a stable scalar or container before hashing."
    )


def _stable_json(value: Any) -> str:
    """Serialize a canonical value using stable JSON settings."""
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _dtype_metadata(series: pd.Series) -> Dict[str, Any]:
    """Return deterministic metadata for a pandas Series dtype."""
    dtype = series.dtype
    metadata: Dict[str, Any] = {"dtype": str(dtype)}
    if isinstance(dtype, pd.CategoricalDtype):
        metadata["categories"] = [
            _canonical_json(item) for item in dtype.categories.tolist()
        ]
        metadata["ordered"] = bool(dtype.ordered)
    return metadata


def _validate_inputs(
    df: pd.DataFrame,
    operation: Optional[str],
    parameters: Optional[Mapping[str, Any]],
) -> None:
    """Validate the public provenance contract before serialization."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if operation is not None and not isinstance(operation, str):
        raise TypeError("operation must be a string or None")
    if parameters is not None and not isinstance(parameters, Mapping):
        raise TypeError("parameters must be a mapping or None")


def dataframe_fingerprint(
    df: pd.DataFrame,
    *,
    operation: Optional[str] = None,
    parameters: Optional[Mapping[str, Any]] = None,
) -> str:
    """Return a deterministic SHA-256 identity for a DataFrame and context.

    The fingerprint covers column order and labels, dtype metadata, index
    structure and values, cell values, ``DataFrame.attrs``, and—when
    supplied—the analytical operation and its parameters.  The function does
    not modify ``df`` and does not write raw data anywhere.

    Parameters
    ----------
    df : pandas.DataFrame
        Input data whose exact analytical identity should be recorded.
    operation : str, optional
        Stable operation name, for example ``"impute_mice"``.  Include it
        when the identifier should distinguish different workflows on the
        same input.
    parameters : mapping of str to Any, optional
        Operation settings such as seeds, method names, and iteration counts.
        Values must consist of deterministic scalar or container types.

    Returns
    -------
    str
        A lowercase, 64-character hexadecimal SHA-256 digest.

    Raises
    ------
    TypeError
        If ``df`` is not a DataFrame, the context types are invalid, or a
        value cannot be represented deterministically.

    Examples
    --------
    >>> import pandas as pd
    >>> from missingly.provenance import dataframe_fingerprint
    >>> frame = pd.DataFrame({"age": [20.0, None, 40.0]})
    >>> digest = dataframe_fingerprint(
    ...     frame,
    ...     operation="impute_simple",
    ...     parameters={"strategy": "mean"},
    ... )
    >>> len(digest)
    64
    >>> digest == dataframe_fingerprint(
    ...     frame,
    ...     operation="impute_simple",
    ...     parameters={"strategy": "mean"},
    ... )
    True
    """
    _validate_inputs(df, operation, parameters)

    payload = {
        "schema_version": _SCHEMA_VERSION,
        "columns": [_canonical_json(label) for label in df.columns.tolist()],
        "column_names": [_canonical_json(name) for name in df.columns.names],
        "dtypes": [
            _dtype_metadata(df.iloc[:, position])
            for position in range(df.shape[1])
        ],
        "index": {
            "class": type(df.index).__name__,
            "names": [_canonical_json(name) for name in df.index.names],
            "values": [_canonical_json(value) for value in df.index.tolist()],
        },
        "data": [
            [_canonical_json(value) for value in row]
            for row in df.itertuples(index=False, name=None)
        ],
        "attrs": _canonical_json(df.attrs),
        "operation": operation,
        "parameters": _canonical_json(parameters or {}),
    }
    serialized = _stable_json(payload).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def analysis_provenance(
    df: pd.DataFrame,
    operation: str,
    parameters: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a replay-oriented provenance manifest for an analysis.

    Parameters
    ----------
    df : pandas.DataFrame
        Exact input data supplied to the analytical operation.
    operation : str
        Stable public operation name, such as ``"impute_mice"``.
    parameters : mapping of str to Any, optional
        Deterministic operation settings, including any random seed.

    Returns
    -------
    dict
        JSON-compatible manifest containing schema and package versions, the
        normalized settings, an input-only digest, and a configured-analysis
        digest.

    Raises
    ------
    TypeError
        If the input or context violates the deterministic serialization
        contract.
    ValueError
        If ``operation`` is empty or contains only whitespace.

    Examples
    --------
    >>> import pandas as pd
    >>> from missingly.provenance import analysis_provenance
    >>> frame = pd.DataFrame({"age": [20.0, None, 40.0]})
    >>> manifest = analysis_provenance(
    ...     frame,
    ...     "impute_mice",
    ...     {"m": 5, "random_state": 42},
    ... )
    >>> manifest["package"]
    'missingly'
    >>> len(manifest["analysis_sha256"])
    64
    """
    _validate_inputs(df, operation, parameters)
    if not operation.strip():
        raise ValueError("operation must not be empty")

    normalized_parameters = _canonical_json(parameters or {})
    return {
        "schema_version": _SCHEMA_VERSION,
        "package": "missingly",
        "package_version": __version__,
        "operation": operation,
        "parameters": normalized_parameters,
        "input_sha256": dataframe_fingerprint(df),
        "analysis_sha256": dataframe_fingerprint(
            df,
            operation=operation,
            parameters=parameters,
        ),
    }
