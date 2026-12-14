"""Long/wide import-export and provenance replay for multiple-imputation objects.

A multiple-imputation (MI) object in this package is an ordered list of
*m* completed ``pandas.DataFrame`` objects (the contract produced by
:func:`missingly.impute.impute_mice` with ``n_imputations=m`` and returned by a
future FCS engine).  This module converts that list to and from two portable
representations and provides provenance replay so a downstream consumer can
verify it received the intended MI object.

Representations
---------------
* **Long format** - the *m* completed frames stacked vertically with an
  ``.imputation`` identifier column (one row per observation per imputation).
* **Wide format** - the *m* completed frames placed side by side with each
  original column suffixed by its imputation (for example ``x.imp0``,
  ``x.imp1``), one row per original observation.

Both directions are provided (:func:`to_long_format` / :func:`from_long_format`
and :func:`to_wide_format` / :func:`from_wide_format`) together with a
round-trip consistency check (:func:`validate_mi_roundtrip`) that verifies
value, dtype and index preservation.

Provenance replay
-----------------
:func:`mi_provenance` records a manifest containing per-frame SHA-256 digests
and an overall ``mi_object_sha256`` digest (built on
:func:`missingly.provenance.dataframe_fingerprint`).  :func:`verify_mi_provenance`
recomputes the digest from a received MI object and raises if it does not match
the manifest, so a consumer can confirm the object is the intended one.

No parity or superiority claim is made against any reference tool.

References
----------
* van Buuren, S. (2018). *Flexible Imputation of Missing Data* (2nd ed.).
  CRC/Chapman & Hall.  (Discussion of long-format multiple-imputation data,
  as used by R's ``mice`` package.)
* Rubin, D. B. (1987). *Multiple Imputation for Nonresponse in Surveys*. Wiley.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from ._version import __version__
from .provenance import dataframe_fingerprint

__all__ = [
    "from_long_format",
    "from_wide_format",
    "mi_object_fingerprint",
    "mi_provenance",
    "to_long_format",
    "to_wide_format",
    "validate_mi_roundtrip",
    "verify_mi_provenance",
]


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

#: Default name of the imputation-identifier column in long format.
DEFAULT_ID_COLUMN = ".imputation"

#: Default per-imputation column suffix template for wide format.
DEFAULT_SUFFIX_TEMPLATE = ".imp{index}"


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _as_frame_list(dfs: Any, name: str) -> list[pd.DataFrame]:
    """Return *dfs* as a non-empty ``list`` of DataFrames with shared columns.

    Parameters
    ----------
    dfs : sequence of pandas.DataFrame
        The MI object (ordered list of completed frames).
    name : str
        Argument name used in error messages.

    Returns
    -------
    list of pandas.DataFrame
        The frames as a list.

    Raises
    ------
    TypeError
        If any element is not a DataFrame.
    ValueError
        If the list is empty or the frames do not share identical columns.
    """
    if not isinstance(dfs, Sequence) or isinstance(dfs, (str, bytes)):
        msg = f"{name} must be a sequence of pandas DataFrames."
        raise TypeError(msg)
    frames = list(dfs)
    if not frames:
        msg = f"{name} must contain at least one completed DataFrame."
        raise ValueError(msg)
    for i, frame in enumerate(frames):
        if not isinstance(frame, pd.DataFrame):
            msg = f"{name}[{i}] must be a pandas DataFrame."
            raise TypeError(msg)
    reference_columns = list(frames[0].columns)
    for i, frame in enumerate(frames[1:], start=1):
        if list(frame.columns) != reference_columns:
            msg = (
                f"{name}[{i}] columns do not match {name}[0]; all imputations "
                f"must share the same columns."
            )
            raise ValueError(msg)
    return frames


# ---------------------------------------------------------------------------
# Long format
# ---------------------------------------------------------------------------


def to_long_format(
    dfs: Sequence[pd.DataFrame],
    *,
    id_column: str = DEFAULT_ID_COLUMN,
    id_values: Sequence[Any] | None = None,
) -> pd.DataFrame:
    """Stack a list of completed frames into a single long-format frame.

    Each frame contributes its rows unchanged; an identifier column recording
    the imputation index is prepended.  The result has ``m * n`` rows (m
    imputations of n observations) and one row per observation per imputation.

    Parameters
    ----------
    dfs : sequence of pandas.DataFrame
        The *m* completed DataFrames, all sharing identical columns.
    id_column : str, default ".imputation"
        Name of the imputation-identifier column to prepend.
    id_values : sequence, optional
        Identifier value for each imputation.  Defaults to ``range(m)``
        (``0, 1, ..., m-1``).  Must have one value per frame.

    Returns
    -------
    pandas.DataFrame
        The stacked long-format frame.

    Raises
    ------
    TypeError
        If *dfs* is not a sequence of DataFrames or *id_column* is not a str.
    ValueError
        If *dfs* is empty, columns differ across frames, *id_column* collides
        with an existing column, or *id_values* has the wrong length.

    Examples
    --------
    >>> import pandas as pd
    >>> from missingly._mi_io import to_long_format
    >>> f1 = pd.DataFrame({"x": [1.0, 2.0]})
    >>> f2 = pd.DataFrame({"x": [3.0, 4.0]})
    >>> long = to_long_format([f1, f2])
    >>> long["x"].tolist()
    [1.0, 2.0, 3.0, 4.0]
    >>> long[".imputation"].tolist()
    [0, 0, 1, 1]
    """
    frames = _as_frame_list(dfs, "dfs")
    if not isinstance(id_column, str):
        msg = "id_column must be a string."
        raise TypeError(msg)
    for i, frame in enumerate(frames):
        if id_column in frame.columns:
            msg = f"id_column {id_column!r} collides with a column of dfs[{i}]."
            raise ValueError(msg)
    if id_values is None:
        identifiers: Sequence[Any] = list(range(len(frames)))
    else:
        identifiers = list(id_values)
        if len(identifiers) != len(frames):
            msg = (
                f"id_values must have one value per imputation "
                f"({len(frames)}); got {len(identifiers)}."
            )
            raise ValueError(msg)
    pieces = []
    for identifier, frame in zip(identifiers, frames):
        piece = frame.copy()
        piece.insert(0, id_column, identifier)
        pieces.append(piece)
    return pd.concat(pieces, axis=0, ignore_index=False)


def from_long_format(
    long_df: pd.DataFrame,
    *,
    id_column: str = DEFAULT_ID_COLUMN,
) -> list[pd.DataFrame]:
    """Split a long-format frame back into a list of completed frames.

    Rows are grouped by ``id_column`` (in ascending identifier order) and the
    identifier column is dropped, recovering one DataFrame per imputation with
    its original index and dtypes.

    Parameters
    ----------
    long_df : pandas.DataFrame
        The long-format frame produced by :func:`to_long_format`.
    id_column : str, default ".imputation"
        Name of the imputation-identifier column.

    Returns
    -------
    list of pandas.DataFrame
        One completed DataFrame per imputation, ordered by identifier.

    Raises
    ------
    TypeError
        If *long_df* is not a DataFrame or *id_column* is not a str.
    ValueError
        If *id_column* is absent from *long_df*.

    Examples
    --------
    >>> import pandas as pd
    >>> from missingly._mi_io import from_long_format, to_long_format
    >>> f1 = pd.DataFrame({"x": [1.0, 2.0]})
    >>> f2 = pd.DataFrame({"x": [3.0, 4.0]})
    >>> imported = from_long_format(to_long_format([f1, f2]))
    >>> [frame["x"].tolist() for frame in imported]
    [[1.0, 2.0], [3.0, 4.0]]
    """
    if not isinstance(long_df, pd.DataFrame):
        msg = "long_df must be a pandas DataFrame."
        raise TypeError(msg)
    if not isinstance(id_column, str):
        msg = "id_column must be a string."
        raise TypeError(msg)
    if id_column not in long_df.columns:
        msg = f"id_column {id_column!r} is not present in long_df."
        raise ValueError(msg)
    grouped = long_df.groupby(id_column, sort=True)
    frames = []
    for _, group in grouped:
        frames.append(group.drop(columns=[id_column]))
    return frames


# ---------------------------------------------------------------------------
# Wide format
# ---------------------------------------------------------------------------


def to_wide_format(
    dfs: Sequence[pd.DataFrame],
    *,
    suffix_template: str = DEFAULT_SUFFIX_TEMPLATE,
) -> pd.DataFrame:
    """Place a list of completed frames side by side in wide format.

    Every frame must share the same index (one row per original observation).
    Each original column is suffixed with its imputation index using
    ``suffix_template.format(index=i)`` (for example ``.imp0``, ``.imp1``), and
    the frames are concatenated column-wise.

    Parameters
    ----------
    dfs : sequence of pandas.DataFrame
        The *m* completed DataFrames sharing identical columns and index.
    suffix_template : str, default ".imp{index}"
        ``str.format`` template producing each imputation's column suffix.

    Returns
    -------
    pandas.DataFrame
        The wide-format frame with ``m * p`` columns (p original columns).

    Raises
    ------
    TypeError
        If *dfs* is not a sequence of DataFrames or *suffix_template* is not a
        str.
    ValueError
        If *dfs* is empty, columns/index differ across frames, or a generated
        column name collides.

    Examples
    --------
    >>> import pandas as pd
    >>> from missingly._mi_io import to_wide_format
    >>> f1 = pd.DataFrame({"x": [1.0, 2.0]})
    >>> f2 = pd.DataFrame({"x": [3.0, 4.0]})
    >>> wide = to_wide_format([f1, f2])
    >>> wide.columns.tolist()
    ['x.imp0', 'x.imp1']
    >>> wide["x.imp1"].tolist()
    [3.0, 4.0]
    """
    frames = _as_frame_list(dfs, "dfs")
    if not isinstance(suffix_template, str):
        msg = "suffix_template must be a string."
        raise TypeError(msg)
    reference_index = frames[0].index
    for i, frame in enumerate(frames[1:], start=1):
        if not frame.index.equals(reference_index):
            msg = (
                f"dfs[{i}] index does not match dfs[0]; wide format requires "
                f"aligned rows across imputations."
            )
            raise ValueError(msg)
    pieces = []
    seen_columns: set[str] = set()
    for i, frame in enumerate(frames):
        suffix = suffix_template.format(index=i)
        piece = frame.copy()
        piece.columns = [f"{column}{suffix}" for column in frame.columns]
        for column in piece.columns:
            if column in seen_columns:
                msg = f"generated wide column name {column!r} collides."
                raise ValueError(msg)
            seen_columns.add(column)
        pieces.append(piece)
    return pd.concat(pieces, axis=1, ignore_index=False)


def from_wide_format(
    wide_df: pd.DataFrame,
    *,
    n_imputations: int | None = None,
    suffixes: Sequence[str] | None = None,
    suffix_template: str = DEFAULT_SUFFIX_TEMPLATE,
) -> list[pd.DataFrame]:
    """Split a wide-format frame back into a list of completed frames.

    Columns are assigned to imputations by matching their suffix.  Provide
    either an explicit ``suffixes`` list or ``n_imputations`` together with the
    ``suffix_template`` used by :func:`to_wide_format`.

    Parameters
    ----------
    wide_df : pandas.DataFrame
        The wide-format frame produced by :func:`to_wide_format`.
    n_imputations : int, optional
        Number of imputations; suffixes are generated from *suffix_template*.
    suffixes : sequence of str, optional
        Explicit per-imputation suffixes.  Overrides *n_imputations*.
    suffix_template : str, default ".imp{index}"
        Template used to generate suffixes when *suffixes* is not given.

    Returns
    -------
    list of pandas.DataFrame
        One completed DataFrame per imputation, with suffixes stripped.

    Raises
    ------
    TypeError
        If *wide_df* is not a DataFrame.
    ValueError
        If neither *suffixes* nor *n_imputations* is given, or a suffix matches
        no column.

    Examples
    --------
    >>> import pandas as pd
    >>> from missingly._mi_io import from_wide_format, to_wide_format
    >>> f1 = pd.DataFrame({"x": [1.0, 2.0]})
    >>> f2 = pd.DataFrame({"x": [3.0, 4.0]})
    >>> imported = from_wide_format(to_wide_format([f1, f2]), n_imputations=2)
    >>> [frame["x"].tolist() for frame in imported]
    [[1.0, 2.0], [3.0, 4.0]]
    """
    if not isinstance(wide_df, pd.DataFrame):
        msg = "wide_df must be a pandas DataFrame."
        raise TypeError(msg)
    if suffixes is not None:
        resolved = [str(suffix) for suffix in suffixes]
    elif n_imputations is not None:
        resolved = [suffix_template.format(index=i) for i in range(int(n_imputations))]
    else:
        msg = "provide either suffixes or n_imputations."
        raise ValueError(msg)
    if not resolved:
        msg = "at least one imputation suffix is required."
        raise ValueError(msg)
    frames = []
    for suffix in resolved:
        matching = [
            column
            for column in wide_df.columns
            if isinstance(column, str) and column.endswith(suffix)
        ]
        if not matching:
            msg = f"no wide column ends with suffix {suffix!r}."
            raise ValueError(msg)
        frame = wide_df[matching].copy()
        frame.columns = [column[: -len(suffix)] for column in matching]
        frames.append(frame)
    return frames


# ---------------------------------------------------------------------------
# Round-trip consistency validation
# ---------------------------------------------------------------------------


def validate_mi_roundtrip(
    dfs: Sequence[pd.DataFrame],
    *,
    kind: str = "long",
    id_column: str = DEFAULT_ID_COLUMN,
    suffix_template: str = DEFAULT_SUFFIX_TEMPLATE,
) -> None:
    """Verify that exporting *dfs* and importing back reproduces them exactly.

    Performs the round trip for *kind* (``"long"`` or ``"wide"``) and compares
    each original frame with its reconstruction using
    :func:`pandas.testing.assert_frame_equal`, which checks values, dtypes,
    columns and index.  Raises if anything differs.

    Parameters
    ----------
    dfs : sequence of pandas.DataFrame
        The MI object to round-trip.
    kind : str, default "long"
        ``"long"`` or ``"wide"``.
    id_column : str, default ".imputation"
        Identifier column used for the ``"long"`` round trip.
    suffix_template : str, default ".imp{index}"
        Suffix template used for the ``"wide"`` round trip.

    Returns
    -------
    None
        Returns normally only when the round trip is exact.

    Raises
    ------
    ValueError
        If *kind* is unknown or the round trip does not reproduce *dfs*.

    Examples
    --------
    >>> import pandas as pd
    >>> from missingly._mi_io import validate_mi_roundtrip
    >>> f1 = pd.DataFrame({"x": [1.0, 2.0]})
    >>> f2 = pd.DataFrame({"x": [3.0, 4.0]})
    >>> validate_mi_roundtrip([f1, f2], kind="long")
    >>> validate_mi_roundtrip([f1, f2], kind="wide")
    """
    frames = _as_frame_list(dfs, "dfs")
    if kind == "long":
        exported = to_long_format(frames, id_column=id_column)
        imported = from_long_format(exported, id_column=id_column)
    elif kind == "wide":
        exported = to_wide_format(frames, suffix_template=suffix_template)
        imported = from_wide_format(
            exported, n_imputations=len(frames), suffix_template=suffix_template
        )
    else:
        msg = f"kind must be 'long' or 'wide'; got {kind!r}."
        raise ValueError(msg)
    if len(imported) != len(frames):
        msg = (
            f"round-trip changed the number of imputations: "
            f"{len(frames)} -> {len(imported)}."
        )
        raise ValueError(msg)
    for i, (original, reconstructed) in enumerate(zip(frames, imported)):
        try:
            pd.testing.assert_frame_equal(original, reconstructed)
        except AssertionError as exc:
            msg = f"round-trip mismatch for imputation {i}: {exc}"
            raise ValueError(msg) from exc


# ---------------------------------------------------------------------------
# Provenance replay
# ---------------------------------------------------------------------------


def mi_object_fingerprint(
    dfs: Sequence[pd.DataFrame],
    *,
    operation: str | None = None,
    parameters: Mapping[str, Any] | None = None,
) -> str:
    """Return a deterministic SHA-256 identity for an MI object.

    Each frame is fingerprinted with
    :func:`missingly.provenance.dataframe_fingerprint` (covering dtype, index,
    values and the optional operation/parameters context); the per-frame
    digests are then combined in order together with the imputation count.  The
    result depends on the frames, their order, and the context.

    Parameters
    ----------
    dfs : sequence of pandas.DataFrame
        The MI object (ordered list of completed frames).
    operation : str, optional
        Stable operation name folded into every frame's fingerprint.
    parameters : mapping, optional
        Deterministic settings folded into every frame's fingerprint.

    Returns
    -------
    str
        A lowercase 64-character hexadecimal SHA-256 digest.

    Raises
    ------
    TypeError
        If *dfs* is not a sequence of DataFrames.
    ValueError
        If *dfs* is empty.

    Examples
    --------
    >>> import pandas as pd
    >>> from missingly._mi_io import mi_object_fingerprint
    >>> frame = pd.DataFrame({"x": [1.0, 2.0]})
    >>> digest = mi_object_fingerprint([frame])
    >>> len(digest)
    64
    >>> digest == mi_object_fingerprint([frame.copy()])
    True
    """
    frames = _as_frame_list(dfs, "dfs")
    frame_digests = [
        dataframe_fingerprint(frame, operation=operation, parameters=parameters)
        for frame in frames
    ]
    payload = f"{len(frame_digests)}\n" + "\n".join(frame_digests)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def mi_provenance(
    dfs: Sequence[pd.DataFrame],
    operation: str,
    parameters: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a replay-oriented provenance manifest for an MI object.

    The manifest records package versions, the operation and its parameters,
    the per-frame SHA-256 digests (pure data identity) and the overall
    ``mi_object_sha256`` digest (data plus context).  A downstream consumer can
    store this manifest and later call :func:`verify_mi_provenance`.

    Parameters
    ----------
    dfs : sequence of pandas.DataFrame
        The MI object (ordered list of completed frames).
    operation : str
        Stable public operation name, for example ``"impute_mice"``.
    parameters : mapping, optional
        Deterministic operation settings such as seeds and imputation count.

    Returns
    -------
    dict
        JSON-compatible manifest with keys ``schema_version``, ``package``,
        ``package_version``, ``operation``, ``parameters``,
        ``n_imputations``, ``frame_sha256`` and ``mi_object_sha256``.

    Raises
    ------
    TypeError
        If *dfs* is not a sequence of DataFrames or *operation* is not a str.
    ValueError
        If *dfs* is empty or *operation* is empty.

    Examples
    --------
    >>> import pandas as pd
    >>> from missingly._mi_io import mi_provenance
    >>> frame = pd.DataFrame({"x": [1.0, 2.0]})
    >>> manifest = mi_provenance([frame], "impute_mice", {"m": 1})
    >>> manifest["package"]
    'missingly'
    >>> len(manifest["mi_object_sha256"])
    64
    """
    frames = _as_frame_list(dfs, "dfs")
    if not isinstance(operation, str):
        msg = "operation must be a string."
        raise TypeError(msg)
    if not operation.strip():
        msg = "operation must not be empty."
        raise ValueError(msg)
    return {
        "schema_version": 1,
        "package": "missingly",
        "package_version": __version__,
        "operation": operation,
        "parameters": dict(parameters) if parameters is not None else {},
        "n_imputations": len(frames),
        "frame_sha256": [dataframe_fingerprint(frame) for frame in frames],
        "mi_object_sha256": mi_object_fingerprint(
            frames, operation=operation, parameters=parameters
        ),
    }


def verify_mi_provenance(
    dfs: Sequence[pd.DataFrame],
    manifest: Mapping[str, Any],
) -> None:
    """Raise unless *dfs* matches the digest recorded in *manifest*.

    Recomputes :func:`mi_object_fingerprint` from *dfs* using the manifest's
    operation and parameters and compares it with ``manifest["mi_object_sha256"]``.

    Parameters
    ----------
    dfs : sequence of pandas.DataFrame
        The received MI object to verify.
    manifest : mapping
        A manifest produced by :func:`mi_provenance`.

    Returns
    -------
    None
        Returns normally only when the digests match.

    Raises
    ------
    TypeError
        If *manifest* is not a mapping or *dfs* is not a sequence of DataFrames.
    ValueError
        If the manifest lacks ``mi_object_sha256`` or the digests differ.

    Examples
    --------
    >>> import pandas as pd
    >>> from missingly._mi_io import mi_provenance, verify_mi_provenance
    >>> frame = pd.DataFrame({"x": [1.0, 2.0]})
    >>> manifest = mi_provenance([frame], "impute_mice")
    >>> verify_mi_provenance([frame], manifest)
    """
    if not isinstance(manifest, Mapping):
        msg = "manifest must be a mapping."
        raise TypeError(msg)
    if "mi_object_sha256" not in manifest:
        msg = "manifest must contain 'mi_object_sha256'."
        raise ValueError(msg)
    expected = manifest["mi_object_sha256"]
    actual = mi_object_fingerprint(
        dfs,
        operation=manifest.get("operation"),
        parameters=manifest.get("parameters"),
    )
    if actual != expected:
        msg = (
            "MI object does not match its provenance manifest: the recomputed "
            "mi_object_sha256 differs from the recorded digest."
        )
        raise ValueError(msg)
