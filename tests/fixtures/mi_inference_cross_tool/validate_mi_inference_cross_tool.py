"""Validate a narrowly scoped Missingly-versus-reference-tool MI inference comparison.

This validator is the inference-breadth counterpart of
``tests/fixtures/mice_numeric_fcs/validate_cross_tool_comparison.py``.  It
compares scalar inference metrics (pooled estimates, degrees of freedom,
p-values, ...) produced by Missingly against a reference tool (for example R
``mice``/``mitml``) for one estimator family and one fixture dataset, under a
reviewed absolute-tolerance contract.

The reference side is **PENDING**: no reference tool is available in the local
environment, so the reference artifact is produced in CI once a reference tool
is installed.  Until then this validator has no live reference to compare
against and **no parity or superiority claim is made**.  The local tests
exercise the validator's accept/reject logic with synthetic artifacts.

Contract and artifact shapes
----------------------------
The contract records the reviewed identity fields (reference tool, version,
seed, dataset digest, estimator family) and a non-empty mapping of metric name
to absolute tolerance.  The reference and subject artifacts each carry the same
identity fields plus a ``metrics`` mapping.  Validation passes only when every
identity field agrees and every toleranced metric is within its bound.
"""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from typing import Any

import missingly


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's bytes.

    Parameters
    ----------
    path : pathlib.Path
        File to hash.

    Returns
    -------
    str
        Lowercase hexadecimal SHA-256 digest.
    """
    return sha256(path.read_bytes()).hexdigest()


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    """Return ``value`` as a mapping or raise.

    Parameters
    ----------
    value : object
        Candidate mapping.
    name : str
        Field name used in the error message.

    Returns
    -------
    mapping
        The value, guaranteed to be a mapping.

    Raises
    ------
    TypeError
        If the value is not a mapping.
    """
    if not isinstance(value, Mapping):
        msg = f"{name} must be a mapping."
        raise TypeError(msg)
    return value


def _check_contract_identity(
    reference: Mapping[str, Any], contract: Mapping[str, Any]
) -> None:
    """Check that the reference artifact matches the reviewed contract.

    Parameters
    ----------
    reference : mapping
        Reference-tool artifact.
    contract : mapping
        Reviewed comparison contract.

    Raises
    ------
    ValueError
        If the schema version or any identity field disagrees.
    """
    if contract.get("schema_version") != 1:
        msg = "cross-tool contract schema_version must be 1"
        raise ValueError(msg)
    for key in (
        "reference_tool",
        "reference_tool_version",
        "seed",
        "dataset_sha256",
        "family",
    ):
        if reference.get(key) != contract.get(key):
            msg = f"reference artifact {key} does not match comparison contract"
            raise ValueError(msg)


def _check_subject_identity(
    subject: Mapping[str, Any],
    contract: Mapping[str, Any],
    dataset_sha256: str,
) -> None:
    """Check that the Missingly subject artifact matches the contract.

    Parameters
    ----------
    subject : mapping
        Missingly artifact.
    contract : mapping
        Reviewed comparison contract.
    dataset_sha256 : str
        Digest computed from the fixture bytes actually read.

    Raises
    ------
    ValueError
        If the subject tool, running version, seed, family or data digest
        does not match the contract.
    """
    if subject.get("subject_tool") != "Missingly":
        msg = "comparison subject must be Missingly"
        raise ValueError(msg)
    if subject.get("subject_tool_version") != missingly.__version__:
        msg = (
            f"Missingly subject version {subject.get('subject_tool_version')!r} "
            f"does not match running version {missingly.__version__!r}"
        )
        raise ValueError(msg)
    if subject.get("seed") != contract.get("seed"):
        msg = "Missingly subject seed does not match comparison contract"
        raise ValueError(msg)
    if subject.get("dataset_sha256") != contract.get("dataset_sha256"):
        msg = "Missingly subject dataset_sha256 does not match comparison contract"
        raise ValueError(msg)
    if subject.get("family") != contract.get("family"):
        msg = "Missingly subject family does not match comparison contract"
        raise ValueError(msg)
    if dataset_sha256 != contract.get("dataset_sha256"):
        msg = "fixture dataset_sha256 does not match comparison contract"
        raise ValueError(msg)


def _check_metrics(
    reference_metrics: Mapping[str, Any],
    subject_metrics: Mapping[str, Any],
    tolerances: Mapping[str, Any],
) -> None:
    """Check every toleranced metric against the reference within bound.

    Parameters
    ----------
    reference_metrics : mapping
        Reference-tool metrics.
    subject_metrics : mapping
        Missingly metrics.
    tolerances : mapping
        Metric name to absolute tolerance.

    Raises
    ------
    ValueError
        If a metric is missing, non-finite, or outside its tolerance.
    """
    for metric, tolerance in tolerances.items():
        if metric not in reference_metrics or metric not in subject_metrics:
            msg = f"missing metric {metric!r} in reference or subject artifact"
            raise ValueError(msg)
        reference_value = float(reference_metrics[metric])
        subject_value = float(subject_metrics[metric])
        bound = float(tolerance)
        if not all(
            math.isfinite(value) for value in (reference_value, subject_value, bound)
        ):
            msg = "cross-tool metrics and tolerances must be finite"
            raise ValueError(msg)
        if bound < 0 or abs(subject_value - reference_value) > bound:
            msg = f"{metric} exceeds reviewed tolerance"
            raise ValueError(msg)


def validate_mi_inference_cross_tool_comparison(
    reference: Mapping[str, Any],
    subject: Mapping[str, Any],
    contract: Mapping[str, Any],
    dataset_sha256: str,
) -> None:
    """Compare MI inference metrics under a reviewed contract.

    Parameters
    ----------
    reference : mapping
        Scalar artifact emitted by the reference tool (for example R
        ``mice``/``mitml``).
    subject : mapping
        Scalar artifact emitted by Missingly on the identical fixture.  Its
        ``subject_tool_version`` must equal the running ``missingly.__version__``.
    contract : mapping
        Reviewed identity fields and per-metric absolute tolerances.
    dataset_sha256 : str
        SHA-256 hex digest computed from the fixture bytes actually read.

    Returns
    -------
    None
        Returns normally only when every identity field agrees and every
        toleranced metric is within its bound.

    Raises
    ------
    ValueError
        If identity fields differ, the subject version or data digest does not
        match, the tolerance set is empty, metrics are malformed, or a reviewed
        bound is exceeded.

    Examples
    --------
    >>> digest = "a" * 64
    >>> identity = {"reference_tool": "R mice", "reference_tool_version": "1",
    ...             "seed": 1, "dataset_sha256": digest, "family": "linear"}
    >>> reference = {**identity, "metrics": {"q_bar_x": 2.0}}
    >>> subject = {"subject_tool": "Missingly",
    ...            "subject_tool_version": missingly.__version__, **identity,
    ...            "metrics": {"q_bar_x": 2.0}}
    >>> contract = {"schema_version": 1, **identity, "estimand": "slope",
    ...             "tolerances": {"q_bar_x": 0.1}}
    >>> validate_mi_inference_cross_tool_comparison(
    ...     reference, subject, contract, digest
    ... )
    """
    _require_mapping(reference.get("metrics"), "reference metrics")
    _require_mapping(subject.get("metrics"), "subject metrics")
    tolerances = _require_mapping(contract.get("tolerances"), "tolerances")
    _check_contract_identity(reference, contract)
    _check_subject_identity(subject, contract, dataset_sha256)
    if not tolerances:
        msg = "comparison tolerance set must not be empty"
        raise ValueError(msg)
    _check_metrics(reference["metrics"], subject["metrics"], tolerances)


def main(reference_path: Path, subject_path: Path, contract_path: Path) -> None:
    """Validate three JSON artifacts supplied by the CI workflow.

    The dataset digest is computed from the fixture CSV that sits next to the
    contract, not taken from either artifact.

    Parameters
    ----------
    reference_path : pathlib.Path
        Reference-tool scalar artifact path.
    subject_path : pathlib.Path
        Missingly scalar artifact path.
    contract_path : pathlib.Path
        Reviewed cross-tool comparison contract path.

    Returns
    -------
    None
        Returns normally only after the scoped comparison passes.
    """
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    subject = json.loads(subject_path.read_text(encoding="utf-8"))
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    dataset_sha256 = _sha256_file(contract_path.parent / "mi_inference_fixture.csv")
    validate_mi_inference_cross_tool_comparison(
        reference, subject, contract, dataset_sha256
    )


if __name__ == "__main__":
    if len(sys.argv) != 4:
        msg = (
            "Usage: validate_mi_inference_cross_tool.py "
            "<ref.json> <missingly.json> <contract.json>"
        )
        raise SystemExit(msg)
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
