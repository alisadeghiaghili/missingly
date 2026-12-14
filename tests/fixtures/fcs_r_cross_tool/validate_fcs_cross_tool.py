"""Validate the aggregate Missingly-versus-R ``mice`` FCS comparison.

Modeled on ``tests/fixtures/mice_numeric_fcs/validate_cross_tool_comparison.py``
but comparing three metric families instead of one pooled-mean estimand:

* ``pooled_mean_<col>`` — compared against the mean of the R reference's
  per-chain values ``chain_<i>_mean_<col>``;
* ``pooled_prop_<col>_<level>`` — compared against the mean of the R
  reference's per-chain values ``chain_<i>_prop_<col>_<level>``;
* ``rubin_<name>`` — compared directly against the R reference's
  ``rubin_<name>`` value (Rubin-pooled quantities are pooled identically on
  both sides, so no chain averaging happens here).

Identity checks (contract schema, tool names, pinned mice version, seed,
CSV SHA-256 recomputed from the fixture bytes, running Missingly version)
mirror the existing validator.  The committed tolerances are provisional
(see the contract's ``status`` field); this script is the comparison
machinery, not a parity claim.

Lint note: user-facing validation messages are long by design (they name
the offending field); they are built into a local variable before the
``raise`` so the ruff TRY003 debt of the sibling fixture script is not
replicated here.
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


_DATASET_FILENAME = "fcs_cross_tool.csv"
_MEAN_PREFIX = "pooled_mean_"
_PROP_PREFIX = "pooled_prop_"
_RUBIN_PREFIX = "rubin_"


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's bytes."""
    return sha256(path.read_bytes()).hexdigest()


def _check_contract_identity(
    reference: Mapping[str, Any], contract: Mapping[str, Any]
) -> None:
    """Check the contract schema and that the R reference matches it."""
    if contract.get("schema_version") != 1:
        message = "cross-tool contract schema_version must be 1"
        raise ValueError(message)
    for key in ("reference_tool", "reference_tool_version", "seed"):
        if reference.get(key) != contract.get(key):
            message = f"R reference {key} does not match comparison contract"
            raise ValueError(message)


def _check_subject_identity(
    subject: Mapping[str, Any],
    contract: Mapping[str, Any],
    dataset_sha256: str,
) -> None:
    """Check the Missingly subject tool, running version, seed and digest."""
    if subject.get("subject_tool") != "Missingly":
        message = "comparison subject must be Missingly"
        raise ValueError(message)
    if subject.get("subject_tool_version") != missingly.__version__:
        message = (
            f"Missingly subject version "
            f"{subject.get('subject_tool_version')!r} does not match running "
            f"version {missingly.__version__!r}"
        )
        raise ValueError(message)
    if subject.get("seed") != contract.get("seed"):
        message = "Missingly subject seed does not match comparison contract"
        raise ValueError(message)
    if subject.get("dataset_sha256") != contract.get("dataset_sha256"):
        message = "Missingly subject dataset_sha256 does not match comparison contract"
        raise ValueError(message)
    if dataset_sha256 != contract.get("dataset_sha256"):
        message = "fixture CSV dataset_sha256 does not match comparison contract"
        raise ValueError(message)


def _metric_mappings(
    reference: Mapping[str, Any],
    subject: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]:
    """Return the reference metrics, subject metrics and tolerances."""
    mappings = (
        reference.get("metrics"),
        subject.get("metrics"),
        contract.get("tolerances"),
    )
    if not all(isinstance(item, Mapping) for item in mappings):
        message = "comparison artifacts must provide metric mappings"
        raise TypeError(message)
    return reference["metrics"], subject["metrics"], contract["tolerances"]


def _chain_average(
    reference_metrics: Mapping[str, Any], suffix: str, subject_name: str
) -> float:
    """Average the R reference's per-chain values carrying *suffix*."""
    chain_values = [
        float(value)
        for name, value in reference_metrics.items()
        if name.endswith(suffix)
    ]
    if not chain_values:
        message = f"reference has no chained metrics for subject {subject_name!r}"
        raise ValueError(message)
    return sum(chain_values) / len(chain_values)


def _check_metric(
    subject_name: str,
    tolerance: Any,
    reference_metrics: Mapping[str, Any],
    subject_metrics: Mapping[str, Any],
) -> None:
    """Compare one subject metric against the reference under its bound."""
    if not isinstance(tolerance, (int, float)) or isinstance(tolerance, bool):
        message = "tolerances must be finite non-negative numbers"
        raise TypeError(message)
    tolerance = float(tolerance)
    if tolerance < 0:
        message = "tolerances must be non-negative"
        raise ValueError(message)
    if subject_name.startswith(_MEAN_PREFIX):
        suffix = f"_mean_{subject_name.removeprefix(_MEAN_PREFIX)}"
        target = _chain_average(reference_metrics, suffix, subject_name)
        if subject_name not in subject_metrics:
            message = f"missing subject metric {subject_name!r}"
            raise ValueError(message)
        actual = float(subject_metrics[subject_name])
    elif subject_name.startswith(_PROP_PREFIX):
        suffix = f"_prop_{subject_name.removeprefix(_PROP_PREFIX)}"
        target = _chain_average(reference_metrics, suffix, subject_name)
        if subject_name not in subject_metrics:
            message = f"missing subject metric {subject_name!r}"
            raise ValueError(message)
        actual = float(subject_metrics[subject_name])
    elif subject_name.startswith(_RUBIN_PREFIX):
        if subject_name not in reference_metrics:
            message = f"missing reference metric {subject_name!r}"
            raise ValueError(message)
        if subject_name not in subject_metrics:
            message = f"missing subject metric {subject_name!r}"
            raise ValueError(message)
        target = float(reference_metrics[subject_name])
        actual = float(subject_metrics[subject_name])
    else:
        message = (
            f"unsupported tolerance metric name {subject_name!r}; expected "
            "one of pooled_mean_*, pooled_prop_* or rubin_*"
        )
        raise ValueError(message)
    if not all(math.isfinite(number) for number in (target, actual, tolerance)):
        message = "cross-tool metrics and tolerances must be finite"
        raise ValueError(message)
    if abs(actual - target) > tolerance:
        message = f"{subject_name} exceeds reviewed tolerance"
        raise ValueError(message)


def validate_cross_tool_comparison(
    reference: Mapping[str, Any],
    subject: Mapping[str, Any],
    contract: Mapping[str, Any],
    dataset_sha256: str,
) -> None:
    """Compare aggregate completed-value quantities under a contract.

    Parameters
    ----------
    reference : mapping of str to Any
        Scalar artifact emitted by the pinned R ``mice`` generator.
    subject : mapping of str to Any
        Artifact emitted by Missingly on the identical fixture. Its
        ``subject_tool_version`` must equal the running
        ``missingly.__version__``.
    contract : mapping of str to Any
        Reviewed identity fields and per-metric absolute tolerances.
    dataset_sha256 : str
        SHA-256 hex digest computed from the fixture bytes actually read.

    Returns
    -------
    None
        Returns normally only when every tolerance-checked metric agrees.

    Raises
    ------
    ValueError
        If identity fields differ, the subject version or data digest does
        not match, the tolerance set is empty, or a tolerance bound is
        exceeded.
    TypeError
        If an artifact's metrics or the tolerance map have the wrong type.

    Examples
    --------
    >>> import missingly
    >>> digest = "a" * 64
    >>> reference = {"reference_tool": "R mice", "reference_tool_version": "1",
    ...              "seed": 1, "dataset_sha256": digest,
    ...              "metrics": {"chain_1_mean_x": 2.0,
    ...                          "rubin_qbar_slope": 0.5}}
    >>> subject = {"subject_tool": "Missingly",
    ...            "subject_tool_version": missingly.__version__,
    ...            "seed": 1, "dataset_sha256": digest,
    ...            "metrics": {"pooled_mean_x": 2.0,
    ...                        "rubin_qbar_slope": 0.5}}
    >>> contract = {"schema_version": 1, "reference_tool": "R mice",
    ...             "reference_tool_version": "1", "seed": 1,
    ...             "dataset_sha256": digest, "estimand": "aggregate",
    ...             "tolerances": {"pooled_mean_x": 0.0,
    ...                            "rubin_qbar_slope": 0.0}}
    >>> validate_cross_tool_comparison(reference, subject, contract, digest)
    """
    _check_contract_identity(reference, contract)
    _check_subject_identity(subject, contract, dataset_sha256)
    reference_metrics, subject_metrics, tolerances = _metric_mappings(
        reference, subject, contract
    )
    if not tolerances:
        message = "comparison tolerance set must not be empty"
        raise ValueError(message)
    for subject_name, tolerance in tolerances.items():
        _check_metric(subject_name, tolerance, reference_metrics, subject_metrics)


def main(reference_path: Path, subject_path: Path, contract_path: Path) -> None:
    """Validate three JSON artifacts supplied by the CI workflow.

    The dataset digest is computed from the fixture CSV that sits next to
    the contract, not taken from either artifact.

    Parameters
    ----------
    reference_path : pathlib.Path
        R ``mice`` aggregate artifact path.
    subject_path : pathlib.Path
        Missingly aggregate artifact path.
    contract_path : pathlib.Path
        Comparison contract path.

    Returns
    -------
    None
        Returns normally only after the comparison passes.
    """
    reference, subject, contract = (
        json.loads(path.read_text(encoding="utf-8"))
        for path in (reference_path, subject_path, contract_path)
    )
    dataset_sha256 = _sha256_file(contract_path.parent / _DATASET_FILENAME)
    validate_cross_tool_comparison(reference, subject, contract, dataset_sha256)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        message = (
            "Usage: validate_fcs_cross_tool.py <r.json> <missingly.json> "
            "<contract.json>"
        )
        raise SystemExit(message)
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
