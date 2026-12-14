"""Contract tests for the FCS cross-tool fixture scaffold (issue #71).

R is **not** installed locally, so the R ``mice`` side of the comparison has
not been executed and these tests are not — and must not be read as — a
parity claim.  What they pin locally:

* the committed fixture CSV hashes to the digest recorded in the contract;
* the contract declares its provisional, unreviewed status;
* the validator's identity checks and tolerance families accept matching
  artifacts and reject drift (metric outside bound, wrong version, wrong
  seed, wrong digest, empty tolerances, unknown metric names);
* the R generator script exists and stays pinned (mice 3.19.0, seed 71,
  method vector, "NOT YET EXECUTED" status);
* the Missingly subject generator is deterministic (same inputs → same
  aggregate metrics), at reduced settings for runtime.
"""

from __future__ import annotations

from hashlib import sha256
import importlib.util
import json
from pathlib import Path

import missingly
import pytest

_FIXTURE_DIR = Path(__file__).parent / "fixtures" / "fcs_r_cross_tool"
_VALIDATOR_SCRIPT = _FIXTURE_DIR / "validate_fcs_cross_tool.py"
_GENERATOR_SCRIPT = _FIXTURE_DIR / "generate_fcs_reference.py"
_R_SCRIPT = _FIXTURE_DIR / "generate_mice_reference.R"
_CONTRACT_PATH = _FIXTURE_DIR / "cross_tool_contract.json"
_CSV_PATH = _FIXTURE_DIR / "fcs_cross_tool.csv"

_SPEC = importlib.util.spec_from_file_location(
    "fcs_cross_tool_validator", _VALIDATOR_SCRIPT
)
assert _SPEC is not None
assert _SPEC.loader is not None
_VALIDATOR = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_VALIDATOR)

_GEN_SPEC = importlib.util.spec_from_file_location(
    "fcs_cross_tool_generator", _GENERATOR_SCRIPT
)
assert _GEN_SPEC is not None
assert _GEN_SPEC.loader is not None
_GENERATOR = importlib.util.module_from_spec(_GEN_SPEC)
_GEN_SPEC.loader.exec_module(_GENERATOR)

_DIGEST = "a" * 64


def _reference() -> dict:
    """Return a minimal R reference artifact."""
    return {
        "reference_tool": "R mice",
        "reference_tool_version": "3.19.0",
        "seed": 7,
        "metrics": {
            "chain_1_mean_y": 1.0,
            "chain_2_mean_y": 3.0,
            "chain_1_prop_b_yes": 0.4,
            "chain_2_prop_b_yes": 0.6,
            "rubin_qbar_slope": 0.5,
        },
    }


def _subject() -> dict:
    """Return a minimal Missingly subject artifact."""
    return {
        "subject_tool": "Missingly",
        "subject_tool_version": missingly.__version__,
        "seed": 7,
        "dataset_sha256": _DIGEST,
        "metrics": {
            "pooled_mean_y": 2.0,
            "pooled_prop_b_yes": 0.5,
            "rubin_qbar_slope": 0.5,
        },
    }


def _contract() -> dict:
    """Return a minimal comparison contract."""
    return {
        "schema_version": 1,
        "reference_tool": "R mice",
        "reference_tool_version": "3.19.0",
        "seed": 7,
        "dataset_sha256": _DIGEST,
        "estimand": "aggregate completed-value quantities",
        "tolerances": {
            "pooled_mean_y": 0.25,
            "pooled_prop_b_yes": 0.10,
            "rubin_qbar_slope": 0.10,
        },
    }


# ---------------------------------------------------------------------------
# Committed fixture and contract
# ---------------------------------------------------------------------------


def test_committed_fixture_bytes_match_contract_digest():
    """The committed CSV hashes to the digest the contract records."""
    contract = json.loads(_CONTRACT_PATH.read_text(encoding="utf-8"))
    digest = sha256(_CSV_PATH.read_bytes()).hexdigest()
    assert digest == contract["dataset_sha256"]


def test_contract_declares_provisional_status():
    """The contract honestly marks its tolerances as pending R execution."""
    contract = json.loads(_CONTRACT_PATH.read_text(encoding="utf-8"))
    assert contract["status"] == "provisional_pending_r_execution"
    assert contract["reference_tool"] == "R mice"
    assert contract["reference_tool_version"] == "3.19.0"


def test_r_generator_script_is_present_and_pinned():
    """The R script exists, is marked unexecuted, and pins mice/seed/methods."""
    text = _R_SCRIPT.read_text(encoding="utf-8")
    assert "NOT YET EXECUTED" in text
    assert "3.19.0" in text
    assert "seed" in text.lower()
    for method in ("logreg", "polyreg", "polr"):
        assert method in text


# ---------------------------------------------------------------------------
# Validator logic (synthetic artifacts — no R needed)
# ---------------------------------------------------------------------------


def test_validator_accepts_matching_aggregate_artifacts():
    """All three metric families pass inside their bounds."""
    _VALIDATOR.validate_cross_tool_comparison(
        _reference(), _subject(), _contract(), _DIGEST
    )


def test_validator_rejects_metric_outside_bound():
    """A mean outside its tolerance fails loudly."""
    subject = _subject()
    subject["metrics"]["pooled_mean_y"] = 2.3
    with pytest.raises(ValueError, match="exceeds reviewed tolerance"):
        _VALIDATOR.validate_cross_tool_comparison(
            _reference(), subject, _contract(), _DIGEST
        )


def test_validator_rejects_proportion_outside_bound():
    """A category proportion outside its tolerance fails loudly."""
    subject = _subject()
    subject["metrics"]["pooled_prop_b_yes"] = 0.7
    with pytest.raises(ValueError, match="exceeds reviewed tolerance"):
        _VALIDATOR.validate_cross_tool_comparison(
            _reference(), subject, _contract(), _DIGEST
        )


def test_validator_rejects_rubin_quantity_outside_bound():
    """A Rubin quantity outside its tolerance fails loudly."""
    subject = _subject()
    subject["metrics"]["rubin_qbar_slope"] = 0.9
    with pytest.raises(ValueError, match="exceeds reviewed tolerance"):
        _VALIDATOR.validate_cross_tool_comparison(
            _reference(), subject, _contract(), _DIGEST
        )


def test_validator_rejects_empty_tolerance_set():
    """An empty tolerance map must not make anything pass."""
    contract = _contract()
    contract["tolerances"] = {}
    with pytest.raises(ValueError, match="must not be empty"):
        _VALIDATOR.validate_cross_tool_comparison(
            _reference(), _subject(), contract, _DIGEST
        )


def test_validator_rejects_wrong_subject_version():
    """A subject artifact from another Missingly version fails."""
    subject = _subject()
    subject["subject_tool_version"] = "0.0.0"
    with pytest.raises(ValueError, match="version"):
        _VALIDATOR.validate_cross_tool_comparison(
            _reference(), subject, _contract(), _DIGEST
        )


def test_validator_rejects_wrong_seed():
    """A seed mismatch between subject and contract fails."""
    subject = _subject()
    subject["seed"] = 8
    with pytest.raises(ValueError, match="seed"):
        _VALIDATOR.validate_cross_tool_comparison(
            _reference(), subject, _contract(), _DIGEST
        )


def test_validator_rejects_dataset_hash_not_matching_the_csv():
    """The digest computed from the CSV bytes must match the contract."""
    with pytest.raises(ValueError, match="dataset_sha256"):
        _VALIDATOR.validate_cross_tool_comparison(
            _reference(), _subject(), _contract(), "b" * 64
        )


def test_validator_rejects_unknown_metric_family():
    """Tolerance names outside the three families are rejected."""
    contract = _contract()
    contract["tolerances"] = {"cell_level_x": 0.1}
    with pytest.raises(ValueError, match="unsupported tolerance metric"):
        _VALIDATOR.validate_cross_tool_comparison(
            _reference(), _subject(), contract, _DIGEST
        )


# ---------------------------------------------------------------------------
# Subject generator determinism (reduced settings for runtime)
# ---------------------------------------------------------------------------


def test_subject_generator_is_deterministic():
    """Two runs of the subject generator give identical aggregate metrics."""
    first = _GENERATOR.build_subject_artifact(_CSV_PATH, m=2, maxit=2, seed=11)
    second = _GENERATOR.build_subject_artifact(_CSV_PATH, m=2, maxit=2, seed=11)
    assert first["metrics"] == second["metrics"]
    assert first["dataset_sha256"] == sha256(_CSV_PATH.read_bytes()).hexdigest()
    assert first["subject_tool_version"] == missingly.__version__
    # Spot-check the metric schema.
    assert "pooled_mean_y" in first["metrics"]
    assert "pooled_prop_o_high" in first["metrics"]
    assert "rubin_qbar_slope_y_x1" in first["metrics"]
