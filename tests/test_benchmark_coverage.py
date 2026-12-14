"""Coverage-driven contract tests for :mod:`missingly.benchmark` (issue #69).

Each test drives one rejected-manifest branch of ``BenchmarkManifest``
construction or ``from_dict`` that the happy-path suite in
``tests/test_benchmark.py`` does not reach: non-string or blank identity
fields, malformed metric mappings, non-finite metrics, schema-version and
digest type/value rejections, bad seed types and non-mapping payloads.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from missingly.benchmark import BenchmarkManifest


@pytest.fixture
def manifest() -> BenchmarkManifest:
    """Return a valid manifest used as the base for rejection probes."""
    return BenchmarkManifest(
        dataset_name="toy",
        dataset_license="CC0-1.0",
        dataset_sha256="a" * 64,
        dataset_source_url="https://example.test/toy.csv",
        reference_tool="R mice",
        reference_tool_version="3.17.0",
        reference_platform="R 4.4 on Ubuntu 24.04",
        reference_script_sha256="b" * 64,
        method="mice::mice(m=5, method='pmm')",
        missing_value_policy="R NA values retained",
        estimand="Little MCAR chi-square",
        expected_metrics={"chi_square": 25.1},
        tolerances={"chi_square": 1e-6},
    )


def test_non_string_identity_field_is_type_error(manifest):
    """Identity fields must be strings, not other scalars."""
    with pytest.raises(TypeError, match="dataset_name must be a string"):
        replace(manifest, dataset_name=123)


def test_blank_identity_field_is_value_error(manifest):
    """Whitespace-only identity strings are rejected."""
    with pytest.raises(ValueError, match="dataset_name must not be empty"):
        replace(manifest, dataset_name="   ")


def test_non_string_metric_name_is_type_error(manifest):
    """Metric names inside the mappings must be strings."""
    with pytest.raises(TypeError, match="expected_metrics metric must be a string"):
        replace(manifest, expected_metrics={1: 2.0})


def test_metrics_must_be_a_mapping(manifest):
    """expected_metrics and tolerances must be mappings of numbers."""
    with pytest.raises(TypeError, match="expected_metrics must be a mapping"):
        replace(manifest, expected_metrics=[("chi_square", 25.1)])


def test_empty_metrics_mapping_is_value_error(manifest):
    """At least one metric is required in every numeric mapping."""
    with pytest.raises(ValueError, match="must contain at least one metric"):
        replace(manifest, expected_metrics={})


def test_boolean_metric_value_is_type_error(manifest):
    """Booleans are not accepted as numeric metrics."""
    with pytest.raises(TypeError, match="must be a finite number"):
        replace(manifest, expected_metrics={"chi_square": True})


def test_non_numeric_metric_value_is_type_error(manifest):
    """Strings are not numeric metrics."""
    with pytest.raises(TypeError, match="must be a finite number"):
        replace(manifest, expected_metrics={"chi_square": "25.1"})


def test_non_finite_metric_value_is_value_error(manifest):
    """NaN and infinity are rejected for every metric."""
    with pytest.raises(ValueError, match="must be finite"):
        replace(manifest, expected_metrics={"chi_square": float("inf")})
    with pytest.raises(ValueError, match="must be finite"):
        replace(manifest, expected_metrics={"chi_square": float("nan")})


def test_non_integer_schema_version_is_type_error(manifest):
    """schema_version must be an integer type."""
    with pytest.raises(TypeError, match="schema_version must be an integer"):
        replace(manifest, schema_version="1")


def test_unknown_schema_version_is_value_error(manifest):
    """Only the current schema version is accepted."""
    with pytest.raises(ValueError, match="schema_version must be 2"):
        replace(manifest, schema_version=3)


def test_non_string_dataset_digest_is_type_error(manifest):
    """dataset_sha256 must be a string before pattern checks run."""
    with pytest.raises(TypeError, match="dataset_sha256 must be"):
        replace(manifest, dataset_sha256=123)


def test_non_string_script_digest_is_type_error(manifest):
    """reference_script_sha256 must be a string before pattern checks."""
    with pytest.raises(TypeError, match="reference_script_sha256 must be"):
        replace(manifest, reference_script_sha256=123)


def test_uppercase_script_digest_is_value_error(manifest):
    """Script digests must be lowercase hexadecimal."""
    with pytest.raises(ValueError, match="reference_script_sha256 must be"):
        replace(manifest, reference_script_sha256="A" * 64)


def test_non_integer_seed_is_type_error(manifest):
    """seed must be an integer or None; bool and float are rejected."""
    with pytest.raises(TypeError, match="seed must be an integer or None"):
        replace(manifest, seed=True)
    with pytest.raises(TypeError, match="seed must be an integer or None"):
        replace(manifest, seed=1.5)


def test_from_dict_rejects_non_mapping_payload(manifest):
    """from_dict requires an exact-schema mapping, not JSON text or lists."""
    with pytest.raises(TypeError, match="payload must be a mapping"):
        BenchmarkManifest.from_dict(manifest.to_json())
    with pytest.raises(TypeError, match="payload must be a mapping"):
        BenchmarkManifest.from_dict([("dataset_name", "toy")])
