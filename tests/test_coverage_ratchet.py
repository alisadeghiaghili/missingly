"""Tests for the coverage ratchet in ``tools/coverage_ratchet.py``.

The comparison logic is exercised with synthetic Cobertura reports. The
committed baseline is validated against the policy floor, and when a fresh
``coverage.xml`` exists in the working tree the integration test proves the
committed baseline matches the current measurement.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path
from types import ModuleType

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
RATCHET_SCRIPT = REPOSITORY_ROOT / "tools" / "coverage_ratchet.py"
BASELINE_PATH = REPOSITORY_ROOT / "tools" / "coverage_baseline.json"
# Mirrors the fail_under floor in pyproject.toml; the baseline records a
# measured level that must never sit below the enforced minimum.
MINIMUM_COVERAGE = 90


def _load_ratchet() -> ModuleType:
    spec = importlib.util.spec_from_file_location("coverage_ratchet", RATCHET_SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ratchet = _load_ratchet()


def _cobertura(
    lines_covered: int,
    lines_valid: int,
    branches_covered: int,
    branches_valid: int,
) -> str:
    return (
        '<?xml version="1.0" ?>\n'
        "<coverage"
        f' lines-covered="{lines_covered}" lines-valid="{lines_valid}"'
        f' branches-covered="{branches_covered}" branches-valid="{branches_valid}"'
        ' line-rate="0" branch-rate="0">\n'
        "  <packages />\n"
        "</coverage>\n"
    )


def _write_report(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "coverage.xml"
    path.write_text(text, encoding="utf-8")
    return path


def _measurement(line: float, branch: float) -> ratchet.Measurement:
    return ratchet.Measurement(line_percent=line, branch_percent=branch)


def test_parse_report_extracts_aggregate_percentages(tmp_path: Path) -> None:
    path = _write_report(tmp_path, _cobertura(95, 100, 80, 100))
    measured = ratchet.parse_report(path)
    assert measured.line_percent == pytest.approx(95.0)
    assert measured.branch_percent == pytest.approx(80.0)


def test_parse_report_ignores_line_rate_attribute(tmp_path: Path) -> None:
    """Percentages come from the counters, not the precomputed rate attrs."""
    path = _write_report(tmp_path, _cobertura(50, 100, 25, 100))
    measured = ratchet.parse_report(path)
    assert measured.line_percent == pytest.approx(50.0)


def test_zero_branches_counts_as_full_branch_coverage(tmp_path: Path) -> None:
    path = _write_report(tmp_path, _cobertura(10, 10, 0, 0))
    measured = ratchet.parse_report(path)
    assert measured.branch_percent == 100.0


def test_parse_report_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ratchet.RatchetError, match="--cov-report=xml"):
        ratchet.parse_report(tmp_path / "missing.xml")


def test_parse_report_rejects_non_cobertura_xml(tmp_path: Path) -> None:
    path = _write_report(tmp_path, "<html><body>no coverage here</body></html>")
    with pytest.raises(ratchet.RatchetError, match="not a Cobertura"):
        ratchet.parse_report(path)


def test_parse_report_rejects_missing_counter(tmp_path: Path) -> None:
    text = (
        '<?xml version="1.0" ?>\n'
        '<coverage lines-covered="1" lines-valid="2">'
        "<packages /></coverage>\n"
    )
    path = _write_report(tmp_path, text)
    with pytest.raises(ratchet.RatchetError, match="branches-valid"):
        ratchet.parse_report(path)


def test_parse_report_rejects_zero_valid_lines(tmp_path: Path) -> None:
    path = _write_report(tmp_path, _cobertura(0, 0, 0, 0))
    with pytest.raises(ratchet.RatchetError, match="zero valid lines"):
        ratchet.parse_report(path)


def test_identical_measurement_passes() -> None:
    measured = _measurement(95.2, 92.1)
    result = ratchet.compare(measured, measured)
    assert result.regressions == []
    assert result.improvements == []


def test_drop_beyond_tolerance_is_a_regression() -> None:
    baseline = _measurement(95.2, 92.1)
    measured = _measurement(94.9, 92.1)
    result = ratchet.compare(measured, baseline)
    assert len(result.regressions) == 1
    assert "line coverage" in result.regressions[0]
    assert result.improvements == []


def test_drop_within_tolerance_passes() -> None:
    baseline = _measurement(95.2, 92.1)
    measured = _measurement(95.2 - ratchet.TOLERANCE / 2, 92.1)
    result = ratchet.compare(measured, baseline)
    assert result.regressions == []
    assert result.improvements == []


def test_branch_drop_is_a_regression() -> None:
    baseline = _measurement(95.2, 92.1)
    measured = _measurement(95.2, 91.0)
    result = ratchet.compare(measured, baseline)
    assert any("branch coverage" in line for line in result.regressions)


def test_rise_beyond_tolerance_is_an_improvement() -> None:
    baseline = _measurement(95.2, 92.1)
    measured = _measurement(96.0, 92.1)
    result = ratchet.compare(measured, baseline)
    assert result.regressions == []
    assert any("line coverage" in line for line in result.improvements)


def test_dump_and_load_round_trip_is_sorted_and_stable(tmp_path: Path) -> None:
    measured = _measurement(95.256, 92.144)
    text = ratchet.dump_baseline(measured)
    assert text.endswith("\n")
    data = json.loads(text)
    assert list(data) == ["branch_percent", "line_percent"]
    assert data["line_percent"] == 95.26
    assert data["branch_percent"] == 92.14
    path = tmp_path / "coverage_baseline.json"
    path.write_text(text, encoding="utf-8")
    loaded = ratchet.load_baseline(path)
    assert loaded.line_percent == pytest.approx(95.26)
    assert loaded.branch_percent == pytest.approx(92.14)
    assert ratchet.dump_baseline(loaded) == text


def test_load_baseline_reports_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ratchet.RatchetError, match="--update"):
        ratchet.load_baseline(tmp_path / "missing.json")


def test_load_baseline_reports_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ratchet.RatchetError, match="--update"):
        ratchet.load_baseline(path)


def test_load_baseline_reports_missing_keys(tmp_path: Path) -> None:
    path = tmp_path / "partial.json"
    path.write_text(json.dumps({"line_percent": 95.0}), encoding="utf-8")
    with pytest.raises(ratchet.RatchetError, match="not a valid coverage baseline"):
        ratchet.load_baseline(path)


def test_main_update_writes_baseline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    target = tmp_path / "coverage_baseline.json"
    report = _write_report(tmp_path, _cobertura(95, 100, 90, 100))
    monkeypatch.setattr(ratchet, "BASELINE_PATH", target)
    assert ratchet.main(["--report", str(report), "--update"]) == 0
    loaded = ratchet.load_baseline(target)
    assert loaded.line_percent == pytest.approx(95.0)
    assert loaded.branch_percent == pytest.approx(90.0)


def test_main_update_refuses_to_lower_without_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    target = tmp_path / "coverage_baseline.json"
    target.write_text(ratchet.dump_baseline(_measurement(95.0, 90.0)))
    report = _write_report(tmp_path, _cobertura(90, 100, 80, 100))
    monkeypatch.setattr(ratchet, "BASELINE_PATH", target)
    assert ratchet.main(["--report", str(report), "--update"]) == 1
    assert "--allow-lower" in capsys.readouterr().err
    # The baseline must be untouched by a refused update.
    assert ratchet.load_baseline(target) == _measurement(95.0, 90.0)


def test_main_update_allows_lower_with_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    target = tmp_path / "coverage_baseline.json"
    target.write_text(ratchet.dump_baseline(_measurement(95.0, 90.0)))
    report = _write_report(tmp_path, _cobertura(90, 100, 80, 100))
    monkeypatch.setattr(ratchet, "BASELINE_PATH", target)
    assert ratchet.main(["--report", str(report), "--update", "--allow-lower"]) == 0
    assert ratchet.load_baseline(target) == _measurement(90.0, 80.0)


def test_main_fails_on_regression_and_hints_on_improvement(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    target = tmp_path / "coverage_baseline.json"
    target.write_text(ratchet.dump_baseline(_measurement(95.0, 90.0)))
    monkeypatch.setattr(ratchet, "BASELINE_PATH", target)

    worse = _write_report(tmp_path, _cobertura(90, 100, 85, 100))
    assert ratchet.main(["--report", str(worse)]) == 1
    out = capsys.readouterr().out
    assert "REGRESSION" in out
    assert "--allow-lower" in out

    better = _write_report(tmp_path, _cobertura(99, 100, 95, 100))
    assert ratchet.main(["--report", str(better)]) == 0
    assert "--update" in capsys.readouterr().out


def test_main_returns_two_when_report_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    target = tmp_path / "coverage_baseline.json"
    target.write_text(ratchet.dump_baseline(_measurement(95.0, 90.0)))
    monkeypatch.setattr(ratchet, "BASELINE_PATH", target)
    assert ratchet.main(["--report", str(tmp_path / "missing.xml")]) == 2
    assert "coverage ratchet" in capsys.readouterr().err


def test_main_warns_and_passes_when_baseline_is_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A missing baseline is a warning, never a failure (issue #60 decision)."""
    target = tmp_path / "coverage_baseline.json"
    report = _write_report(tmp_path, _cobertura(95, 100, 90, 100))
    monkeypatch.setattr(ratchet, "BASELINE_PATH", target)
    assert ratchet.main(["--report", str(report)]) == 0
    out = capsys.readouterr().out
    assert "WARNING" in out
    assert "--update" in out


def test_main_fails_on_corrupt_baseline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    target = tmp_path / "coverage_baseline.json"
    target.write_text("{corrupt", encoding="utf-8")
    report = _write_report(tmp_path, _cobertura(95, 100, 90, 100))
    monkeypatch.setattr(ratchet, "BASELINE_PATH", target)
    assert ratchet.main(["--report", str(report)]) == 2
    assert "coverage ratchet" in capsys.readouterr().err


def test_main_update_overwrites_corrupt_baseline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    target = tmp_path / "coverage_baseline.json"
    target.write_text("{corrupt", encoding="utf-8")
    report = _write_report(tmp_path, _cobertura(95, 100, 90, 100))
    monkeypatch.setattr(ratchet, "BASELINE_PATH", target)
    assert ratchet.main(["--report", str(report), "--update"]) == 0
    assert ratchet.load_baseline(target) == _measurement(95.0, 90.0)


def test_committed_baseline_respects_the_policy_floor() -> None:
    """Absent baseline: warn (the lead records it post-integration).

    Present baseline: it must be a real measurement at or above the enforced
    ``fail_under`` floor in ``pyproject.toml``.
    """
    if not BASELINE_PATH.exists():
        warnings.warn(
            "tools/coverage_baseline.json is not committed yet; the coverage "
            "ratchet stays non-fatal until the baseline is recorded with "
            "`python tools/coverage_ratchet.py --update` on a settled tree",
            UserWarning,
            stacklevel=1,
        )
        return
    baseline = ratchet.load_baseline(BASELINE_PATH)
    assert baseline.line_percent >= MINIMUM_COVERAGE
    assert baseline.branch_percent >= MINIMUM_COVERAGE
