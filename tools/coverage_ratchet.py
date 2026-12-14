"""Coverage ratchet for the missingly quality gate.

The gate records the measured line and branch coverage of the test suite in
``tools/coverage_baseline.json`` and fails when a fresh measurement drops
below the baseline.  Unlike the hard ``fail_under`` floor in ``pyproject.toml``
(the single source of the minimum-coverage policy), this ratchet makes
coverage *non-decreasing*: once the suite has measured a level, a pull
request that silently drops it fails CI even if it stays above the floor.

Semantics
---------
A fresh measurement passes when ``measured >= baseline - TOLERANCE`` for both
line and branch coverage.  ``TOLERANCE`` (percentage points) absorbs
interpreter-version and platform measurement noise between the machine that
recorded the baseline and the CI runner; it is deliberately small enough that
real regressions — new uncovered code, deleted tests — still fail loudly.

A *missing* baseline file is not fatal: the gate prints a loud warning and
passes, so the suite stays green until the baseline is recorded once on a
settled tree (see ``--update`` below).  A corrupt baseline file is fatal.
The fatal conditions are exactly: the baseline is corrupt, or a measurement
falls below the committed baseline beyond the tolerance.

Usage
-----
Check a fresh measurement against the baseline::

    python tools/coverage_ratchet.py

Point the gate at a different Cobertura report (the CI pytest run writes
``coverage.xml``)::

    python tools/coverage_ratchet.py --report path/to/coverage.xml

Raise the baseline after coverage legitimately improved::

    python tools/coverage_ratchet.py --update

``--update`` refuses to *lower* the baseline unless ``--allow-lower`` is
also given; lowering it is an explicit, reviewable decision, never a
side effect.  Exit codes are 0 for pass/update/missing-baseline warning,
1 for a regression, and 2 when the report cannot be read or the committed
baseline is corrupt.
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = REPO_ROOT / "tools" / "coverage_baseline.json"
DEFAULT_REPORT = REPO_ROOT / "coverage.xml"
# Measurement noise absorbed between the baseline machine and CI runners, in
# percentage points.  Keep this small: a genuine regression is usually much
# larger, and the hard floor in pyproject.toml still guards the absolute
# minimum independently of this tolerance.
TOLERANCE = 0.1


class RatchetError(RuntimeError):
    """Raised when the coverage report or baseline cannot be read."""


@dataclass(frozen=True)
class Measurement:
    """One coverage measurement in percent.

    Attributes
    ----------
    line_percent : float
        Covered statement lines as a percentage of valid lines.
    branch_percent : float
        Covered branches as a percentage of valid branches; ``100.0`` when
        the report contains no branchable lines at all.
    """

    line_percent: float
    branch_percent: float


@dataclass(frozen=True)
class Comparison:
    """Outcome of comparing a measurement with the baseline.

    Attributes
    ----------
    regressions : list of str
        Metrics that fell below the baseline beyond the tolerance. Any entry
        fails the gate.
    improvements : list of str
        Metrics that rose above the baseline beyond the tolerance.
    """

    regressions: list[str]
    improvements: list[str]


def parse_report(path: Path) -> Measurement:
    """Extract aggregate line and branch coverage from a Cobertura report.

    Parameters
    ----------
    path : Path
        Cobertura XML file, for example the ``coverage.xml`` written by
        ``pytest --cov-report=xml``.

    Returns
    -------
    Measurement
        Line and branch coverage in percent.

    Raises
    ------
    RatchetError
        If the file is missing, is not valid Cobertura XML, or lacks the
        aggregate counters.
    """
    try:
        # The report is this project's own build artifact produced by the
        # test suite, not untrusted input; defusedxml would be an undeclared
        # dependency for a CI-only tool, so stdlib parsing stays.
        root = ET.parse(path).getroot()  # noqa: S314
    except (OSError, ET.ParseError) as exc:
        message = (
            f"cannot read coverage report {path}: {exc}; "
            "run the test suite with --cov=missingly --cov-branch "
            "--cov-report=xml first"
        )
        raise RatchetError(message) from exc
    if root.tag != "coverage":
        message = f"{path} is not a Cobertura coverage report (root <{root.tag}>)"
        raise RatchetError(message)

    def counter(name: str) -> int:
        value = root.attrib.get(name)
        if value is None:
            message = f"{path}: coverage report has no '{name}' attribute"
            raise RatchetError(message)
        return int(float(value))

    lines_valid = counter("lines-valid")
    lines_covered = counter("lines-covered")
    branches_valid = counter("branches-valid")
    branches_covered = counter("branches-covered")
    if lines_valid <= 0:
        message = f"{path}: coverage report measured zero valid lines"
        raise RatchetError(message)
    line_percent = 100.0 * lines_covered / lines_valid
    branch_percent = (
        100.0 * branches_covered / branches_valid if branches_valid > 0 else 100.0
    )
    return Measurement(line_percent=line_percent, branch_percent=branch_percent)


def compare(measured: Measurement, baseline: Measurement) -> Comparison:
    """Compare a fresh measurement with the recorded baseline.

    Parameters
    ----------
    measured : Measurement
        Coverage measured on the current tree.
    baseline : Measurement
        Coverage recorded in the committed baseline.

    Returns
    -------
    Comparison
        Regressions (fail the gate) and improvements (pass with a hint).
    """
    regressions: list[str] = []
    improvements: list[str] = []
    for label, current, recorded in (
        ("line", measured.line_percent, baseline.line_percent),
        ("branch", measured.branch_percent, baseline.branch_percent),
    ):
        if current < recorded - TOLERANCE:
            regressions.append(
                f"{label} coverage {current:.2f}% is below the baseline "
                f"{recorded:.2f}% (tolerance {TOLERANCE:.2f} points)"
            )
        elif current > recorded + TOLERANCE:
            improvements.append(f"{label} coverage {recorded:.2f}% -> {current:.2f}%")
    return Comparison(regressions=regressions, improvements=improvements)


def dump_baseline(measured: Measurement) -> str:
    """Serialise a measurement as stable, sorted JSON.

    Parameters
    ----------
    measured : Measurement
        Measurement to record.

    Returns
    -------
    str
        JSON text ending in a newline.

    Examples
    --------
    >>> print(dump_baseline(Measurement(95.25, 92.5)), end="")
    {
      "branch_percent": 92.5,
      "line_percent": 95.25
    }
    """
    payload = {
        "line_percent": round(measured.line_percent, 2),
        "branch_percent": round(measured.branch_percent, 2),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def load_baseline(path: Path) -> Measurement:
    """Read a baseline file written by :func:`dump_baseline`.

    Parameters
    ----------
    path : Path
        Baseline JSON file.

    Returns
    -------
    Measurement
        The recorded coverage.

    Raises
    ------
    RatchetError
        If the file is missing or is not a valid baseline.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        message = f"cannot read baseline {path}: {exc}; create it with --update"
        raise RatchetError(message) from exc
    try:
        return Measurement(
            line_percent=float(data["line_percent"]),
            branch_percent=float(data["branch_percent"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        message = f"{path} is not a valid coverage baseline: {exc}"
        raise RatchetError(message) from exc


def _load_baseline_or_none(path: Path) -> tuple:
    """Load a baseline, distinguishing *missing* from *corrupt*.

    Parameters
    ----------
    path : Path
        Baseline JSON file.

    Returns
    -------
    tuple
        ``(measurement, None)`` when the baseline exists and parses,
        ``(None, None)`` when it is missing, or ``(None, error)`` when it
        exists but is corrupt.
    """
    if not path.exists():
        return None, None
    try:
        return load_baseline(path), None
    except RatchetError as exc:
        return None, exc


def format_report(
    measured: Measurement, baseline: Measurement, result: Comparison
) -> str:
    """Render a comparison as the text printed by the gate.

    Parameters
    ----------
    measured : Measurement
        Coverage measured on the current tree.
    baseline : Measurement
        Coverage recorded in the committed baseline.
    result : Comparison
        Outcome of :func:`compare`.

    Returns
    -------
    str
        Multi-line report.
    """
    lines = [
        (
            f"coverage ratchet: line {measured.line_percent:.2f}% "
            f"(baseline {baseline.line_percent:.2f}%), "
            f"branch {measured.branch_percent:.2f}% "
            f"(baseline {baseline.branch_percent:.2f}%)"
        ),
    ]
    lines.extend(f"REGRESSION: {item}" for item in result.regressions)
    lines.extend(f"improved: {item}" for item in result.improvements)
    if result.regressions:
        lines.append(
            "coverage ratchet failed: coverage dropped against "
            "tools/coverage_baseline.json. Add tests for the new or changed "
            "code; do not lower the baseline unless the drop is intentional "
            "and reviewed (then: python tools/coverage_ratchet.py --update "
            "--allow-lower, committed in the same pull request)."
        )
    elif result.improvements:
        lines.append(
            "coverage ratchet passed; coverage went up. Ratchet the baseline "
            "with `python tools/coverage_ratchet.py --update` and commit it."
        )
    else:
        lines.append(
            "coverage ratchet passed: coverage is non-decreasing against "
            "tools/coverage_baseline.json."
        )
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse command-line arguments.

    Parameters
    ----------
    argv : sequence of str or None
        Arguments without the program name; ``None`` reads ``sys.argv``.

    Returns
    -------
    argparse.Namespace
        Parsed options.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT,
        help="Cobertura XML report to measure (default: coverage.xml)",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="rewrite tools/coverage_baseline.json from the current measurement",
    )
    parser.add_argument(
        "--allow-lower",
        action="store_true",
        help="with --update, permit rewriting the baseline to a lower value",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ratchet.

    Parameters
    ----------
    argv : sequence of str or None
        Command-line arguments; ``None`` reads ``sys.argv``.

    Returns
    -------
    int
        0 when the gate passes, the baseline was updated, or the baseline is
        not committed yet (warning), 1 on regression, 2 when the report
        cannot be read or the committed baseline is corrupt.
    """
    args = _parse_args(argv)
    try:
        measured = parse_report(args.report)
    except RatchetError as exc:
        print(f"coverage ratchet: {exc}", file=sys.stderr)
        return 2
    if args.update:
        return _run_update(measured, allow_lower=args.allow_lower)
    baseline, baseline_error = _load_baseline_or_none(BASELINE_PATH)
    if baseline is None:
        if baseline_error is not None:
            print(f"coverage ratchet: {baseline_error}", file=sys.stderr)
            return 2
        print(
            "coverage ratchet: WARNING — "
            "tools/coverage_baseline.json is not committed yet, so the "
            "non-decreasing coverage floor is not enforced. Record it "
            "once on a settled tree with `python tools/"
            "coverage_ratchet.py --update` and commit the file (measured "
            "now: line "
            f"{measured.line_percent:.2f}%, branch "
            f"{measured.branch_percent:.2f}%)."
        )
        return 0
    result = compare(measured, baseline)
    print(format_report(measured, baseline, result))
    return 1 if result.regressions else 0


def _run_update(measured: Measurement, *, allow_lower: bool) -> int:
    """Rewrite the baseline from ``measured``.

    Parameters
    ----------
    measured : Measurement
        Coverage measured on the current tree.
    allow_lower : bool
        When False, refuse to rewrite the baseline to a lower value.

    Returns
    -------
    int
        0 when the baseline was written, 1 when a lowering was refused.
    """
    baseline, baseline_error = _load_baseline_or_none(BASELINE_PATH)
    if baseline_error is not None:
        print(
            f"coverage ratchet: {baseline_error}; --update overwrites the corrupt file"
        )
    if (
        baseline is not None
        and not allow_lower
        and (
            measured.line_percent < baseline.line_percent - TOLERANCE
            or measured.branch_percent < baseline.branch_percent - TOLERANCE
        )
    ):
        print(
            "coverage ratchet: --update would LOWER the baseline "
            f"(line {baseline.line_percent:.2f}% -> "
            f"{measured.line_percent:.2f}%, branch "
            f"{baseline.branch_percent:.2f}% -> "
            f"{measured.branch_percent:.2f}%). Re-run with "
            "--allow-lower only if this drop is intentional and "
            "reviewed.",
            file=sys.stderr,
        )
        return 1
    BASELINE_PATH.write_text(dump_baseline(measured), encoding="utf-8")
    print(f"coverage ratchet: baseline written to {BASELINE_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
