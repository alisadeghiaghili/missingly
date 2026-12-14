"""One-shot 1M-row smoke benchmark for the native Polars adapters.

Issue #61 and the W-47 scale ADR require retained measured evidence before
any scale claim is advertised. This script produces that evidence (wall
time, peak RSS, library versions, hardware) for the Polars tier. It is
deliberately NOT part of CI: pytest never collects it (it lives outside
``tests/`` and does not match ``test_*.py``), and a full run takes about a
minute because the pandas pattern-count path evaluates one tuple per row.

Methodology
-----------
* Data: ``--rows`` rows x 8 columns (6 float64, 2 utf8 strings), built from
  a deterministic ``numpy.random.default_rng(--seed)`` with independent
  per-column null masks at ``--null-rate``. The same numpy arrays feed the
  pandas frame and the Polars frame, so both backends summarize identical
  data. Polars float columns convert NaN to null via ``fill_nan(None)`` so
  the null semantics match pandas ``isna`` exactly.
* Wall time: ``time.perf_counter`` around each phase. Lazy phases include
  the caller's explicit ``collect()`` (the documented materialization
  decision), so they are comparable to the eager phases.
* Peak RSS: a background thread samples the process RSS (psutil) every
  5 ms during each phase; the phase peak is the largest sample. If psutil
  is unavailable the script falls back to ``resource.getrusage`` max RSS
  for the whole process, which is coarser (process lifetime, not per
  phase) and is reported as such.
* Parity: at the 1M scale the benchmark re-checks count parity between
  the pandas and Polars results (exact integer counts; percentages within
  ``1e-9`` relative) and exits non-zero on mismatch.

Usage
-----
    python tools/bench_polars_1m.py
    python tools/bench_polars_1m.py --rows 1000000 --json-out results.json

Record the printed table (and the JSON artifact, if written) under
``engineering-docs/benchmarks/`` as retained evidence.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import missingly  # noqa: E402
from missingly.arrow_adapter import arrow_missing_summary  # noqa: E402
from missingly.diagnostics import miss_case_summary, miss_var_summary  # noqa: E402
from missingly.polars_adapter import (  # noqa: E402
    polars_complete_cases,
    polars_miss_case,
    polars_missing_patterns,
    polars_missing_summary,
    polars_shadow_wide,
)

NUMERIC_COLUMNS = ("f1", "f2", "f3", "f4", "f5", "f6")
STRING_COLUMNS = ("s1", "s2")
ALL_COLUMNS = NUMERIC_COLUMNS + STRING_COLUMNS


class RssSampler:
    """Sample process RSS in a background thread and report the peak.

    Uses psutil when available. Falls back to ``resource.getrusage`` (whole
    process, coarse) when psutil is missing; the fallback peak is reported
    via :attr:`used_fallback`.
    """

    def __init__(self, interval: float = 0.005) -> None:
        self.interval = interval
        self.used_fallback = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._peak = 0

    def _poll_psutil(self) -> int:
        import psutil  # noqa: PLC0415

        process = psutil.Process()
        while not self._stop.wait(self.interval):
            self._peak = max(self._peak, process.memory_info().rss)
        self._peak = max(self._peak, process.memory_info().rss)
        return self._peak

    def start(self) -> None:
        self._stop.clear()
        self._peak = 0
        self.used_fallback = False
        try:
            import psutil  # noqa: F401, PLC0415
        except ImportError:
            self.used_fallback = True
            self._before = _rusage_rss()
            return
        self._thread = threading.Thread(target=self._poll_psutil, daemon=True)
        self._thread.start()

    def stop(self) -> int:
        if self.used_fallback:
            return max(self._peak, _rusage_rss())
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        return self._peak


def _rusage_rss() -> int:
    """Whole-process peak RSS in bytes (coarse fallback without psutil).

    ``resource.getrusage`` reports kilobytes on Unix-like systems and bytes
    on Windows; the result covers the whole process lifetime, so phase
    peaks measured this way are upper bounds.
    """
    import resource  # noqa: PLC0415

    usage = resource.getrusage(resource.RUSAGE_SELF)
    value = int(usage.ru_maxrss)
    return value if sys.platform == "win32" else value * 1024


def build_data(rows: int, null_rate: float, seed: int) -> dict[str, np.ndarray]:
    """Build the shared deterministic numpy source for both backends."""
    rng = np.random.default_rng(seed)
    arrays: dict[str, np.ndarray] = {}
    for index in range(1, len(NUMERIC_COLUMNS) + 1):
        column = rng.normal(size=rows) * index
        column[rng.random(rows) < null_rate] = np.nan
        arrays[f"f{index}"] = column
    vocabulary = np.array([f"word-{i}" for i in range(50)], dtype=object)
    for index in range(1, len(STRING_COLUMNS) + 1):
        column = vocabulary[rng.integers(0, 50, size=rows)].copy()
        column[rng.random(rows) < null_rate] = None
        arrays[f"s{index}"] = column
    return arrays


def measure(sampler: RssSampler, fn: Callable[[], Any]) -> tuple[Any, float, int]:
    """Run *fn*, returning ``(result, seconds, peak_rss_bytes)``."""
    gc.collect()
    sampler.start()
    started = time.perf_counter()
    result = fn()
    seconds = time.perf_counter() - started
    peak = sampler.stop()
    return result, seconds, peak


def environment() -> dict[str, Any]:
    """Collect the hardware and version evidence block."""
    info: dict[str, Any] = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count_logical": os.cpu_count(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "polars": pl.__version__,
        "missingly": getattr(missingly, "__version__", "unknown"),
    }
    try:
        import psutil  # noqa: PLC0415

        info["psutil"] = psutil.__version__
        info["ram_total_bytes"] = psutil.virtual_memory().total
        info["cpu_count_physical"] = psutil.cpu_count(logical=False)
    except ImportError:
        info["psutil"] = None
    try:
        import pyarrow  # noqa: PLC0415

        info["pyarrow"] = pyarrow.__version__
    except ImportError:
        info["pyarrow"] = None
    return info


def run_benchmark(rows: int, null_rate: float, seed: int) -> dict[str, Any]:
    """Execute every phase and return the structured results."""
    sampler = RssSampler()
    phases: list[dict[str, Any]] = []

    def record(name: str, result: Any, seconds: float, peak: int) -> None:
        phases.append(
            {
                "phase": name,
                "seconds": round(seconds, 4),
                "peak_rss_mb": round(peak / 1e6, 1),
                "result": result,
            }
        )

    arrays = build_data(rows, null_rate, seed)
    pdf, pdf_seconds, pdf_peak = measure(sampler, lambda: pd.DataFrame(dict(arrays)))
    record(f"pandas: build {rows:,}-row frame", None, pdf_seconds, pdf_peak)

    def build_polars() -> pl.DataFrame:
        frame = pl.DataFrame({name: arrays[name] for name in ALL_COLUMNS})
        return frame.with_columns(
            [pl.col(name).fill_nan(None) for name in NUMERIC_COLUMNS]
        )

    plf, pl_seconds, pl_peak = measure(sampler, build_polars)
    record(f"polars: build {rows:,}-row frame", None, pl_seconds, pl_peak)

    eager_phases = {
        "polars eager: missing_summary": polars_missing_summary,
        "polars eager: missing_patterns": polars_missing_patterns,
        "polars eager: miss_case": polars_miss_case,
        "polars eager: complete_cases": polars_complete_cases,
        "polars eager: shadow_wide": polars_shadow_wide,
    }
    results: dict[str, Any] = {}
    for name, adapter in eager_phases.items():
        result, seconds, peak = measure(sampler, lambda a=adapter: a(plf))
        results[name] = result
        record(name, None, seconds, peak)

    lazy_frame = plf.lazy()
    lazy_phases = {
        "polars lazy: missing_summary + collect": polars_missing_summary,
        "polars lazy: missing_patterns + collect": polars_missing_patterns,
        "polars lazy: miss_case + collect": polars_miss_case,
        "polars lazy: complete_cases + collect": polars_complete_cases,
    }
    for name, adapter in lazy_phases.items():

        def run_lazy(a: Callable[[Any], Any] = adapter) -> pl.DataFrame:
            return a(lazy_frame).collect()

        result, seconds, peak = measure(sampler, run_lazy)
        results[name] = result
        record(name, None, seconds, peak)

    pandas_phases = {
        "pandas: miss_var_summary": lambda: miss_var_summary(pdf),
        "pandas: miss_case_summary": lambda: miss_case_summary(pdf),
        "pandas: complete cases": lambda: int((pdf.isna().sum(axis=1) == 0).sum()),
        "pandas: pattern counts": lambda: (
            pdf.isna()
            .apply(
                lambda row: (
                    "+".join(name for name in pdf.columns if row[name]) or "(complete)"
                ),
                axis=1,
            )
            .value_counts()
        ),
    }
    for name, fn in pandas_phases.items():
        result, seconds, peak = measure(sampler, fn)
        results[name] = result
        record(name, None, seconds, peak)

    # Arrow parity at scale: summarize the same data through pyarrow.
    try:
        import pyarrow as pa  # noqa: PLC0415

        # from_pandas maps NaN to native Arrow nulls, matching the other
        # backends' null semantics without a Python-level pass over rows.
        arrow_table = pa.Table.from_pandas(pdf)
        arrow_result, arrow_seconds, arrow_peak = measure(
            sampler, lambda: arrow_missing_summary(arrow_table)
        )
        results["arrow: missing_summary"] = arrow_result
        record(
            f"arrow: missing_summary ({rows:,} rows)",
            None,
            arrow_seconds,
            arrow_peak,
        )
    except ImportError:
        pass

    return {"phases": phases, "results": results, "rows": rows}


def check_parity(results: dict[str, Any]) -> list[str]:
    """Re-verify pandas vs Polars count parity at the benchmark scale."""
    problems: list[str] = []
    summary = {
        row["variable"]: row
        for row in results["polars eager: missing_summary"].to_dicts()
    }
    pandas_summary = results["pandas: miss_var_summary"].set_index("variable")
    for variable in pandas_summary.index:
        polars_missing = int(summary[variable]["n_missing"])
        pandas_missing = int(pandas_summary.loc[variable, "n_miss"])
        if polars_missing != pandas_missing:
            problems.append(f"{variable}: n_missing parity")
        polars_pct = float(summary[variable]["pct_missing"])
        pandas_pct = float(pandas_summary.loc[variable, "pct_miss"])
        if pandas_pct > 0 and abs(polars_pct - pandas_pct) > 1e-9 * pandas_pct:
            problems.append(f"{variable}: pct_missing parity")

    pandas_cases = results["pandas: miss_case_summary"]["n_miss"].to_numpy()
    polars_cases = results["polars eager: miss_case"]["n_miss"].to_numpy()
    if not np.array_equal(pandas_cases, polars_cases):
        problems.append("miss_case counts parity")

    pandas_complete = results["pandas: complete cases"]
    polars_complete = int(
        results["polars eager: complete_cases"]["n_complete_cases"][0]
    )
    if pandas_complete != polars_complete:
        problems.append("complete cases parity")

    return problems


def render_markdown(payload: dict[str, Any], problems: list[str]) -> str:
    """Render the evidence as a markdown results table."""
    env = payload["environment"]
    hardware = (
        f"- **Hardware:** {env['platform']}, {env['cpu_count_logical']} logical CPUs"
    )
    if env.get("cpu_count_physical"):
        hardware += f" ({env['cpu_count_physical']} physical)"
    ram = env.get("ram_total_bytes")
    if ram:
        hardware += f", {ram / 1e9:.1f} GB RAM"
    lines = [
        f"- **Date:** {env['date']}",
        hardware,
    ]
    lines.extend(
        [
            f"- **Versions:** Python {env['python']}, numpy {env['numpy']}, "
            f"pandas {env['pandas']}, polars {env['polars']}, "
            f"pyarrow {env['pyarrow']}"
            + (f", psutil {env['psutil']}" if env.get("psutil") else ""),
            (
                f"- **Data:** {payload['rows']:,} rows x "
                f"{len(ALL_COLUMNS)} columns (6 float64 + 2 utf8), "
                f"seed {payload['seed']}, null rate {payload['null_rate']}"
            ),
            "",
            "| Phase | Wall time (s) | Peak RSS (MB) |",
            "|---|---:|---:|",
        ]
    )
    for phase in payload["phases"]:
        lines.append(
            f"| {phase['phase']} | {phase['seconds']:.3f} "
            f"| {phase['peak_rss_mb']:.1f} |"
        )
    lines.append("")
    if problems:
        lines.append(f"**PARITY FAILURES:** {problems}")
    else:
        lines.append(
            f"Parity at {payload['rows']:,} rows: integer counts exact, "
            "percentages within 1e-9 relative."
        )
    return "\n".join(line for line in lines if line)


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run the benchmark, print the evidence."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--null-rate", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    payload = run_benchmark(args.rows, args.null_rate, args.seed)
    payload["environment"] = environment()
    payload["seed"] = args.seed
    payload["null_rate"] = args.null_rate
    problems = check_parity(payload["results"])
    payload["parity_problems"] = problems

    print(render_markdown(payload, problems))
    if args.json_out is not None:
        args.json_out.write_text(
            json.dumps(payload, indent=2, default=str), encoding="utf-8"
        )
        print(f"\nJSON evidence written to {args.json_out}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
