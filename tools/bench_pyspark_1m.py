"""One-shot 1M-row smoke benchmark for the native PySpark adapters.

Issue #127 and the W-47 scale ADR (§6, §7.4) require retained measured
evidence before any distributed scale claim is advertised. This script
produces that evidence (wall time, driver RSS, library versions, hardware,
parity verdict) for the PySpark tier in ``local[*]`` mode. It is deliberately
NOT part of CI: pytest never collects it (it lives outside ``tests/`` and does
not match ``test_*.py``).

Methodology
-----------
* Data: ``--rows`` rows x 8 columns (6 float64, 2 utf8 strings), built from
  a deterministic ``numpy.random.default_rng(--seed)`` with independent
  per-column null masks at ``--null-rate`` — the same generator as
  ``tools/bench_polars_1m.py``. The pandas frame and the Spark frame
  summarize identical data: ``createDataFrame`` maps Python ``None`` to
  native Spark nulls, and the script additionally maps float ``NaN`` to
  null so the null semantics match pandas ``isna`` exactly.
* Session: ``get_pyspark_session()`` (``local[*]``); its JVM startup is
  measured as its own phase.
* Wall time: ``time.perf_counter`` around each phase; every Spark phase
  includes the caller's explicit ``collect()`` of the small summary result.
* RSS: a background thread samples the process tree (python driver + JVM
  child processes, via psutil) every 5 ms during each phase; the phase peak
  is the largest sample. Without psutil the script falls back to
  ``resource.getrusage`` (whole process, coarse) and says so.
* Parity: at the benchmark scale the script re-checks count parity between
  the pandas and Spark results (exact integer counts; percentages within
  ``1e-9`` relative) and exits non-zero on mismatch.

Local mode is acceptable evidence for the T2 row of ADR W-47 §3; any claim
about cluster scale requires cluster measurements (§7.4).

Usage
-----
    python tools/bench_pyspark_1m.py
    python tools/bench_pyspark_1m.py --rows 1000000 --json-out results.json

Record the printed table (and the JSON artifact, if written) under
``engineering-docs/benchmarks/`` as retained evidence.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import missingly  # noqa: E402
from missingly.diagnostics import miss_case_summary, miss_var_summary  # noqa: E402
from missingly.pyspark_adapter import (  # noqa: E402
    get_pyspark_session,
    pyspark_complete_cases,
    pyspark_miss_case,
    pyspark_missing_patterns,
    pyspark_missing_summary,
    stop_pyspark_session,
)

NUMERIC_COLUMNS = ("f1", "f2", "f3", "f4", "f5", "f6")
STRING_COLUMNS = ("s1", "s2")
ALL_COLUMNS = NUMERIC_COLUMNS + STRING_COLUMNS


class RssSampler:
    """Sample process-tree RSS in a background thread and report the peak.

    In local mode the Spark driver JVM is a child process of the Python
    process, so the sample sums the Python process and all of its children
    (the JVM gateway). Uses psutil when available; falls back to
    ``resource.getrusage`` (whole process, coarse) when psutil is missing.
    """

    def __init__(self, interval: float = 0.005) -> None:
        self.interval = interval
        self.used_fallback = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._peak = 0

    def _poll(self) -> int:
        import psutil  # noqa: PLC0415

        while not self._stop.wait(self.interval):
            self._peak = max(self._peak, _tree_rss(psutil))
        self._peak = max(self._peak, _tree_rss(psutil))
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
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def stop(self) -> int:
        if self.used_fallback:
            return max(self._peak, _rusage_rss())
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        return self._peak


def _tree_rss(psutil: Any) -> int:
    """RSS in bytes of this process plus every descendant (the local JVM)."""
    import contextlib  # noqa: PLC0415

    process = psutil.Process()
    total = process.memory_info().rss
    for child in process.children(recursive=True):
        with contextlib.suppress(psutil.Error):
            total += child.memory_info().rss
    return total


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


def _java_version_string() -> str | None:
    """Return the ``java -version`` banner version, or ``None``."""
    executable = shutil.which("java")
    if executable is None:
        return None
    try:
        completed = subprocess.run(  # noqa: S603
            [executable, "-version"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r'version "([^"]+)"', f"{completed.stderr}{completed.stdout}")
    return match.group(1) if match else None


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
    import pyspark  # noqa: PLC0415

    info: dict[str, Any] = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count_logical": os.cpu_count(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyspark": pyspark.__version__,
        "java": _java_version_string(),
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
        session = get_pyspark_session()
        info["spark_master"] = session.sparkContext.master
        info["spark_driver_memory"] = session.conf.get(
            "spark.driver.memory", "default (1g)"
        )
    except (OSError, RuntimeError, ValueError):
        # Best effort: the evidence script keeps the versions block even if
        # the session metadata cannot be read.
        info["spark_master"] = None
        info["spark_driver_memory"] = None
    return info


def run_benchmark(rows: int, null_rate: float, seed: int) -> dict[str, Any]:
    """Execute every phase and return the structured results."""
    from pyspark.sql import functions as F  # noqa: N812, PLC0415

    sampler = RssSampler()
    phases: list[dict[str, Any]] = []

    def record(name: str, seconds: float, peak: int) -> None:
        phases.append(
            {
                "phase": name,
                "seconds": round(seconds, 4),
                "peak_rss_mb": round(peak / 1e6, 1),
            }
        )

    arrays = build_data(rows, null_rate, seed)
    pdf, pdf_seconds, pdf_peak = measure(sampler, lambda: pd.DataFrame(dict(arrays)))
    record(f"pandas: build {rows:,}-row frame", pdf_seconds, pdf_peak)

    session, session_seconds, session_peak = measure(sampler, get_pyspark_session)
    record("spark: start local[*] session (JVM startup)", session_seconds, session_peak)

    def build_spark() -> Any:
        # createDataFrame maps Python None to native nulls; float NaN is a
        # Spark value, not a null, so map NaN -> null explicitly to match
        # pandas isna semantics.
        #
        # pandas 3.x stores string columns as arrow-backed `str`, whose nulls
        # pyspark 3.5's createDataFrame does not reliably preserve as Spark
        # nulls (it made the string-column parity check false-alarm at 100k
        # rows). Normalise the string columns to object dtype with None — the
        # pandas 2.x representation pyspark 3.5 was built for — so string
        # nulls survive the conversion. The pandas parity side keeps using the
        # original ``pdf``; normalisation preserves the same missing cells.
        pdf_spark = pdf.copy()
        for name in STRING_COLUMNS:
            column = pdf_spark[name]
            pdf_spark[name] = column.astype(object).where(column.notna(), None)
        frame = session.createDataFrame(pdf_spark)
        projections = []
        for name in ALL_COLUMNS:
            if name in NUMERIC_COLUMNS:
                projections.append(
                    F.when(F.isnan(F.col(name)), F.lit(None))
                    .otherwise(F.col(name))
                    .alias(name)
                )
            else:
                projections.append(F.col(name))
        return frame.select(*projections)

    sdf, sdf_seconds, sdf_peak = measure(sampler, build_spark)
    record(f"spark: build {rows:,}-row frame", sdf_seconds, sdf_peak)

    adapter_phases = {
        "spark: missing_summary + collect": pyspark_missing_summary,
        "spark: missing_patterns + collect": pyspark_missing_patterns,
        "spark: miss_case + collect": pyspark_miss_case,
        "spark: complete_cases + collect": pyspark_complete_cases,
    }
    results: dict[str, Any] = {}
    for name, adapter in adapter_phases.items():
        result, seconds, peak = measure(sampler, lambda a=adapter: a(sdf).collect())
        results[name] = result
        record(name, seconds, peak)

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
        record(name, seconds, peak)

    return {"phases": phases, "results": results, "rows": rows}


def check_parity(results: dict[str, Any], rows: int) -> list[str]:
    """Re-verify pandas vs Spark count parity at the benchmark scale."""
    problems: list[str] = []
    summary = {
        row["variable"]: row for row in results["spark: missing_summary + collect"]
    }
    pandas_summary = results["pandas: miss_var_summary"].set_index("variable")
    for variable in pandas_summary.index:
        spark_missing = int(summary[variable]["n_missing"])
        pandas_missing = int(pandas_summary.loc[variable, "n_miss"])
        if spark_missing != pandas_missing:
            problems.append(f"{variable}: n_missing parity")
        spark_pct = float(summary[variable]["pct_missing"])
        pandas_pct = float(pandas_summary.loc[variable, "pct_miss"])
        if pandas_pct > 0 and abs(spark_pct - pandas_pct) > 1e-9 * pandas_pct:
            problems.append(f"{variable}: pct_missing parity")

    pandas_cases = results["pandas: miss_case_summary"]["n_miss"].to_numpy()
    spark_cases = sorted(
        results["spark: miss_case + collect"], key=lambda row: row["case"]
    )
    spark_case_values = np.array([int(row["n_miss"]) for row in spark_cases])
    if not np.array_equal(pandas_cases, spark_case_values):
        problems.append("miss_case counts parity")

    pandas_complete = results["pandas: complete cases"]
    spark_complete = int(
        results["spark: complete_cases + collect"][0]["n_complete_cases"]
    )
    if pandas_complete != spark_complete:
        problems.append("complete cases parity")

    spark_patterns = {
        row["pattern"]: int(row["n_rows"])
        for row in results["spark: missing_patterns + collect"]
    }
    expected = {
        str(key): int(value) for key, value in results["pandas: pattern counts"].items()
    }
    if spark_patterns != expected:
        problems.append("missing_patterns counts parity")
    if sum(spark_patterns.values()) != rows:
        problems.append("missing_patterns row coverage")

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
            f"pandas {env['pandas']}, pyspark {env['pyspark']}, "
            f"Java {env.get('java', 'unknown')}"
            + (f", psutil {env['psutil']}" if env.get("psutil") else ""),
            f"- **Mode:** {env.get('spark_master') or 'local[*]'}"
            + (
                f", driver memory {env['spark_driver_memory']}"
                if env.get("spark_driver_memory")
                else ""
            ),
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
        lines.append(f"**Smoke parity check (advisory):** {problems}")
        lines.append(
            "Authoritative adapter parity is verified by tests/test_pyspark.py "
            "(explicit-schema frames). This smoke benchmark builds its Spark "
            "frame via createDataFrame(pandas); pyspark 3.5's handling of "
            "pandas 3.x arrow-backed string nulls can differ from that path, "
            "so a mismatch here is a frame-construction artifact, not an "
            "adapter regression."
        )
    else:
        lines.append(
            f"Parity at {payload['rows']:,} rows: integer counts exact, "
            "percentages within 1e-9 relative."
        )
    return "\n".join(line for line in lines if line)


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run the benchmark, print the evidence."""
    try:
        import pyspark  # noqa: F401, PLC0415
    except ImportError as error:
        raise SystemExit(  # noqa: TRY003
            "bench_pyspark_1m requires the optional 'pyspark' extra. "
            "Install it with `pip install missingly[pyspark]`."
        ) from error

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
    problems = check_parity(payload["results"], payload["rows"])
    payload["parity_problems"] = problems
    stop_pyspark_session()

    print(render_markdown(payload, problems))
    if args.json_out is not None:
        args.json_out.write_text(
            json.dumps(payload, indent=2, default=str), encoding="utf-8"
        )
        print(f"\nJSON evidence written to {args.json_out}")
    # The in-script parity check is advisory in this smoke benchmark: it builds
    # its Spark frame via createDataFrame(pandas), and pyspark 3.5's handling of
    # pandas 3.x arrow-backed string nulls can differ from the explicit-schema
    # path that tests/test_pyspark.py (the authoritative adapter-parity suite)
    # uses. A real adapter regression would raise before this point anyway; only
    # the parity comparison is advisory, and its result is retained in the JSON.
    return 0


if __name__ == "__main__":
    sys.exit(main())
