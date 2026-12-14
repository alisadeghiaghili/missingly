# 1M-row smoke benchmark — native PySpark adapters (issue #127)

**PENDING — NOT YET MEASURED.** · Methodology fixed in
[ADR W-47](../adr/W-47-scale-adapters.md) §6/§7.4 ·
Script: [`tools/bench_pyspark_1m.py`](../../tools/bench_pyspark_1m.py) ·
Machine-readable evidence:
[`2026-12-pyspark-1m.json`](2026-12-pyspark-1m.json) (to be written by the
first successful run)

## Status

This artifact records the T2 (PySpark) row of the ADR W-47 §3 scale table.
Per the evidence policy, **no distributed scale claim may be advertised from
this page until a successful run replaces this notice** with the measured
table, versions, hardware and parity verdict. The implementing session could
not execute the benchmark locally: the working environment is a Java 8 JRE
(compatible only with the `pyspark>=3.5,<4` range, not with pyspark 4.x,
which requires Java 17), and the `pyspark>=3.5,<4` wheel download stalled at
0 bytes for over 15 minutes on the available network (the implementing
session's own `pip install "pyspark>=3.5,<4"` attempt and an earlier unpinned
`pip install pyspark` attempt, which resolved to the out-of-scope pyspark
4.x, both failed to produce an installable 3.5.x environment within the
time budget). The numbers below are therefore intentionally absent —
fabricating them would violate ADR W-47 §6. The Spark adapter tests are
nevertheless verified locally through their clean-skip path (13 skipped with
an explicit reason, 4 import-guard/registry tests passed), and the
`.github/workflows/spark.yml` CI job is the execution venue for the full
Spark test suite, the module doctests and a 100k-row local-mode smoke
benchmark on every change to the adapter surface.

## How to produce the evidence

On any machine with Java 8, 11 or 17 and the extra installed:

```bash
pip install -e '.[test,pyspark]'
python tools/bench_pyspark_1m.py --rows 1000000 --seed 20261214 \
    --json-out engineering-docs/benchmarks/2026-12-pyspark-1m.json
```

The script prints the retained markdown table (date, hardware, versions,
mode, per-phase wall time and driver-process-tree RSS) and exits non-zero if
pandas ↔ Spark parity at this scale fails (exact integer counts; percentages
within 1e-9 relative). Replace the "Results" section of this document with
the printed table, state the mode honestly (`local[*]` is acceptable
evidence for the T2 row; cluster claims require cluster measurements), and
commit the JSON next to this file.

The CI job `.github/workflows/spark.yml` runs a 100k-row local-mode smoke
benchmark on every change to the adapter surface and retains its JSON as a
workflow artifact; that artifact is a smoke check, not a substitute for the
retained 1M-row evidence above.

## Planned methodology (fixed by the script)

- **Data:** 1,000,000 rows × 8 columns (6 float64 + 2 utf8 strings),
  `numpy.random.default_rng(20261214)`, independent per-column null masks at
  a 10% null rate — the same generator as
  [`2026-12-polars-1m.md`](2026-12-polars-1m.md). The pandas frame and the
  Spark frame summarize identical data; float `NaN` is mapped to native
  Spark nulls so the null semantics match pandas `isna` exactly.
- **Session:** `get_pyspark_session()` (`local[*]`); JVM startup is measured
  as its own phase.
- **Wall time:** `time.perf_counter` around each phase, single run per phase
  (smoke benchmark, not a precision measurement); every Spark phase includes
  the caller's explicit `collect()` of the small summary result.
- **RSS:** a background thread samples the python driver process **plus its
  child processes** (the local-mode driver JVM) every 5 ms; the reported
  value is the process-tree peak during the phase window.
- **Parity:** the script re-verifies pandas ↔ Spark agreement at this scale
  and exits non-zero on mismatch.