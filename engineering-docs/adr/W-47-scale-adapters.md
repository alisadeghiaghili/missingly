# W-47 — Scale adapters: Polars now, distributed summary tiers later

**2026-12-14** · Status: accepted (scope-fixing for issue #127) ·
Refs #40, #61, #127 · Repository: `missingly` `main`

## 1. Context

`missingly` is a pandas library. Issue #127 asks for the ability to handle
"very large data" and package speed, proposing a move toward Polars and
PySpark/Dask using the out-of-core-backend and scale-tier pattern of the
veridist ADRs, with dependencies as lazy extras. Issue #61 (P1, R5) scopes
the first step: capability-based large-data adapters with numerical parity
and memory-budget tests — optional Polars/Arrow adapters, an execution
policy with explicit materialization behavior, 1M smoke benchmarks, and
cross-backend parity fixtures.

Two problems motivate the record. First, without a tier definition, every
"we support big data" claim is unfalsifiable; the project needs a policy
that ties scale claims to retained measured evidence. Second, issue #127 as
filed leaves the distributed scope open ("pyspark optional extra (and dask
if the ADR keeps it)"), which would let a later implementation drift into
imputation engines or unbounded adapter surface. This ADR fixes both.

## 2. Decision

Three decisions, in priority order:

1. **Polars is the in-process scale tier, now.** Polars ships as the lazy
   `polars` extra (`polars>=1.0.0`) with the adapter module
   `missingly/polars_adapter.py`: lazy-preserving one-pass summary adapters,
   a capability registry (`polars_capabilities()`), an explicit
   materialization policy (nothing materializes implicitly; `collect()` is
   the caller's decision), native-null-only counting, and an actionable
   `ImportError` when the extra is absent. Executed by issue #61; measured
   evidence in
   [`engineering-docs/benchmarks/2026-12-polars-1m.md`](../benchmarks/2026-12-polars-1m.md).
2. **PySpark is the designated distributed tier, deferred.** Issue #127
   implements distributed *summary* adapters behind a `pyspark` extra under
   the boundaries of §4 and the deliverables of §7. It is not started by
   #61 and must not ship before its own benchmark evidence exists (§6).
3. **Dask is not adopted as a tier.** Rejected for v1: Dask's differentiator
   is single-machine multi-core execution with a distributed scheduler, and
   that niche is already covered in-process by Polars (multi-core, lazy,
   lower overhead, no scheduler to operate). Carrying a second distributed
   extra would double the parity and evidence surface for a tier users can
   reach with Polars at smaller scale and Spark beyond it. Dask is revisited
   only if a concrete user need appears that Polars and Spark both fail
   (e.g. interactive notebooks that already standardize on Dask collections).

Arrow is not a scale tier: `pyarrow` is the interchange format for large
columnar data. `missingly/arrow_adapter.py` provides a one-pass
`arrow_missing_summary` mirroring the Polars summary; it has no lazy
execution tier because Arrow tables are in-memory containers.

## 3. Scale tiers

| Tier | Engine | Install | Data scale (guidance) | Operations | Materialization | Status |
|---|---|---|---|---|---|---|
| T0 | pandas | core dependency | 10⁵–10⁷ rows in RAM | full API: imputation (MICE/FCS, PMM, hot-deck, …), diagnostics, visualisation | in-memory by definition | shipped |
| T1 | Polars | `[polars]` extra | 10⁷–10⁹ rows; lazy/out-of-core via scans | summary/diagnostic adapters (§4); capability registry | explicit `collect()` only | shipped by #61; evidence: [2026-12-polars-1m](../benchmarks/2026-12-polars-1m.md) |
| T1.5 | Arrow (pyarrow) | user-installed `pyarrow` | in-memory columnar interchange | one-pass summary mirroring T1 | n/a (in-memory) | shipped by #61 |
| T2 | PySpark | future `[pyspark]` extra | 10⁹+ rows, cluster | summary/diagnostic adapters only (§4, §7) | `collect()` of small summaries | scoped by this ADR (#127); no evidence yet |
| — | Dask | not adopted | — | — | — | rejected (§2.3) |

Scale guidance is a planning heuristic, not a claim; only measured evidence
(§6) turns a row of this table into an advertiseable capability.

## 4. Boundaries: summaries now, iterative engines stay in T0/T1

**Distributed tiers (T2) are summary/diagnostic adapters only.** Permitted
operations are one-pass or diagnostic computations over distributed frames:
per-variable missingness summaries, per-row (case) missing counts,
missingness-pattern counts, complete-case counts, and nullity aggregates.

**Iterative engines stay in the pandas/Polars tier for v1.** MICE/FCS, PMM,
and the other iterative imputers require repeated full-frame state,
row-level random access, and model refits per iteration — workloads that do
not map cleanly onto Spark's DataFrame transformations and would force a
parity surface far beyond what this project can evidence. They remain T0
(pandas) features, with T1 (Polars) available for single-machine speed;
moving them to a distributed tier is explicitly out of scope until an ADR
amends this section with measured evidence.

**Boundary rule for contributors:** an adapter that needs to hold more than
one pass over the full frame in memory or to mutate rows belongs to T0/T1;
T2 adapters must be expressible as a bounded number of transformations plus
one small `collect()`.

## 5. Dependency policy

Every optional backend follows the pattern established by
`missingly/polars_adapter.py`:

1. **Lazy extras.** The backend is declared in `[project.optional-dependencies]`
   (`polars>=1.0.0` today; `pyspark>=3.5` expected for #127) and is never a
   core dependency.
2. **Lazy import at the boundary.** The module never imports the backend at
   module import time; a private `_require_<backend>()` helper imports it at
   call time. Importing `missingly` must not pull in Polars, PySpark, or
   Arrow (`tests/test_import_side_effects.py` guards this).
3. **Actionable typed `ImportError`.** The helper raises
   `ImportError("… requires the optional '<extra>' extra. Install it with
   `pip install missingly[<extra>]`.")` chained from the original error —
   the message names the failing adapter and the exact install command.
4. **Typed rejection of foreign frames.** Adapters accept only native frames
   of their backend and raise `TypeError` naming the accepted types for
   pandas/foreign inputs, never converting implicitly.
5. **Clean test skips.** Test modules use
   `pytest.importorskip("<backend>")` so the suite is green without the
   extra installed.

## 6. Benchmark-evidence policy

No scale claim is advertised in package documentation, release notes, or
the README before the relevant measured evidence exists, in the veridist
ADR-0005 style:

- a runnable script under `tools/` (never collected by pytest, never in CI
  by default) that builds the stated dataset and measures the stated
  operations;
- a retained artifact under `engineering-docs/benchmarks/` recording
  methodology, wall time, peak RSS, library versions, hardware (CPU, RAM),
  and the raw machine-readable JSON produced by the script;
- parity verification at the benchmark scale (integer counts exact;
  percentages within a documented tolerance).

The first such artifact is
[`engineering-docs/benchmarks/2026-12-polars-1m.md`](../benchmarks/2026-12-polars-1m.md)
with its JSON alongside. Any claim of the form "handles N rows" or "X×
faster at scale" must link an artifact covering that N and that operation.
Stale evidence is re-measured, not re-quoted.

## 7. Scope of issue #127 (fixed by this ADR)

Issue #127 is implemented **only** as follows. Anything outside this list
requires an ADR amendment.

### 7.1 Deliverables

- **Extra:** `pyspark = ["pyspark>=3.5,<4"]` in `pyproject.toml`; no core
  dependency change.
- **Module:** `missingly/pyspark_adapter.py` following the §5 dependency
  policy (`_require_pyspark()`; adapters accept `pyspark.sql.DataFrame`
  only; pandas inputs rejected with the same `TypeError` pattern).
- **Summary adapters** (mirroring the T1 surface, same result columns):
  - `pyspark_missing_summary` → `variable`, `n_missing`, `n_complete`,
    `pct_missing` (mirrors `polars_missing_summary`);
  - `pyspark_miss_case` → `case`, `n_miss`, `pct_miss` (positional case
    index; mirrors `polars_miss_case` / `missingly.diagnostics.miss_case_summary`);
  - `pyspark_missing_patterns` → `pattern`, `n_rows`, `pct_rows`, same
    ordering rule as the Polars adapter (mirrors
    `polars_missing_patterns`);
  - `pyspark_complete_cases` → `n_complete_cases`, `n_rows`,
    `pct_complete_cases`;
  - a capability registry entry mirroring `polars_capabilities()` so
    callers can discover the distributed surface.
- **Tests:** import-guard test (actionable `ImportError` without the extra),
  parity tests against the pandas path on deterministic fixtures (skipped
  cleanly without the extra), and the T2 row of the §3 table backed by an
  artifact per §6.

### 7.2 Not in scope for #127

- Any imputation engine (MICE/FCS, PMM, hot-deck, …) on Spark or Dask
  (§4 boundary).
- Dask adapters of any kind (§2.3).
- Visualisation on distributed frames.
- Writing back imputed data from a distributed tier.

### 7.3 Parity tolerance policy for T2

- **Integer counts** (`n_missing`, `n_miss`, `n_rows`, `n_complete_cases`):
  exact equality. Counts are integer sums of the same null predicate; any
  difference is a logic error.
- **Percentages** (`pct_*`, 0–100 scale): absolute tolerance 1e-9, or
  relative 1e-9 where the value is nonzero. Justification: Spark and pandas
  evaluate the float64 arithmetic in different orders (`n*100/len` vs
  `(n/len)*100`) and may partition differently; both remain within a few
  ulps. The tolerance is documented in the parity test module and must not
  be loosened without a new ADR note.
- **Fixture data:** small deterministic frames checked in under
  `tests/fixtures/` (or generated from a fixed seed) shared by both paths,
  including edge cases: zero rows, zero columns, all-null columns.

### 7.4 Evidence artifacts for #127

For every advertised T2 scale point: a script `tools/bench_pyspark_*.py`,
a retained markdown artifact `engineering-docs/benchmarks/<date>-pyspark-<scale>.md`
(methodology, wall time, executor/driver RSS, Spark version, cluster or
local-mode hardware, parity verdict), and the raw JSON next to it. Local
mode (`local[*]`) is acceptable evidence for the T2 row of §3; a claim
about cluster scale requires cluster measurements.

## 8. Consequences

**Positive:** the scale story is falsifiable (evidence policy); the #127
implementer has a fixed adapter surface, tolerance policy, and artifact
format; Dask ambiguity is removed; users get measured 1M-row evidence for
the Polars tier immediately.

**Cost:** two extra modules (`polars_adapter.py` now, `pyspark_adapter.py`
later) plus parity and evidence maintenance per backend; the T2 row stays
"no evidence" until #127 produces artifacts, which must be stated whenever
the roadmap is quoted.

**Neutral:** Arrow remains an interchange convenience, not a roadmap item.

## 9. References

- Issue #40 (scale strategy umbrella), #61 (Polars/Arrow adapters, this
  record's execution), #127 (distributed summary adapters, scoped by §7).
- [`engineering-docs/benchmarks/2026-12-polars-1m.md`](../benchmarks/2026-12-polars-1m.md) —
  first retained evidence artifact.
- [`engineering-docs/refactor-decisions-2026-12.md`](../refactor-decisions-2026-12.md) —
  house decision-record style.
- veridist ADR-0005 (out-of-core backends / scale tiers / benchmark
  evidence style referenced by #127).