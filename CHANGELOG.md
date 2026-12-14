# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `missingly.impute_auto` (issue #132) — an explicit "fill the gaps
  sensibly" entry point that picks the appropriate imputer per column
  instead of requiring the caller to choose: numeric columns receive a
  central tendency (`strategy="median"` by default, robust to outliers;
  `"mean"` available), and every other dtype (bool, boolean, category,
  string, object, datetime, timedelta) receives its most frequent value.
  Complete columns keep their exact dtype and values; nullable integers
  and float32 are preserved per the `impute_mean`/`impute_median` dtype
  contract. Also exposed as `df.miss.impute_auto(...)` and via
  `df.miss.impute("auto")`. Model-based families (k-NN, PMM, MICE, forests,
  hot-deck) and time-indexed data (`impute_ts`) remain explicit functions —
  auto-selection cannot safely infer those from the frame alone.
- `missingly.impute_fcs` — a fully conditional specification (FCS)
  multiple-imputation engine (issue #71, successor to #44) with explicit
  per-target-type conditional-model contracts: Bayesian-ridge posterior
  draws (numeric), statsmodels logistic regression (binary), multinomial
  logit (unordered), proportional-odds `OrderedModel` (ordinal), and
  Type-1 shared-draw predictive mean matching (reusing the `impute_pmm`
  kernel). Visit-sequence/predictor-matrix/bounds/where-mask execution
  controls with `impute_mice`-identical validation, expected-value-based
  convergence diagnostics with non-convergence warnings, `SeedSequence.spawn`
  chain seeding, Rubin-compatible `n_imputations` output, and a typed
  `return_result` contract. Validated by seeded conditional-model recovery
  tests and MCAR/MAR simulation studies (binary proportion bias +0.039 vs
  +0.227 for the `impute_mice` approximation). `impute_mice` and the golden
  matrix are unchanged. R `mice` cross-tool parity is **not** claimed:
  fixture scaffolding (`tests/fixtures/fcs_r_cross_tool/`) awaits R
  execution. Docs: `docs/source/fcs_engine.rst`.
- MI inference breadth and MNAR sensitivity workflows (issue #79):
  Barnard-Rubin/Rubin small-sample df and t-inference
  (`barnard_rubin_df`, `mi_t_inference`), a joint Wald test
  (`mi_joint_wald_test`), D1/D2/D3-style imputation diagnostics
  (`d1_mi_vs_reference`, `d2_between_variability`,
  `d3_imputation_sensitivity`, `composite_imputation_diagnostic`), a typed
  per-family pooling protocol (`pool_model_results`/`PooledModelResult`;
  `FAMILY_POOLING_VALIDITY` in `missingly._mi_inference`), covariance-aware
  contrast/prediction pooling (`pool_linear_contrast`, `pool_predictions`),
  MNAR delta/tipping-point/pattern-mixture sensitivity
  (`missingly._mi_sensitivity`), and MI long/wide import-export with
  round-trip validation + provenance replay (`missingly._mi_io`).
  Cross-tool fixtures are scaffolded but PENDING (no reference tool
  locally); no parity claim is made.
- `missingly.i18n` with a `Translator` backed by JSON message catalogs
  (`missingly/locales/{en,fa,de}.json`), shipping as package data (issue
  #83). The HTML report is now localizable via
  `create_report(..., language="fa" | "de")`, with English fallback for
  missing keys, a stable `UnsupportedLocaleError` for unknown locales,
  Persian RTL layout, localized severity badges and MCAR interpretation
  prose, and a global-state-free, thread-safe design. New docs page:
  *Localization (i18n)*.
- Independently verified scikit-learn estimator compliance for
  `MissinglyImputer` (issue #78): `tests/test_sklearn_compliance.py` runs
  the official scikit-learn estimator checks (with a self-auditing,
  individually justified exclusion list for the DataFrame-only input
  contract) plus clone/pickle/GridSearchCV/feature-names/no-leakage/
  container-rejection tests; fixed the mixin order (`TransformerMixin`
  before `BaseEstimator`, required by scikit-learn >=1.6 checks), added
  `n_features_in_`, implemented the `get_feature_names_out(input_features=...)`
  protocol, and made sparse/polars/pyarrow/NumPy rejection errors actionable
  (type name + conversion hint). New `sklearn-compliance` CI workflow
  (Python 3.11–3.13) and `docs/source/sklearn_compliance.rst` documenting
  the contract and exclusions. `set_output` output configs are honored;
  metadata routing remains an explicit non-goal.
- A bundled, licensed RTL font asset (Vazirmatn Regular 33.003, SIL OFL
  1.1) with deterministic local-only font discovery (no network, no
  user-cache writes), bundled-font-first resolution for reproducible
  Persian/Arabic rendering, graceful fallback warnings when no compatible
  font exists, RTL visual-regression tests (PNG pixel references +
  structural/no-tofu/accessibility assertions) in
  `tests/test_rtl_visual_regression.py`, wheel/sdist packaging proofs for
  the font and its license, and a new *RTL / Persian rendering* docs page
  (issue #84).
- Measured scale adapters (issue #61): `missingly.polars_adapter` gained
  capability-based discovery (`polars_capabilities()`, `POLARS_ADAPTERS`)
  and lazy-preserving one-pass summary adapters (`polars_missing_patterns`,
  `polars_miss_case`, `polars_complete_cases`, `polars_shadow_wide`) with
  pandas-parity fixtures and memory-budget tests; new
  `missingly.arrow_adapter.arrow_missing_summary` mirrors the summary on
  pyarrow tables. Added scale-adapters ADR (W-47,
  `engineering-docs/adr/W-47-scale-adapters.md`) scoping the future PySpark
  summary tier, plus retained 1M-row benchmark evidence under
  `engineering-docs/benchmarks/`.
- The optional PySpark distributed summary tier (issue #127, ADR W-47
  §7): `pip install missingly[pyspark]` adds `pyspark>=3.5,<4` and
  `missingly.pyspark_adapter` with four one-pass summary adapters mirroring
  the Polars surface (`pyspark_missing_summary`, `pyspark_miss_case`,
  `pyspark_missing_patterns`, `pyspark_complete_cases`), a static capability
  registry (`pyspark_capabilities()`), and a lazy local-mode session helper
  with an explicit shutdown contract; pandas/foreign frames are rejected,
  never converted. Imputation, Dask, visualisation and write-back remain
  out of scope; the T2 benchmark artifact is pending its first measured run
  (`.github/workflows/spark.yml` is the execution venue).
- Executable quality gates (issue #60): a numpydoc docstring gate for the
  public API (`tests/test_docstring_gates.py`, CI quality job) and a
  non-decreasing coverage ratchet (`tools/coverage_ratchet.py` +
  `tools/coverage_baseline.json`, CI test job); all surfaced docstring
  violations fixed (Examples/Parameters/Returns sections, numpydoc section
  order) across the public modules; documented quality commands and
  baseline-refresh procedures in CONTRIBUTING.md/TESTING.md/CONVENTIONS.md.

### Removed

- The legacy `data_quality_toolkit` forwarding shims are removed (issue #81):
  `clean_names`, `remove_empty`, `coalesce_columns`
  (`missingly.manipulation`); `memory_usage_mb`, `optimize_dtypes`,
  `chunk_apply` — the entire `missingly.performance` module is deleted; and
  `hotelling_test` (`missingly.stats_extra`). The `df.miss` accessor wrappers
  `clean_names`, `remove_empty` and `coalesce_columns` are removed with them.
  All were deprecated since v0.2.0, always emitted `FutureWarning`, and were
  never part of the frozen `__all__` surface. No missingly runtime path
  imports `data_quality_toolkit` any more — enforced by tests; replacements
  live in the sister package (migration guide:
  `docs/source/migration_v2.rst`).

### Fixed

- Predictive mean matching (`impute_pmm` and the
  `MissinglyImputer(strategy="pmm")` transformer path) no longer depends on
  NumPy's implementation-defined `argpartition` order when selecting the
  *k* nearest donors. The donor pool is now ordered canonically (score
  distance ascending, then donor index ascending), so a fixed
  `random_state` yields the same imputed values on every supported NumPy
  stack — the same root cause and fix as the weighted hot-deck repair
  released in 2.0.1 (issue #125, extended to PMM). **Disclosure: the
  seed→output mapping for seeded PMM changes**; the golden `pmm` entry for
  the `numpy2.3-pandas2-sklearn1.7` stack was re-recorded accordingly (the
  W-05 re-record precedent), and the frozen legacy-transformer parity test
  now documents the one deliberate strategy exception with replacement
  characterisation tests.
- Weighted hot-deck donor selection gained canonical-pool-order,
  permutation-invariance, and tied-donor exchangeability regression tests
  (issue #125 acceptance).

## [2.0.2] - 2026-12-14

### Changed

- The CI mypy gate now type-checks the whole package
  (``mypy missingly --ignore-missing-imports``) instead of only
  ``missingly/benchmark.py`` with ``--follow-imports=skip``. The refactor-heavy
  modules (``_dtypes.py`` and the split visualisation families) were previously
  outside the typed gate; the package is type-clean under this check, so the
  gate now protects all of it against regressions. Third-party libraries without
  stubs are still skipped because ``pandas-stubs`` is not a dependency.
- Completed the visualisation family split: ``vis_miss_fct`` moved from
  ``summary_plots`` to ``matrix_plots``, next to the ``vis_miss`` it facets, so
  the plot-family modules no longer import from one another. The public API is
  unchanged — ``static.py``, ``visualisation/__init__.py`` and ``visualise``
  re-export the same 23 names — and the moved function no longer binds an
  unused ``fig`` variable. Lint debt went down (ruff ratchet reports improvements
  in ``RUF002``/``RUF003``/``RUF059``).
- Refreshed the ``visualisation/__init__.py`` and ``visualise`` module docstrings,
  which still described the pre-split layout (a single large ``static`` module).
- Refactored the ``_canonical_json`` if/elif chain in ``provenance.py`` into an
  ordered ``(predicate, encoder)`` dispatch table that reuses the
  ``_dtypes.classify_column`` idiom, resolving the cyclomatic-complexity warning
  (ruff ``C901``/``PLR0911``/``PLR0912`` now report zero for the module). The
  ``pd.NA``/``pd.NaT`` identity check and the trailing ``pd.isna`` catch-all are
  preserved, and the encoder order keeps the subclass hierarchy. The change is
  behaviour-preserving: ``dataframe_fingerprint`` and ``analysis_sha256`` digests
  are byte-identical. The provenance tests were extended to cover ``pd.NaT``,
  numpy integer/bool scalars, and subclasses of supported types.
- Extracted the MICE engine from ``impute.py`` into a new ``missingly/mice.py``
  module (``impute_mice`` and its private helpers), with the shared categorical
  encoding pair (``_split_encode``/``_decode``) and execution guards
  (``_resolve_strict_mode``/``_warn_if_large``) moved to a new
  ``missingly/_impute_helpers.py`` so both modules can use them without an import
  cycle. ``impute.py`` re-exports ``impute_mice``, so the public import path is
  unchanged. The refactor is behaviour-preserving — the full suite is green
  (3863 tests, including the MICE golden fixtures) — and ``impute.py`` shrank
  from 3432 to 2364 lines.
- Internal refactoring with no public API change, resolving the remaining
  architecture-analysis findings. The model-based imputers (``impute_logreg``,
  ``impute_polyreg``, ``impute_polr``, ``impute_rf``, ``impute_gb``) and their
  shared encoding/fill helpers moved from ``impute.py`` into a new
  ``missingly/_model_impute.py``; ``impute.py`` re-exports every moved name and
  shrank from 2373 to 1186 lines. ``impute_mice`` was split into
  execution-control validation and result-assembly helpers, clearing its
  cyclomatic-complexity finding. The remaining flagged functions across
  ``mi_contracts``, ``transformer``, ``timeseries``, ``simulate``, the
  visualisation family, ``_distance``, ``compare`` and ``diagnostics`` were
  reduced by the same behaviour-preserving helper extraction. The full suite is
  green (3863 tests, including the golden fixtures), mypy is clean, and the
  ruff ratchet baseline was refreshed with total debt decreased.

## [2.0.1] - 2026-12-12

### Security

- HTML report escaping is locked by tests: the Jinja2 environment used by
  ``create_report`` is asserted to have ``autoescape`` enabled, and column
  names, row index labels, categorical values and the title containing HTML
  are checked to appear only escaped (SQ-13). A ``Security notes`` docs page
  states the escaping, network, random-number and hashing behaviour of the
  code.

### Changed

- Internal refactoring with no public API change: the four shared missing-value
  helpers (`_LEGACY_ENCODED`, `_normalize_missing`, `_fill_nan_with_col_means`,
  `_restore_categorical_dtype`) moved from `missingly/impute.py` to the internal
  dtype layer `missingly/_dtypes.py`. `hotdeck.py` and `transformer.py` now
  import them from there instead of reaching into `impute.py` internals, and
  `impute.py` re-exports them so the frozen golden oracle and existing import
  paths keep working.
- `missingly/visualisation/static.py` (2721 lines) was split into plot-family
  modules — `matrix_plots.py`, `summary_plots.py` and `special_plots.py` — with
  the shared guard/plumbing in `_static_common.py`. `static.py` remains the
  public facade (same 23 names, same `__all__`), so `missingly.visualise` and
  every public import path are unchanged. The ruff baseline was re-keyed for
  the new files and lint debt went down (13 over-long lines removed by
  formatting).
- The Sphinx documentation version now matches the package: `docs/source/conf.py`
  reports the package version (it still said `1.0.0` after the package moved to
  the 2.x line), and a new packaging-contract test asserts that `conf.py`'s
  `release` equals `missingly.__version__` so the two cannot drift apart again
  (W-19 preparation).
- Added the manual **Record golden stack values** workflow
  (`.github/workflows/record-golden.yml`). It runs
  `tests/golden/capture_golden.py` on every Python version of the CI matrix
  with the same `pip install -e '.[test,all]'` resolution the test job uses and
  uploads one JSON artifact per resolved stack, so the golden matrix can be
  re-recorded on the stacks CI actually exercises after an intentional
  behaviour change. The workflow is covered by the existing action-pinning
  gate, and CONTRIBUTING.md documents the merge rule (changed cases only for
  existing stacks; whole payload for new stack keys) (W-36).
- The domain exception hierarchy is now part of the top-level public API:
  `MissinglyError` and its subclasses are exported from `missingly` and
  listed in `__all__`, so `from missingly import MissinglyError` works as
  well as `from missingly.exceptions import ...` (W-18).
- The package now passes `mypy` cleanly under default settings (0 errors
  across 32 modules). The fixes are type-level only — explicit integer-dtype
  index arrays (numpy defaults an empty list to float64, which `np.ix_`
  rejects), a loop variable that can no longer be `None` where it is
  subtracted, and precise casts/annotations — with no runtime behaviour
  change. Strict-mode typing remains a separate, larger effort (W-25).
- Removed an unreachable branch in the KNN transformer: the inductive
  imputer rejects `metric="mixed"` in `fit`, so the dead mixed-metric branch
  and its unused `_knn_train_df_` attribute could never run (W-18).
- Removed dead code: an unused internal MICE history-tracking estimator
  wrapper (superseded by the manual iteration loop) and its now-unused
  `sklearn.base` imports. Lint debt dropped accordingly (W-18).
- The model-based imputers — `impute_knn`, `impute_mice`, `impute_rf` and
  `impute_gb` — now preserve the input column order. They previously returned
  the numeric columns first (the legacy encoding-based layout), which was
  inconsistent with `impute_mean` / `impute_median` / `impute_mode`,
  `impute_knn(metric="mixed")`, `impute_polyreg` and `impute_polr`, all of
  which already kept the input order. The v1 column-order characterisation
  test is updated to the restored input-order behaviour (W-06 / WP-21).
- Ruff lint configuration aligned with the SonarQube rule families (`E`, `W`,
  `F`, `B`, `BLE`, `S`, `N`, `C90`, `PL`, `SIM`, `ERA`, `UP`, `RUF`, `NPY`, `PD`,
  `PT`, `TRY`, `RET`, `ARG`, `ISC`, `DTZ`, `PGH`) with `max-complexity = 15`,
  `max-args = 13` and `max-positional-args = 13`. A ratchet script,
  `tools/ruff_ratchet.py`, compares per-file and per-rule counts and the
  unformatted file set with `tools/ruff_baseline.json`; CI fails on any new
  violation and the baseline records existing debt. The ``quality`` extra pins
  ``ruff==0.17.3`` so the baseline stays reproducible (SQ-02).
- Removed local working notes from the repository root; project rules now live in
  CONVENTIONS.md and CONTRIBUTING.md; documentation states the enforced coverage
  gate from pyproject.toml instead of a pinned measured figure (HYG-01, HYG-02,
  F-326, F-197).
- Reworded historical notes in the changelog, conventions and test docstrings so
  they describe project facts neutrally; no entries were removed (HYG-03).
- Raised the dependency floors to what the code uses: ``pandas>=2.1.0``
  (``DataFrame.map``) and ``scikit-learn>=1.4.0`` (random-forest imputation
  with missing feature values; ``OrdinalEncoder(encoded_missing_value=...)``
  alone needs 1.1). ``requirements.txt`` now mirrors the ``pyproject.toml``
  floors exactly and no longer carries a stray extras hint, and the module
  notes in ``compare.py``, ``performance.py`` and ``stats_extra.py`` state the
  pandas 2.1 minimum (WP-01; F-154, F-195, F-196, F-314, F-330, F-384).
- CI quality gates: the R-oracle workflow also runs when ``missingly/**``
  changes (pull requests and pushes to ``main``); the coverage threshold is
  now a single ``fail_under = 90`` in ``pyproject.toml`` with branch coverage
  enabled, replacing the 80% gate in ``ci.yml``; fixture CSVs are no longer
  git-ignored by a blanket ``*.csv`` rule; ``actionlint`` lints the workflows
  in the quality job; and third-party actions in ``ci.yml``, ``r-oracle.yml``
  and ``docs-pages.yml`` are pinned to commit SHAs (WP-02; F-062, F-319,
  F-320).

### Fixed

- `impute_logreg`, `impute_polyreg` and the `impute_polr` multinomial
  fallback no longer pass raw `datetime64`/`timedelta64` targets to
  `LogisticRegression`. scikit-learn 1.10 probes the encoded label uniques
  with `is_scalar_nan`, and `isinstance(np.timedelta64, numbers.Real)` is
  `True`, so an incomplete temporal target in the deprecated
  nominal-category path raised an uncaught `TypeError`
  (`float() argument must be ... not 'datetime.timedelta'`). Temporal
  targets are now encoded to sorted category codes before the fit and the
  predictions are decoded back, which is exactly what `LabelEncoder` did
  internally — outputs on scikit-learn < 1.10 are unchanged (verified on
  1.7.2/1.9.1/1.10.0; golden suite green on every recorded stack). Two
  regression tests cover the polyreg and logreg paths (issue #128, W-51).
- Weighted hot-deck (`impute_hotdeck_weighted`) no longer depends on NumPy's
  implementation-defined `argpartition` order when candidate donors are equally
  distant. The donor pool is now ordered canonically (distance ascending, then
  position ascending), so a fixed `random_state` yields the same imputed values
  on every supported stack. The seeded characterisation test was re-pinned to
  the canonical output; the previous pin flipped on NumPy 2.x stacks.
- Visualisation functions no longer drop data silently. `vis_parallel_coords`
  now warns when it skips rows with fewer than two valid numeric values (a
  line needs two points), and `vis_miss_fct` / `vis_miss_by_group` now warn
  when rows have a missing group label, which pandas cannot facet or group and
  previously vanished without notice (W-17).
- The German and Persian READMEs now show the correct **BUSL-1.1** license
  (badge and notice) instead of Apache 2.0, matching the English README and
  the project's actual license. The English README's stale
  `missingly/stats.py` reference was corrected to `missingly/diagnostics.py`
  (W-20, W-21).
- `impute_mice` no longer switches engines silently. `return_history=True`
  (and `return_result=True`) records per-iteration means through a manual
  iteration-by-iteration FCS loop rather than the default engine; the two are
  independent implementations, so a fixed `random_state` can yield different
  imputed values across call styles. The `return_history` docstring now
  documents this explicitly (W-07).
- `shadow_long` no longer corrupts its output for DataFrames with duplicate
  index labels. Its per-cell `df.loc[idx, col]` loop returned a *Series* (not a
  scalar) for a duplicated label, placing Series objects into the `value` and
  `missing` columns. It now iterates each column positionally (`.items()`),
  yielding one scalar per row; this also avoids the slow per-cell `.loc` lookup
  (W-15).
- The legacy/experimental shims (`hotelling_test`, `pattern_monotone_test`,
  `missing_correlation_matrix`, `gap_table`, `vis_gap_lengths`, `clean_names`,
  `remove_empty`, `coalesce_columns`, `miss_as_feature`, `chunk_apply`,
  `memory_usage_mb`, `optimize_dtypes`) now emit exactly one `FutureWarning`
  per call. `__init__` re-wrapped functions their source modules already
  decorate with `@deprecated_api`, so the warning fired twice. The stale
  "will be removed in v0.3.0" comment (the package is at 2.0.0) was replaced
  with the actual removal policy (W-18).
- Little's MCAR test (`mcar_test`) no longer raises `RuntimeError` on
  large-magnitude data such as dollar-scale income. Its observed-data EM used a
  purely absolute convergence tolerance, but for large parameters the float64
  noise floor of the parameter change — dominated by the cancellation in
  `expected_cross/n - outer(mu, mu)`, i.e. about `eps * mu^2` — exceeds any
  small absolute tolerance, so EM spun to `max_iter` without converging. The
  effective tolerance is now raised to a safety multiple of that noise floor;
  for ordinary-scale parameters the floor stays far below the tolerance, so
  convergence behaviour and the fitted moments are unchanged and the frozen R
  naniar oracle match is preserved (W-12).
- `compare_imputations` now masks and evaluates rows by *position* instead of by
  index label. With a duplicated index, the old label-based `.loc` masking
  blanked every row sharing a sampled label — over-masking beyond `mask_frac`
  and computing RMSE/accuracy against the wrong rows. Positional masking blanks
  exactly `mask_frac` of the rows and scores against those same rows; behaviour
  is unchanged for unique indices (W-09).
- `gg_miss_fct` now honours its `missing_values` argument. It was previously
  accepted and documented but silently ignored (only `NaN`/`None` counted), so
  factor-grouped missingness heatmaps under-reported missingness for
  sentinel-coded data; it now uses the same `isna() | isin(...)` rule as the
  rest of the module. The `special_missing` docstring no longer claims an
  unimplemented "global mapping" mode (keys that are not columns are ignored).
- Little's MCAR test (`mcar_test`) no longer merges distinct missing-data
  patterns on wide frames. The per-row pattern bitmask used `int64` powers of
  two, which wrap at `2**63`: for 63+ columns the high bits collapsed to
  zero/negative, so rows differing only in those columns were counted as one
  pattern — undercounting `missing_patterns`, corrupting the chi-square
  statistic, and even producing a negative degrees of freedom. The encoding now
  switches to arbitrary-precision Python ints for wide frames (extracted into
  `_missing_pattern_codes`), keeping it injective (W-12).
- The documented way to reset `missingly.config` to defaults
  (`missingly.config = MissinglyConfig()`) was a no-op for modules that captured
  the singleton at import time (`from missingly.config import config`), so stale
  settings silently persisted after a "reset". `MissinglyConfig.reset()` now
  restores every default in place, and the configuration docstring points to it
  (W-10).
- `create_report` no longer crashes when Little's MCAR test's observed-data EM
  fails to converge: the `RuntimeError` it raises is now caught (like the other
  numeric failures) and degraded to a `UserWarning`, so the report is still
  produced. `_safe_plot` no longer calls `plt.close("all")` on a plot failure —
  it now closes only the figures that call created, leaving any figures the
  caller had open untouched. The Top-10-rows table header now renders: the
  missing `col_row_index` label was added to the English, Persian, and German
  translations (previously every report showed an empty `<th>` there).
- `impute_logreg`, `impute_polyreg`, and `impute_polr` no longer leave NaN in
  columns outside their narrow target type *silently* (F-104 / W-04). Those
  columns are still used as predictors and returned as-is — the single-target
  contract and the frozen v1 column-order oracle are unchanged — but a
  `UserWarning` now names every incomplete column left unimputed and points to
  an imputer that completes the whole frame (`impute_mean`, `impute_knn`, or
  `impute_mice`).
- `impute_mice` now accepts `strict_mode` (per-call override of
  `missingly.config.strict_mode`), restoring the package-wide rule documented
  in `missingly.config` for every imputation function. The manual FCS loop
  (used with `return_history` / `return_result` / execution controls) no
  longer swallows conditional-model failures silently: with `strict_mode=True`
  a fit/predict failure raises `ImputationError`; with `strict_mode=False`
  (the default) it still falls back to the observed column mean but now emits
  a `UserWarning` naming the column. The default sklearn `IterativeImputer`
  path propagates estimator failures unchanged (W-03).
- `simulate_mar` / `simulate_mnar` now satisfy their definitions (WP-19; F-038,
  F-121, F-122, F-183). `frac` is the achieved overall proportion (previously
  about 1.25x for MAR and 1.125x for MNAR, and less than `frac` above 0.5): the
  two-group probabilities are rescaled so their mean equals `frac`, exactly even
  when probabilities are capped at 1. The default median split is now by rank
  with tied values shared fractionally, so binary and discrete drivers no
  longer degenerate to MCAR (a driver with more than half of its values at the
  maximum used to give every row the same probability). `simulate_mar` raises
  `ValueError` when `predictor_col` equals `target_col`; an explicit
  `threshold` that leaves every row on one side now emits a `UserWarning`.
  `simulate_mixed` protects MAR drivers: an MCAR step without `columns` skips
  them, and any step that would blank a MAR step's `predictor_col` raises
  `ValueError`. MAR and MNAR masks for a fixed seed change (they violated the
  requested mechanism or rate); `simulate_mcar` masks are unchanged. The four
  duplicated blocks in `simulate.py` share one helper.
- `simulate_mnar` now rejects an input frame that already contains missing
  values, matching `simulate_mcar` / `simulate_mar` (previously it silently
  accepted incomplete frames while its siblings raised). `simulate_mixed`
  validates each step spec before dispatch: a missing `target_col` /
  `predictor_col` key, a non-numeric MAR driver, or a non-numeric MNAR target
  now raise a descriptive `ValueError` instead of producing a degenerate
  (zero-missingness) mask or an opaque `TypeError`. `simulate_mixed` also
  rejects a `random_state` that is not `None` or a non-negative integer with
  `InvalidSeedError`, because step seeds are derived arithmetically
  (`random_state + i`) and cannot accept `Generator` / `RandomState` / boolean
  seeds (WP-20).
- Added one internal dtype normalisation layer (`missingly._dtypes`) and routed
  the imputers in `missingly.impute` through it (WP-04). Nullable `Int64` /
  `Float64`, `float32`, `int64`, `bool`, `boolean`, `string`, `category`,
  datetime (naive and time-zone aware), timedelta and mixed-type `object`
  columns no longer crash the imputers or silently change dtype (F-014,
  F-018, F-020, F-023, F-027, F-051, F-055, F-058, F-091, F-093, F-098, F-100,
  F-105, F-107, F-234, F-235, F-252, F-343):
  - nullable numeric columns are modelled as `float64` instead of crashing
    `impute_rf`, `impute_gb`, `impute_mice` (`return_history`, `where`,
    `bounds`, `visit_sequence`, `predictor_matrix`) and `impute_pmm`, and are
    restored to their original dtype; integer imputations from KNN, MICE, RF,
    GB and PMM are rounded to the nearest integer, so `Int64` stays `Int64`;
  - `impute_mean`, `impute_median` and `FittedImputer` rewrite only incomplete
    columns, treat `bool` / `boolean` / datetime / timedelta / `string` columns
    as non-numeric (mode fill) and keep a nullable integer dtype when the fill
    value is integral (otherwise `Float64`); `float32` stays `float32`;
  - `impute_mice(..., return_result=True)` accepts `int64`, `float32`, `Int64`
    and interleaved string columns because the completed frames now keep the
    original column order and dtypes;
  - the logistic imputers (`impute_logreg`, `impute_polyreg`, `impute_polr`)
    encode nullable numeric predictors by value instead of lexical rank and
    cast predicted labels to the column dtype;
  - an all-missing column raises `InsufficientDataError` in `impute_mean`,
    `impute_median` and `impute_knn` (both metrics), matching `impute_mode`
    and `impute_mice`; `impute_knn(metric="mixed")` uses the donor mode for
    boolean columns and rounds integer columns;
  - model-based imputers (`impute_knn`, `impute_mice`, `impute_rf`,
    `impute_gb`, `impute_polyreg`, `impute_polr`, `impute_logreg`) no longer
    treat complete datetime, timedelta or mixed-type `object` columns as
    numbers or ordinal categories: they pass through unchanged and are not
    predictors. Incomplete ones that the previous release imputed without
    error (datetime in KNN, MICE, RF, GB and the logistic imputers;
    timedelta and mixed-type object in `impute_knn(metric="mixed")` and the
    logistic imputers) now emit a `FutureWarning` and keep working; every
    other incomplete case raises the new
    `missingly.exceptions.UnsupportedDtypeError`;
  - `impute_mice(bounds=...)` on a boolean column emits a `FutureWarning`
    (the bound is ignored; it will become an error).
  - column order of the encoding-based imputers is unchanged (numeric columns
    first); `impute_knn(metric="mixed")` keeps the input order.
- `MissinglyImputer` now classifies column dtypes with the same layer as the
  functional imputers (WP-04, F-039, F-041, F-043). Nullable `Int64` /
  `Float64` / `boolean` / `string`, `float32`, `int64`, `bool`, datetime,
  timedelta and mixed-type `object` columns no longer crash `fit` or
  `transform` for any strategy, and the imputed columns come back in their
  original dtype:
  - numeric columns are modelled as `float64`; columns without missing values
    are returned exactly as given (an `int64` column stays `int64`, where it
    used to become `float64`); integer targets of `knn`, `mice`, `pmm`, `rf`
    and `gb` are rounded to the nearest integer so `Int64` stays `Int64`
    (`rf` / `gb` no longer fail on an `Int64` target); `mean` and `median`
    keep a nullable integer dtype when the fill is integral and return
    `Float64` otherwise;
  - `boolean` and `bool` targets are imputed as categories and come back as
    `boolean` / `bool` (the tree strategies returned floats such as `1.0` among
    the booleans in an `object` column);
  - `mean`, `median`, `mode`, `pmm` and `hotdeck` fill datetime, timedelta and
    mixed-type `object` columns with observed values;
  - `knn`, `mice`, `rf` and `gb` pass a complete datetime, timedelta or
    mixed-type `object` column through unchanged and no longer use it as a
    predictor; an incomplete datetime column that the previous release imputed
    as a nominal category now emits a `FutureWarning` and keeps working (also
    when the datetime column was complete at `fit` time and only has gaps at
    `transform` time: they are filled with the training mode), every other
    incomplete case raises `UnsupportedDtypeError`;
  - `mean`, `median` and `mode` raise `InsufficientDataError` for a column
    without observed values instead of failing on a shape mismatch.
  Output for `float64` and plain categorical inputs is unchanged (locked by
  `tests/golden/test_transformer_legacy_parity.py`).
- Unified `random_state` handling for stochastic imputers and argument
  validation (WP-05, F-033, F-111, F-203, F-231, F-244):
  - every stochastic function (`impute_hotdeck_random`,
    `impute_hotdeck_weighted`, `impute_pmm`, `impute_logreg`,
    `impute_polyreg`, `impute_polr`, `impute_rf`, `impute_gb`, `impute_mice`)
    accepts `None`, non-negative integers of any size (Python or numpy), a
    `numpy.random.Generator` and a `numpy.random.RandomState`; integer seeds
    give the same output as before. Other values raise
    `missingly.exceptions.InvalidSeedError` before any draw (F-231). It is a
    `ConfigurationError` and is also a `ValueError` and a `TypeError`, so
    code that caught those builtins for invalid seeds keeps working. A
    `impute_polyreg`, `impute_polr`, `impute_rf` and `impute_gb` used to
    return a silent mean or mode fallback for an invalid seed; they now raise
    (F-033);
  - a `bool` seed (`True` / `False`) is deprecated, not rejected: it still
    gives exactly the output of `1` / `0` as before, and emits a
    `FutureWarning`. A future release will raise `InvalidSeedError` for it;
  - `impute_rf` and `impute_gb` no longer turn a `Generator` seed, an integer
    of 2**32 or more, or a negative seed into mean imputation; these seeds
    now fit the model, and invalid seeds raise (F-033);
  - `impute_mice(return_result=True)` accepts numpy integers for
    `random_state`, `max_iter` and `n_imputations` (F-111);
  - `validate_positive_int` (counters such as `n_neighbors`, `n_donors`,
    `n_imputations`, `max_iter`, `n_nearest_donors`) treats a `bool` as
    `1` / `0`, as before, and emits a `FutureWarning`; `False` is still
    rejected where zero is not allowed. A future release will reject booleans
    with `TypeError` (F-203, deprecated rather than rejected, so existing
    code keeps its output);
  - `impute_mice(return_result=True, n_imputations=True)` now works; it used
    to fail with `ValueError` after all chains had run (F-111);
  - `impute_mice` accepts numpy-integer `bounds` and non-string column labels
    in `visit_sequence` (F-244).
  - Not changed here (WP-05b, needs owner approval): chain-seed derivation
    `random_state + i` (F-246) and the default seed policy (`random_state=0`
    versus `None`, F-247). Defaults are unchanged.
  - Not changed here: `simulate_*` and `compare_imputations` still use the
    previous seed handling (F-231 follow-up, outside this work package).
- Fixed dtype handling in hot-deck imputation and missingness simulation
  (WP-04, F-012, F-232, F-233, F-358):
  - `impute_hotdeck_weighted` accepts bool and nullable `boolean` columns,
    matching them as categories instead of crashing (F-012);
  - `impute_hotdeck_weighted` copies donor values exactly, so `Int64`
    integers beyond 2**53 keep their precision (F-233);
  - `impute_hotdeck_random` copies donor values without the naive
    NumPy round trip, so tz-aware datetime columns keep their time zone and
    no longer emit a pandas FutureWarning or fail (F-232);
  - `simulate_mcar`, `simulate_mar`, `simulate_mnar` and `simulate_mixed`
    return bool columns they mask as nullable `boolean` instead of failing
    or emitting a pandas FutureWarning (F-358). int64 columns still become
    float64 when masked, as before.
- Static-plot figure lifetime and degenerate inputs (WP-06): a static plot
  that creates its own figure now closes it when it raises afterwards, for
  example after a misspelled column name (F-375). A call given `ax` never
  creates a figure (F-366). A frame with no rows or no columns makes
  `matrix` and `miss_cooccurrence` (no columns) and the column-based plots
  raise a clear `ValueError` instead of a `TypeError`, `KeyError` or
  matplotlib error (F-367, F-302). Other degenerate frames (no rows, no
  missing values, all values missing) are drawn as an annotated empty state
  without runtime warnings, and `miss_row_profile` no longer shows a
  completeness axis beyond 100% (F-302, F-374). `vis_miss_cumsum_var` and
  `vis_miss_cumsum_case` no longer divide by zero when nothing is missing
  (F-380).
- Static-plot API hygiene (WP-06): unsupported keyword arguments of the static
  plot functions, `interactive=True` on functions without a Plotly backend and
  an unknown `backend` value are no longer swallowed silently; each emits a
  `FutureWarning` naming the argument (a future release will raise
  `TypeError`; F-147, F-365, F-303). Styling arguments the Plotly backend
  cannot honour (`color`, `figsize`, `cmap`, ...) now emit a `UserWarning`
  (F-303). Interactive calls without Plotly now raise the `ImportError` that
  names `missingly[interactive]` (F-299). `matrix(color=...)` accepts any
  Matplotlib colour string (F-301). `fontsize` is honoured by `heatmap`,
  `miss_cooccurrence`, `vis_miss_by_group` and by `dendrogram` for the
  `left`/`right` orientations (F-370, F-371). `miss_case` labels its x axis
  "Row (sorted by # missing)" when sorted and `vis_parallel_coords` no longer
  hard-codes a colour in its title (F-368, F-382). The module, README and API
  documentation now state which functions lack `ax`, return a non-`Axes`
  value, or have a Plotly backend, and that `heatmap` masking is on by
  default (F-298, F-364).
- Fixed the ``df.miss`` accessor (WP-07): ``dendrogram()`` and
  ``vis_miss_fct()`` no longer always raise ``TypeError`` (the accessor passed
  ``method='ward'`` into scipy and ``ax`` twice; F-005, F-006, F-047, F-048),
  ``vis_impute_dist()`` takes the required ``column`` (F-072) and
  ``vis_miss_span()`` accepts the default window, ``span_every`` and ``span``
  (F-209, F-210). Accessor methods now mirror the signature of the function
  they wrap, so parameters such as ``missing_values`` and the ``mcar_test``
  tuning arguments (``max_iter``, ``tol``, ``ridge``) are forwarded (F-205);
  every v1 positional call form (for example ``df.miss.matrix(ax)``) keeps
  working. ``DataFrame.miss.mar_mnar_test`` now raises for a partly
  missing target exactly like ``missingness_association_test`` instead of
  silently dropping rows (F-070, F-206, F-207). ``dendrogram`` gained an
  honoured ``method`` linkage argument (default ``"average"``, the previous
  module-function behaviour).
- Deprecated the accessor arguments that were silently ignored
  (``vis_miss(show_pct=...)`` for the matplotlib backend and
  ``miss_cluster(method=...)``): they now emit a ``FutureWarning`` (F-071,
  F-208). The accessor documentation no longer claims to expose every public
  function and lists what it omits (F-204). A signature-parity test and a
  contract test covering every accessor wrapper guard against future drift.
- R-oracle validators now enforce their own identities. The Little's MCAR validator
  hashes its generator script and compares it with the manifest, and checks the naniar
  version and the R version and platform. The scoped mice comparison rejects an empty
  tolerance set, computes the CSV SHA-256 itself instead of trusting a literal, and
  requires the Missingly subject version to match the running package. The mice README
  now states that the scoped Missingly comparison is run (WP-03; F-309, F-310, F-311,
  F-312).
- Importing missingly no longer switches the global matplotlib backend to Agg (WP-06, F-035).
- Restored the packaging metadata lost when the license field was updated:
  the ``docs``, ``test``, ``quality``, ``polars`` and ``upset`` extras that the
  CI and documentation workflows install, the dynamic version source, the
  explicit package list, the ruff and coverage configuration, the Python 3.13
  and 3.14 classifiers and the previous dependency floors (for example
  ``pandas>=2.0.0``). The license remains ``BUSL-1.1``; the redundant
  ``License ::`` classifier is removed because PEP 639 does not allow it next
  to a license expression. The unused ``dev`` extra introduced by the same
  edit is removed in favour of ``test`` and ``quality``. A packaging contract
  test now fails if a workflow installs an undeclared extra or the version
  source, tool configuration or Python classifiers drift.
- Corrected typed MICE custom-estimator metadata to disclose ordinal encoding
  and the unvalidated categorical FCS approximation when categorical targets
  are supplied.
- Made typed MICE results disclose default numeric Bayesian-ridge and
  ordinal-encoded categorical approximation contracts, including the latter's
  multinomial/ordinal FCS limitation.
- Made MICE ``where`` and typed-result eligibility masks reject null boolean
  entries instead of accepting an ambiguous three-valued imputation policy.
- Made typed MICE results preserve ``where=False`` structural missingness
  while continuing to reject chains that leave imputation-eligible cells null.
- Made the sklearn transformer reject duplicate DataFrame column labels with
  stable, actionable errors before backend-specific validation.
- Made predictor-free transformer PMM draw reproducibly from observed training
  donors instead of producing a mean outside the donor support.
- Made ``miss_row_profile`` return an annotated axes for empty rows or columns
  instead of raising a histogram error or emitting an all-NaN runtime warning.
- Made ``DataFrame.miss.impute`` reject every unsupported strategy through
  ``InvalidStrategyError``, including unhashable Python values that previously
  leaked a mapping ``TypeError``.
- Made predictor-free ``impute_polr`` calls use their safe observed modal
  baseline without importing ``statsmodels``. This valid no-estimator path is
  unchanged by ``strict_mode=True``.
- Reconciled the contributor guidance, README examples, legacy requirements,
  and repository line-ending policy with the supported public API. In
  particular, the documented Python floor is 3.9, time-series examples use
  the actual summary schema, and mixed-metric KNN is no longer presented as
  an inductive sklearn transformer mode.

- Reimplemented Little's MCAR test with an observed-data EM M-step, explicit
  convergence/error contracts, and an offline frozen `naniar` R oracle fixture.
- Prevented `MissinglyImputer.transform` from refitting on evaluation data or
  using evaluation rows as donors. Unsafe transductive transformer modes now
  fail explicitly pending a train-only implementation.
- Restored posterior stochasticity to MICE history chains and reject identical
  chain traces as invalid convergence evidence rather than reporting R-hat as
  acceptable.
- Made static visualisation offline-only: rendering no longer downloads fonts,
  writes a user font cache, or imports DQT. Empty MICE convergence plots now
  issue a warning instead of writing operational output to stdout.
- Aligned the static ``bar`` visualization with its public count contract and
  Plotly backend; bars now report missing-value counts rather than percentages.
- Corrected single-feature PMM to make deterministic random hot-deck draws
  from observed donors instead of producing an unsupported regression mean.
  PMM targets without observed donors now raise ``InsufficientDataError``.
- Made ``FittedImputer`` reject duplicate, missing, extra, and unknown schema
  labels before filling, while retaining support for reordered unique labels.
- Made public ``impute_mode`` preserve nullable extension dtypes and raise
  ``InsufficientDataError`` for all-missing columns instead of leaking backend
  failures.
- Repaired the observedness-association screen for one-feature, intercept-only
  inputs; duplicate labels and non-finite numeric outcomes now fail early, and
  recoverable logistic fit failures emit a feature-named warning. This remains
  an exploratory observed-data association screen and does not identify MAR/MNAR.
- ``XeroGraph_LICENSE`` (the Apache-2.0 text for the adapted XeroGraph code)
  is now listed in ``license-files`` and ships in the wheel and the sdist next
  to ``LICENSE`` and ``NOTICE``. The sdist no longer contains a partial
  ``tests/`` tree that could not run without ``conftest.py`` and the test
  fixtures (``MANIFEST.in`` prunes it); run the tests from a git checkout. A
  packaging contract test builds both artefacts and checks their contents;
  the ``test`` extra therefore installs ``build`` and ``setuptools>=77.0.0``
  (WP-01; F-153, F-383).

### Added
- Promoted the Little's MCAR R oracle to schema v2 with reviewed R/package,
  platform, and generator-script SHA-256 provenance from the locked workflow.
- Added a locked R 4.4.2/``naniar`` v1.1.0 workflow that regenerates and
  validates scalar Little's MCAR oracle evidence with source/data SHA-256
  identities, without publishing raw records.
- Added a protected GitHub Pages deployment workflow for the Sphinx site and
  linked the package metadata and README documentation badge to the public URL.
- Added typed, validated contracts for missingness schemas, imputation plans,
  FCS kernels, MI data, and MI diagnostic results; existing imputation APIs
  retain their return contracts pending a deliberate migration.
- Added a versioned, privacy-preserving ``BenchmarkManifest`` contract for
  reproducible cross-tool numerical evidence without raw records.
- Added a machine-readable manifest for the frozen Little's MCAR oracle; its
  inherited R-version/platform provenance gap is now explicit rather than
  being presented as parity evidence.
- Deterministic DataFrame and configured-analysis SHA-256 provenance manifests.
- Closed-form Rubin pooling conformance tests and an evidence-gated competitor roadmap.
- Branch reconciliation and statistical TDD policy documents.
- `missingness_association_test`, an explicitly limited observed-data association
  screen with named results.

### Changed

- MICE results for a given `random_state` differ from earlier releases because
  chain seeds are now derived with `SeedSequence.spawn` (WP-05, F-246).
  `impute_mice` used to give chain *k* the seed `base_seed + k`, so chain 1 of
  `random_state=s` repeated chain 0 of `random_state=s + 1`; chains now come
  from `numpy.random.SeedSequence(base_seed).spawn(n_imputations)` and never
  share a stream, within a call or across consecutive seeds. Results stay
  deterministic for a given seed, a single chain equals the first chain of a
  multi-chain call, and `result.data.plan.seed_sequence` holds the derived
  seeds. The golden `mice` and `mice_history` entries were re-recorded; the
  default seed (`random_state=0`) is unchanged.
- Hardened the release workflow: publishing now depends on a job that runs the
  test suite, builds the distributions once and fails unless the pushed tag,
  ``missingly.__version__`` and the built wheel version are identical. PyPI
  publishing uses trusted publishing from a dedicated job (the only one with
  ``id-token: write``) in the ``pypi`` environment, the GitHub Release is
  created in a separate job with only ``contents: write``, the workflow default
  is ``contents: read`` and every action is pinned to a full commit SHA
  (WP-01-R, F-050).
- Renamed the `.gitignore` section for local working files and moved local tool patterns out of `.gitignore` (HYG-04).

- Recorded the authoritative Python 3.12 CI coverage baseline as 89.64%
  (3589/4004) and its `coverage-py312` artifact, without changing the
  separately tracked coverage-enforcement target.

- `diagnose_missing` now reports MCAR evidence without claiming to identify MAR or
  MNAR. Report recommendations require documented assumptions and sensitivity analysis.
- Scalar MI pooling now distinguishes `lambda` from small-sample `fmi` and rejects
  non-finite estimates or invalid within-imputation variances.
- Mixed KNN uses Missingly's internal Gower implementation rather than an external
  runtime package.
- Runtime and distribution versions now share one metadata source.
- Build metadata uses the SPDX license format and explicit package-data configuration,
  eliminating setuptools deprecation and ambiguous-package warnings.

### Fixed
- Removed public MAR-versus-MNAR identification claims. `mar_mnar_test` remains as a
  warning-emitting compatibility wrapper and will be removed in a future major release.
- Reporting edge cases, localized recommendations, RTL font fallback, Little's MCAR
  handling, and pandas 3-compatible UpSet rendering.
- Stale Sphinx module references, invalid NumPy-doc sections, and undeclared Pandoc
  requirements that prevented warning-free API and notebook documentation builds.

### Removed
- Placeholder-only test modules that reported skipped work without testing behavior.

## [1.0.0] - 2026-07-29

### Added
- **ReadTheDocs deployment**: `.readthedocs.yaml` added; live docs at
  https://missingly.readthedocs.io
- `Documentation` URL added to `pyproject.toml`.
- `numpydoc` added to `[docs]` optional dependencies.

### Changed
- `docs/source/conf.py`: version bumped to `1.0.0`, `numpydoc` + `napoleon`
  extensions enabled, `intersphinx` expanded to pandas/numpy/sklearn/scipy/matplotlib,
  `autodoc_mock_imports` added for optional deps, copyright year updated to 2026.
- Public API frozen: all modules expose `__all__`; breaking changes now
  require a major version bump.

### Fixed
- `conf.py` version was stale at `0.1.0` — now reads `1.0.0` / `1.0`.

## [0.3.0] - 2026-07-22

### Changed
- Refactored visualisation layer into structured modules (`visualisation.static`,
  `visualisation.interactive`) and improved documentation/examples for all public plots.
- `missingly/visualise.py` is now a thin re-export facade; all implementation lives
  in `missingly/visualisation/`.
- Smoke test suite (`tests/test_visualise_smoke.py`) extended to cover all public
  visualisation functions including sentinel `missing_values`, shadow scatter,
  parallel coordinates, span, group breakdown, and imputation diagnostics.

## [0.2.0] - 2026-04-15

### Added
- **KNN with Gower distance** (`metric="mixed"`) for `impute_knn` and
  `MissinglyImputer(strategy="knn", metric="mixed")`: statistically sound
  imputation for mixed numeric + categorical datasets.
- `impute_knn` now selects the distance metric via the `metric` parameter
  (`"euclidean"` default, `"mixed"` for Gower).
- `MissinglyImputer` accepts `metric` and forwards it to `impute_knn`.
- New tests: `test_impute_knn_mixed.py` — covers Gower distance, edge cases
  (all-numeric, all-categorical, single-column), and sklearn `Pipeline`
  compatibility.

### Fixed
- `impute_knn` no longer crashes on DataFrames that contain only categorical
  columns when `metric="euclidean"` (ordinal encoding is applied first).

## [0.1.0] - 2025-01-10

### Added
- Initial public release.
- `df.miss.*` accessor (mirrors R `naniar`).
- `MissinglyImputer` sklearn-compatible transformer.
- Visualisation module: `matrix`, `vis_miss`, `bar`, `miss_case`,
  `miss_var_pct`, `miss_patterns`, `miss_cooccurrence`, `heatmap`,
  `upset`, `miss_cluster`, `dendrogram`, `shadow_scatter`,
  `vis_miss_fct`, `vis_miss_by_group`, `vis_impute_dist`,
  `miss_impute_compare`, `scatter_miss`, `vis_miss_cumsum_var`,
  `vis_miss_cumsum_case`, `vis_miss_span`, `vis_parallel_coords`.
- Statistical tests: `mcar_test`, `mar_mnar_test`, `diagnose_missing`.
- Time-series support: `miss_ts_summary`, `vis_ts_miss`, `impute_ts`, `gap_table`.
- Multiple imputation: `impute_mice` with Rubin's Rules pooling utilities.
- HTML report generation: `create_report`.
- `data_quality_toolkit` integration: `heatmap` delegates to
  `data_quality_toolkit.visualization.correlation_heatmap` when available.
