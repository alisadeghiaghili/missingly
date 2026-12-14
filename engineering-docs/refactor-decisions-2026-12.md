# Refactoring decision record — missingly

**2026-12-12** · Status: decisions approved; execution not started · Repository pin: `d4ab42a7c9a70c7f862da6d44272ca1c491ac82f` (clean working tree)

[فارسی](refactor-decisions-2026-12.fa.md) | **English** | [Deutsch](refactor-decisions-2026-12.de.md)

## 1. Background

`missingly` (version 2.0.0, license BUSL-1.1) is a Python package for diagnosing, visualising, and imputing missing data in pandas DataFrames. On 2026-12-12 its architecture was mapped with Archify and a static analysis<sup id="fnref-static-analysis"><a href="#fn-static-analysis">1</a></sup> was run on the pinned commit. This record captures the approved refactoring decisions so they survive outside the chat session.

## 2. Architecture diagram

- The interactive diagram is stored at [diagrams/missingly-architecture.html](diagrams/missingly-architecture.html); the editable candidate lives at `.archify/architecture-missingly-20261214-140000/candidate.json` (regenerated 2026-12-14 for the `mice.py` / `_model_impute.py` split; it supersedes the 2026-12-12 candidate at `.archify/architecture-missingly-20261212-142700/candidate.json`).
- It shows 19 components and 31 relationships in two regions — "Analysis & visualisation" and "Imputation engine" — plus the external `scikit-learn` and `matplotlib/seaborn` (+Plotly) dependencies.
- Every component carries source references; 39 references were verified against commit `35b3da3`.
- The analysis workbench (findings, Atlas, AI tasks) is at `.archify/code-analysis-missingly-20261212-150500/analysis/repo.analysis.html`.

<details>
<summary>Regenerating the diagram</summary>

The full command is preserved with the candidate file; the output is rewritten to the diagram path:

```bash
node <archify>/bin/archify.mjs finalize architecture \
  .archify/architecture-missingly-20261214-140000/candidate.json \
  engineering-docs/diagrams/missingly-architecture.html \
  --repo-root . --quality showcase --json
```

</details>

## 3. Analysis findings

The analysis ran on the working tree with the Python adapter (pyright-parser, Python 3.14 syntax) and found 21 findings — 0 errors, 4 warnings, 17 info — with no import cycles<sup id="fnref-import-cycle"><a href="#fn-import-cycle">2</a></sup>. Coverage: 36 package files analysed, 110 test/generated files excluded by role; rules run: `coupling/import-cycle`, `coupling/cycle`, `coupling/hub`, `coupling/concentration`, `coupling/internal-leak`, `complexity/function`. Limits: this is a static analysis<sup id="fnref-static-analysis-2"><a href="#fn-static-analysis">1</a></sup> — no tests or runtime checks were executed; 775 external symbols are unresolved (third-party libraries); `docs-source`, `manual_tests`, and `tools` are outside the diagram.

| # | Finding | Location |
|---|---|---|
| W1 | `impute_mice` has cyclomatic complexity<sup id="fnref-cyclomatic-complexity"><a href="#fn-cyclomatic-complexity">3</a></sup> 36 across 346 lines | `missingly/impute.py:1678` |
| W2 | `impute.py` is 3432 lines (threshold 1500) | `missingly/impute.py` |
| W3 | `static.py` is 2721 lines (threshold 1500) | `missingly/visualisation/static.py` |
| W4 | `_canonical_json` has cyclomatic complexity 32 across 71 lines | `missingly/provenance.py:29` |

## 4. Decisions (priority order)

1. **Move shared helpers into `_dtypes.py`.** `hotdeck.py` (`hotdeck.py:64`) and `transformer.py` (`transformer.py:98-102`) currently import private helpers from `impute.py` (`_normalize_missing`, `_restore_categorical_dtype`, `_fill_nan_with_col_means`, `_LEGACY_ENCODED`). Moving them into the internal dtype layer removes the reverse dependency and shrinks `impute.py`.
2. **Split `visualisation/static.py` by plot family** — matrix plots, summary/percentage plots, and special plots (upset, parallel coordinates). The `visualise.py` facade and the public re-exports stay unchanged, so the public API does not move.
3. **Extract the MICE engine into `mice.py` only when FCS behaviour is going to change.** Otherwise `impute_mice` stays in place with targeted tests; the separable branches are temporal-target encoding, the categorical ordinal-encoding path, the numeric Bayesian-ridge fit, and the FCS loop. *(Executed 2026-12-12 as a standalone behaviour-preserving extraction — see the item 3 note in the status section below.)*
4. **Replace the if/elif chain in `_canonical_json` with a dtype→handler dispatch table.** The function is self-contained (no incoming callers), so the change is cheap and covered by the existing provenance tests. *(Executed 2026-12-12 after contract hardening — see the item 4 note in the status section below.)*

**Safety rule for every step:** the golden tests<sup id="fnref-golden-test"><a href="#fn-golden-test">4</a></sup> under `tests/golden/` — including the frozen oracle `tests/golden/legacy_transformer.py` — must keep passing, and the project test suite runs after each step.

## 5. Agreed execution scope (2026-12-12)

- Items 1 and 2 are approved for execution now: both are mechanical and covered by existing tests.
- Items 3 and 4 are deferred until a concrete reason exists — an FCS behaviour change for item 3, a provenance change for item 4. *(Both were subsequently executed on 2026-12-12 — item 4 once its contract was hardened, and item 3 as a behaviour-preserving extraction; see below.)*

**Execution and release status (2026-12-12):** Items 1 and 2 were executed and merged into `main` (`4bd06f6` and `193b219`/`034c87a`). Two pre-existing blockers on the same path were fixed along the way: deterministic weighted hot-deck donor selection for distance ties (`e41fa07`), and the merge of the temporal-target fix for sklearn 1.10 (`184ab7f`, #128) plus a pandas-version-robust test normalisation (`903a95c`) and release-workflow extras alignment (`fb3c48b`). The full CI matrix went green and version `2.0.1` was published to PyPI and as a GitHub Release (tag `v2.0.1`). Of the analysis findings, the `static.py` size warning is resolved by the split; the `_canonical_json` complexity warning is resolved by the dispatch-table refactor below; the `impute.py` size is reduced by the MICE extraction below, and the `impute_mice` complexity warning moves with the engine into `mice.py` (item 3 executed).

**Item 4 execution (2026-12-12):** Item 4 was re-examined before execution and the contract was hardened first so the refactor could be verified. The provenance tests had only exercised exact types, so two gaps were closed: `pd.NaT`, numpy integer/bool scalars, and subclasses of supported types are now pinned (a `datetime` subclass must reach the `datetime` branch, and a `namedtuple` must canonicalise as a tuple). The if/elif chain was then replaced with an ordered `(predicate, encoder)` dispatch table that reuses the existing `_dtypes.classify_column` idiom. The `pd.NA`/`pd.NaT` identity check and the trailing `pd.isna` catch-all are preserved outside the table, and the encoder order preserves the subclass hierarchy (`pd.Timestamp` before `datetime`, `datetime` before `date`). The refactor is behaviour-preserving by direct comparison: `dataframe_fingerprint` digests for a representative frame, with and without operation context, are byte-identical before and after, and the full suite is green. The W4 complexity finding is resolved — ruff now reports zero `C901`, `PLR0911`, and `PLR0912` findings for `provenance.py`.

**Item 3 execution (2026-12-12):** The MICE engine was extracted into a new `missingly/mice.py` as a behaviour-preserving refactor, carried out without waiting for an FCS behaviour change. The engine — `impute_mice` and its private helpers (`_mice_model_failure`, `_run_mice_with_history`, `_drop_boolean_bounds`, `_fill_categorical_gaps`, `_chain_seeds`, `_mice_impute_array`, `_mice_conditional_model_contract`, and the MICE-only validators `_validate_visit_sequence`, `_validate_bounds_intervals`, `_is_real_number`) — now lives in `mice.py`. The categorical ordinal-encoding pair (`_split_encode`, `_decode`) and the shared execution guards (`_resolve_strict_mode`, `_warn_if_large`) moved to a new `missingly/_impute_helpers.py` so both `impute.py` and `mice.py` can use them without an import cycle. `impute.py` re-exports `impute_mice` and `_fill_categorical_gaps` so the historical `missingly.impute` import paths keep working. The refactor is behaviour-preserving: `impute.py` shrank from 3432 to 2364 lines and the full suite (3863 tests, including the MICE golden fixtures) is green. Ruff moved the matching debt with the code — `impute.py` C901, E501 and UP006 all dropped, and `mice.py`'s modernised type hints eliminated its UP006/UP035 — and the baseline was refreshed. W1 (the `impute_mice` complexity) moves rather than resolves (the function is unchanged, now at `mice.py:533`), and W2 (the `impute.py` size) is reduced but `impute.py` is still above the 1500-line threshold.

## 6. Follow-up review and complexity sweep (2026-12-14)

**Follow-up review (2026-12-14):** A fresh Archify analysis of the refactored tree found 19 findings — 0 errors, 3 warnings, 16 info: W1 (`impute_mice` cyclomatic complexity 36, now in `mice.py`), W2 (`impute.py` at 2373 lines), a new `coupling/concentration` warning (the `missingly` package holds 76% of the analysed source lines), and 16 info-level complexity/nesting signals across the modules; W3 and W4 were confirmed resolved. All three follow-up directions were approved — the review itself, the info-level complexity reduction, and the full resolution of W1 and W2 — under the guardrail that nothing needed or still-to-be-implemented may be deleted: every change is a behaviour-preserving reorganisation.

**W2 execution (2026-12-14, `4262386`):** The model-based imputers were extracted into a new `missingly/_model_impute.py`: `impute_logreg`, `impute_polyreg`, `impute_polr`, `impute_rf`, `impute_gb` and their shared helpers (`_encode_feature_pair`, `_encode_features`, `_fill_feature_matrix`, `_temporal_target_codes`, `_assign_labels`, `_ordinal_target_categories`, `_is_nan_scalar`, `_missing_to_nan`, `_impute_column_by_column`, `_warn_unsupported_incomplete`). `impute.py` re-exports every moved name so the historical `missingly.impute` import paths keep working, and `_LEGACY_CONDITIONAL` moved to `_dtypes.py` beside `_LEGACY_ENCODED`. `impute.py` shrank from 2373 to 1186 lines — W2 resolved. Three test files that monkeypatched estimator classes on `missingly.impute` now patch `missingly._model_impute` instead.

**W1 execution (2026-12-14, `810a85d`):** `impute_mice` was split by extracting its execution-control validation (`_resolve_imputation_mask`, `_validate_predictor_matrix`, `_resolve_bounds`, `_require_observed_targets`) and its `return_result` assembly (`_build_imputation_result`) into named helpers; the validation order, exception types, and messages are unchanged. The ruff `C901` finding for `mice.py` (complexity 28 by its counter) is gone — W1 resolved.

**Info-level sweep (2026-12-14):** All 16 info findings were reduced by the same behaviour-preserving method (`a7a5f4c`, `e7171f6`, `9db4e9d`, `dca3f1b`): the `mi_contracts` validators and the transformer opaque-column split; the polr statsmodels backend/fallback blocks and the shared nominal-target column helper (also used by polyreg), the MICE history-loop initialisation/feature-selection/bounds helpers, `impute_ts` method resolution and per-method filling, and `simulate_mixed` seed/spec validation; the Plotly heatmap significance mask (vectorised to an identical result), the UpSet empty-state/combination-count/panel-trace helpers, the matplotlib heatmap significance mask, and `miss_impute_compare` column resolution/row drawing; the Gower numeric-range and pair-distance helpers; the comparison masking/scoring/finalisation helpers; and Little's MCAR argument/data validation and chi-square accumulation.

**Final verification (2026-12-14):** A fresh Archify run reports 1 finding — 0 errors, 1 warning, 0 info. The remaining warning is the `coupling/concentration` fact that the `missingly` package holds 76% of the analysed source lines; it is accepted with reason: `missingly` is the project's only production package, the share is a static fact about a single-package project rather than evidence that a module should be split, and the file-level size warnings that drove the earlier splits are all resolved. Quality gates: the full suite is green (3863 passed, 6 skipped, including the golden tests and the MICE fixtures), mypy is clean over 39 files, and the ruff ratchet is green with the refreshed baseline (total debt decreased).

**Release (2026-12-14):** The full CI matrix went green and version `2.0.2` was published to PyPI and as a GitHub Release (tag `v2.0.2`). The release contains the changes listed under `2.0.2` in the changelog — all internal refactoring with no public API change — on top of `2.0.1`.

---

<p id="fn-static-analysis" dir="ltr" align="left"><strong>1.</strong> <bdi>Static analysis</bdi> — examining source code without executing it. Findings are maintenance signals, not proof of runtime defects. <a href="#fnref-static-analysis" aria-label="Back to text">↩</a></p>

<p id="fn-import-cycle" dir="ltr" align="left"><strong>2.</strong> <bdi>Import cycle</bdi> — module A imports module B and B imports A, directly or transitively, so they cannot load or be reasoned about independently. The analysis found none in this package. <a href="#fnref-import-cycle" aria-label="Back to text">↩</a></p>

<p id="fn-cyclomatic-complexity" dir="ltr" align="left"><strong>3.</strong> <bdi>Cyclomatic complexity</bdi> — the number of independent paths through a function (roughly, decision points plus one). Higher values are harder to read and to test fully. <a href="#fnref-cyclomatic-complexity" aria-label="Back to text">↩</a></p>

<p id="fn-golden-test" dir="ltr" align="left"><strong>4.</strong> <bdi>Golden test</bdi> — a test that pins the output of a reference implementation; after a refactor the recorded values must still match. <a href="#fnref-golden-test" aria-label="Back to text">↩</a></p>
