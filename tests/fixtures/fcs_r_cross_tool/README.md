# FCS cross-tool fixture scaffold (issue #71) — R `mice` comparison

**Status: scaffolding only. The R side has NOT been executed.** No parity
claim is made anywhere in this directory. R is not installed on the
development machine (`where.exe Rscript` finds nothing), so only the
Missingly side of the comparison is locally runnable.

## What is here

| file | role | locally runnable |
| --- | --- | --- |
| `fcs_cross_tool.csv` | deterministic synthetic fixture (200 rows; numeric, binary, unordered, ordinal targets, ~20 % missing each). Regenerate with `python generate_fcs_fixture_csv.py`. | yes |
| `generate_fcs_reference.py` | runs `missingly._fcs.impute_fcs` (default `m=3`, `maxit=10`, seed `71`) and writes aggregate JSON: per-chain/pooled completed-cell means, pooled category proportions, Rubin-pooled slope (`mi.pool_scalar_estimates`). | yes |
| `generate_mice_reference.R` | the planned R `mice` counterpart emitting the same aggregate schema (`mice` 3.19.0 pinned in the header; `polr` needs the recommended `nnet` package). | **no — pending R execution in CI or a manual step** |
| `cross_tool_contract.json` | identity fields + provisional absolute tolerances per metric. `status: provisional_pending_r_execution` — the tolerances are loose placeholders, NOT reviewed agreement bounds. | n/a |
| `validate_fcs_cross_tool.py` | compares a Missingly subject artifact with an R reference artifact under the contract: CSV SHA-256, running-version pin, per-metric tolerance families (`pooled_mean_*`, `pooled_prop_*`, `rubin_*`). | yes (with synthetic artifacts in tests) |

## How the comparison is meant to run

1. CI (or a manual step on an R machine) runs `generate_mice_reference.R`
   against `fcs_cross_tool.csv` with the pinned `mice` version and the seed
   in the contract, producing `fcs_reference_r.json`.
2. `python generate_fcs_reference.py` produces `fcs_reference_subject.json`
   on the same CSV.
3. `python validate_fcs_cross_tool.py fcs_reference_r.json
   fcs_reference_subject.json cross_tool_contract.json` fails loudly on
   identity drift (CSV digest, Missingly version) or on any metric outside
   its provisional tolerance.

## Honesty notes

- The committed tolerances are provisional. They were chosen to be loose
  enough for a first run, not reviewed; tighten them only after the R side
  has actually executed and the differences have been inspected.
- `impute_fcs` and R `mice` use different conditional-model implementations
  (Bayesian-ridge posterior draws vs `norm`'s, statsmodels vs R's internal
  logistic/multinomial/ordinal fits), so exact agreement is not expected;
  the fixture compares aggregate completed-value distributions and Rubin
  quantities, not cell-level values.
- Until step 1 has run at least once, this fixture proves only that the
  scaffolding works — see `tests/test_fcs_r_fixture_scaffold.py`.