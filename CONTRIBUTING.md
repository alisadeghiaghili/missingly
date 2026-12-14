# Contributing to missingly

First off, thank you for considering contributing to `missingly`. It's people like you that make open source such a great community.

## Where do I go from here?

If you've noticed a bug or have a feature request, please [open an issue](https://github.com/alisadeghiaghili/missingly/issues). It's generally best to discuss features before working on them to ensure they align with the project's goals.

## Fork & create a branch

If you're ready to contribute code, fork the repository and create a new branch for your feature or bug fix.

```bash
git checkout -b my-new-feature
```

## Get the code running

1.  Create a virtual environment.
2.  Install the package in editable mode with all the development dependencies:

```bash
pip install -e .[docs,test]
```

## Running tests

Please make sure to run the tests before submitting a pull request.

```bash
pytest
```

## Golden output tests

`tests/golden/impute_float64_golden.json` records the exact float64 output of
every imputation case per software stack (keyed by numpy major.minor, pandas
major, scikit-learn major.minor), because forest, boosting and chained-
equation output legitimately depends on those versions. A stack without
recorded values fails the test; it is never skipped. Recorded stacks:
`numpy2.0-pandas2-sklearn1.6`, `numpy2.2-pandas2-sklearn1.7`,
`numpy2.3-pandas2-sklearn1.7`, `numpy2.4-pandas3-sklearn1.9`,
`numpy2.5-pandas3-sklearn1.9`.

To record a new stack, run the capture script on that stack and merge the
result into the JSON file:

```bash
python tests/golden/capture_golden.py out.json
```

The **Record golden stack values** workflow (`.github/workflows/record-golden.yml`,
manual dispatch) records every Python-version stack the CI test job can resolve
on the same `pip install -e '.[test,all]'` resolution CI uses, and uploads one
JSON artifact per resolved stack. After an intentional behaviour change that
alters golden outputs (for example W-05/F-003 changed PMM donor selection):

1. Dispatch the workflow on the branch containing the change.
2. Download the artifacts; each run prints and names its `stack_key`.
3. Merge into `impute_float64_golden.json` using this rule:
   - **existing recorded stack** — merge only the intentionally changed cases
     (e.g. only the `pmm` entry); every other entry of an existing stack is a
     deliberate characterisation lock and must stay untouched;
   - **new stack key** — merge the whole payload so the golden test stops
     hard-failing on that stack.
4. Re-run the golden tests on the development stack and commit the merged JSON
   together with the behaviour change's re-record note in the test docstring.

Comparison allows 1e-12 relative/absolute difference, which absorbs platform
math-library rounding only. See the docstring of
`tests/golden/test_impute_float64_golden.py` for the re-recording policy.

## Lint ratchet

Ruff lint and format checks run as a ratchet rather than a hard zero. The
rule set in `pyproject.toml` (`[tool.ruff.lint]`) mirrors the families SonarQube
reports. Existing debt is recorded per file and rule in
`tools/ruff_baseline.json`. The baseline is generated with `ruff==0.17.3`,
the version pinned in `pyproject.toml`'s dev dependencies; use that exact
version so counts stay reproducible.

```bash
python tools/ruff_ratchet.py            # check against the baseline
python tools/ruff_ratchet.py --update   # rewrite the baseline after fixing debt
```

The check fails when a violation count rises, a new file/rule pair appears, or
a formatted file becomes unformatted. Fixing debt passes and prints a hint to
run `--update`; commit the refreshed baseline in the same pull request. Do not
raise the baseline to hide a new violation. Tests for the gate live in
`tests/test_ruff_ratchet.py`.

## Coverage ratchet

On top of the hard `fail_under` floor in `pyproject.toml` (the single source
of the minimum-coverage policy), CI enforces a *non-decreasing* coverage
ratchet: `tools/coverage_ratchet.py` compares the measured line and branch
coverage against `tools/coverage_baseline.json` and fails when coverage drops
beyond a documented 0.1-point tolerance (which absorbs interpreter/platform
measurement noise). A missing baseline file is a loud warning, never a
failure; the baseline is recorded once on a settled tree by the release
owner.

```bash
pytest tests/ --cov=missingly --cov-branch --cov-report=xml  # produce coverage.xml
python tools/coverage_ratchet.py                             # check against the baseline
python tools/coverage_ratchet.py --update                    # raise the baseline after coverage improved
python tools/coverage_ratchet.py --update --allow-lower      # ONLY with a reviewed, intentional drop
```

Rules:

- `--update` refuses to lower the baseline unless `--allow-lower` is also
  given; lowering is an explicit, reviewable decision committed in the same
  pull request.
- Fix a regression by testing the new or changed code — never by lowering
  the baseline or excluding the uncovered file.
- Do not copy measured percentages into documentation; the baseline file and
  `pyproject.toml` are the only sources.
- Tests for the gate live in `tests/test_coverage_ratchet.py`.

## Docstring gate

`tests/test_docstring_gates.py` is an executable docstring-quality gate for
the public API. It walks `missingly.__all__` and requires every symbol to
have a numpydoc-convention docstring: a one-line summary, sections in
numpydoc's canonical order, a `Parameters` section wherever the signature
takes parameters, a `Returns` section wherever the signature annotates a
non-`None` return, an `Examples` section, and no documented parameter that
does not exist in the live signature (the doc-vs-code integrity rule).

```bash
python -m pytest tests/test_docstring_gates.py -q -p no:cacheprovider
```

Rules:

- Fix violations by editing the docstring — never by weakening the gate.
- The gate's `EXEMPT` mapping is for genuinely exempt symbols only (each
  entry needs a written reason); it is not a place to park real violations.
- The CI quality job runs this gate on every pull request.

## What CI enforces

| Job | Gate |
|---|---|
| quality | ruff lint/format ratchet (`tools/ruff_ratchet.py`), `mypy missingly --ignore-missing-imports`, docstring gate, benchmark doctests, actionlint |
| test (3.9–3.14) | full pytest suite with branch coverage; `fail_under` from `pyproject.toml`; on 3.12 also the coverage ratchet (`tools/coverage_ratchet.py`) |
| polars | native Polars suite incl. Arrow parity and memory tests, plus Polars/Arrow adapter doctests |
| package | wheel + sdist build and `twine check` |
| docs | Sphinx HTML build with warnings as errors |

## Project rules

### Supported runtime

- **Target Python**: 3.9+. Target Python 3.9+ language and library features
  only; CI exercises Python 3.9 through 3.14.
- Core dependencies are `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`,
  `scikit-learn`, `statsmodels` and `jinja2`; `upsetplot`, Plotly, RTL support
  and Polars are optional extras. Do not add a dependency without prior
  discussion in an issue.
- Core code never imports `data_quality_toolkit` — not at import time and not
  at call time. The former forwarding shims were removed in the v2 line
  (issue #81); `tests/test_import_side_effects.py` pins the boundary.

### Quality gate

- CI fails below the `fail_under` value in `pyproject.toml`,
  currently 98% line and branch coverage. That file is the single source of
  the threshold; documents state the gate and do not copy a measured figure.
- Do not mask uncovered code with exclusions.
- Every defect starts with a failing regression test, committed before the fix.
  A passing smoke test is not evidence that a statistical method is correct.
- Always test these edge cases: an all-missing column or row, no missing data,
  mixed dtypes (int, float, str, category, datetime), high-cardinality
  categoricals, single-row and single-column frames, and duplicate column
  names (which must raise rather than corrupt data).
- Shared fixtures live in the root `conftest.py`; tests live in `tests/`.

### Documentation policy

- Use NumPy-style docstrings. Every module has a module docstring. Every public
  function documents a one-line summary and Parameters, Returns, Examples (and
  Notes for algorithm-specific behaviour); cite the source for a published
  algorithm. Type hints are required on public signatures.
- Parameters, Returns, Examples sections must be executable or verifiable
  against the code; a claim in documentation needs code and a test behind it.
- Record every user-visible change in `CHANGELOG.md` under `[Unreleased]`. When
  public behaviour changes, update `README.md` and the relevant `docs/` pages
  in the same pull request.
- Do not claim large-data support without a benchmark and a tested execution
  contract. Native Polars missingness summaries exist; full Arrow/Polars
  execution and million-row benchmarks are planned work.

### Public API in examples

Examples in documentation use only supported names:

```python
df.miss.impute(strategy="mean")
simulate_mcar(df, frac=0.2, random_state=42)
from missingly.report import create_report
from missingly.timeseries import gap_table, miss_ts_summary, vis_ts_miss, impute_ts
```

### Errors

Fail loudly with an actionable message. Prefer the most specific domain
exception at public boundaries: `MissinglyError` (base), `ImputationError`,
`InsufficientDataError`, `InvalidStrategyError`, `MissingColumnError` and
`ConfigurationError`. Never silently return a wrong result when input is bad.

### Workflow

1. Read the relevant modules before changing them.
2. Write the failing test first, then the implementation with full docstrings.
3. Run the whole suite; no regressions, warnings, skips or xfails are accepted
   without an issue, a rationale and an expiry.
4. Use Conventional Commits with the accurate type (`test:`, `fix:`, `feat:`,
   `docs:`, `chore:`, `ci:`), one bounded change per pull request, linked to an
   issue.

## Submitting a pull request

When you're ready to submit your pull request, please provide a clear description of the changes you've made. If your PR addresses an existing issue, please reference it in the description.

Thank you for your contribution!
