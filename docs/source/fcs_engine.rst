Fully conditional specification (FCS) engine
============================================

.. currentmodule:: missingly._fcs

.. note::

   **Status (issue #71).** ``impute_fcs`` is a new, statistically motivated
   FCS engine shipped alongside — not inside — the legacy
   :func:`missingly.impute.impute_mice`, whose behaviour is pinned by the
   golden-fixture matrix and deliberately unchanged. The engine is verified
   by seeded simulation studies and closed-form conditional-model recovery
   tests (numbers below). **Cross-tool parity with R ``mice`` is NOT
   established**: the fixture scaffolding exists
   (``tests/fixtures/fcs_r_cross_tool/``) but the R side has not been
   executed (R is not installed on the development machine). Do not treat
   ``impute_fcs`` as a validated drop-in for ``mice::mice`` until that
   comparison has run.

Public API
----------

.. autofunction:: missingly._fcs.impute_fcs

The engine is exposed as ``missingly.impute_fcs`` (added to ``__all__``).
It returns Rubin-compatible completed DataFrames (a list when
``n_imputations > 1``); pooling stays in :mod:`missingly.mi`
(``pool_scalar_estimates``, ``pool_linear_regression_results``,
``mi_with``/``mi_fit``).

Conditional-model contracts
---------------------------

Each incomplete target column receives one of five kernels, assigned
automatically from the observed data or requested explicitly via
``methods``:

====================  ================  =============================================
target                auto method       conditional model
====================  ================  =============================================
numeric               bayesian_ridge    BayesianRidge posterior draw (mean + std)
2 observed levels     logit             statsmodels Logit MLE; Bernoulli draws
3+ unordered levels   multinomial       statsmodels MNLogit MLE; draws from probs
ordered categorical   ordered           statsmodels OrderedModel, proportional odds
numeric (explicit)    pmm               Type-1 shared-draw predictive mean matching
====================  ================  =============================================

The ``pmm`` kernel is numeric-only and must be requested through
``methods``; it follows the Type-1 convention of
:func:`missingly.impute.impute_pmm`: recipients and donors are scored with
the *same* ``BayesianRidge`` posterior draw, the ``n_nearest_donors``
closest donors are ordered canonically (distance, then index), and one is
chosen uniformly at random per recipient.  The implementation is the shared
:func:`missingly.impute._pmm_impute_column` helper, so donor selection is
identical to ``impute_pmm``.

Degenerate cases (documented, not separate ids): a target with no predictors
is resampled from its observed values (numeric) or empirical category
distribution (categorical); a categorical target with a single observed
level is filled with that level (``"constant"``); a conditional model whose
fit or prediction raises falls back to the observed column mean/mode with a
:class:`UserWarning`, or raises :class:`~missingly.exceptions.ImputationError`
under ``strict_mode=True`` (the :mod:`missingly.mice` convention).

FCS machinery
-------------

* **Visit sequence** — every sweep updates the targets in ``visit_sequence``
  (default: column order). Validated exactly like ``impute_mice``'s.
* **Predictor matrix** — every other modelled column by default; a boolean
  0/1 matrix (zero diagonal, validated like ``impute_mice``'s) selects
  predictors per target. Complete opaque columns (datetime, timedelta,
  mixed object) are neither modelled nor used as predictors.
* **Bounds** — inclusive numeric bounds clip only newly imputed numeric
  values, after each draw; observed cells are never clipped. Boolean-column
  bounds follow the ``impute_mice`` FutureWarning-and-drop convention.
* **Where mask** — an aligned boolean mask may only *restrict* the originally
  missing cells. Observed cells are never touched (pinned by tests and by
  the :class:`~missingly.mi_contracts.MIData` contract under
  ``return_result=True``); cells excluded by ``where`` stay missing.
* **Dtype handling** — the package's normalisation layer: numeric columns
  (including ``Int64``/``Float64``/``float32``) round-trip in their original
  dtype (integer cells rounded, ties to even); ``bool``/``boolean``/
  ``category``/``string``/``object`` keep their dtype; incomplete datetime,
  timedelta or mixed-object targets raise
  :class:`~missingly.exceptions.UnsupportedDtypeError`; complete opaque
  columns pass through unchanged.
* **Seeding** — ``random_state`` follows the package seed contract; per-chain
  seeds come from ``numpy.random.SeedSequence(base_seed).spawn`` exactly as
  in :func:`missingly.mice.impute_mice`, and every stochastic draw inside a
  chain comes from that chain's single ``numpy.random.Generator``. Same
  seed ⇒ byte-identical output (pinned by tests).

Iteration control and convergence
---------------------------------

Chains run at most ``max_iter`` sweeps. Convergence is assessed per chain on
the change of each target's *expected* imputed value — the conditional
predictive mean, i.e. the deterministic component of the draw. The noise of
the individual Bernoulli/multinomial/posterior draws is deliberately **not**
part of the criterion. A chain converges when that maximum absolute change
is below ``convergence_tol`` for ``convergence_patience`` consecutive
sweeps, and then stops early; non-converged chains emit a ``UserWarning``
naming the chain indices and are reported through ``return_result``
(``validation["all_chains_converged"]``).

The default tolerance (``5e-2``) is an **advisory heuristic**, calibrated on
seeded simulations of this package:

* a clean numeric chain (n = 600, 30 % missing, strong signal) settles at
  about 1e-3 per sweep and converges within ~4 sweeps even at ``1e-2``;
* a settled *mixed-data* FCS chain still fluctuates by about 0.005–0.07 per
  sweep even after 30 sweeps, because draw noise propagates through the
  imputed predictor cells — the default sits above that noise floor;
* a chain below ``convergence_patience + 1`` sweeps, or one moving by O(1)
  per sweep, never satisfies the criterion and is flagged.

For a rigorous between-chain assessment, run
:func:`missingly.diagnostics.mice_convergence` (Gelman–Rubin R-hat,
threshold 1.1) on the ``return_history`` traces with ``n_imputations ≥ 2`` —
the traces are in exactly that format.

What IS verified (seeded, reproducible on the pinned stack)
-----------------------------------------------------------

**Conditional-model recovery** (``tests/test_fcs_contracts.py``, large
simulated samples):

* numeric: the slope of 60-repetition-averaged posterior draws recovers the
  true slope 2.0 as **2.035** (tolerance 0.15); kernel expectations equal
  the ``BayesianRidge`` predictive mean to 1e-10.
* binary: the statsmodels ``Logit`` MLE recovers ``(0.5, 1.5)`` as
  **(0.538, 1.541)** (tolerance 0.1); fitted probabilities match the true
  logistic curve with max error **0.010** (tolerance 0.03); 200-repetition
  Bernoulli draw frequencies match within 0.14 per row (4 standard errors
  of 200 draws) and within 0.02 overall.
* multinomial: fitted category probabilities match the true softmax with
  max error **0.014** (tolerance 0.03) — after fixing a missing-intercept
  bug this suite caught (pre-fix max error 0.154); draw frequencies match
  mean fitted probabilities within 0.02.
* ordinal: cumulative probabilities are monotone in the predictor
  (proportional odds); fitted probabilities at x = 0 match the empirical
  conditional distribution within 0.10 (empirical-se limited).
* PMM: every imputed value is an exact copy of an observed value; imputed
  values correlate > 0.5 with the predictor; donor selection is centring-
  invariant (same convention as ``impute_pmm``, atol 1e-9).

**Simulation study** (``tests/test_fcs_simulation.py``; n = 400, 25 %
missing, max_iter = 5, 5 repetitions per cell, seeds pinned):

==============================  ==========  ==========
quantity                        impute_fcs  impute_mice
==============================  ==========  ==========
MCAR numeric bias (cond. mean)     +0.060      -0.003
MCAR numeric RMSE (true y)          1.42       1.42
MCAR imputed slope (true 1.5)       1.57       1.46
MCAR binary proportion bias         +0.039      +0.227
MAR numeric bias (cond. mean)       -0.066      -0.065
MAR numeric RMSE (true y)           1.41       1.35
MAR binary proportion bias          +0.018      +0.196
==============================  ==========  ==========

The binary rows are the discriminating comparison: the legacy engine's
ordinal-encoded Bayesian-ridge approximation misplaces the completed-cell
proportion by about +0.2, while the FCS logistic kernel stays within about
+0.04. Numeric targets share the same posterior-draw kernel in both
engines, so those rows are a consistency check, not a differentiator.
Rubin pooling of five FCS chains through ``mi.pool_scalar_estimates``
produces a pooled mean within 0.15 of truth, positive between-chain
variance, ``fmi`` in [0, 1), and pooled 95 % intervals covering the truth
in ≥ 3 of 5 seeded reps.

**Engine invariants** (``tests/test_fcs_engine.py``): observed cells
byte-identical across every dtype family; ``where`` restriction semantics;
visit-sequence validation and order sensitivity; predictor-matrix
validation and effect; bounds clipping (imputed cells only); seed
determinism and the ``SeedSequence.spawn`` chain-seed convention;
``n_imputations`` independence; convergence flag + warning paths;
``return_result`` typed contract (``MIData``/``ImputationPlan`` invariants);
degenerate-dtype boundaries; strict-mode raise vs mean/mode fallback.

What is NOT verified
--------------------

* **Cross-tool parity with R ``mice``.** ``tests/fixtures/fcs_r_cross_tool/``
  contains the fixture CSV, the Missingly aggregate generator, the planned
  ``mice`` R generator (pinned to mice 3.19.0, seed 71), a provisional
  tolerance contract, and a validator. **The R side has never been
  executed** (no R on the development machine); the committed tolerances
  are loose placeholders marked
  ``"status": "provisional_pending_r_execution"``. Running the comparison
  is a CI/manual step (see the fixture README). Until then, no parity,
  agreement, or equivalence claim of any kind is made.
* **General inferential parity.** No Rubin-inference comparison against R
  (``mice::pool``) has been executed; the Rubin quantities in the study
  above exercise this package's own pooling only.
* **Beyond the simulated scenarios.** The MAR evidence covers one MAR
  mechanism (missingness through ``sigmoid(0.8 + 0.7x)``); MNAR, interactions,
  non-linear conditional models, and survey weights are not studied.
* **Conditional-model adequacy in general.** Recovering a known DGP does
  not validate the engine on arbitrary real data; the imputation model is
  only as good as its conditional specification.

Limitations
-----------

* **Performance.** Each sweep refits the conditional models with
  statsmodels/sklearn; wide frames with many incomplete columns are slower
  than the legacy engine's single-kernel path. The large-DataFrame warning
  applies.
* **Convergence heuristic.** The per-chain criterion is absolute and
  advisory (see above); single-chain FCS convergence cannot be assessed
  rigorously, and the flag is a diagnostic, not proof of stationarity.
* **No follow-up equations / passive imputation.** Transformations and
  interactions must be materialised as columns before imputation.
* **Datetime/timedelta/mixed-object columns** are never modelled (they
  raise when incomplete), matching the package-wide modelled-dtype policy.
* **One frame at a time.** No cluster/panel structure, no survey design,
  no block-wise visit schedules.

Example
-------

.. code-block:: python

   import missingly as mi

   completed = mi.impute_fcs(
       df,
       max_iter=10,
       random_state=42,
       n_imputations=5,
       methods={"income": "pmm"},          # predictive mean matching
       bounds={"age": (18, 120)},          # numeric bounds only
   )
   pooled = mi.pool_scalar_estimates(
       [frame["income"].mean() for frame in completed],
       [frame["income"].var(ddof=1) / len(frame) for frame in completed],
   )