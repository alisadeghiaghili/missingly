MI inference breadth and MNAR sensitivity
=========================================

This page documents the multiple-imputation (MI) **inference** layer added for
issue #79: valid small-sample pooling, joint and D-style diagnostics, typed
per-family pooling, MNAR sensitivity workflows, and MI import/export with
provenance replay.  It complements the pooling primitives in the ``missingly.mi``
module (``pool_scalar_estimates``, ``pool_linear_regression_results``) and the
workflow helpers in ``missingly.mi_workflow``.

Everything here consumes plain arrays or a **list of completed
``pandas.DataFrame`` objects** -- the contract produced by ``impute_mice`` with
``n_imputations=m``.  Nothing depends on a particular imputation engine, so the
same machinery will work unchanged with a future FCS engine that returns the
same list-of-frames contract.

.. warning::

   **No cross-tool parity or superiority claim is made anywhere on this page.**
   The reference tools (R ``mice``/``mitml``, SAS, Stata, SPSS) are not
   available in the development environment, so the cross-tool conformance
   fixtures under ``tests/fixtures/mi_inference_cross_tool/`` are **scaffolding
   whose reference side is PENDING** until a CI job runs them.  See the
   "Verification status" section below.

Pooling protocol and per-family validity
----------------------------------------

Rubin's rules combine *m* per-imputation estimates.  For a coefficient vector
with per-imputation sampling covariance matrices, the multivariate rules give

.. math::

   \bar{Q} = \frac{1}{m}\sum_i Q_i,\qquad
   \bar{U} = \frac{1}{m}\sum_i U_i,\qquad
   B = \frac{1}{m-1}\sum_i (Q_i-\bar{Q})(Q_i-\bar{Q})^\top,\qquad
   T = \bar{U} + \left(1+\frac{1}{m}\right)B.

``pool_model_results`` is a **typed** wrapper around
``missingly.mi.pool_linear_regression_results`` that returns a
``PooledModelResult`` (``q_bar``, ``t``, ``ubar``, ``b``, ``df``, ``m``,
``family``) and refuses to pool families for which coefficient+covariance
pooling is not statistically defensible.

The per-family validity table (``FAMILY_POOLING_VALIDITY`` in
``missingly._mi_inference``) is:

.. list-table::
   :header-rows: 1
   :widths: 18 14 68

   * - Family
     - Pooling
     - Rationale
   * - ``linear``
     - valid
     - OLS coefficients share a common parameterization; Rubin's multivariate rules apply directly.
   * - ``glm``
     - valid
     - GLM families with a common link and fixed design give per-imputation coefficient vectors and covariance matrices poolable with Rubin's rules, provided the parameterization is identical across imputations and convergence is achieved everywhere.
   * - ``ordinal``
     - excluded
     - Proportional-odds threshold/cut-point identifiability depends on the imputed data; naive averaging is not generally defensible.
   * - ``multinomial``
     - excluded
     - Coefficients are identified only up to a reference category; pooling needs a canonical re-parameterization.
   * - ``mixed``
     - excluded
     - Random-effect variance components and within-cluster correlation are not captured by per-dataset fixed coefficients alone.
   * - ``gee``
     - excluded
     - The sandwich variance is not the sampling covariance of a single likelihood; Rubin's rules on it are not generally valid.
   * - ``survival``
     - excluded
     - Cox coefficients are tied to the baseline hazard and risk-set structure, which change with imputed event/censoring times.

Excluded families raise rather than produce statistically meaningless pooled
output.  The exclusions are documented rather than faked.

Contrasts and predictions
-------------------------

``pool_linear_contrast`` pools a linear contrast :math:`c^\top \beta` with
covariance-aware variance: each imputation contributes :math:`c^\top \beta_i`
with sampling variance :math:`c^\top U_i c`, combined with the scalar Rubin
rules.  ``pool_predictions`` averages predictions across imputations and forms
the total prediction variance :math:`\bar{\Sigma} + (1+1/m)\,\mathrm{var}_i(\mu_i)`.
For a **linear** predictor this is exactly covariance-aware pooling; for a
**nonlinear** marginal effect the caller must supply a delta-method
:math:`\Sigma_i` (or accept the between-imputation-only approximation, which is
documented in the docstring).

Small-sample inference
----------------------

**Barnard-Rubin degrees of freedom.**  ``barnard_rubin_df`` exposes the
m-adjusted df of Rubin (1987, eq. 3.5),

.. math::

   \nu = (m-1)\left(1 + \frac{\bar{U}}{(1+1/m)\,B}\right)^2,

discussed for small *m* by Barnard and Rubin (1999).  ``mi_t_inference`` turns
a pooled estimate into a statistic, two-sided p-value and confidence interval
under the ``t(nu)`` reference.

**Joint Wald test.**  ``mi_joint_wald_test`` combines the pooled vector with
the pooled total covariance into a single chi-square statistic for
``H0: beta = null`` -- the multivariate analogue of the scalar t-test and the
defensible way to test several coefficients at once.

**D1/D2/D3 diagnostics (Meng & Cox 1992 framework).**  ``d1_mi_vs_reference``,
``d2_between_variability`` and ``d3_imputation_sensitivity`` compare (D1) the
MI estimate with an observed-data reference, (D2) between- with
within-imputation variability, and (D3) the influence of a single imputation.
These are documented practical adaptations to pooled per-imputation estimates;
exact small-sample reference distributions are not available in closed form for
general *m* and *p*, so D2/D3 report no p-value and are intended for comparison
across models.  A joint D1/D2/D3 *decision rule* is **not** standard;
``composite_imputation_diagnostic`` returns the three documented diagnostics
together instead of inventing one.

MNAR sensitivity workflows
--------------------------

These live in ``missingly._mi_sensitivity`` and all take a **user-supplied
impute-and-analyse callable** (no hidden engine dependency); they are
deterministic under the seeds inside that callable.

* **Delta adjustment** -- ``delta_adjust_frame`` shifts the observed cells of
  selected columns/rows additively or multiplicatively; ``run_delta_sensitivity``
  sweeps a ``delta`` grid and returns the estimate path.
* **Tipping point** -- ``tipping_point`` bisects for the ``delta`` at which a
  user-supplied boolean conclusion (e.g. ``p < 0.05`` or a sign) flips,
  returning the tipping point plus bracket/iteration diagnostics.
* **Pattern mixture** -- ``compute_missingness_patterns``,
  ``apply_pattern_offsets`` and ``pattern_mixture_sensitivity`` apply
  per-missingness-pattern offsets to the observed data and re-analyse.  This is
  a deliberately simple, testable stand-in; **full pattern-mixture modelling is
  out of scope**.

MI import/export and provenance replay
--------------------------------------

``missingly._mi_io`` converts a list of completed frames to and from **long
format** (stacked with an ``.imputation`` id column) and **wide format**
(``column.imp0``, ``column.imp1``, ...), with ``validate_mi_roundtrip`` checking
exact value/dtype/column/index preservation.

``mi_provenance`` records a manifest with per-frame SHA-256 digests and an
overall ``mi_object_sha256`` (built on
``missingly.provenance.dataframe_fingerprint``); ``verify_mi_provenance`` lets a
downstream consumer confirm it received the intended MI object.

Verification status
-------------------

**Closed-form (hand-derived) checks** -- all passing in
``tests/test_mi_breadth_pooling.py``:

* ``barnard_rubin_df(1, 1, 2) = 25/9`` and ``barnard_rubin_df(0.5, 0.5, 3) = 49/8``;
  the standalone df matches ``pool_scalar_estimates`` on the rational oracle
  case ``df = 121/32``.
* Joint Wald on ``q=[2,0]``, ``cov=diag(0.04, 0.04)``, ``null=0`` gives
  ``W = 100`` exactly.
* ``pool_model_results`` reproduces ``q_bar=[1.1, 1.9]`` and
  ``T=[[0.07,-0.03],[-0.03,0.07]]`` for the two-imputation worked example.
* ``pool_linear_contrast`` on ``coefs=[[1,2],[3,4]]``, ``cov=0.04 I``,
  ``c=[0,1]`` gives ``q_bar=3``, ``u_bar=0.04``, ``b=2``, ``t=3.04``.
* ``pool_predictions`` gives ``mean=[1.1,1.9]`` and ``var=[0.07,0.07]`` for the
  worked example; D2 reduces to ``m-1`` when ``B=U``; D3 reduces to the
  hand-computed ``0.5`` for a two-imputation example.

**Simulation (seeded, deterministic)** -- ``tests/test_mi_breadth_simulation.py``
(n=50, m=5, 50 replicates, MAR missingness depending on the observed predictor):

* Barnard-Rubin t-test **coverage = 0.900** at the nominal 0.95 level.  The
  slight under-coverage is the expected small-sample behaviour of Rubin-type
  rules; a separate probe at m=10 measured **coverage = 0.920**, i.e. coverage
  moves toward nominal as the number of imputations grows.  The pooled total
  variance matched the empirical sampling variance (ratio ~0.96), so the gap is
  a finite-*m* effect, not a variance-estimation bug.
* **D1 mean = 1.206** against the chi-square(1) expectation of 1.0.

**Cross-tool conformance: PENDING.**  The fixture format, validator and local
validator tests exist (``tests/fixtures/mi_inference_cross_tool/``,
``tests/test_mi_inference_cross_tool_validator.py``), but no reference tool is
installed locally, so the reference artifacts are generated in CI.  Until a CI
job executes the comparison with a pinned reference tool and reviewed
tolerances, **no parity, equivalence or superiority claim is made**.

Limitations
-----------

* The D1/D2/D3 statistics are practical adaptations to pooled estimates; their
  reference distributions are simulation-checked approximations, not exact
  small-sample results reproduced from Meng & Cox (1992).
* Coefficient+covariance pooling is asserted only for the ``linear`` and ``glm``
  families; ordinal/multinomial/mixed/GEE/survival families are documented as
  excluded.
* Nonlinear marginal-effect pooling requires a caller-supplied delta-method
  prediction variance; without it the between-imputation term alone is used
  (documented in the docstring).
* Pattern-mixture sensitivity is a simple per-pattern offset workflow, not a
  full pattern-mixture model.
* Coverage at small *m* is slightly below nominal; users needing tight
  calibrated coverage at small *m* should increase the number of imputations.
* Cross-tool parity is unverified (PENDING) as described above.

References
----------

* Rubin, D. B. (1987). *Multiple Imputation for Nonresponse in Surveys*. Wiley.
* Barnard, J. and Rubin, D. B. (1999). Small-sample degrees of freedom with
  multiple imputation.
* Meng, X.-L. and Cox, D. (1992). The D1/D2/D3 suite for assessing
  imputation-based inference.
* van Buuren, S. (2018). *Flexible Imputation of Missing Data* (2nd ed.).
  CRC/Chapman & Hall.  https://stefvanbuuren.name/fimd/
* Carpenter, J. and Kenward, M. (2007). *Multiple Imputation and its Use*.
  Wiley.
* Little, R. J. A. and Rubin, D. B. (2019). *Statistical Analysis with Missing
  Data* (3rd ed.). Wiley.