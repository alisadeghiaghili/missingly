sklearn estimator compliance
============================

This page is the prose form of the executable contract in
``tests/test_sklearn_compliance.py``, which closes GitHub issue #78
("*Complete sklearn estimator and dataframe-container compliance*").  The
compliance suite runs in the ``sklearn-compliance`` CI workflow on Python
3.11, 3.12 and 3.13 against the installed scikit-learn.

Supported estimator contract
----------------------------

``missingly.transformer.MissinglyImputer`` guarantees:

* **Input container.**  ``fit`` and ``transform`` accept pandas
  ``DataFrame`` objects with unique column labels only.  NumPy arrays,
  scipy.sparse matrices, polars frames and pyarrow tables are rejected
  with an actionable ``TypeError`` that names the offending type and the
  conversion to apply (see *Container rejection policy* below).
* **Output.**  ``transform`` returns a pandas ``DataFrame`` with the
  fit-time column order, the input's index, and no missing values.
  Observed values are preserved exactly; column dtypes are preserved
  (``float64``, nullable ``Int64``/``Float64``, ``category``, ``boolean``
  and ``string`` all keep their dtype under ``strategy="mean"``).
* **Fitted-state attributes.**  ``fit`` records ``feature_names_in_``
  and ``n_features_in_``; ``get_feature_names_out(input_features=None)``
  returns the fit-time names and validates ``input_features`` against
  them, as required by the scikit-learn ``Pipeline`` protocol.
  ``check_is_fitted`` works through ``__sklearn_is_fitted__``.
* **Estimator API.**  ``clone``, ``get_params``/``set_params`` round-trips,
  pickle round-trips (a pickled fitted estimator produces identical
  transform output for every strategy) and ``GridSearchCV`` smoke runs are
  verified for all supported strategies.
* **No leakage.**  ``fit`` learns from training rows only; ``transform``
  never refits and never uses evaluation-row statistics.  Mean/median/mode
  fill values are pinned to train-only statistics; KNN fills stay inside
  the observed training range; hot-deck and PMM fills are sampled only
  from the observed training donor pool.
* **Determinism.**  With ``random_state`` fixed, repeated transforms are
  identical, fitting a clone reproduces the same output, and the
  deterministic strategies are invariant to row subsets and row order.
* **Inductive strategies only.**  ``strategy`` is validated eagerly in
  ``__init__``/``set_params`` (a deliberate, test-pinned deviation from
  scikit-learn's deferred-validation convention; see the exclusion list
  below).  ``"logreg"``, ``"polyreg"`` and ``"polr"`` raise
  ``NotImplementedError`` because their implementations are transductive.

Official scikit-learn estimator checks
--------------------------------------

The compliance suite executes every check produced by the installed
scikit-learn's check engine (``estimator_checks_generator`` on
scikit-learn >= 1.6, ``check_estimator(..., generate_only=True)`` on
1.4/1.5 - the same engine ``parametrize_with_checks`` uses) against
``MissinglyImputer(strategy="mean")``, the fully supported, deterministic
configuration.  The exclusion list is self-auditing: an exclusion that
starts passing fails the suite, and an exclusion whose check no longer
exists in the installed scikit-learn also fails the suite, so the
documented contract always matches the installed engine.

Checks that pass (verified on scikit-learn 1.7) include
``check_estimator_cloneable``, ``check_estimator_repr``,
``check_no_attributes_set_in_init``, ``check_mixin_order``,
``check_estimators_unfitted``, ``check_transformers_unfitted``,
``check_estimator_sparse_tag``/``check_estimator_sparse_array``/
``check_estimator_sparse_matrix`` (the sparse inputs are rejected as the
tags declare), ``check_parameters_default_constructible``,
``check_get_params_invariance``, ``check_set_params``,
``check_estimator_tags_renamed`` and ``check_valid_tag_types``.

Documented exclusions
---------------------

Each exclusion below is pinned, with its justification, in
``tests/test_sklearn_compliance.py`` (``_EXPECTED_CHECK_FAILURES``).

**DataFrame-only input contract.**  The following official checks feed
NumPy arrays (or ``numpy.memmap`` / ``_NotAnArray`` stand-ins) to
``fit``/``transform``.  ``MissinglyImputer`` accepts pandas DataFrames
only and rejects every other container with an actionable ``TypeError``,
so these checks cannot apply; their DataFrame-path equivalents are
covered by dedicated contract tests in the compliance suite:
``check_fit_score_takes_y``, ``check_estimators_overwrite_params``,
``check_dont_overwrite_parameters``, ``check_estimators_fit_returns_self``,
``check_readonly_memmap_input``, ``check_n_features_in_after_fitting``,
``check_estimators_dtypes``, ``check_complex_data``,
``check_dtype_object``, ``check_pipeline_consistency``,
``check_estimators_pickle`` (including the ``readonly_memmap`` variant),
``check_f_contiguous_array_estimator``,
``check_transformer_data_not_an_array``, ``check_transformer_general``
(including the ``readonly_memmap`` variant),
``check_transformer_preserve_dtypes``, ``check_transformer_n_iter``,
``check_methods_sample_order_invariance``, ``check_methods_subset_invariance``,
``check_fit2d_1sample``, ``check_fit2d_1feature``, ``check_dict_unchanged``,
``check_fit_idempotent``, ``check_fit_check_is_fitted``,
``check_n_features_in``, ``check_fit1d``, ``check_fit2d_predict1d`` and
``check_positive_only_tag_during_fit`` (the container is rejected before
any value semantics apply).

**``check_estimators_empty_data_messages``.**  The check feeds NumPy
arrays (rejected by the container contract above); additionally, an empty
DataFrame fit raises ``InsufficientDataError``, which is deliberately not
a ``ValueError`` subclass in the missingly exception hierarchy.

**``check_estimators_nan_inf``.**  The check mandates rejecting NaN in
``fit``/``transform``, which contradicts the imputer contract: NaN is the
input ``MissinglyImputer`` exists to handle.  scikit-learn's own
``SimpleImputer`` and ``KNNImputer`` fail this identical check.
Infinity input is rejected with ``ValueError`` at fit time and is pinned
by ``test_inf_in_fit_is_rejected``.

**``check_do_not_raise_errors_in_init_or_set_params``.**
``MissinglyImputer`` validates ``strategy`` eagerly in ``__init__`` and
``set_params``.  This is a documented, test-pinned deviation
(``tests/test_transformer.py::test_invalid_strategy_raises`` and
``::test_set_params_rejects_invalid_strategy``); the frozen legacy
reference implementation (``tests/golden/legacy_transformer.py``) behaves
identically.  Moving validation to fit time - the scikit-learn convention
this check enforces - would be a breaking API change.

Container rejection policy
--------------------------

Unsupported containers are rejected in both ``fit`` and ``transform``
with ``TypeError``; the message names the exact type and the conversion
to apply:

* ``scipy.sparse`` matrix: convert with ``X.toarray()`` and wrap the
  result in a ``pandas.DataFrame``.
* NumPy ``ndarray``: wrap it in a ``pandas.DataFrame``.
* ``polars.DataFrame`` / ``polars.LazyFrame``: convert with
  ``X.to_pandas()``.
* ``pyarrow.Table``: convert with ``X.to_pandas()``.

``set_output`` and metadata routing
-----------------------------------

``MissinglyImputer`` inherits ``set_output`` from scikit-learn's
``TransformerMixin`` (``_SetOutputMixin``) and the output configs are
honored: ``transform="pandas"`` (the default) returns pandas, and
``transform="polars"`` wraps the output as a polars frame when the polars
backend is installed.  The compliance suite pins both behaviors.

Metadata routing is **not** claimed: the estimator registers no metadata
consumers, advertises no ``set_<method>_request`` setters, and its
``fit``/``transform`` signatures declare no metadata parameters.  The
compliance suite pins this and it is an explicit exclusion.

Version support
---------------

The package declares ``scikit-learn>=1.4``.  The compliance suite adapts
to the installed engine (check names, the ``readonly_memmap`` variants and
the mixin-provided ``set_output`` may differ across scikit-learn releases);
when a new scikit-learn release changes the check set, the failure messages
point at ``tests/test_sklearn_compliance.py`` and this page as the places
to update the contract.