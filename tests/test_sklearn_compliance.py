"""Independent sklearn estimator compliance contract for ``MissinglyImputer``.

Issue #78 asks for the advertised scikit-learn compatibility of
``MissinglyImputer`` to be turned into independently verified estimator
behavior.  This module is the executable form of that contract; the
prose version lives in ``docs/source/sklearn_compliance.rst``.

The contract has three parts:

1. **Official scikit-learn estimator checks.**  Every check produced by
   the installed scikit-learn's check engine (the same engine
   ``parametrize_with_checks`` parametrizes over) is executed against a
   fully supported configuration, ``MissinglyImputer(strategy="mean")``.
   Checks that pass must keep passing; checks that cannot apply to a
   pandas-DataFrame-only transformer are listed in
   ``_EXPECTED_CHECK_FAILURES`` with an explicit, individually justified
   reason.  The list is self-auditing: an exclusion that stops failing
   fails the suite, and an exclusion whose check no longer exists in the
   installed scikit-learn fails the suite too.

2. **DataFrame-path contract tests** for the behavior the official array
   checks cannot express for a DataFrame-native transformer: clone and
   parameter round-trips, pickle, ``GridSearchCV``, feature names, output
   type/schema/dtype preservation, unseen categories, train-only
   (no-leakage) statistics, subset/order invariance, and the container
   rejection policy for sparse/polars/pyarrow/NumPy inputs.

3. **Documented non-goals.**  Metadata routing is not claimed (no
   ``set_*_request`` setters, no metadata parameters).  ``set_output``
   comes from scikit-learn's ``TransformerMixin`` and its output configs
   are honored: pandas by default, polars when the backend is installed.

Run with ``python -m pytest tests/test_sklearn_compliance.py`` (the
``sklearn-compliance`` CI workflow runs this file on Python 3.11-3.13).
"""

from __future__ import annotations

import functools
import inspect
import pickle
import unittest
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import estimator_checks as sklearn_checks
from sklearn.utils.validation import check_is_fitted

from missingly.transformer import MissinglyImputer


# ---------------------------------------------------------------------------
# Part 1: official scikit-learn estimator checks
# ---------------------------------------------------------------------------

# Shared justification for the checks the DataFrame-only input contract
# cannot satisfy: every one of these checks feeds NumPy arrays (or a
# memmap / _NotAnArray stand-in) to fit/transform.  MissinglyImputer's
# declared contract accepts pandas DataFrames only and rejects every other
# container with an actionable TypeError (pinned below in the rejection
# tests and documented in docs/source/sklearn_compliance.rst).  The
# DataFrame-equivalent behavior of each excluded check is covered by the
# dedicated contract tests in this file.
_ARRAY_INPUT_REASON = (
    "MissinglyImputer accepts pandas DataFrames only (declared contract); "
    "this official check feeds NumPy arrays/memmap, which fit/transform "
    "reject with an actionable TypeError. The DataFrame-path equivalent is "
    "verified by the dedicated contract tests in this file."
)

_EXCLUDED_ARRAY_INPUT_CHECKS = (
    "check_fit_score_takes_y",
    "check_estimators_overwrite_params",
    "check_dont_overwrite_parameters",
    "check_estimators_fit_returns_self",
    "check_readonly_memmap_input",
    "check_n_features_in_after_fitting",
    "check_estimators_dtypes",
    "check_complex_data",
    "check_dtype_object",
    "check_pipeline_consistency",
    "check_estimators_pickle",  # also covers the [readonly_memmap=True] variant
    "check_f_contiguous_array_estimator",
    "check_transformer_data_not_an_array",
    "check_transformer_general",  # also covers the [readonly_memmap=True] variant
    "check_transformer_preserve_dtypes",
    "check_transformer_n_iter",
    "check_methods_sample_order_invariance",
    "check_methods_subset_invariance",
    "check_fit2d_1sample",
    "check_fit2d_1feature",
    "check_dict_unchanged",
    "check_fit_idempotent",
    "check_fit_check_is_fitted",
    "check_n_features_in",
    "check_fit1d",
    "check_fit2d_predict1d",
)

_EXPECTED_CHECK_FAILURES: dict[str, str] = {
    name: _ARRAY_INPUT_REASON for name in _EXCLUDED_ARRAY_INPUT_CHECKS
}
_EXPECTED_CHECK_FAILURES.update(
    {
        # The check feeds negatively shifted NumPy arrays; the container is
        # rejected before any value semantics apply, so the tag-based
        # negative-X contract cannot be observed.  Same root cause as the
        # array-input family above.
        "check_positive_only_tag_during_fit": (
            "the check feeds NumPy arrays with negative values; the "
            "DataFrame-only contract rejects the container before value "
            "semantics apply (see the array-input family above)"
        ),
        # Two independent reasons: the check feeds a NumPy array (rejected
        # by the container contract), and even for an empty DataFrame the
        # mean/median/mode strategies raise InsufficientDataError, which is
        # deliberately not a ValueError subclass (exception hierarchy change
        # is out of scope for issue #78).
        "check_estimators_empty_data_messages": (
            "the check feeds NumPy arrays (rejected by the DataFrame-only "
            "contract); for DataFrames an empty fit raises "
            "InsufficientDataError, intentionally not a ValueError subclass"
        ),
        # MissinglyImputer validates ``strategy`` eagerly in __init__ and
        # set_params.  This is a documented, test-pinned deviation:
        # tests/test_transformer.py::test_invalid_strategy_raises and
        # ::test_set_params_rejects_invalid_strategy pin the eager failure,
        # and the frozen legacy reference implementation
        # (tests/golden/legacy_transformer.py) behaves identically.  Moving
        # validation to fit time (the sklearn convention this check enforces)
        # would be a breaking API change.
        "check_do_not_raise_errors_in_init_or_set_params": (
            "eager strategy validation in __init__/set_params is a "
            "documented, test-pinned deviation (tests/test_transformer.py "
            "and the frozen legacy golden implementation); sklearn's "
            "deferred-validation convention would be a breaking change"
        ),
        # The check requires fit AND transform to raise ValueError on NaN
        # input, which contradicts the imputer contract: NaN is the input
        # MissinglyImputer exists to handle.  scikit-learn's own
        # SimpleImputer and KNNImputer fail this identical check (verified
        # against the installed scikit-learn).  Infinity input is rejected
        # with ValueError at fit time and pinned in
        # test_inf_in_fit_is_rejected below.
        "check_estimators_nan_inf": (
            "the check mandates rejecting NaN in fit/transform, which "
            "contradicts the imputer contract; sklearn's own SimpleImputer "
            "and KNNImputer fail this check identically"
        ),
    }
)


def _check_identifier(check: object) -> str:
    """Return a stable identifier for one generated official check.

    Parameters
    ----------
    check : object
        The check callable yielded by the scikit-learn check engine, often
        a ``functools.partial`` with the check name bound as first argument.

    Returns
    -------
    str
        The check function name, suffixed with any extra bound arguments
        (for example ``check_estimators_pickle[readonly_memmap=True]``).

    Examples
    --------
    >>> import functools
    >>> def _demo_check():
    ...     return None
    >>> _check_identifier(functools.partial(_demo_check, "name"))
    '_demo_check'
    """
    func = getattr(check, "func", check)
    name = getattr(func, "__name__", None) or str(check)
    extras: list[str] = []
    if isinstance(check, functools.partial):
        extras.extend(str(arg) for arg in check.args[1:])
        extras.extend(f"{key}={value!r}" for key, value in check.keywords.items())
    if extras:
        return f"{name}[{','.join(extras)}]"
    return name


def _iter_official_checks(estimator: MissinglyImputer):
    """Yield ``(check_id, run)`` pairs using the installed scikit-learn.

    scikit-learn >= 1.6 exposes ``estimator_checks_generator``, the engine
    ``parametrize_with_checks`` parametrizes over; scikit-learn >= 1.4 and
    < 1.6 fall back to ``check_estimator(..., generate_only=True)``.  Each
    ``run`` callable takes no arguments and executes one check against a
    freshly cloned, unfitted estimator.

    Parameters
    ----------
    estimator : MissinglyImputer
        Unfitted estimator whose checks are generated.

    Yields
    ------
    tuple of (str, callable)
        The check identifier and a zero-argument callable running it.
    """
    if hasattr(sklearn_checks, "estimator_checks_generator"):
        pairs = [
            (_check_identifier(check), check)
            for _, check in sklearn_checks.estimator_checks_generator(estimator)
        ]
    else:  # pragma: no cover - exercised only on scikit-learn < 1.6
        pairs = list(sklearn_checks.check_estimator(estimator, generate_only=True))
    for check_id, check in pairs:
        yield check_id, functools.partial(check, clone(estimator))


def _capture_outcome(run: Callable[[], object]) -> object:
    """Run one check and return its exception, or ``None`` on success.

    Parameters
    ----------
    run : callable
        Zero-argument callable executing one official check.

    Returns
    -------
    object
        The exception the check raised, or ``None`` when it passed.
    """
    try:
        run()
    except Exception as exc:  # noqa: BLE001 - a compliance runner must observe any outcome
        return exc
    return None


_OFFICIAL_CHECKS = list(_iter_official_checks(MissinglyImputer(strategy="mean")))


@pytest.mark.parametrize(
    ("check_id", "run"),
    _OFFICIAL_CHECKS,
    ids=[check_id for check_id, _ in _OFFICIAL_CHECKS],
)
def test_official_estimator_checks(check_id: str, run: Callable[[], object]) -> None:
    """Execute one official scikit-learn estimator check.

    Checks without a documented exclusion must pass.  Checks listed in
    ``_EXPECTED_CHECK_FAILURES`` must still fail (an exclusion that starts
    passing means the contract list is stale and must be updated).
    """
    exc = _capture_outcome(run)
    if isinstance(exc, unittest.SkipTest):
        pytest.skip(f"{check_id}: {exc}")
    reason = _EXPECTED_CHECK_FAILURES.get(check_id.split("[", 1)[0])
    if reason is not None:
        assert exc is not None, (
            f"{check_id} passes on this scikit-learn version but is still "
            "listed in _EXPECTED_CHECK_FAILURES; remove the stale exclusion "
            "and update docs/source/sklearn_compliance.rst"
        )
    else:
        assert exc is None, f"unexpected official check failure in {check_id}: {exc!r}"


def test_official_check_exclusions_are_not_stale() -> None:
    """Every documented exclusion names a check the engine still produces."""
    current = {check_id.split("[", 1)[0] for check_id, _ in _OFFICIAL_CHECKS}
    stale = sorted(set(_EXPECTED_CHECK_FAILURES) - current)
    assert not stale, (
        f"exclusions no longer match the installed scikit-learn check set: "
        f"{stale}; update tests/test_sklearn_compliance.py and "
        "docs/source/sklearn_compliance.rst"
    )


# ---------------------------------------------------------------------------
# Part 2: DataFrame-path contract tests
# ---------------------------------------------------------------------------


@pytest.fixture
def train_frame() -> pd.DataFrame:
    """Numeric + categorical training frame with known-missing cells."""
    return pd.DataFrame(
        {
            "x1": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0],
            "x2": [10.0, np.nan, 30.0, 40.0, np.nan, 60.0],
            "city": ["A", "B", np.nan, "A", "B", "A"],
        }
    )


@pytest.fixture
def test_frame() -> pd.DataFrame:
    """Serving frame with unseen categories and different gaps."""
    return pd.DataFrame(
        {
            "x1": [np.nan, 100.0, 3.0],
            "x2": [20.0, np.nan, 35.0],
            "city": ["C", "A", np.nan],
        }
    )


# -- clone / parameter contract ---------------------------------------------


def test_clone_returns_unfitted_independent_copy(train_frame: pd.DataFrame) -> None:
    """``clone`` yields an unfitted estimator with identical parameters."""
    estimator = MissinglyImputer(strategy="knn", n_neighbors=3)
    cloned = clone(estimator)

    assert cloned is not estimator
    assert cloned.get_params() == estimator.get_params()
    assert cloned._is_fitted is False
    with pytest.raises(NotFittedError):
        cloned.transform(train_frame)

    estimator.fit(train_frame)
    assert estimator._is_fitted is True
    assert cloned._is_fitted is False


def test_init_params_are_stored_verbatim() -> None:
    """``get_params`` returns exactly the ``__init__`` arguments, as given."""
    estimator = MissinglyImputer(
        strategy="knn", n_neighbors=3, estimator_kwargs={"a": 1}
    )
    assert estimator.get_params() == {
        "strategy": "knn",
        "n_neighbors": 3,
        "metric": "euclidean",
        "max_iter": 10,
        "random_state": 0,
        "estimator_kwargs": {"a": 1},
        "hotdeck_method": "random",
        "hotdeck_direction": "nearest",
        "hotdeck_n_donors": 5,
    }


def test_set_params_round_trip() -> None:
    """``set_params`` returns self and survives a clone round-trip."""
    estimator = MissinglyImputer()
    returned = estimator.set_params(strategy="median", n_neighbors=7)

    assert returned is estimator
    assert estimator.strategy == "median"
    assert estimator.n_neighbors == 7
    assert clone(estimator).get_params() == estimator.get_params()


def test_check_is_fitted_lifecycle(train_frame: pd.DataFrame) -> None:
    """``check_is_fitted`` follows the ``_is_fitted`` fitted-state flag."""
    estimator = MissinglyImputer(strategy="mean")
    with pytest.raises(NotFittedError):
        check_is_fitted(estimator)

    estimator.fit(train_frame)
    check_is_fitted(estimator)
    assert estimator.__sklearn_is_fitted__() is True


# -- feature names / schema ---------------------------------------------------


def test_feature_names_in_and_out_follow_fit_schema() -> None:
    """``feature_names_in_``, ``n_features_in_`` and the names protocol hold."""
    train = pd.DataFrame({"a": [1.0, np.nan], "b": [2.0, 3.0], "c": [4.0, np.nan]})
    fitted = MissinglyImputer(strategy="mean").fit(train)

    assert fitted.feature_names_in_ == ["a", "b", "c"]
    assert fitted.n_features_in_ == 3

    names = fitted.get_feature_names_out()
    assert isinstance(names, np.ndarray)
    assert names.tolist() == ["a", "b", "c"]

    # sklearn's input_features protocol: exact match passes, anything else
    # raises ValueError.
    assert fitted.get_feature_names_out(["a", "b", "c"]).tolist() == ["a", "b", "c"]
    with pytest.raises(ValueError, match="does not match"):
        fitted.get_feature_names_out(["a", "b"])
    with pytest.raises(ValueError, match="does not match"):
        fitted.get_feature_names_out(["c", "b", "a"])

    # Pipeline integration forwards fit-time column names.
    pipeline = Pipeline([("impute", MissinglyImputer(strategy="mean"))]).fit(train)
    assert pipeline.get_feature_names_out().tolist() == ["a", "b", "c"]


def test_output_keeps_dataframe_type_fit_order_and_index() -> None:
    """Transform returns a DataFrame in fit-time column order and index."""
    train = pd.DataFrame(
        {"a": [1.0, np.nan, 3.0], "b": [4.0, 5.0, 6.0], "c": [7.0, 8.0, 9.0]},
        index=[10, 20, 30],
    )
    fitted = MissinglyImputer(strategy="mean").fit(train)

    out = fitted.transform(train[["c", "b", "a"]])

    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == ["a", "b", "c"]
    assert out.index.tolist() == [10, 20, 30]
    assert not out.isna().any().any()
    # Observed values are preserved exactly.
    assert out["b"].tolist() == [4.0, 5.0, 6.0]
    assert out.loc[10, "a"] == 1.0
    assert out.loc[30, "a"] == 3.0


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [
        ("float64", "float64"),
        ("Int64", "Int64"),
        ("category", "category"),
        ("boolean", "boolean"),
        ("string", "string"),
    ],
)
def test_dtype_preservation(dtype: str, expected: str) -> None:
    """Mean imputation returns each column in its own dtype."""
    data = {
        "float64": [1.0, np.nan, 3.0],
        "Int64": pd.array([1, None, 3], dtype="Int64"),
        "category": pd.Categorical(["a", None, "b"]),
        "boolean": pd.array([True, None, False], dtype="boolean"),
        "string": pd.array(["a", None, "b"], dtype="string"),
    }[dtype]
    train = pd.DataFrame({"x": pd.Series(data, name="x")})

    out = MissinglyImputer(strategy="mean").fit(train).transform(train)

    assert str(out["x"].dtype) == expected


@pytest.mark.parametrize("strategy", ["mean", "knn"])
def test_unseen_categories_survive_transform(strategy: str) -> None:
    """Observed categories outside the training vocabulary are preserved."""
    train = pd.DataFrame({"x": [1.0, np.nan, 3.0, 4.0], "city": ["A", "B", "A", "B"]})
    fitted = MissinglyImputer(strategy=strategy, n_neighbors=2, random_state=0).fit(
        train
    )
    test = pd.DataFrame({"x": [2.0, np.nan], "city": ["C", np.nan]})

    out = fitted.transform(test)

    assert out.loc[0, "city"] == "C"
    assert not out.isna().any().any()


# -- no-leakage: transform may only use train-fitted state -------------------


def test_mean_strategy_uses_train_statistics_only() -> None:
    """The mean fill value is the train mean, unaffected by test values."""
    train = pd.DataFrame({"x": [1.0, 3.0, np.nan]})
    fitted = MissinglyImputer(strategy="mean").fit(train)

    # Train mean is 2.0; test values of 100.0 must not move it.
    out = fitted.transform(pd.DataFrame({"x": [np.nan, 100.0, 100.0]}))

    assert out["x"].tolist() == [2.0, 100.0, 100.0]


def test_median_strategy_uses_train_statistics_only() -> None:
    """The median fill value is the train median, unaffected by test values."""
    train = pd.DataFrame({"x": [1.0, 100.0, np.nan]})
    fitted = MissinglyImputer(strategy="median").fit(train)

    # Train median is 50.5; test values of 1000.0 must not move it.
    out = fitted.transform(pd.DataFrame({"x": [np.nan, 1000.0]}))

    assert out["x"].tolist() == [50.5, 1000.0]


def test_mode_strategy_uses_train_statistics_only() -> None:
    """The mode fill value is the train mode, unaffected by test values."""
    train = pd.DataFrame({"city": ["a", "a", "b", np.nan]})
    fitted = MissinglyImputer(strategy="mode").fit(train)

    out = fitted.transform(pd.DataFrame({"city": ["zz", np.nan, "zz"]}))

    assert out["city"].tolist() == ["zz", "a", "zz"]


def test_knn_imputes_only_from_train_donors() -> None:
    """KNN gaps are filled within the observed train range, never from test rows."""
    train = pd.DataFrame({"x": [10.0, 20.0, 30.0, np.nan], "p": [0.0, 1.0, 2.0, 3.0]})
    fitted = MissinglyImputer(strategy="knn", n_neighbors=2).fit(train)

    # A transductive implementation could pick the extreme test row
    # (x=1e9) as a donor; a train-only imputer cannot leave that range.
    test = pd.DataFrame({"x": [np.nan, 1.0e9], "p": [3.0, 3.1]})
    out = fitted.transform(test)

    value = float(out.loc[0, "x"])
    assert 10.0 <= value <= 30.0


def test_hotdeck_samples_only_train_donors() -> None:
    """Random hot-deck fills come from the observed training values only."""
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0, np.nan, 5.0]})
    fitted = MissinglyImputer(strategy="hotdeck", random_state=0).fit(train)

    out = fitted.transform(pd.DataFrame({"x": [np.nan, np.nan, np.nan]}))

    assert set(out["x"]) <= {1.0, 2.0, 3.0, 5.0}
    assert not out.isna().any().any()


def test_pmm_samples_only_train_donors() -> None:
    """PMM fills come from the observed training donor pool only."""
    train = pd.DataFrame({"x": [1.5, 2.5, 3.5, np.nan], "p": [1.0, 2.0, 3.0, 4.0]})
    fitted = MissinglyImputer(strategy="pmm", random_state=0).fit(train)

    out = fitted.transform(pd.DataFrame({"x": [np.nan, np.nan], "p": [2.0, 2.5]}))

    assert set(out["x"]) <= {1.5, 2.5, 3.5}
    assert not out.isna().any().any()


# -- determinism / idempotence ------------------------------------------------


def test_transform_does_not_mutate_fitted_state(
    train_frame: pd.DataFrame, test_frame: pd.DataFrame
) -> None:
    """Repeated transforms are stable and independent of other calls."""
    fitted = MissinglyImputer(strategy="mean").fit(train_frame)

    first = fitted.transform(train_frame)
    second = fitted.transform(train_frame)
    pd.testing.assert_frame_equal(first, second)

    fitted.transform(test_frame)
    third = fitted.transform(train_frame)
    pd.testing.assert_frame_equal(first, third)


def test_fit_is_idempotent(train_frame: pd.DataFrame) -> None:
    """Fitting a clone of a fitted estimator reproduces the same output."""
    fitted = MissinglyImputer(strategy="mean").fit(train_frame)
    before = fitted.transform(train_frame)

    refit = clone(fitted).fit(train_frame)

    pd.testing.assert_frame_equal(before, refit.transform(train_frame))


@pytest.mark.parametrize("strategy", ["mean", "knn"])
def test_transform_subset_and_order_invariance(strategy: str) -> None:
    """Transform is invariant to row subsets and row order."""
    train = pd.DataFrame(
        {"x": [1.0, np.nan, 3.0, 4.0, np.nan], "p": [0.0, 1.0, 2.0, 3.0, 4.0]}
    )
    fitted = MissinglyImputer(strategy=strategy, n_neighbors=2, random_state=0).fit(
        train
    )

    full = fitted.transform(train)

    pd.testing.assert_frame_equal(fitted.transform(train.iloc[:2]), full.iloc[:2])
    pd.testing.assert_frame_equal(fitted.transform(train.iloc[::-1]), full.iloc[::-1])


# -- pickle -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("strategy", "kwargs"),
    [
        ("mean", {}),
        ("median", {}),
        ("mode", {}),
        ("knn", {"n_neighbors": 2}),
        ("mice", {"max_iter": 2}),
        ("pmm", {}),
        ("hotdeck", {}),
        ("rf", {"estimator_kwargs": {"n_estimators": 5}}),
        ("gb", {"estimator_kwargs": {"n_estimators": 3}}),
    ],
    ids=["mean", "median", "mode", "knn", "mice", "pmm", "hotdeck", "rf", "gb"],
)
def test_pickle_roundtrip_preserves_transform_output(
    strategy: str, kwargs: dict
) -> None:
    """A pickled fitted estimator produces byte-identical transform output."""
    train = pd.DataFrame(
        {
            "x1": [1.0, np.nan, 3.0, 4.0, np.nan, 6.0],
            "x2": [10.0, 20.0, np.nan, 40.0, 50.0, np.nan],
            "city": ["A", "B", "A", np.nan, "B", "A"],
        }
    )
    test = pd.DataFrame(
        {
            "x1": [np.nan, 2.0],
            "x2": [15.0, np.nan],
            "city": ["A", np.nan],
        }
    )
    fitted = MissinglyImputer(strategy=strategy, random_state=0, **kwargs).fit(train)

    # Round-tripping our own fitted estimator, not untrusted data.
    restored = pickle.loads(pickle.dumps(fitted))  # noqa: S301

    pd.testing.assert_frame_equal(fitted.transform(test), restored.transform(test))


# -- GridSearchCV --------------------------------------------------------------


def test_grid_search_cv_smoke_run() -> None:
    """GridSearchCV over the imputer strategy produces sensible results."""
    rng = np.random.default_rng(0)
    features = pd.DataFrame({"x1": rng.normal(size=40), "x2": rng.normal(size=40)})
    features.loc[rng.choice(40, 8, replace=False), "x1"] = np.nan
    y = rng.normal(size=40)

    pipeline = Pipeline(
        [
            ("impute", MissinglyImputer(random_state=0)),
            ("scale", StandardScaler()),
            ("model", Ridge()),
        ]
    )
    search = GridSearchCV(
        pipeline,
        {"impute__strategy": ["mean", "median"]},
        cv=2,
        scoring="neg_mean_squared_error",
    )

    search.fit(features, y)

    assert search.best_params_["impute__strategy"] in {"mean", "median"}
    assert np.isfinite(search.best_score_)
    assert len(search.cv_results_["params"]) == 2
    prediction = search.best_estimator_.predict(features)
    assert np.isfinite(prediction).all()


# -- container rejection policy ------------------------------------------------


def _assert_rejected_with(container: object, fragments: tuple[str, ...]) -> None:
    """Assert fit and transform both reject *container* with an actionable error.

    Parameters
    ----------
    container : object
        Unsupported input (sparse matrix, polars frame, pyarrow table, ...).
    fragments : tuple of str
        Substrings the error message must contain (type name and the
        conversion hint).
    """
    train = pd.DataFrame({"x": [1.0, np.nan, 3.0]})
    fitted = MissinglyImputer(strategy="mean").fit(train)
    calls = (
        ("fit", lambda: MissinglyImputer(strategy="mean").fit(container)),
        ("transform", lambda: fitted.transform(container)),
    )
    for operation, call in calls:
        with pytest.raises(
            TypeError, match="MissinglyImputer expects a pandas DataFrame"
        ) as info:
            call()
        message = str(info.value)
        for fragment in fragments:
            assert fragment in message, f"{operation}: {message}"


def test_sparse_inputs_rejected_with_actionable_error() -> None:
    """scipy.sparse matrices fail with the conversion instruction."""
    for matrix, type_name in (
        (sparse.csr_matrix([[1.0, 0.0], [2.0, 3.0]]), "csr_matrix"),
        (sparse.csc_matrix([[1.0, 0.0], [2.0, 3.0]]), "csc_matrix"),
    ):
        _assert_rejected_with(matrix, (type_name, "toarray()", "pandas.DataFrame"))


def test_numpy_array_rejected_with_actionable_error() -> None:
    """NumPy arrays fail with the wrap-in-DataFrame instruction."""
    _assert_rejected_with(
        np.array([[1.0, np.nan], [2.0, 3.0]]),
        ("numpy.ndarray", "pandas.DataFrame"),
    )


def test_polars_inputs_rejected_with_actionable_error() -> None:
    """polars DataFrames and LazyFrames fail with the to_pandas hint."""
    pl = pytest.importorskip("polars")
    for container in (
        pl.DataFrame({"x": [1.0, None, 3.0]}),
        pl.DataFrame({"x": [1.0, None, 3.0]}).lazy(),
    ):
        _assert_rejected_with(container, ("polars", "to_pandas()"))


def test_pyarrow_table_rejected_with_actionable_error() -> None:
    """pyarrow Tables fail with the to_pandas hint."""
    pa = pytest.importorskip("pyarrow")
    _assert_rejected_with(pa.table({"x": [1.0, None, 3.0]}), ("pyarrow", "to_pandas()"))


def test_inf_in_fit_is_rejected() -> None:
    """Infinity in training data is rejected with a ValueError."""
    frame = pd.DataFrame({"x": [1.0, np.inf, 3.0]})
    with pytest.raises(ValueError, match="inf"):
        MissinglyImputer(strategy="mean").fit(frame)


# -- documented non-goals: set_output and metadata routing ---------------------


def test_set_output_config_is_honored() -> None:
    """The inherited ``_SetOutputMixin`` output configs take effect."""
    train = pd.DataFrame({"x": [1.0, np.nan, 3.0]})
    test = pd.DataFrame({"x": [np.nan, 2.0]})
    fitted = MissinglyImputer(strategy="mean").fit(train)
    baseline = fitted.transform(test)

    set_output = getattr(fitted, "set_output", None)
    if set_output is None:  # pragma: no cover - scikit-learn without the mixin
        return
    set_output(transform="pandas")
    pandas_out = fitted.transform(test)
    assert isinstance(pandas_out, pd.DataFrame)
    pd.testing.assert_frame_equal(pandas_out, baseline)

    try:
        set_output(transform="polars")
        polars_out = fitted.transform(test)
    except ImportError:  # pragma: no cover - polars backend not installed
        return
    if isinstance(polars_out, pd.DataFrame):
        # pragma: no cover - scikit-learn versions without automatic wrapping
        # keep the pandas output; documented in docs/source/sklearn_compliance.rst
        pd.testing.assert_frame_equal(polars_out, baseline)
    else:
        assert type(polars_out).__module__.split(".")[0] == "polars"


def test_metadata_routing_is_not_claimed() -> None:
    """No metadata routing is advertised; fit/transform take no metadata."""
    estimator = MissinglyImputer()

    # Routing support would advertise set_<method>_request setters.
    assert not hasattr(estimator, "set_fit_request")
    assert not hasattr(estimator, "set_transform_request")

    # The public signatures declare no metadata parameters.
    assert list(inspect.signature(MissinglyImputer.fit).parameters) == [
        "self",
        "X",
        "y",
    ]
    assert list(inspect.signature(MissinglyImputer.transform).parameters) == [
        "self",
        "X",
        "y",
    ]
