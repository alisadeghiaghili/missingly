"""Characterisation: float64 and plain categorical inputs keep their output.

Written before the dtype handling of ``MissinglyImputer`` changed.  The frozen
pre-change implementation in :mod:`tests.golden.legacy_transformer` is the
reference, so the comparison holds on every software stack without recorded
values.

Exception — ``pmm``: the donor pool of the transformer PMM path was given a
canonical order (distance ascending, then donor index) in issue #125, because
NumPy's ``argpartition`` output order is an implementation detail that made
seeded output stack-dependent.  The frozen oracle still encodes the old
argpartition-order algorithm, so exact parity no longer holds for that one
strategy; the new behaviour is pinned by the characterisation tests at the
bottom of this file and by the re-recorded ``pmm`` entry of
``impute_float64_golden.json``.  Every other strategy keeps its full parity
coverage.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
import pytest

from missingly.transformer import MissinglyImputer
from tests.golden.legacy_transformer import LegacyMissinglyImputer

pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")

_SEED = 20261107

STRATEGY_PARAMS: Dict[str, dict] = {
    "mean": {},
    "median": {},
    "mode": {},
    "knn": {"n_neighbors": 3},
    "mice": {"max_iter": 3, "random_state": 1},
    "pmm": {"random_state": 2},
    "rf": {"random_state": 3, "estimator_kwargs": {"n_estimators": 8}},
    "gb": {"random_state": 4, "estimator_kwargs": {"n_estimators": 8}},
    "hotdeck": {"random_state": 5},
}

# Strategies still expected to match the frozen pre-change implementation.
# ``pmm`` is excluded: its donor-pool ordering was deliberately changed in
# issue #125 (canonical (distance, index) order replaces argpartition order);
# see the module docstring and ``TestPmmCanonicalOrderReplacement`` below.
_PARITY_STRATEGIES = sorted(k for k in STRATEGY_PARAMS if k != "pmm")


def _frozen_oracle_supports_tree_strings() -> bool:
    """Whether the frozen legacy oracle's tree path can run on this stack.

    The never-edited oracle (:mod:`tests.golden.legacy_transformer`) fits its
    tree strategies with ``X.loc[mask, col].values.reshape(-1, 1)``. On
    stacks whose default string columns are arrow-backed (pandas 3.x),
    ``.values`` is an ``ArrowStringArray``, which rejects ``reshape`` — so
    the oracle itself raises ``NotImplementedError`` for ``gb``/``rf`` before
    any comparison can happen. The *current* transformer handles those
    strings fine; it is the frozen oracle that predates them. On such stacks
    the tree-strategy parity comparison is therefore not meaningful and the
    two tree strategies are dropped from the parity set (every other
    strategy still runs). Tree parity stays validated on the pandas-2 stack
    the oracle was frozen against.
    """
    probe_frame = pd.DataFrame({"a": [1.0, 2.0]})
    probe_frame["g"] = np.where(probe_frame["a"] > 0.0, "hi", "lo").astype(object)
    # Deliberately mirrors the oracle's own ``.values.reshape`` operation: the
    # detection must use the exact call that fails on arrow-backed stacks, so
    # PD011's .to_numpy() suggestion would mask the very failure we detect.
    probe = probe_frame.loc[probe_frame["a"] > 0.0, "g"].values  # noqa: PD011
    try:
        probe.reshape(-1, 1)
    except (NotImplementedError, AttributeError):
        return False
    return True


if not _frozen_oracle_supports_tree_strings():  # pragma: no cover - stack-dependent
    _PARITY_STRATEGIES = [s for s in _PARITY_STRATEGIES if s not in ("gb", "rf")]


def _frame(rows: int, seed: int, *, with_category: bool) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(rows, 3))
    frame = pd.DataFrame(
        {
            "a": base[:, 0] * 3.0 + 10.0,
            "b": base[:, 0] + base[:, 1],
            "c": base[:, 2] * 0.5,
        }
    )
    frame["g"] = np.where(frame["a"] > 10.0, "hi", "lo").astype(object)
    steps = [("a", 7), ("b", 5), ("c", 9), ("g", 6)]
    if with_category:
        frame["h"] = pd.Categorical(np.where(frame["b"] > 0.0, "up", "down"))
        steps.append(("h", 8))
    for column, step in steps:
        frame.loc[frame.index[step - 1 :: step], column] = np.nan
    return frame


@pytest.fixture(params=[False, True], ids=["object_only", "object_and_category"])
def frames(request: pytest.FixtureRequest) -> tuple:
    with_category = request.param
    return (
        _frame(40, _SEED, with_category=with_category),
        _frame(15, _SEED + 1, with_category=with_category),
    )


def _pair(strategy: str) -> tuple:
    params = STRATEGY_PARAMS[strategy]
    return (
        MissinglyImputer(strategy=strategy, **params),
        LegacyMissinglyImputer(strategy=strategy, **params),
    )


@pytest.mark.parametrize("strategy", _PARITY_STRATEGIES)
def test_fit_transform_matches_pre_change_output(strategy: str, frames: tuple) -> None:
    train, _ = frames
    current, legacy = _pair(strategy)
    pd.testing.assert_frame_equal(
        current.fit_transform(train), legacy.fit_transform(train), check_exact=True
    )


@pytest.mark.parametrize("strategy", _PARITY_STRATEGIES)
def test_transform_of_unseen_rows_matches_pre_change_output(
    strategy: str, frames: tuple
) -> None:
    train, test = frames
    current, legacy = _pair(strategy)
    pd.testing.assert_frame_equal(
        current.fit(train).transform(test),
        legacy.fit(train).transform(test),
        check_exact=True,
    )


@pytest.mark.parametrize("strategy", _PARITY_STRATEGIES)
def test_complete_input_matches_pre_change_output(strategy: str, frames: tuple) -> None:
    train, _ = frames
    complete = train.copy()
    complete["a"] = complete["a"].fillna(0.0)
    complete["b"] = complete["b"].fillna(0.0)
    complete["c"] = complete["c"].fillna(0.0)
    complete["g"] = complete["g"].fillna("lo")
    if "h" in complete:
        complete["h"] = complete["h"].fillna("up")
    current, legacy = _pair(strategy)
    pd.testing.assert_frame_equal(
        current.fit_transform(complete),
        legacy.fit_transform(complete),
        check_exact=True,
    )


@pytest.mark.parametrize("strategy", _PARITY_STRATEGIES)
def test_numeric_only_input_matches_pre_change_output(
    strategy: str, frames: tuple
) -> None:
    train, test = frames
    numeric_train = train[["a", "b", "c"]]
    numeric_test = test[["a", "b", "c"]]
    current, legacy = _pair(strategy)
    pd.testing.assert_frame_equal(
        current.fit(numeric_train).transform(numeric_test),
        legacy.fit(numeric_train).transform(numeric_test),
        check_exact=True,
    )


@pytest.mark.parametrize("strategy", _PARITY_STRATEGIES)
def test_single_all_missing_categorical_row_matches_pre_change_output(
    strategy: str, frames: tuple
) -> None:
    train, test = frames
    row = test.iloc[[0]].copy()
    row["g"] = np.nan
    current, legacy = _pair(strategy)
    pd.testing.assert_frame_equal(
        current.fit(train).transform(row),
        legacy.fit(train).transform(row),
        check_exact=True,
    )


# ---------------------------------------------------------------------------
# Replacement characterisation for the deliberately changed PMM path (#125)
# ---------------------------------------------------------------------------


class TestPmmCanonicalOrderReplacement:
    """Pinned behaviour of the transformer PMM path after the canonical
    donor-pool ordering change of issue #125.  These replace the exact
    parity-with-frozen-oracle coverage that the old argpartition-order
    algorithm provided for ``strategy='pmm'``."""

    def test_seeded_fit_transform_is_repeatable(self, frames: tuple) -> None:
        train, _ = frames
        first = MissinglyImputer(strategy="pmm", random_state=2).fit_transform(train)
        second = MissinglyImputer(strategy="pmm", random_state=2).fit_transform(train)
        pd.testing.assert_frame_equal(first, second, check_exact=True)

    def test_imputed_values_come_from_training_donors(self, frames: tuple) -> None:
        train, test = frames
        imputer = MissinglyImputer(strategy="pmm", random_state=2)
        imputer.fit(train)
        result = imputer.transform(test)
        for column in imputer.numeric_cols_:
            observed = train[column].dropna()
            missing = test[column].isna()
            if observed.empty or not missing.any():
                continue
            filled = set(result.loc[missing, column].tolist())
            assert filled.issubset(set(observed.tolist()))

    def test_swapping_equal_value_donors_never_changes_output(self) -> None:
        """Donors with tied target values are exchangeable: the imputed
        value must not depend on which of them the seeded draw lands on."""
        train = pd.DataFrame(
            {"x": [1.0, 2.0, 2.0, 3.0, 4.0], "y": [10.0, 50.0, 50.0, 30.0, 40.0]}
        )
        test = pd.DataFrame({"x": [2.5], "y": [np.nan]})
        baseline = (
            MissinglyImputer(strategy="pmm", random_state=0).fit(train).transform(test)
        )
        swapped = train.iloc[[0, 2, 1, 3, 4]].reset_index(drop=True)
        result = (
            MissinglyImputer(strategy="pmm", random_state=0)
            .fit(swapped)
            .transform(test)
        )
        pd.testing.assert_frame_equal(result, baseline)
