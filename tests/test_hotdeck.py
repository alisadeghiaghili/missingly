"""Tests for hot-deck imputation functions.

Property invariants tested per variant
---------------------------------------
* No missing values remain after imputation.
* All imputed values are drawn from the original observed pool
  (distribution-preservation property).
* CategoricalDtype is preserved.
* Index and columns are unchanged.
* Edge cases: single observed value, all-missing column (must raise),
  no missing data (no-op), mixed dtypes.
"""

import numpy as np
import pandas as pd
import pytest

from missingly.hotdeck import (
    _pick_inverse_distance_donor,
    impute_hotdeck_random,
    impute_hotdeck_sequential,
    impute_hotdeck_weighted,
)
from missingly.transformer import MissinglyImputer


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def numeric_df():
    return pd.DataFrame({"a": [1.0, np.nan, 3.0, np.nan, 5.0]})


@pytest.fixture
def mixed_df():
    return pd.DataFrame(
        {
            "age": [25.0, np.nan, 35.0, 40.0, np.nan],
            "city": pd.Categorical(["Paris", "Lyon", np.nan, "Paris", "Lyon"]),
        }
    )


@pytest.fixture
def no_missing_df():
    return pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": ["a", "b", "c"]})


# ---------------------------------------------------------------------------
# impute_hotdeck_random
# ---------------------------------------------------------------------------


class TestHotdeckRandom:
    def test_no_missing_after_imputation(self, mixed_df):
        result = impute_hotdeck_random(mixed_df, random_state=0)
        assert result.isnull().sum().sum() == 0

    def test_imputed_values_in_donor_pool(self, numeric_df):
        donors = {1.0, 3.0, 5.0}
        result = impute_hotdeck_random(numeric_df, random_state=42)
        imputed = result.loc[numeric_df["a"].isna(), "a"]
        assert set(imputed).issubset(donors)

    def test_categorical_dtype_preserved(self, mixed_df):
        result = impute_hotdeck_random(mixed_df, random_state=0)
        assert isinstance(result["city"].dtype, pd.CategoricalDtype)

    def test_columns_unchanged(self, mixed_df):
        result = impute_hotdeck_random(mixed_df, random_state=0)
        assert list(result.columns) == list(mixed_df.columns)

    def test_index_preserved(self, mixed_df):
        result = impute_hotdeck_random(mixed_df, random_state=0)
        pd.testing.assert_index_equal(result.index, mixed_df.index)

    def test_no_missing_input_is_noop(self, no_missing_df):
        result = impute_hotdeck_random(no_missing_df, random_state=0)
        pd.testing.assert_frame_equal(result, no_missing_df)

    def test_single_observed_value(self):
        df = pd.DataFrame({"a": [np.nan, np.nan, 7.0]})
        result = impute_hotdeck_random(df, random_state=0)
        assert (result["a"] == 7.0).all()

    def test_all_missing_raises(self):
        df = pd.DataFrame({"a": [np.nan, np.nan]})
        with pytest.raises(ValueError, match="no observed values"):
            impute_hotdeck_random(df)

    def test_reproducible_with_seed(self, mixed_df):
        r1 = impute_hotdeck_random(mixed_df, random_state=99)
        r2 = impute_hotdeck_random(mixed_df, random_state=99)
        pd.testing.assert_frame_equal(r1, r2)

    def test_different_seeds_give_different_imputations(self):
        """W-28: random hot-deck must actually consume the RNG.  Two
        different seeds have to give different imputations on a frame with
        many holes (60 distinct observed values, 60 missing); a mutation
        that pins the donor to the first observed row, or ignores
        ``random_state``, makes the two runs identical and is caught here.
        """
        gen = np.random.default_rng(0)
        values = gen.uniform(0.0, 100.0, 60)
        x = np.full(120, np.nan)
        x[::2] = values
        df = pd.DataFrame({"x": x})
        missing = df["x"].isna()
        r1 = impute_hotdeck_random(df, random_state=1)
        r2 = impute_hotdeck_random(df, random_state=2)
        assert not r1.loc[missing, "x"].equals(r2.loc[missing, "x"])

    def test_returns_dataframe(self, mixed_df):
        assert isinstance(impute_hotdeck_random(mixed_df), pd.DataFrame)


# ---------------------------------------------------------------------------
# impute_hotdeck_sequential
# ---------------------------------------------------------------------------


class TestHotdeckSequential:
    def test_forward_locf(self):
        df = pd.DataFrame({"a": [1.0, np.nan, np.nan, 4.0]})
        result = impute_hotdeck_sequential(df, direction="forward")
        assert result["a"].tolist() == [1.0, 1.0, 1.0, 4.0]

    def test_backward_nocb(self):
        df = pd.DataFrame({"a": [np.nan, np.nan, 3.0, 4.0]})
        result = impute_hotdeck_sequential(df, direction="backward")
        assert result["a"].tolist() == [3.0, 3.0, 3.0, 4.0]

    def test_nearest_fills_all(self, numeric_df):
        result = impute_hotdeck_sequential(numeric_df, direction="nearest")
        assert result.isnull().sum().sum() == 0

    def test_forward_leaves_leading_nan(self):
        df = pd.DataFrame({"a": [np.nan, 2.0, np.nan]})
        result = impute_hotdeck_sequential(df, direction="forward")
        assert pd.isna(result["a"].iloc[0])
        assert result["a"].iloc[2] == 2.0

    def test_categorical_dtype_preserved(self, mixed_df):
        result = impute_hotdeck_sequential(mixed_df, direction="nearest")
        assert isinstance(result["city"].dtype, pd.CategoricalDtype)

    def test_invalid_direction_raises(self, numeric_df):
        with pytest.raises(ValueError, match="direction"):
            impute_hotdeck_sequential(numeric_df, direction="sideways")

    def test_no_missing_input_is_noop(self, no_missing_df):
        result = impute_hotdeck_sequential(no_missing_df)
        pd.testing.assert_frame_equal(result, no_missing_df)

    def test_returns_dataframe(self, numeric_df):
        assert isinstance(impute_hotdeck_sequential(numeric_df), pd.DataFrame)


# ---------------------------------------------------------------------------
# impute_hotdeck_weighted
# ---------------------------------------------------------------------------


class TestHotdeckWeighted:
    def test_no_missing_after_imputation(self, mixed_df):
        result = impute_hotdeck_weighted(mixed_df, random_state=0)
        assert result.isnull().sum().sum() == 0

    def test_imputed_values_in_donor_pool(self, numeric_df):
        donors = {1.0, 3.0, 5.0}
        result = impute_hotdeck_weighted(numeric_df, n_donors=3, random_state=0)
        imputed = result.loc[numeric_df["a"].isna(), "a"]
        assert set(imputed).issubset(donors)

    def test_categorical_dtype_preserved(self, mixed_df):
        result = impute_hotdeck_weighted(mixed_df, random_state=0)
        assert isinstance(result["city"].dtype, pd.CategoricalDtype)

    def test_n_donors_1_is_deterministic(self, numeric_df):
        r1 = impute_hotdeck_weighted(numeric_df, n_donors=1, random_state=0)
        r2 = impute_hotdeck_weighted(numeric_df, n_donors=1, random_state=99)
        # With n_donors=1 the nearest neighbour is always chosen regardless of seed
        pd.testing.assert_frame_equal(r1, r2)

    def test_all_missing_raises(self):
        df = pd.DataFrame({"a": [np.nan, np.nan], "b": [1.0, 2.0]})
        with pytest.raises(ValueError, match="no observed values"):
            impute_hotdeck_weighted(df)

    def test_returns_dataframe(self, mixed_df):
        assert isinstance(impute_hotdeck_weighted(mixed_df), pd.DataFrame)

    def test_index_preserved(self, mixed_df):
        result = impute_hotdeck_weighted(mixed_df, random_state=0)
        pd.testing.assert_index_equal(result.index, mixed_df.index)

    def test_categorical_matchers_restrict_the_weighted_donor_pool(self):
        """A categorical match must outweigh earlier rows from another group."""
        df = pd.DataFrame(
            {
                "group": ["A", "A", "A", "A", "B", "B", "B", "B"],
                "value": [1.0, 1.0, 1.0, np.nan, 100.0, 100.0, 100.0, np.nan],
            }
        )

        result = impute_hotdeck_weighted(df, n_donors=1, random_state=0)

        assert result.loc[3, "value"] == 1.0
        assert result.loc[7, "value"] == 100.0


# ---------------------------------------------------------------------------
# MissinglyImputer(strategy='hotdeck') — inductive random donor policy
# ---------------------------------------------------------------------------


class TestMissinglyImputerHotdeck:
    def test_no_missing_after_fit_transform(self, mixed_df):
        imp = MissinglyImputer(strategy="hotdeck", hotdeck_method="random")
        result = imp.fit_transform(mixed_df)
        assert result.isnull().sum().sum() == 0

    def test_categorical_dtype_preserved(self, mixed_df):
        imp = MissinglyImputer(strategy="hotdeck", hotdeck_method="random")
        result = imp.fit_transform(mixed_df)
        assert isinstance(result["city"].dtype, pd.CategoricalDtype)

    def test_returns_dataframe(self, mixed_df):
        imp = MissinglyImputer(strategy="hotdeck", hotdeck_method="random")
        assert isinstance(imp.fit_transform(mixed_df), pd.DataFrame)

    def test_transform_uses_train_donors_only(self):
        """Donors for transform() must come from training data, not test data."""
        train = pd.DataFrame({"a": [10.0, 20.0, 30.0]})
        test = pd.DataFrame({"a": [np.nan]})
        imp = MissinglyImputer(strategy="hotdeck", hotdeck_method="random")
        imp.fit(train)
        result = imp.transform(test)
        assert result["a"].iloc[0] in {10.0, 20.0, 30.0}

    @pytest.mark.parametrize("method", ["sequential", "weighted"])
    def test_non_inductive_variants_raise(self, method, mixed_df):
        """Variants without a train-only donor policy fail in sklearn mode."""
        with pytest.raises(NotImplementedError, match="Only random hot-deck"):
            MissinglyImputer(strategy="hotdeck", hotdeck_method=method).fit(mixed_df)


# ---------------------------------------------------------------------------
# Canonical donor-pool order (issue #125 acceptance: permutation invariance)
# ---------------------------------------------------------------------------


class _PickPosition:
    """Deterministic stand-in for a Generator that always draws ``position``."""

    def __init__(self, position):
        self._position = position

    def choice(self, n, p=None):  # noqa: ARG002 - mirrors Generator.choice
        return self._position


class TestCanonicalDonorPoolOrder:
    """``_pick_inverse_distance_donor`` must order the candidate pool by
    (distance, index) so a seeded draw cannot depend on NumPy's internal
    ``argpartition`` ordering, which has changed across versions."""

    def test_pool_is_sorted_by_distance_then_index(self):
        # Distinct distances: the k smallest values form a unique set, so
        # only the pool *order* is under test.  For three donors the
        # canonical pool is distance 0.1 (index 3), then 0.2 (index 1),
        # then 0.5 (index 0).
        dists = np.array([0.5, 0.2, 0.6, 0.1, 0.9])
        for position, expected in [(0, 3), (1, 1), (2, 0)]:
            chosen = _pick_inverse_distance_donor(dists, 3, _PickPosition(position))
            assert chosen == expected

    def test_tied_candidates_are_ordered_by_index_within_the_pool(self):
        # The two 0.5 candidates are tied *inside* the pool (the 0.9 and 1.0
        # are strictly farther, so the top-3 set is unique).  The canonical
        # order must be 0.1@0, 0.5@1, 0.5@2 — index breaks the tie, never
        # NumPy's argpartition internals.
        dists = np.array([0.1, 0.5, 0.5, 0.9, 1.0])
        for position, expected in [(0, 0), (1, 1), (2, 2)]:
            chosen = _pick_inverse_distance_donor(dists, 3, _PickPosition(position))
            assert chosen == expected

    @pytest.mark.parametrize("seed", [0, 1, 7, 42])
    def test_seeded_output_is_repeatable(self, seed):
        """Same frame and seed must give byte-identical output every run."""
        df = pd.DataFrame(
            {
                "x": [1.0, 2.0, 3.0, 4.0, np.nan, np.nan],
                "y": [10.0, 20.0, np.nan, 40.0, 50.0, 60.0],
            }
        )
        first = impute_hotdeck_weighted(df, n_donors=2, random_state=seed)
        second = impute_hotdeck_weighted(df, n_donors=2, random_state=seed)
        pd.testing.assert_frame_equal(first, second)

    def test_swapping_tied_donors_never_changes_the_selection(self):
        """Issue #125 acceptance: shuffling tied-distance inputs must not
        change the selection outcome.

        Rows 1 and 2 are identical on every matching feature, so any
        recipient is exactly tied between them, and both carry the same
        target value.  Swapping the tied donor rows must therefore leave
        every imputed value unchanged — for *every* seed, because the draw
        may legitimately land on either tied donor.
        """
        frame = pd.DataFrame(
            {
                "x": [1.0, 2.0, 2.0, 3.0, 4.0, 5.0],
                "y": [10.0, 50.0, 50.0, np.nan, np.nan, 40.0],
            }
        )
        swap = [0, 2, 1, 3, 4, 5]  # exchange only the two tied donor rows
        shuffled = frame.iloc[swap].reset_index(drop=True)
        for seed in range(21):
            baseline = impute_hotdeck_weighted(frame, n_donors=2, random_state=seed)
            result = impute_hotdeck_weighted(shuffled, n_donors=2, random_state=seed)
            for pos, orig in enumerate(swap):
                assert result.loc[pos, "y"] == baseline.loc[orig, "y"], (
                    f"seed {seed}: row {orig} changed under tied-donor swap"
                )

    def test_tied_recipient_always_receives_a_tied_donors_value(self):
        """The recipient at x=3 is exactly tied between the two y=50 donors;
        no seed may impute any other value."""
        frame = pd.DataFrame(
            {
                "x": [1.0, 2.0, 2.0, 3.0],
                "y": [10.0, 50.0, 50.0, np.nan],
            }
        )
        for seed in range(21):
            result = impute_hotdeck_weighted(frame, n_donors=2, random_state=seed)
            assert result.loc[3, "y"] == 50.0
