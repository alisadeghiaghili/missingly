"""Defensive-branch coverage for MissinglyImputer and MICE controls (issue #69).

Covers the tree-fit skip guard, the fitted-state RuntimeErrors reached via
tampered instances, the hot-deck transform path, the PMM unobserved-target
warning, and the predictor-matrix acceptance branch.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from missingly.mice import impute_mice
from missingly.transformer import MissinglyImputer


def test_tree_fit_skips_column_with_few_observations():
    """A column with <2 observed values trains no model and stays missing."""
    frame = pd.DataFrame({"a": [1.0, np.nan, np.nan], "b": [1.0, 2.0, 3.0]})
    imputer = MissinglyImputer(strategy="rf", random_state=0).fit(frame)
    assert imputer._is_fitted
    serving = pd.DataFrame({"a": [np.nan], "b": [4.0]})
    result = imputer.transform(serving)
    assert result["a"].isna().all()
    assert result["b"].tolist() == [4.0]


def test_require_fitted_imputer_guards_missing_imputer():
    """The knn/mice transform path refuses a fitted-state violation."""
    frame = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [4.0, 5.0, 6.0]})
    imputer = MissinglyImputer(strategy="knn", n_neighbors=1).fit(frame)
    imputer.imputer_ = None
    with pytest.raises(RuntimeError, match="missing its sklearn imputer"):
        imputer.transform(frame)


def test_hotdeck_transform_uses_training_donors():
    """The inductive hot-deck path samples only from training donors."""
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan], "b": [4.0, 5.0, 6.0, 7.0]})
    imputer = MissinglyImputer(
        strategy="hotdeck", hotdeck_method="random", random_state=0
    ).fit(frame)
    serving = pd.DataFrame({"a": [np.nan], "b": [8.0]})
    result = imputer.transform(serving)
    assert result["a"].notna().all()
    assert result.loc[0, "a"] in {1.0, 2.0, 3.0}


def test_hotdeck_transform_requires_donor_pool():
    """The hot-deck transform path refuses a tampered donor pool."""
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    imputer = MissinglyImputer(strategy="hotdeck", random_state=0).fit(frame)
    imputer._train_df_ = None
    serving = pd.DataFrame({"a": [np.nan], "b": [4.0]})
    with pytest.raises(RuntimeError, match="no fitted donor pool"):
        imputer.transform(serving)


def test_hotdeck_sequential_variant_is_rejected():
    """Non-random hot-deck variants have no inductive implementation."""
    frame = pd.DataFrame({"a": [1.0, np.nan]})
    with pytest.raises(NotImplementedError, match="random hot-deck"):
        MissinglyImputer(strategy="hotdeck", hotdeck_method="sequential").fit(frame)


def test_tree_feature_fill_requires_fit_values():
    """The GB feature filler refuses a tampered fill-value state."""
    imputer = MissinglyImputer(strategy="gb")
    imputer._tree_feature_fill_values_ = None
    with pytest.raises(RuntimeError, match="fill values are unavailable"):
        imputer._fill_tree_features_from_training(np.array([[np.nan]]), [0])


def test_pmm_transform_requires_training_data():
    """The PMM transform path refuses a tampered training frame."""
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    imputer = MissinglyImputer(strategy="pmm", random_state=0).fit(frame)
    imputer._train_df_ = None
    serving = pd.DataFrame({"a": [np.nan], "b": [4.0]})
    with pytest.raises(RuntimeError, match="no fitted training data"):
        imputer.transform(serving)


def test_pmm_warns_when_target_never_observed():
    """A PMM target with no training donor is skipped with a warning."""
    frame = pd.DataFrame({"a": [1.0, 2.0], "b": [np.nan, np.nan]})
    imputer = MissinglyImputer(strategy="pmm", random_state=0).fit(frame)
    serving = pd.DataFrame({"a": [3.0, 4.0], "b": [np.nan, np.nan]})
    with pytest.warns(UserWarning, match="no observed training values"):
        result = imputer.transform(serving)
    assert result["b"].isna().all()
    assert result["a"].tolist() == [3.0, 4.0]


def test_impute_mice_accepts_valid_predictor_matrix():
    """A valid square 0/1 matrix with a zero diagonal is accepted."""
    frame = pd.DataFrame(
        {"a": [1.0, np.nan, 3.0, 4.0], "b": [np.nan, 2.0, np.nan, 4.0]}
    )
    matrix = pd.DataFrame([[0, 1], [1, 0]], index=["a", "b"], columns=["a", "b"])
    result = impute_mice(frame, max_iter=2, random_state=0, predictor_matrix=matrix)
    assert not result.isna().any().any()
