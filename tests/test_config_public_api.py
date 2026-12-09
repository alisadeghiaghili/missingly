"""Public API contracts for package-wide Missingly configuration."""

from __future__ import annotations

import missingly
import pandas as pd
import pytest
from missingly import impute as impute_module
from missingly.config import MissinglyConfig


def test_missingly_config_is_publicly_exported() -> None:
    """Users can construct the documented configuration type from the package."""
    assert missingly.MissinglyConfig is MissinglyConfig


def test_public_config_uses_the_exported_configuration_type() -> None:
    """The singleton configuration remains an instance of its public type."""
    assert isinstance(missingly.config, missingly.MissinglyConfig)


def test_public_config_mutation_changes_imputation_runtime_policy(monkeypatch) -> None:
    """Mutating ``missingly.config`` changes the warning policy used at runtime."""
    frame = pd.DataFrame({"score": [1.0, None, 3.0]})
    monkeypatch.setattr(missingly.config, "large_df_threshold", 1)

    with pytest.warns(UserWarning, match="DataFrame has 3 rows"):
        result = frame.miss.impute("knn", n_neighbors=1)

    assert result.loc[1, "score"] == 2.0


def test_config_reset_mutates_singleton_observed_by_consumers() -> None:
    """``reset()`` restores defaults in place so captured references see it.

    Modules such as ``missingly.impute`` do ``from missingly.config import
    config`` at import time, so rebinding ``missingly.config`` to a new
    ``MissinglyConfig()`` leaves them on the stale object.  ``reset()`` mutates
    the shared singleton instead, which is the documented way back to defaults.
    """
    # The imputer captured the very same singleton object.
    assert impute_module._config is missingly.config
    missingly.config.strict_mode = True
    try:
        assert impute_module._config.strict_mode is True
        missingly.config.reset()
        # The reset reaches the imputer and every other field is default.
        assert missingly.config.strict_mode is False
        assert impute_module._config.strict_mode is False
        assert missingly.config.large_df_threshold == 50_000
        assert missingly.config.knn_cat_neighbors_threshold == 5
    finally:
        missingly.config.reset()
