"""Accessor plumbing coverage for the .miss namespace (issue #69).

Covers the VAR_KEYWORD forwarding branch of the signature-mirroring
wrapper and the constructor's container guard.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import pytest

import missingly  # noqa: F401 - importing registers the .miss accessor
from missingly.accessor import MissinglyAccessor


def test_accessor_forwards_var_keyword_arguments():
    """Extra keyword arguments reach the wrapped function via **kwargs."""
    frame = pd.DataFrame({"a": [1.0, None, 3.0], "b": ["x", None, "y"]})
    with pytest.warns(FutureWarning):
        axes = frame.miss.matrix(junk_kwarg=1)
    assert axes is not None
    plt.close("all")


def test_accessor_rejects_non_dataframe():
    """The accessor constructor refuses anything that is not a DataFrame."""
    with pytest.raises(TypeError, match="requires a DataFrame"):
        MissinglyAccessor(pd.Series([1.0, 2.0]))
