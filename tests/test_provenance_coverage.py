"""Serialization-contract coverage for the provenance helpers (issue #69).

Covers the ``pd.isna`` failure fallback: a value whose ``__array__``
protocol raises propagates through ``pd.isna`` and must be rejected as an
unsupported provenance value.
"""

from __future__ import annotations

import pandas as pd
import pytest

from missingly.provenance import _canonical_json, dataframe_fingerprint


class _Unrepresentable:
    """Value whose ``__array__`` protocol fails, so ``pd.isna`` propagates it."""

    def __array__(self, dtype=None, copy=None):
        raise ValueError


def test_canonical_json_raises_for_unrepresentable_value():
    """A value that no encoder matches and pd.isna rejects is unsupported."""
    with pytest.raises(TypeError, match="Unsupported provenance value"):
        _canonical_json(_Unrepresentable())


def test_fingerprint_rejects_unrepresentable_cells():
    """Cell values that cannot be canonicalised fail the fingerprint."""
    frame = pd.DataFrame({"a": [_Unrepresentable(), 1.0]})
    with pytest.raises(TypeError, match="Unsupported provenance value"):
        dataframe_fingerprint(frame)
