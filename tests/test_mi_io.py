"""Tests for MI long/wide import-export and provenance replay (issue #79).

Round-trip tests assert exact frame equality (values, dtypes, columns and
index) via ``pandas.testing.assert_frame_equal``; provenance tests check that
the MI-object digest is deterministic, order-sensitive and detects tampering.
"""

from __future__ import annotations

import pandas as pd
import pytest

from missingly._mi_io import (
    from_long_format,
    from_wide_format,
    mi_object_fingerprint,
    mi_provenance,
    to_long_format,
    to_wide_format,
    validate_mi_roundtrip,
    verify_mi_provenance,
)


def _pair() -> list[pd.DataFrame]:
    """Return two completed frames with a custom index and mixed dtypes."""
    return [
        pd.DataFrame({"x": [1.0, 2.0], "flag": [1, 0]}, index=[10, 20]),
        pd.DataFrame({"x": [3.0, 4.0], "flag": [1, 1]}, index=[10, 20]),
    ]


# ---------------------------------------------------------------------------
# Long format
# ---------------------------------------------------------------------------


def test_to_long_format_stacks_with_id_column():
    """Stacking produces one row per observation per imputation plus ids."""
    long = to_long_format(_pair())
    assert long["x"].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert long[".imputation"].tolist() == [0, 0, 1, 1]
    assert len(long) == 4


def test_long_roundtrip_preserves_frames_exactly():
    """Export then import reproduces values, dtypes, columns and index."""
    frames = _pair()
    imported = from_long_format(to_long_format(frames))
    assert len(imported) == 2
    pd.testing.assert_frame_equal(imported[0], frames[0])
    pd.testing.assert_frame_equal(imported[1], frames[1])


def test_long_roundtrip_preserves_dtypes():
    """Integer columns stay integer and float columns stay float."""
    imported = from_long_format(to_long_format(_pair()))
    assert str(imported[0]["flag"].dtype) == "int64"
    assert str(imported[0]["x"].dtype) == "float64"


def test_to_long_format_custom_id_column_and_values():
    """A custom id column name and explicit id values are honoured."""
    long = to_long_format(_pair(), id_column=".imp", id_values=[7, 8])
    assert ".imp" in long.columns
    assert long[".imp"].tolist() == [7, 7, 8, 8]


def test_to_long_format_rejects_empty():
    """An empty list of frames must fail."""
    with pytest.raises(ValueError, match="at least one"):
        to_long_format([])


def test_to_long_format_rejects_mismatched_columns():
    """Frames with different columns must fail."""
    with pytest.raises(ValueError, match="columns do not match"):
        to_long_format([pd.DataFrame({"x": [1.0]}), pd.DataFrame({"y": [1.0]})])


def test_to_long_format_rejects_id_collision():
    """An id column name that already exists in a frame must fail."""
    frame = pd.DataFrame({".imputation": [1.0], "x": [2.0]})
    with pytest.raises(ValueError, match="collides"):
        to_long_format([frame])


def test_to_long_format_rejects_wrong_id_values_length():
    """id_values must have one entry per imputation."""
    with pytest.raises(ValueError, match="one value per imputation"):
        to_long_format(_pair(), id_values=[0])


def test_from_long_format_rejects_missing_id_column():
    """A long frame without the id column must fail."""
    with pytest.raises(ValueError, match="not present"):
        from_long_format(pd.DataFrame({"x": [1.0]}))


# ---------------------------------------------------------------------------
# Wide format
# ---------------------------------------------------------------------------


def test_to_wide_format_suffixes_columns():
    """Each original column is suffixed by its imputation index."""
    wide = to_wide_format(_pair())
    assert list(wide.columns) == ["x.imp0", "flag.imp0", "x.imp1", "flag.imp1"]
    assert wide["x.imp1"].tolist() == [3.0, 4.0]


def test_wide_roundtrip_preserves_frames_exactly():
    """Export then import reproduces values, dtypes, columns and index."""
    frames = _pair()
    imported = from_wide_format(to_wide_format(frames), n_imputations=2)
    assert len(imported) == 2
    pd.testing.assert_frame_equal(imported[0], frames[0])
    pd.testing.assert_frame_equal(imported[1], frames[1])


def test_to_wide_format_custom_suffix_template():
    """A custom suffix template is applied to every imputation."""
    wide = to_wide_format(_pair(), suffix_template=".imp_{index}")
    assert "x.imp_0" in wide.columns
    assert "x.imp_1" in wide.columns


def test_to_wide_format_rejects_misaligned_index():
    """Wide format requires the same index across imputations."""
    with pytest.raises(ValueError, match="index does not match"):
        to_wide_format(
            [
                pd.DataFrame({"x": [1.0]}, index=[0]),
                pd.DataFrame({"x": [2.0]}, index=[1]),
            ]
        )


def test_from_wide_format_requires_suffix_source():
    """Neither suffixes nor n_imputations must fail."""
    wide = to_wide_format(_pair())
    with pytest.raises(ValueError, match="suffixes or n_imputations"):
        from_wide_format(wide)


def test_from_wide_format_rejects_missing_suffix():
    """A suffix that matches no column must fail."""
    wide = to_wide_format(_pair())
    with pytest.raises(ValueError, match="no wide column ends with"):
        from_wide_format(wide, n_imputations=5)


# ---------------------------------------------------------------------------
# Round-trip validation helper
# ---------------------------------------------------------------------------


def test_validate_mi_roundtrip_passes_for_both_kinds():
    """The helper returns normally when the round trip is exact."""
    frames = _pair()
    validate_mi_roundtrip(frames, kind="long")
    validate_mi_roundtrip(frames, kind="wide")


def test_validate_mi_roundtrip_rejects_unknown_kind():
    """An unknown kind must fail."""
    with pytest.raises(ValueError, match="kind must be"):
        validate_mi_roundtrip(_pair(), kind="tidy")


# ---------------------------------------------------------------------------
# Provenance replay
# ---------------------------------------------------------------------------


def test_mi_object_fingerprint_is_deterministic():
    """Identical frames (even copies) produce the same digest."""
    frame = pd.DataFrame({"x": [1.0, 2.0]})
    assert mi_object_fingerprint([frame]) == mi_object_fingerprint([frame.copy()])


def test_mi_object_fingerprint_detects_value_change():
    """A changed cell produces a different digest."""
    a = pd.DataFrame({"x": [1.0, 2.0]})
    b = pd.DataFrame({"x": [1.0, 3.0]})
    assert mi_object_fingerprint([a]) != mi_object_fingerprint([b])


def test_mi_object_fingerprint_is_order_sensitive():
    """Reordering the imputations changes the digest."""
    frames = _pair()
    assert mi_object_fingerprint(frames) != mi_object_fingerprint(frames[::-1])


def test_mi_object_fingerprint_includes_context():
    """The operation/parameters context is folded into the digest."""
    frame = pd.DataFrame({"x": [1.0, 2.0]})
    without = mi_object_fingerprint([frame])
    with_op = mi_object_fingerprint([frame], operation="impute_mice")
    assert without != with_op


def test_mi_object_fingerprint_rejects_empty():
    """An empty MI object must fail."""
    with pytest.raises(ValueError, match="at least one"):
        mi_object_fingerprint([])


def test_mi_provenance_manifest_structure():
    """The manifest carries versions, digests and the imputation count."""
    manifest = mi_provenance(_pair(), "impute_mice", {"m": 2})
    assert manifest["package"] == "missingly"
    assert manifest["operation"] == "impute_mice"
    assert manifest["n_imputations"] == 2
    assert len(manifest["frame_sha256"]) == 2
    assert len(manifest["mi_object_sha256"]) == 64


def test_verify_mi_provenance_passes_for_matching_object():
    """Verification succeeds when the object matches the manifest."""
    frames = _pair()
    manifest = mi_provenance(frames, "impute_mice")
    verify_mi_provenance(frames, manifest)


def test_verify_mi_provenance_detects_tampering():
    """A modified object fails verification."""
    frames = _pair()
    manifest = mi_provenance(frames, "impute_mice")
    tampered = [frames[0], pd.DataFrame({"x": [9.0, 9.0], "flag": [1, 1]})]
    with pytest.raises(ValueError, match="does not match"):
        verify_mi_provenance(tampered, manifest)


def test_mi_provenance_rejects_empty_operation():
    """An empty operation name must fail."""
    with pytest.raises(ValueError, match="must not be empty"):
        mi_provenance(_pair(), "   ")


def test_mi_provenance_rejects_non_dataframe():
    """A non-DataFrame element must fail."""
    with pytest.raises(TypeError, match="must be a pandas DataFrame"):
        mi_provenance([pd.DataFrame({"x": [1.0]}), "not a frame"], "op")
