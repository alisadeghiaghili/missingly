"""W-11: report.py robustness fixes.

Three concrete defects fixed under W-11 in
engineering-docs/missingly/docs/PLAN-2026-12-execution-worklist.md:

1. ``create_report`` crashed with an unhandled ``RuntimeError`` when
   ``mcar_test``'s observed-data EM failed to converge (the except clause did
   not include ``RuntimeError``), so the headline report feature died on
   exactly the messy datasets it targets.
2. ``_safe_plot`` called ``plt.close("all")`` on any plot failure, destroying
   figures the caller created *before* calling ``create_report``.
3. The Top-10-rows table header used ``labels.col_row_index``, which no
   translation defined, so every report rendered an empty ``<th>``.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import missingly.report as report_mod
from missingly.report import _TRANSLATIONS, _safe_plot, create_report

# Module-level messages so the test doubles raise without inline literals
# (keeps the new file free of TRY003 while staying descriptive).
_MCAR_RUNTIME_ERROR = "observed-data EM did not converge"
_RENDER_ERROR = "render boom"


def test_col_row_index_defined_for_every_language():
    for lang, labels in _TRANSLATIONS.items():
        assert "col_row_index" in labels, f"missing col_row_index for {lang!r}"
        assert labels["col_row_index"].strip(), f"empty col_row_index for {lang!r}"


def test_report_html_renders_row_index_header(tmp_path):
    df = pd.DataFrame(
        {"a": [1.0, np.nan, 3.0, np.nan], "b": [np.nan, 2.0, np.nan, 4.0]}
    )
    path = create_report(df, str(tmp_path / "r.html"), language="en")
    html = Path(path).read_text(encoding="utf-8")
    # Before the fix this rendered as an empty <th></th>.
    assert "<th>Row</th>" in html


def test_create_report_survives_mcar_runtime_error(monkeypatch, tmp_path):
    def _boom(_df):
        raise RuntimeError(_MCAR_RUNTIME_ERROR)

    monkeypatch.setattr(report_mod, "mcar_test", _boom)
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [4.0, 5.0, 6.0]})
    with pytest.warns(UserWarning, match="MCAR test failed"):
        path = create_report(df, str(tmp_path / "r.html"))
    assert os.path.exists(path)


def test_safe_plot_preserves_caller_figures():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
    user_fig = plt.figure()
    user_num = user_fig.number

    def _leaking_plot(_df):
        plt.figure()  # leaks a figure, then fails
        raise RuntimeError(_RENDER_ERROR)

    result = _safe_plot(_leaking_plot, df)
    assert result is None
    # The caller's pre-existing figure must survive; only the leaked one closes.
    assert user_num in plt.get_fignums(), "caller's figure was closed by _safe_plot"
    plt.close("all")
