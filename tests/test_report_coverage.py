"""Rendering-fallback coverage for the HTML report helpers (issue #69).

Covers the optional matplotlib import guard inside ``_safe_plot`` and the
Figure-return branch of the plot result handling.
"""

from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from missingly.report import _safe_plot, create_report


class _PlotFailureError(RuntimeError):
    """Sentinel error raised to exercise _safe_plot's failure path."""

    def __init__(self):
        super().__init__("plot boom")


def test_safe_plot_survives_unavailable_matplotlib_module(monkeypatch):
    """The optional import guard degrades and plot failures warn."""
    monkeypatch.setitem(sys.modules, "matplotlib", None)

    def _failing_plot(_frame):
        raise _PlotFailureError()

    frame = pd.DataFrame({"a": [1.0, None]})
    with pytest.warns(UserWarning, match="plot boom"):
        result = _safe_plot(_failing_plot, frame)
    assert result is None


def test_safe_plot_accepts_figure_return():
    """A plot function returning a Figure is serialised like an Axes."""

    def _figure_plot(_frame):
        return plt.figure()

    frame = pd.DataFrame({"a": [1.0, None]})
    result = _safe_plot(_figure_plot, frame)
    assert isinstance(result, str)
    assert len(result) > 0
    plt.close("all")


def test_create_report_labels_low_severity_column(tmp_path):
    """A column missing under 5% of its cells is labelled low severity."""
    frame = pd.DataFrame(
        {
            "full": [1.0] * 40,
            "sparse": [float(i) for i in range(39)] + [np.nan],
        }
    )
    output = tmp_path / "report.html"
    path = create_report(frame, output_path=str(output))
    assert os.path.isabs(path)
    assert path.endswith("report.html")
    html = output.read_text(encoding="utf-8")
    assert "badge-low" in html
    assert "badge-none" in html
