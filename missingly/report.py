"""HTML report generation for missing data analysis.

This module provides :func:`create_report`, which generates a
self-contained, standalone HTML report summarising all aspects of
missingness in a DataFrame.

Importing this module does not change the process-wide Matplotlib backend.
Figures are serialised with :meth:`matplotlib.figure.Figure.savefig` into an
in-memory PNG, which works with any backend, so report generation does not
depend on the backend the caller configured.

Localised reports
-----------------
User-facing report strings come from the JSON message catalogs in
:mod:`missingly.i18n` (``missingly/locales/*.json``), the single source of
truth for localisation (issue #83).  Importing this module reads those
catalogs once to build the :data:`_TRANSLATIONS` label table; the read is
side-effect free (no global state is mutated).  Pass ``language="fa"`` (or
``"de"``) to :func:`create_report` to render the report in another locale;
see :mod:`missingly.i18n` for the locale contract.

Compatibility
-------------
Requires Python 3.9+, pandas 2.0+, matplotlib, and jinja2.
"""

from __future__ import annotations

import base64
import math
import os
import warnings
from io import BytesIO
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from jinja2 import Environment, FileSystemLoader

from .diagnostics import miss_case_summary, n_miss, pct_miss, mcar_test
from .visualise import matrix, bar, heatmap, vis_miss, upset
from .exceptions import UnsupportedLocaleError
from .i18n import DEFAULT_LOCALE, SUPPORTED_LOCALES, Translator


# ---------------------------------------------------------------------------
# i18n: label tables built from the missingly/locales/*.json catalogs
# ---------------------------------------------------------------------------

def _load_translation_tables() -> tuple[dict[str, dict[str, str]], frozenset[str]]:
    """Build per-locale label tables and the RTL set from the catalogs.

    Reads each catalog exactly once at import time.  The read is
    side-effect free: no module-level state other than the tables built
    here is touched.

    Returns
    -------
    tuple
        ``({locale: messages}, frozenset of RTL locale codes)``.

    Examples
    --------
    >>> tables, rtl = _load_translation_tables()
    >>> sorted(tables)
    ['de', 'en', 'fa']
    >>> sorted(rtl)
    ['fa']
    """
    tables: dict[str, dict[str, str]] = {}
    rtl: set[str] = set()
    for code in SUPPORTED_LOCALES:
        translator = Translator(code)
        tables[code] = dict(translator.messages)
        if translator.direction == "rtl":
            rtl.add(code)
    return tables, frozenset(rtl)


_TRANSLATIONS: dict[str, dict[str, str]]
_RTL_LANGUAGES: frozenset[str]
_SUPPORTED_LANGUAGES: frozenset[str]
_TRANSLATIONS, _RTL_LANGUAGES = _load_translation_tables()
_SUPPORTED_LANGUAGES = frozenset(SUPPORTED_LOCALES)


def _resolve_translator(language: str) -> Translator:
    """Return a :class:`~missingly.i18n.Translator`, silently using English.

    Parameters
    ----------
    language : str
        Requested locale code.

    Returns
    -------
    Translator
        Translator for *language*, or an English translator when the
        code is unsupported.

    Examples
    --------
    >>> _resolve_translator("xx").locale
    'en'
    >>> _resolve_translator("fa").direction
    'rtl'
    """
    try:
        return Translator(language)
    except UnsupportedLocaleError:
        return Translator(DEFAULT_LOCALE)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _fig_to_b64(fig: plt.Figure) -> str:
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=120)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _safe_plot(plot_fn, df: pd.DataFrame, **kwargs) -> Optional[str]:
    """Call a plot function and return a base64 PNG string, or None on failure.

    Works for functions that return either a Figure or an Axes.
    On failure, emits a UserWarning and returns None so the report is
    still generated without the offending plot.

    Catches only specific, expected failure modes:
    - ``ImportError`` / ``ModuleNotFoundError``: optional matplotlib filter import.
    - ``TypeError``, ``ValueError``: bad arguments to the plot function.
    - ``RuntimeError``: matplotlib backend or rendering failure.
    - ``MemoryError``: frame too large to render.
    """
    figures_before = set(plt.get_fignums())
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*set_bad.*")
            try:
                import matplotlib as _mpl
                warnings.filterwarnings(
                    "ignore", category=_mpl.MatplotlibDeprecationWarning
                )
            except (ImportError, ModuleNotFoundError):
                pass

            result = plot_fn(df, **kwargs)

            # Accept both Axes and Figure returns
            if isinstance(result, plt.Figure):
                fig = result
            elif hasattr(result, "figure"):
                fig = result.figure
            else:
                fig = plt.gcf()

            b64 = _fig_to_b64(fig)
            plt.close(fig)
        return b64
    except (TypeError, ValueError, RuntimeError, MemoryError) as exc:
        warnings.warn(
            f"Plot {plot_fn.__name__!r} failed: {exc}", UserWarning, stacklevel=2
        )
        # Close only the figures this call created; never the caller's.
        for fig_num in plt.get_fignums():
            if fig_num not in figures_before:
                plt.close(fig_num)
        return None


def _mcar_interpretation(
    p_value: float, overall_pct: float, lang: str = DEFAULT_LOCALE
) -> dict:
    """Produce assumption-aware interpretation of Little's MCAR test.

    All human-readable prose comes from the :mod:`missingly.i18n`
    catalogs, so every supported locale renders the same statistical
    conclusions in its own language.  Statistical mechanism labels
    (``MCAR not rejected``, ``Evidence against MCAR``) and technical
    terms (MCAR, MAR, MNAR, p-value) intentionally stay English in
    every locale.

    Parameters
    ----------
    p_value : float
        P-value from Little's MCAR test. A non-significant value is evidence
        insufficient to reject MCAR; it is not proof that data are MCAR.
    overall_pct : float
        Percentage of all values that are missing.
    lang : {"en", "fa", "de"}, default="en"
        Language used for human-readable details. An unsupported code
        silently falls back to English; :func:`create_report` validates
        and warns before calling this helper.

    Returns
    -------
    dict
        Mechanism evidence, explanatory text, and an analysis recommendation
        selected from missingness magnitude and explicit assumptions rather
        than an unidentifiable MAR/MNAR label.

    Examples
    --------
    >>> result = _mcar_interpretation(0.20, 12.0)
    >>> result["mechanism"]
    'MCAR not rejected'
    """
    translator = _resolve_translator(lang)

    if math.isnan(p_value):
        mechanism = translator.translate("mcar.mechanism_unknown")
        mechanism_detail = translator.translate("mcar.detail_unknown")
    elif p_value > 0.05:
        mechanism = translator.translate("mcar.mechanism_not_rejected")
        mechanism_detail = translator.translate(
            "mcar.detail_not_rejected", p_value=p_value
        )
    else:
        mechanism = translator.translate("mcar.mechanism_rejected")
        mechanism_detail = translator.translate(
            "mcar.detail_rejected", p_value=p_value
        )

    if overall_pct < 5:
        recommendation = translator.translate("rec.low_title")
        recommendation_detail = translator.translate("rec.low_detail")
    elif overall_pct < 20:
        recommendation = translator.translate("rec.moderate_title")
        recommendation_detail = translator.translate("rec.moderate_detail")
    else:
        recommendation = translator.translate("rec.high_title")
        recommendation_detail = translator.translate("rec.high_detail")

    return {
        "mechanism": mechanism,
        "mechanism_detail": mechanism_detail,
        "recommendation": recommendation,
        "recommendation_detail": recommendation_detail,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def create_report(
    df: pd.DataFrame,
    output_path: str = "missing_data_report.html",
    title: str = "Missing Data Analysis Report",
    missing_values: Optional[list] = None,
    language: str = DEFAULT_LOCALE,
) -> str:
    """Generate a self-contained HTML report for missing data analysis.

    Parameters
    ----------
    df : pd.DataFrame
        Data to analyse; must not be empty.
    output_path : str, optional
        Path of the written HTML file. Defaults to
        ``"missing_data_report.html"``.  The returned path is absolute
        regardless of what is passed here.
    title : str, optional
        Report title shown in the HTML ``<title>`` element.  The visible
        page heading uses the localised ``title`` message instead.
    missing_values : list, optional
        Additional sentinel values treated as missing on top of NaN.
    language : str, optional
        Locale for the report UI: ``"en"`` (English), ``"fa"`` (Persian,
        right-to-left) or ``"de"`` (German); see :mod:`missingly.i18n`
        for the locale contract.  Unsupported codes emit a
        :class:`UserWarning` and fall back to ``"en"`` for backward
        compatibility; :class:`~missingly.i18n.Translator` itself is
        strict and raises instead.

    Returns
    -------
    str
        Absolute path to the saved HTML file.

    Raises
    ------
    ValueError
        If *df* is empty.

    Examples
    --------
    >>> import os
    >>> import tempfile
    >>> import pandas as pd
    >>> frame = pd.DataFrame({"a": [1.0, None]})
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     path = create_report(
    ...         frame, output_path=os.path.join(tmp, "bericht.html"),
    ...         language="de",
    ...     )
    >>> path.endswith("bericht.html")
    True
    """
    if df.empty:
        raise ValueError("Cannot generate a report for an empty DataFrame.")

    try:
        translator = Translator(language)
    except UnsupportedLocaleError:
        warnings.warn(
            f"Language {language!r} is not supported; falling back to "
            f"{DEFAULT_LOCALE!r}. Supported: {sorted(SUPPORTED_LOCALES)}",
            UserWarning,
            stacklevel=2,
        )
        translator = Translator(DEFAULT_LOCALE)
        language = DEFAULT_LOCALE

    labels = dict(translator.messages)
    text_dir = "rtl" if translator.direction == "rtl" else "ltr"
    text_align = "right" if translator.direction == "rtl" else "left"

    df_analysis = df.copy()
    if missing_values:
        df_analysis = df_analysis.replace(missing_values, pd.NA)

    n_rows, n_cols = df_analysis.shape
    total_miss = n_miss(df_analysis)
    overall_pct = pct_miss(df_analysis)
    no_missing = total_miss == 0

    # Build per-column overview rows for the template table
    overview_rows = []
    for col in df_analysis.columns:
        col_miss = int(df_analysis[col].isnull().sum())
        col_pct = float(df_analysis[col].isnull().mean() * 100)
        if col_pct == 0:
            severity_class, severity_key = "none", "severity_none"
        elif col_pct < 5:
            severity_class, severity_key = "low", "severity_low"
        elif col_pct < 20:
            severity_class, severity_key = "medium", "severity_medium"
        else:
            severity_class, severity_key = "high", "severity_high"
        overview_rows.append({
            "column": col,
            "missing": col_miss,
            "pct": col_pct,
            "dtype": str(df_analysis[col].dtype),
            "severity_class": severity_class,
            "severity_label": translator.translate(severity_key),
        })

    # Summary stats dict for the template
    summary = {
        "total_cells": n_rows * n_cols,
        "missing_cells": int(total_miss),
        "pct_missing": float(overall_pct),
        "cols_any_missing": int(df_analysis.isnull().any(axis=0).sum()),
        "rows_any_missing": int(df_analysis.isnull().any(axis=1).sum()),
        "complete_rows": int((~df_analysis.isnull().any(axis=1)).sum()),
    }

    cases = miss_case_summary(df_analysis)
    cases = cases.loc[cases["n_miss"] > 0].nlargest(10, "n_miss")
    cases_rows = [
        {
            "index": row.case,
            "missing": int(row.n_miss),
            "pct": float(row.pct_miss),
        }
        for row in cases.itertuples(index=False)
    ]

    mcar_result = None
    mcar_info = None
    numeric_analysis = df_analysis.select_dtypes(include=[np.number])
    # Little's MCAR test cannot estimate moments for columns containing no
    # observed values.  Such columns remain visible in every descriptive
    # section of the report, but are excluded from this inferential test.
    numeric_analysis = numeric_analysis.loc[
        :, numeric_analysis.notna().any(axis=0)
    ]
    if not numeric_analysis.empty and numeric_analysis.isnull().any(axis=None):
        try:
            mcar_result = mcar_test(numeric_analysis)
            mcar_info = _mcar_interpretation(
                mcar_result["p_value"], overall_pct, lang=language
            )
        except (
            ValueError,
            TypeError,
            np.linalg.LinAlgError,
            ArithmeticError,
            RuntimeError,
        ) as exc:
            warnings.warn(f"MCAR test failed: {exc}", UserWarning, stacklevel=2)

    matrix_plot  = _safe_plot(matrix,   df_analysis)
    bar_plot     = _safe_plot(bar,      df_analysis)
    heatmap_plot = _safe_plot(heatmap,  df_analysis)
    vismiss_plot = _safe_plot(vis_miss, df_analysis)
    upset_plot   = _safe_plot(upset,    df_analysis)

    templates_dir = os.path.join(os.path.dirname(__file__), "templates")
    env = Environment(loader=FileSystemLoader(templates_dir), autoescape=True)
    template = env.get_template("report.html")

    html = template.render(
        title=title,
        language=language,
        lang=language,
        dir=text_dir,
        text_dir=text_dir,
        text_align=text_align,
        labels=labels,
        no_missing=no_missing,
        overview_rows=overview_rows,
        cases_rows=cases_rows,
        summary=summary,
        mcar_result=mcar_result,
        mcar_info=mcar_info,
        matrix_plot=matrix_plot,
        bar_plot=bar_plot,
        heatmap_plot=heatmap_plot,
        vismiss_plot=vismiss_plot,
        upset_plot=upset_plot,
    )

    output_path = os.path.abspath(output_path)
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(html)

    return output_path
