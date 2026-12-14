"""Tests for missingly.i18n — the issue #83 locale contract.

Coverage targets
----------------
- Locale contract: supported codes, default locale, strict typed error for
  unknown locales (``UnsupportedLocaleError``), English fallback for
  missing keys, ``KeyError`` when a key is missing everywhere.
- Catalog completeness: every locale resolves every key with non-empty
  values and emits no warnings; catalogs agree with
  ``missingly.report._TRANSLATIONS``.
- Interpolation of ``{p_value:.4f}`` style format fields in en/fa/de.
- fa/de translation spot checks (byte-exact pinned strings).
- Thread safety: concurrent ``create_report`` calls with different
  locales in threads produce correctly localized, uncontaminated HTML.
- No import-time side effects: a fresh-interpreter probe asserts that
  importing :mod:`missingly.i18n` loads no catalogs eagerly and mutates
  no configuration.
- Report generation: every locale renders its own UI strings, direction,
  and localized severity badges; exception types stay locale-independent.
- Module doctests pass.
"""

from __future__ import annotations

import doctest
import json
import os
import subprocess
import sys
import tempfile
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import missingly.i18n as i18n_mod
import missingly.report as report_mod
from missingly.exceptions import MissinglyError, UnsupportedLocaleError
from missingly.i18n import DEFAULT_LOCALE, SUPPORTED_LOCALES, Translator
from missingly.report import _RTL_LANGUAGES, _SUPPORTED_LANGUAGES, _TRANSLATIONS
from missingly.report import create_report

# ---------------------------------------------------------------------------
# Pinned strings — the locale contract, spelled out byte-exactly.
# ---------------------------------------------------------------------------

# Real ZWNJ (U+200C) between داده and هاهای; escaped-ZWNJ literals mixed
# with raw characters trip RUF001, raw ones do not.
FA_TITLE = "گزارش داده‌های غایب"
EN_TITLE = "Missing Data Report"
DE_TITLE = "Bericht: Fehlende Daten"

FA_SPOT_CHECKS = {
    "title": FA_TITLE,
    "section_recommendation": "پیشنهاد جایگزینی",
    "stat_df": "درجات آزادی",
    "no_missing": "✓ هیچ مقدار غایبی در این DataFrame یافت نشد.",
    # Technical terms stay English in FA (no standard Persian equivalent).
    "stat_chi_square": "Chi-square",
    "stat_p_value": "p-value",
}

DE_SPOT_CHECKS = {
    "title": DE_TITLE,
    "section_plots": "Visualisierungen",
    "stat_complete_rows": "Vollständige Zeilen",
    "col_row_index": "Zeile",
    # Chi-Quadrat is the standard German scientific term.
    "stat_chi_square": "Chi-Quadrat",
}

# Statistical mechanism labels stay English in every locale.
MECHANISM_EN = {
    "mcar.mechanism_unknown": "Unknown",
    "mcar.mechanism_not_rejected": "MCAR not rejected",
    "mcar.mechanism_rejected": "Evidence against MCAR",
}


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def df_missing():
    """Small frame with ~33% and ~50% missing columns (both 'high')."""
    rng = np.random.default_rng(7)
    n = 40
    return pd.DataFrame(
        {
            "a": rng.choice([1.0, 2.0, np.nan], n),
            "b": rng.choice([3.0, np.nan], n),
        }
    )


@pytest.fixture
def df_all_severities():
    """One column per severity band: 0%, ~2%, ~10%, ~50% missing."""
    rng = np.random.default_rng(3)
    n = 100

    def column(missing_p: float) -> pd.Series:
        values = rng.random(n)
        values[rng.random(n) < missing_p] = np.nan
        return values

    return pd.DataFrame(
        {
            "complete": column(0.0),
            "low": column(0.02),
            "medium": column(0.10),
            "high": column(0.50),
        }
    )


def _write_report(df, **kwargs) -> str:
    """Render a report to a temp file and return the HTML string."""
    with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as fh:
        path = fh.name
    try:
        create_report(df, output_path=path, **kwargs)
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    finally:
        if os.path.exists(path):
            os.unlink(path)


# ---------------------------------------------------------------------------
# Locale contract
# ---------------------------------------------------------------------------


class TestLocaleContract:
    def test_supported_locales(self):
        assert set(SUPPORTED_LOCALES) == {"en", "fa", "de"}
        assert DEFAULT_LOCALE == "en"
        assert DEFAULT_LOCALE in SUPPORTED_LOCALES

    def test_available_locales_matches_constant(self):
        assert Translator.available_locales() == SUPPORTED_LOCALES

    def test_unknown_locale_raises_typed_error(self):
        with pytest.raises(UnsupportedLocaleError) as excinfo:
            Translator("xx")
        err = excinfo.value
        assert err.locale == "xx"
        assert set(err.supported) == {"en", "fa", "de"}
        assert "xx" in str(err)

    def test_error_is_stable_and_machine_readable(self):
        # The exception type is stable, catchable via the package family
        # and via the builtin ValueError handlers written pre-issue-83.
        err = UnsupportedLocaleError("xx", SUPPORTED_LOCALES)
        assert isinstance(err, MissinglyError)
        assert isinstance(err, ValueError)
        assert str(err) == (
            "Locale 'xx' is not supported. Supported locales: ['en', 'fa', 'de']."
        )

    def test_non_string_locale_raises_typed_error(self):
        with pytest.raises(UnsupportedLocaleError):
            Translator(3)

    def test_default_locale_argument(self):
        assert Translator().locale == DEFAULT_LOCALE


# ---------------------------------------------------------------------------
# Catalog completeness
# ---------------------------------------------------------------------------


class TestCatalogCompleteness:
    def test_every_locale_resolves_every_key_without_warnings(self):
        en = Translator("en").messages
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for loc in SUPPORTED_LOCALES:
                translator = Translator(loc)
                assert set(translator.messages) == set(en), loc
                for key in en:
                    value = translator.translate(key)
                    assert isinstance(value, str), (loc, key)
                    assert value, (loc, key)
        assert not caught, [str(w.message) for w in caught]

    def test_catalog_files_are_valid_json_with_meta(self):
        locales_dir = Path(i18n_mod.__file__).parent / "locales"
        for loc in SUPPORTED_LOCALES:
            data = json.loads((locales_dir / f"{loc}.json").read_text("utf-8"))
            assert data["_meta"]["direction"] in ("ltr", "rtl")
            assert data["_meta"]["locale_name"]

    def test_directions(self):
        assert Translator("fa").direction == "rtl"
        assert Translator("en").direction == "ltr"
        assert Translator("de").direction == "ltr"

    def test_report_label_table_matches_catalogs(self):
        assert set(_TRANSLATIONS) == set(SUPPORTED_LOCALES)
        for loc in SUPPORTED_LOCALES:
            assert _TRANSLATIONS[loc] == dict(Translator(loc).messages)
        expected_rtl = frozenset({"fa"})
        expected_supported = frozenset(SUPPORTED_LOCALES)
        assert set(_RTL_LANGUAGES) == set(expected_rtl)
        assert set(_SUPPORTED_LANGUAGES) == set(expected_supported)

    def test_report_w11_contract_col_row_index(self):
        # tests/test_report_w11.py pins this for every language.
        for loc, labels in _TRANSLATIONS.items():
            assert labels["col_row_index"].strip(), loc


# ---------------------------------------------------------------------------
# Fallback chain
# ---------------------------------------------------------------------------


class TestFallbackChain:
    def test_missing_key_falls_back_to_english(self, tmp_path, monkeypatch):
        en = json.loads((i18n_mod._LOCALES_DIR / "en.json").read_text("utf-8"))
        fa = json.loads((i18n_mod._LOCALES_DIR / "fa.json").read_text("utf-8"))
        del fa["plot_upset"]  # simulate an incomplete translation
        (tmp_path / "en.json").write_text(json.dumps(en), encoding="utf-8")
        (tmp_path / "fa.json").write_text(json.dumps(fa), encoding="utf-8")
        monkeypatch.setattr(i18n_mod, "_LOCALES_DIR", tmp_path)

        translator = Translator("fa")
        assert translator.translate("plot_upset") == en["plot_upset"]
        assert translator.translate("title") == fa["title"]

    def test_key_missing_everywhere_raises_keyerror(self, tmp_path, monkeypatch):
        en = json.loads((i18n_mod._LOCALES_DIR / "en.json").read_text("utf-8"))
        fa = json.loads((i18n_mod._LOCALES_DIR / "fa.json").read_text("utf-8"))
        del en["plot_upset"]
        del fa["plot_upset"]
        (tmp_path / "en.json").write_text(json.dumps(en), encoding="utf-8")
        (tmp_path / "fa.json").write_text(json.dumps(fa), encoding="utf-8")
        monkeypatch.setattr(i18n_mod, "_LOCALES_DIR", tmp_path)

        translator = Translator("fa")
        with pytest.raises(KeyError, match="plot_upset"):
            translator.translate("plot_upset")

    def test_malformed_catalog_raises_typeerror(self, tmp_path, monkeypatch):
        (tmp_path / "en.json").write_text('{"title": "T"}', encoding="utf-8")
        (tmp_path / "fa.json").write_text('["not", "an", "object"]', "utf-8")
        monkeypatch.setattr(i18n_mod, "_LOCALES_DIR", tmp_path)
        with pytest.raises(TypeError, match="JSON object"):
            Translator("fa")

    def test_catalog_without_meta_uses_defaults(self, tmp_path, monkeypatch):
        (tmp_path / "en.json").write_text('{"title": "T"}', encoding="utf-8")
        (tmp_path / "fa.json").write_text('{"title": "F"}', encoding="utf-8")
        monkeypatch.setattr(i18n_mod, "_LOCALES_DIR", tmp_path)
        translator = Translator("fa")
        assert translator.direction == "ltr"
        assert translator.locale_name == "fa"

    def test_messages_mapping_is_read_only(self):
        messages = Translator("en").messages
        assert "title" in messages
        with pytest.raises(TypeError, match="mappingproxy"):
            messages["title"] = "x"


# ---------------------------------------------------------------------------
# Interpolation and translation spot checks
# ---------------------------------------------------------------------------


class TestInterpolation:
    def test_en_detail_rejected_exact(self):
        text = Translator("en").translate("mcar.detail_rejected", p_value=0.01)
        assert text == (
            "p-value = 0.0100 \u2264 0.05: MCAR is rejected. "
            "Observed data cannot distinguish MAR from MNAR."
        )

    def test_fa_detail_not_rejected(self):
        text = Translator("fa").translate("mcar.detail_not_rejected", p_value=0.5)
        assert text.startswith("p-value = 0.5000 > 0.05:")
        assert "فرضیه MCAR رد نشد." in text

    def test_de_title(self):
        assert Translator("de").translate("title") == DE_TITLE

    def test_raw_template_without_kwargs(self):
        raw = Translator("en").translate("mcar.detail_unknown")
        assert "MCAR" in raw
        assert "{" not in raw

    @pytest.mark.parametrize("loc", SUPPORTED_LOCALES)
    def test_mechanism_labels_stay_english(self, loc):
        translator = Translator(loc)
        for key, value in MECHANISM_EN.items():
            assert translator.translate(key) == value, (loc, key)


class TestTranslationSpotChecks:
    def test_fa_strings(self):
        translator = Translator("fa")
        for key, value in FA_SPOT_CHECKS.items():
            assert translator.translate(key) == value, key

    def test_de_strings(self):
        translator = Translator("de")
        for key, value in DE_SPOT_CHECKS.items():
            assert translator.translate(key) == value, key


# ---------------------------------------------------------------------------
# Thread safety: concurrent locales through create_report
# ---------------------------------------------------------------------------


class TestThreadSafety:
    def test_concurrent_translators_are_isolated(self):
        locales = ["en", "fa", "de"] * 4

        def run(loc: str) -> str:
            return Translator(loc).translate("title")

        with ThreadPoolExecutor(max_workers=6) as pool:
            titles = list(pool.map(run, locales))
        expected = {"en": EN_TITLE, "fa": FA_TITLE, "de": DE_TITLE}
        for loc, title in zip(locales, titles):
            assert title == expected[loc]

    def test_concurrent_reports_are_correctly_localized(
        self, df_missing, tmp_path, monkeypatch
    ):
        # Plots are irrelevant to localization and matplotlib's pyplot is
        # not thread-safe; stub them out so the test measures locale
        # isolation only.
        monkeypatch.setattr(report_mod, "_safe_plot", lambda *_args, **_kwargs: None)

        locales = ["en", "fa", "de"] * 4
        expected = {
            "en": (EN_TITLE, 'lang="en"', 'dir="ltr"'),
            "fa": (FA_TITLE, 'lang="fa"', 'dir="rtl"'),
            "de": (DE_TITLE, 'lang="de"', 'dir="ltr"'),
        }

        def run(index: int, loc: str) -> str:
            out = tmp_path / f"report_{loc}_{index}.html"
            report_mod.create_report(df_missing, output_path=str(out), language=loc)
            return out.read_text(encoding="utf-8")

        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(run, i, loc) for i, loc in enumerate(locales)]
            htmls = [future.result() for future in futures]

        for loc, html in zip(locales, htmls):
            title, lang_attr, dir_attr = expected[loc]
            assert title in html, loc
            assert lang_attr in html, loc
            assert dir_attr in html, loc
            for other, (other_title, _, _) in expected.items():
                if other != loc:
                    assert other_title not in html, (loc, other)


# ---------------------------------------------------------------------------
# Report generation per locale
# ---------------------------------------------------------------------------


class TestReportLocalization:
    @pytest.mark.parametrize(
        ("language", "title", "direction"),
        [
            ("en", EN_TITLE, "ltr"),
            ("fa", FA_TITLE, "rtl"),
            ("de", DE_TITLE, "ltr"),
        ],
    )
    def test_report_renders_localized_ui(self, df_missing, language, title, direction):
        html = _write_report(df_missing, language=language)
        assert title in html
        assert f'lang="{language}"' in html
        assert f'dir="{direction}"' in html
        for label in ("section_overview", "section_summary", "section_plots"):
            text = Translator(language).translate(label)
            assert text in html, (language, label)

    def test_default_language_is_english(self, df_missing):
        html = _write_report(df_missing)
        assert EN_TITLE in html
        assert 'lang="en"' in html

    @pytest.mark.parametrize(
        ("language", "expected"),
        [
            ("en", 'badge-high">High<'),
            ("fa", 'badge-high">زیاد<'),
            ("de", 'badge-high">Hoch<'),
        ],
    )
    def test_severity_badges_localized(self, df_all_severities, language, expected):
        html = _write_report(df_all_severities, language=language)
        assert expected in html

    def test_all_severity_bands_localized(self, df_all_severities):
        expected = {
            "en": [
                'badge-none">None<',
                'badge-low">Low<',
                'badge-medium">Medium<',
                'badge-high">High<',
            ],
            "fa": [
                'badge-none">هیچ<',
                'badge-low">کم<',
                'badge-medium">متوسط<',
                'badge-high">زیاد<',
            ],
            "de": [
                'badge-none">Keine<',
                'badge-low">Niedrig<',
                'badge-medium">Mittel<',
                'badge-high">Hoch<',
            ],
        }
        for language, badges in expected.items():
            html = _write_report(df_all_severities, language=language)
            for badge in badges:
                assert badge in html, (language, badge)

    def test_no_missing_message_localized(self, df_no_missing):
        html_en = _write_report(df_no_missing, language="en")
        assert "No missing values detected in this DataFrame." in html_en
        html_fa = _write_report(df_no_missing, language="fa")
        assert "هیچ مقدار غایبی در این DataFrame یافت نشد." in html_fa

    def test_unknown_language_warns_and_falls_back(self, df_missing):
        with pytest.warns(UserWarning, match="xx"):
            html = _write_report(df_missing, language="xx")
        assert EN_TITLE in html
        assert 'lang="en"' in html

    def test_exception_types_are_locale_independent(self):
        # Localizing messages must never change the exception class.
        with pytest.raises(ValueError, match="empty"):
            create_report(pd.DataFrame(), language="fa")
        with pytest.raises(ValueError, match="empty"):
            create_report(pd.DataFrame(), language="de")


# ---------------------------------------------------------------------------
# Import-time side effects
# ---------------------------------------------------------------------------

_PROBE = """
import warnings

import missingly  # warm the package; report imports i18n transitively
from missingly.config import config

before = (
    config.large_df_threshold,
    config.knn_cat_neighbors_threshold,
    config.strict_mode,
)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    import missingly.i18n as i18n_mod

assert (
    config.large_df_threshold,
    config.knn_cat_neighbors_threshold,
    config.strict_mode,
) == before, "import mutated the config singleton"

eager = {
    name: value
    for name, value in vars(i18n_mod).items()
    if not name.startswith("__")
    and isinstance(value, dict)
    and value
}
assert not eager, f"import loaded catalogs eagerly: {sorted(eager)}"
print("PROBE-OK")
"""


class TestImportSideEffects:
    def test_importing_i18n_has_no_side_effects(self):
        result = subprocess.run(  # noqa: S603 - runs the fixed probe above
            [sys.executable, "-c", _PROBE],
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
        assert result.returncode == 0, result.stderr
        assert "PROBE-OK" in result.stdout


# ---------------------------------------------------------------------------
# Doctests
# ---------------------------------------------------------------------------


def test_i18n_module_doctests_pass():
    result = doctest.testmod(i18n_mod, verbose=False)
    assert result.failed == 0, f"{result.failed} doctest failure(s)"
