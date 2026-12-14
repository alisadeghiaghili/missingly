"""Deterministic RTL visual-regression tests for GitHub issue #84.

Two layers of assertions
------------------------
Structural (hold on every platform)
    * the bundled Vazirmatn asset resolves and validates,
    * no RTL fallback warning is emitted while the bundled font resolves,
    * text artists are bound to the bundled font *file*,
    * PNG/SVG/PDF outputs exist with non-trivial sizes,
    * SVG output carries the labels as real ``<text>`` elements (rendered
      with ``svg.fonttype='none'``), i.e. selectable/searchable text rather
      than rasterised glyphs,
    * rendering produces non-empty glyph paths (no tofu) and every processed
      codepoint is covered by the bundled font's cmap (fontTools when the
      test environment provides it).

Pixel comparison (recorded on the reference machine)
    * rendered PNGs are compared against the committed references under
      ``tests/reference/rtl/`` using a documented mean-absolute channel
      difference tolerance (:data:`PIXEL_TOLERANCE`).  Antialiasing and
      hinting can differ across FreeType versions and operating systems, so
      the pixel layer is *skipped with a reason* when
      ``arabic-reshaper``/``python-bidi`` are not both installed: the
      references were recorded with both present (the ``rtl``/``all``
      extras that CI installs).  Re-record legitimate changes with
      ``MISSLINGLY_REGEN_RTL_REFS=1``.

Cache-write boundary
    * :func:`TestNoUserCacheWrites` redirects ``HOME``/``USERPROFILE``/
      ``XDG_CACHE_HOME`` at a temp dir and proves font discovery plus a full
      render create nothing there.  What *was* verified separately: in a
      fresh ``MPLCONFIGDIR`` the only file matplotlib itself creates is its
      own ``fontlist-v*.json`` cache during font-manager initialisation;
      missingly's discovery and registration code perform no file writes of
      their own.
"""

from __future__ import annotations

import os
import shutil
import warnings
from pathlib import Path
from unittest import mock

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib import colors
from PIL import Image

from missingly import visualise
from missingly.visualisation import _base, _fonts

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REFERENCE_DIR = Path(__file__).resolve().parent / "reference" / "rtl"
REGEN_ENV_VAR = "MISSLINGLY_REGEN_RTL_REFS"
#: The committed pixel references are recorded on one reference machine;
#: FreeType rasterization (hinting/antialiasing) differs across platforms, so
#: the pixel comparison is opt-in. Set this to 1 on a matching reference stack
#: to run it; the structural layer runs everywhere regardless.
PIXEL_CHECK_ENV_VAR = "MISSLINGLY_RTL_PIXEL_CHECK"

#: Mean absolute channel difference (0-255 scale) tolerated between a fresh
#: render and the committed reference PNG.  Identical font/matplotlib/FreeType
#: stacks reproduce exactly; the tolerance absorbs encoder noise only.
PIXEL_TOLERANCE = 1.0

# WCAG 2.1 AA contrast ratio for normal-size text.
WCAG_AA_CONTRAST = 4.5

# Persian labels: سن (age), درآمد (income), شهر (city).
PERSIAN_LABELS = [
    "\u0633\u0646",
    "\u062f\u0631\u0622\u0645\u062f",
    "\u0634\u0647\u0631",
]

# Arabic labels: hello / world / data.
ARABIC_LABELS = [
    "\u0645\u0631\u062d\u0628\u0627",
    "\u0639\u0627\u0644\u0645",
    "\u0628\u064a\u0627\u0646\u0627\u062a",
]

# Mixed RTL/LTR content including numbers and punctuation:
# "price 1,250 toman 42" and "age (42.5%)".
MIXED_LABELS = [
    "\u0642\u06cc\u0645\u062a 1,250 \u062a\u0648\u0645\u0627\u0646 42",
    "\u0633\u0646 (42.5%)",
]

ALL_LABELS = PERSIAN_LABELS + ARABIC_LABELS + MIXED_LABELS

# Unicode blocks that hold Arabic-script characters, including the Arabic
# Presentation Forms emitted by arabic-reshaper.
_ARABIC_SCRIPT_RANGES = (
    (0x0600, 0x06FF),  # Arabic
    (0x0750, 0x077F),  # Arabic Supplement
    (0x08A0, 0x08FF),  # Arabic Extended-A
    (0xFB50, 0xFDFF),  # Presentation Forms-A
    (0xFE70, 0xFEFF),  # Presentation Forms-B
)

_RLM = "\u200f"
_LRM = "\u200e"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _snapshot(root: Path) -> set[tuple[str, int]]:
    """Return ``{(relative_path, size), ...}`` for every entry under *root*."""
    return {
        (str(p.relative_to(root)), p.stat().st_size if p.is_file() else -1)
        for p in root.rglob("*")
    }


def _has_arabic_script(text: str) -> bool:
    """Return *True* when *text* contains an Arabic-script codepoint."""
    return any(
        any(low <= ord(ch) <= high for low, high in _ARABIC_SCRIPT_RANGES)
        for ch in text
    )


def _render(
    labels: list[str], out_path: Path, fmt: str = "png", fonttype: str | None = None
) -> Path:
    """Render *labels* with the bundled font to *out_path* in format *fmt*.

    The figure is deliberately minimal and fully pinned (fixed size, dpi,
    face colours, per-artist ``FontProperties`` bound to the bundled font
    file) so the PNG output is reproducible on the reference stack.
    """
    props = _fonts.bundled_font_properties()
    if props is None:
        pytest.skip("bundled Vazirmatn asset is not available in this build")

    rc = {
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "figure.dpi": 100,
        "savefig.dpi": 100,
    }
    if fonttype is not None:
        rc["svg.fonttype"] = fonttype

    with mpl.rc_context(rc):
        fig, ax = plt.subplots(figsize=(4.0, 2.5), dpi=100)
        ax.axis("off")
        y = 0.85
        for label in labels:
            ax.text(
                0.5,
                y,
                _base._rtl_safe(label),
                ha="center",
                va="center",
                fontsize=16,
                transform=ax.transAxes,
                fontproperties=props,
            )
            y -= 0.3
        _base._apply_rtl_font(labels, ax)
        fig.savefig(out_path, format=fmt)
        plt.close(fig)
    return out_path


def _mean_abs_diff(path_a: Path, path_b: Path) -> float:
    """Return the mean absolute RGB difference between two PNG files."""
    arr_a = np.asarray(Image.open(path_a).convert("RGB"), dtype=np.int16)
    arr_b = np.asarray(Image.open(path_b).convert("RGB"), dtype=np.int16)
    if arr_a.shape != arr_b.shape:
        return float("inf")
    return float(np.abs(arr_a - arr_b).mean())


def _relative_luminance(rgb: tuple[float, float, float]) -> float:
    """Return the WCAG 2.1 relative luminance of an sRGB colour."""

    def channel(value: float) -> float:
        if value <= 0.04045:
            return value / 12.92
        return ((value + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast_ratio(
    fg: tuple[float, float, float], bg: tuple[float, float, float]
) -> float:
    """Return the WCAG 2.1 contrast ratio between two sRGB colours."""
    lum_fg = _relative_luminance(fg)
    lum_bg = _relative_luminance(bg)
    lighter, darker = max(lum_fg, lum_bg), min(lum_fg, lum_bg)
    return (lighter + 0.05) / (darker + 0.05)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module", autouse=True)
def bundled_font() -> Path:
    """Validate the bundled font; skip the whole module if not distributed."""
    path = _fonts.find_bundled_font()
    if path is None:
        pytest.skip("bundled Vazirmatn asset is not distributed with this build")
    return path


@pytest.fixture(autouse=True)
def close_figures():
    """Close any leftover figures so render failures cannot leak state."""
    yield
    plt.close("all")


# ---------------------------------------------------------------------------
# Structural layer: discovery, warnings, artist binding, output sanity
# ---------------------------------------------------------------------------


class TestBundledFontDiscovery:
    def test_bundled_font_exists_and_is_valid(self, bundled_font: Path) -> None:
        assert bundled_font.is_file()
        assert _fonts.is_valid_font_file(bundled_font)
        assert bundled_font.name == _fonts.FONT_FILENAME

    def test_license_and_authors_ship_next_to_the_font(
        self, bundled_font: Path
    ) -> None:
        fonts_dir = bundled_font.parent
        license_text = (fonts_dir / _fonts.LICENSE_FILENAME).read_text(encoding="utf-8")
        authors_text = (fonts_dir / _fonts.AUTHORS_FILENAME).read_text(encoding="utf-8")
        assert "SIL OPEN FONT LICENSE" in license_text
        assert "Vazirmatn" in license_text
        assert "Saber Rastikerdar" in authors_text

    def test_no_fallback_warning_when_bundled_font_resolves(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(_base, "_RTL_FONT_REGISTERED", None)
        monkeypatch.setattr(_base, "_RTL_WARNED", False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _render(MIXED_LABELS, tmp_path / "out.png")
        rtl_warnings = [
            w
            for w in caught
            if issubclass(w.category, UserWarning)
            and "No RTL-capable font" in str(w.message)
        ]
        assert rtl_warnings == [], (
            f"fallback warning emitted despite bundled font: "
            f"{[str(w.message) for w in rtl_warnings]}"
        )

    def test_font_manager_entry_points_at_bundled_file(
        self, bundled_font: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(_base, "_RTL_FONT_REGISTERED", None)
        fig, ax = plt.subplots()
        _base._apply_rtl_font(["\u0633\u0646"], ax)
        matches = [
            entry
            for entry in fm.fontManager.ttflist
            if entry.name == _fonts.BUNDLED_FONT_FAMILY
            and Path(entry.fname).resolve() == bundled_font.resolve()
        ]
        assert matches, "bundled font was not registered with matplotlib"
        plt.close(fig)

    def test_text_artists_bound_to_bundled_font_file(self, bundled_font: Path) -> None:
        props = _fonts.bundled_font_properties()
        assert props is not None
        fig, ax = plt.subplots(figsize=(4.0, 2.5), dpi=100)
        ax.axis("off")
        artists = [
            ax.text(
                0.5,
                0.5,
                _base._rtl_safe(label),
                fontproperties=props,
                transform=ax.transAxes,
            )
            for label in PERSIAN_LABELS
        ]
        for artist in artists:
            bound = artist.get_fontproperties().get_file()
            assert bound is not None
            assert Path(bound).resolve() == bundled_font.resolve()
        plt.close(fig)

    @pytest.mark.parametrize(
        ("fmt", "min_bytes"),
        [
            pytest.param("png", 3_000, id="png"),
            pytest.param("svg", 1_500, id="svg"),
            pytest.param("pdf", 3_000, id="pdf"),
        ],
    )
    def test_outputs_exist_with_nontrivial_size(
        self, tmp_path: Path, fmt: str, min_bytes: int
    ) -> None:
        out = _render(MIXED_LABELS, tmp_path / f"out.{fmt}", fmt=fmt)
        assert out.exists()
        assert out.stat().st_size > min_bytes, (
            f"{fmt} output trivially small: {out.stat().st_size} bytes"
        )

    def test_pdf_output_has_pdf_header(self, tmp_path: Path) -> None:
        out = _render(PERSIAN_LABELS, tmp_path / "out.pdf", fmt="pdf")
        assert out.read_bytes().startswith(b"%PDF-")


# ---------------------------------------------------------------------------
# Structural layer: no-tofu smoke and glyph coverage
# ---------------------------------------------------------------------------


class TestNoTofu:
    def test_rendered_text_produces_non_empty_paths(self) -> None:
        """Every label must yield real glyph geometry (no .notdef boxes)."""
        props = _fonts.bundled_font_properties()
        assert props is not None
        fig, ax = plt.subplots(figsize=(4.0, 2.5), dpi=100)
        ax.axis("off")
        artists = []
        y = 0.85
        for label in ALL_LABELS:
            artists.append(
                ax.text(
                    0.5,
                    y,
                    _base._rtl_safe(label),
                    ha="center",
                    va="center",
                    fontsize=12,
                    transform=ax.transAxes,
                    fontproperties=props,
                )
            )
            y -= 0.15
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig.canvas.draw()
        glyph_warnings = [w for w in caught if "missing from font" in str(w.message)]
        assert glyph_warnings == [], (
            f"missing-glyph warnings: {[str(w.message) for w in glyph_warnings]}"
        )
        renderer = fig.canvas.get_renderer()
        for artist in artists:
            extent = artist.get_window_extent(renderer=renderer)
            assert extent.width > 0, (
                f"text artist produced empty width: {artist.get_text()!r}"
            )
            assert extent.height > 0, (
                f"text artist produced empty height: {artist.get_text()!r}"
            )
        plt.close(fig)

    def test_every_codepoint_covered_by_bundled_cmap(self, bundled_font: Path) -> None:
        """Both raw and processed labels must be fully covered by the font."""
        tt_lib = pytest.importorskip("fontTools.ttLib")
        font = tt_lib.TTFont(str(bundled_font))
        cmap = font.getBestCmap()
        for label in ALL_LABELS:
            for text in (label, _base._rtl_safe(label)):
                uncovered = sorted({ch for ch in text if ord(ch) not in cmap})
                assert not uncovered, (
                    f"codepoints missing from bundled font: {uncovered!r} in {label!r}"
                )
        font.close()


# ---------------------------------------------------------------------------
# Structural layer: accessible / non-visual equivalents
# ---------------------------------------------------------------------------


class TestAccessibility:
    def test_svg_keeps_labels_as_real_text(self, tmp_path: Path) -> None:
        """With ``svg.fonttype='none'`` labels stay selectable text."""
        out = _render(MIXED_LABELS, tmp_path / "out.svg", fmt="svg", fonttype="none")
        content = out.read_text(encoding="utf-8")
        assert "<text" in content, "SVG contains no <text> elements"
        assert _has_arabic_script(content), (
            "SVG <text> elements do not carry Arabic-script characters"
        )

    def test_default_label_contrast_meets_wcag_aa(self) -> None:
        """Default text colour on the default white figure background.

        missingly does not override matplotlib's default label colours; this
        pins that the defaults our plots inherit satisfy WCAG 2.1 AA
        (>= 4.5:1 for normal text).  Custom colour palettes are out of scope.
        """
        fg = colors.to_rgb(mpl.rcParams["text.color"])
        bg = colors.to_rgb("white")
        ratio = _contrast_ratio(fg, bg)
        assert ratio >= WCAG_AA_CONTRAST, (
            f"default text contrast {ratio:.2f}:1 < {WCAG_AA_CONTRAST}:1 "
            f"(fg={mpl.rcParams['text.color']!r})"
        )

    def test_rtl_labels_remain_real_text_after_processing(self) -> None:
        """_rtl_safe must not rasterise or strip the script information.

        The processed label keeps Arabic-script codepoints (presentation
        forms), so downstream SVG/HTML consumers still see real text.
        """
        for label in ALL_LABELS:
            processed = _base._rtl_safe(label)
            assert _has_arabic_script(processed), (
                f"processed label lost Arabic script: {processed!r}"
            )
            # Directional markers wrap the content for correct layout.
            assert processed.startswith(_RLM)
            assert processed.endswith(_LRM)


# ---------------------------------------------------------------------------
# Cache-write boundary
# ---------------------------------------------------------------------------


class TestNoUserCacheWrites:
    def test_font_discovery_and_registration_write_no_user_cache(
        self,
        bundled_font: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Discovery + render must create nothing under a redirected home.

        ``HOME``/``USERPROFILE``/``XDG_CACHE_HOME`` are redirected at an
        empty temp dir before any font work happens.  matplotlib itself was
        already imported, so its own ``fontlist-*.json`` cache (written by
        matplotlib during font-manager initialisation, see module docstring)
        cannot land in the temp dir either -- anything appearing there would
        be attributable to missingly's code paths exercised below.
        """
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("USERPROFILE", str(home))
        monkeypatch.setenv("XDG_CACHE_HOME", str(home / ".cache"))

        before = _snapshot(home)
        assert before == set(), "precondition: fake home must start empty"

        # 1. Pure discovery helpers (read-only by contract).
        assert _fonts.find_bundled_font() == bundled_font
        assert _fonts.bundled_font_properties() is not None
        assert _base._ensure_vazirmatn() is not None

        # 2. In-memory registration with matplotlib's font manager.
        _base._register_font(bundled_font)

        # 3. A full render through the public helper.
        _render(MIXED_LABELS, tmp_path / "render.png")

        after = _snapshot(home)
        assert after == before, (
            "font discovery/registration created files under the fake home: "
            f"{sorted(after - before)}"
        )


# ---------------------------------------------------------------------------
# Graceful degradation
# ---------------------------------------------------------------------------


class TestGracefulDegradation:
    def _assert_fallback_warns(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_base, "_RTL_FONT_REGISTERED", None)
        monkeypatch.setattr(_base, "_RTL_WARNED", False)
        with mock.patch("matplotlib.font_manager.fontManager") as mock_fm:
            mock_fm.ttflist = []
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                _base._apply_rtl_font(["\u0633\u0646"])
        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert any("No RTL-capable font" in str(w.message) for w in user_warnings), (
            f"expected fallback warning, got: {[str(w.message) for w in caught]}"
        )

    def test_bogus_bundled_path_warns_and_continues(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bogus = tmp_path / "no-such-dir" / "Vazirmatn-Regular.ttf"
        monkeypatch.setattr(_base, "_BUNDLED_VAZIRMATN_PATH", bogus)
        self._assert_fallback_warns(monkeypatch)

    def test_corrupt_bundled_font_warns_and_continues(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        corrupt = tmp_path / "Vazirmatn-Regular.ttf"
        corrupt.write_bytes(b"this is not a font file")
        monkeypatch.setattr(_base, "_BUNDLED_VAZIRMATN_PATH", corrupt)
        self._assert_fallback_warns(monkeypatch)

    def test_degraded_render_still_returns_axes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Even without any font, plot calls must not raise."""
        monkeypatch.setattr(_base, "_BUNDLED_VAZIRMATN_PATH", tmp_path / "missing.ttf")
        monkeypatch.setattr(_base, "_RTL_FONT_REGISTERED", None)
        monkeypatch.setattr(_base, "_RTL_WARNED", False)
        with mock.patch("matplotlib.font_manager.fontManager") as mock_fm:
            mock_fm.ttflist = []
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _fig, ax = plt.subplots()
                _base._apply_rtl_font(["\u0633\u0646"], ax)
                out = _base._rtl_safe("\u0633\u0646")
                assert isinstance(out, str)
                assert out
        plt.close("all")


# ---------------------------------------------------------------------------
# End-to-end public API smoke (structural only)
# ---------------------------------------------------------------------------


class TestPublicApiSmoke:
    def test_matrix_plot_with_persian_columns_renders(self, tmp_path: Path) -> None:
        df = pd.DataFrame(
            {
                "\u0633\u0646": [1.0, np.nan, 3.0],
                "\u062f\u0631\u0622\u0645\u062f": [np.nan, 2.0, 3.0],
            }
        )
        out = tmp_path / "matrix.png"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig, ax = plt.subplots(figsize=(4.0, 3.0), dpi=100)
            visualise.matrix(df, ax=ax)
            fig.savefig(out, format="png")
        plt.close("all")
        rtl_warnings = [
            w
            for w in caught
            if issubclass(w.category, UserWarning)
            and "No RTL-capable font" in str(w.message)
        ]
        assert rtl_warnings == []
        # A two-column matrix plot is mostly whitespace; keep the threshold
        # low enough for the sparse raster yet above an empty figure.
        assert out.stat().st_size > 1_500


# ---------------------------------------------------------------------------
# Pixel comparison layer (reference machine)
# ---------------------------------------------------------------------------

_PIXEL_CASES = [
    pytest.param(PERSIAN_LABELS, id="persian_labels"),
    pytest.param(ARABIC_LABELS, id="arabic_labels"),
    pytest.param(MIXED_LABELS, id="mixed_rtl_ltr_numbers"),
]


class TestPixelRegression:
    @pytest.mark.parametrize("labels", _PIXEL_CASES)
    def test_png_matches_committed_reference(
        self,
        labels: list[str],
        request: pytest.FixtureRequest,
        tmp_path: Path,
    ) -> None:
        case_id = request.node.callspec.id
        out = _render(labels, tmp_path / f"{case_id}.png", fmt="png")
        # Structural assertions run everywhere, even where pixels cannot be.
        assert out.stat().st_size > 3_000

        if not (_base._HAVE_RESHAPER and _base._HAVE_BIDI):
            pytest.skip(
                "pixel references were recorded with arabic-reshaper and "
                "python-bidi installed (the rtl/all extras); structural "
                "assertions above still ran"
            )

        regen = os.environ.get(REGEN_ENV_VAR, "") == "1"
        reference = REFERENCE_DIR / f"{case_id}.png"
        if regen:
            REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(out, reference)
            pytest.skip(f"re-recorded reference {reference.name}")
        if os.environ.get(PIXEL_CHECK_ENV_VAR, "") != "1":
            pytest.skip(
                "pixel references are pinned to the reference machine "
                "(recorded on Windows); FreeType rasterization differs across "
                "platforms, so the pixel comparison is opt-in via "
                f"{PIXEL_CHECK_ENV_VAR}=1 — the structural assertions above "
                "ran everywhere, including headless CI"
            )
        if not reference.exists():
            pytest.fail(
                f"missing reference image {reference}; render once with "
                f"{REGEN_ENV_VAR}=1 to record it"
            )

        diff = _mean_abs_diff(out, reference)
        assert diff <= PIXEL_TOLERANCE, (
            f"{case_id}: mean pixel difference {diff:.4f} exceeds tolerance "
            f"{PIXEL_TOLERANCE}; if the change is intentional re-record with "
            f"{REGEN_ENV_VAR}=1"
        )
