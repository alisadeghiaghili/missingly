.. _rtl-support:

==========================
RTL / Persian rendering
==========================

missingly can plot Persian, Arabic and other right-to-left (RTL) labels
deterministically and offline.  This page documents the bundled font, the
exact role of the ``rtl`` extra, font discovery order, fallback behaviour,
accessibility properties and the visual-regression workflow.

Bundled font and licence
========================

The package ships one unmodified font asset:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Item
     - Value
   * - Font
     - Vazirmatn Regular (``missingly/fonts/Vazirmatn-Regular.ttf``)
   * - Version
     - 33.003
   * - Copyright
     - Copyright 2015 The Vazirmatn Project Authors
       (https://github.com/rastikerdar/vazirmatn)
   * - Licence
     - SIL Open Font License, Version 1.1
   * - Source
     - Official GitHub release ``vazirmatn-v33.003.zip``
       (``fonts/ttf/Vazirmatn-Regular.ttf``), downloaded 2026-12-14

The unmodified ``OFL.txt`` and ``AUTHORS.txt`` from the official release
ship next to the font (``missingly/fonts/``), the attribution is recorded in
the repository ``NOTICE`` file, and the full licensing review lives in
``missingly/fonts/README.md``.  All three files are contract-tested to be
present in the wheel and sdist.

Vazirmatn was chosen because it is designed for Persian, fully covers
Arabic-script letters, digits, punctuation and the Arabic Presentation Forms
used by the shaping pipeline, and is released under the permissive OFL 1.1,
which explicitly allows bundling with software of any licence.

The ``rtl`` extra: shaping, not the font
========================================

Installing the bundled font requires **no extra**.  The optional
``rtl`` extra installs two pure-Python shaping libraries:

* ``arabic-reshaper`` -- converts Arabic/Persian letters into their
  context-appropriate Arabic Presentation Forms (initial / medial / final /
  isolated shapes);
* ``python-bidi`` -- applies the Unicode BiDi algorithm so mixed RTL/LTR
  content such as ``قیمت 1,250 تومان 42`` keeps its numbers in the correct
  visual order.

Behaviour without the extra (all states remain supported):

* both libraries present: full reshape + bidi reordering;
* only one present: the available half is applied to RTL runs;
* neither present: RTL runs are reversed as a last-resort order fix and the
  label is wrapped in RLM/LRM directional markers.

In every state Latin content passes through unchanged, and rendering never
raises and never accesses the network.

Font discovery order
====================

When a label contains RTL characters, :mod:`missingly.visualisation._base`
resolves a font in this fixed order:

1. **Bundled asset** -- ``missingly/fonts/Vazirmatn-Regular.ttf``, located
   relative to the package itself (``missingly/visualisation/_fonts.py``).
   This works identically from a source checkout and from an installed
   wheel, is validated by its sfnt header, and is registered with
   matplotlib's in-memory font manager.  Because the bundled asset wins,
   output does not depend on the host's installed font set.
2. **System candidates** -- if the bundled asset is absent or invalid, the
   first available font from a candidate list (Vazirmatn, Vazir, Iran Sans,
   Noto Naskh/Sans/Kufi Arabic, Scheherazade New, Amiri, Tahoma, Arial).
3. **Fallback** -- if no RTL-capable font exists, a ``UserWarning`` is
   emitted at most once per process and the label is still drawn (possibly
   with box glyphs).

Cache-write boundary
====================

Font discovery is deliberately local-only and write-free:

* discovery reads the package tree only; it never downloads and never
  writes to any user cache;
* registration uses ``matplotlib.font_manager.FontManager.addfont``, which
  mutates matplotlib's in-memory font list.  Alternatively, text artists
  can be bound directly to the font file via
  ``matplotlib.font_manager.FontProperties(fname=...)`` (see
  ``_fonts.bundled_font_properties``), which does not touch the font
  manager at all;
* verified behaviour: in a fresh matplotlib config directory the only file
  matplotlib itself creates is its own ``fontlist-*.json`` cache during
  font-manager initialisation.  missingly's discovery/registration code
  performs no file writes; the test suite asserts that a full RTL render
  creates nothing under a redirected ``HOME``/``USERPROFILE``/
  ``XDG_CACHE_HOME``.

Accessibility
=============

What is guaranteed (and tested):

* **Text stays text** -- in SVG output rendered with ``svg.fonttype='none'``
  (a documented matplotlib setting, not missingly's default), labels are
  emitted as real ``<text>`` elements carrying the Arabic-script characters,
  so they remain selectable and searchable; they are not rasterised glyphs.
  The HTML report likewise carries label text as HTML text.
* **No tofu** -- every codepoint of every processed label is covered by the
  bundled font's cmap, and rendering produces non-empty glyph geometry; the
  visual-regression tests assert both (missing-glyph warnings fail the run).
* **Contrast** -- missingly does not override matplotlib's default label
  colours; the test suite pins that the default text colour on the default
  white figure background meets WCAG 2.1 AA (contrast ratio >= 4.5:1).

Known limits (stated honestly):

* PDF output embeds glyphs; text extraction from missingly PDFs is **not**
  guaranteed.  For accessible vector output use SVG with
  ``svg.fonttype='none'``.
* Labels stored in figures/SVG are *presentation-form* (reshaped) strings
  when the shaping libraries are active, so search matches shaped glyphs
  rather than the original logical string.
* Plotly (interactive) output renders client-side and uses fonts available
  in the user's browser; the bundled font is not embedded there.

Visual-regression workflow
==========================

``tests/test_rtl_visual_regression.py`` renders Persian labels, Arabic
labels and mixed RTL/LTR numbers with the bundled font through the headless
Agg backend and asserts:

* structural properties that hold everywhere -- bundled font resolves, no
  fallback warning, artists bound to the bundled font file, PNG/SVG/PDF
  outputs exist with non-trivial size, SVG carries real text, no tofu;
* a pixel comparison of the PNG output against committed reference images
  in ``tests/reference/rtl/`` with a mean-absolute channel-difference
  tolerance of 1.0 (0-255 scale).

The pixel layer is only as portable as the rasteriser: antialiasing and
hinting can differ between FreeType versions and operating systems, so the
references were recorded on the project's reference environment (Windows,
Python 3.13, matplotlib 3.10.6, Vazirmatn 33.003, with ``arabic-reshaper``
and ``python-bidi`` installed).  On hosts where the shaping libraries are
missing the pixel comparison is skipped with a reason while all structural
assertions still run.

To re-record the references after an intentional change::

    MISSLINGLY_REGEN_RTL_REFS=1 python -m pytest tests/test_rtl_visual_regression.py

and commit the updated images in ``tests/reference/rtl/``.