# Bundled RTL font asset

This directory ships the font used for deterministic Persian/Arabic (RTL)
rendering of missingly visualisations (GitHub issue #84).

## Licensing review

| Item | Value |
| --- | --- |
| Font | Vazirmatn Regular (`Vazirmatn-Regular.ttf`) |
| Version | 33.003 (name-table `Version 33.003`) |
| Copyright | Copyright 2015 The Vazirmatn Project Authors (https://github.com/rastikerdar/vazirmatn) |
| Author | Saber Rastikerdar (see `AUTHORS.txt`) |
| License | SIL Open Font License, Version 1.1 (see `OFL.txt`) |
| Source | Official GitHub release `vazirmatn-v33.003.zip`, file `fonts/ttf/Vazirmatn-Regular.ttf`, downloaded from https://github.com/rastikerdar/vazirmatn/releases/download/v33.003/vazirmatn-v33.003.zip |
| Download date | 2026-12-14 |
| Review outcome | OFL 1.1 permits bundling, embedding and redistribution with any software (the font itself may not be sold and reserved names must be kept for unmodified copies). Shipping the unmodified release TTF plus its unmodified `OFL.txt` and `AUTHORS.txt` satisfies the OFL redistribution conditions; the attribution is also recorded in the repository `NOTICE` file, which travels inside the wheel and sdist. |

### License compatibility notes

* missingly itself is BUSL-1.1; the OFL explicitly allows the font to be
  bundled with software of any license, so there is no conflict.
* The font is **not** modified in any way (no subsetting, no renaming), so
  the "Reserved Font Name" clause is not triggered.
* `OFL.txt` and `AUTHORS.txt` are byte-identical copies of the files in the
  official release archive.

## Glyph coverage verified at vendoring time

Checked with fontTools 4.60.1 against the release TTF:

* 1333 glyphs; family name `Vazirmatn`, style `Regular`.
* Full coverage (cmap) of the Persian/Arabic letters, Persian and Arabic
  digits, Latin letters, punctuation, directional marks (RLM/LRM/ZWNJ) and
  the Arabic Presentation Forms codepoints emitted by `arabic-reshaper`
  (e.g. U+FEB3, U+FEE6) used by the RTL rendering pipeline.

## Files

* `Vazirmatn-Regular.ttf` — the font (unmodified upstream release asset).
* `OFL.txt` — SIL Open Font License 1.1 text with the copyright notice.
* `AUTHORS.txt` — upstream copyright-holder list.