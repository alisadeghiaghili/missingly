"""Deterministic, local-only discovery of the bundled RTL font asset.

GitHub issue #84 requires RTL rendering to be reproducible and distributable
without network access.  This module implements the font-discovery half of
that requirement with strict guarantees:

* **Local only** -- nothing here downloads a font or opens a network
  connection; the asset is read from the package tree.
* **No user-cache writes** -- discovery only reads.  It never touches
  matplotlib's font-list cache (which lives in the user's matplotlib config
  directory, ``MPLCONFIGDIR``).  Registering the font with matplotlib is
  done by :mod:`missingly.visualisation._base` through
  ``FontManager.addfont``, which mutates matplotlib's in-memory font list;
  the only file matplotlib itself maintains is its own ``fontlist-*.json``
  cache, written by matplotlib -- not by missingly.
* **Layout independent** -- the asset is located relative to this module's
  own file path, so discovery works identically from a source checkout and
  from an installed wheel.

The bundled asset is Vazirmatn Regular (SIL Open Font License 1.1); see
``missingly/fonts/README.md`` for the licensing review and the repository
``NOTICE`` file for the attribution text that ships with the distributions.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.font_manager as fm

# Filenames of the bundled asset inside ``missingly/fonts/``.
FONT_FILENAME = "Vazirmatn-Regular.ttf"
LICENSE_FILENAME = "OFL.txt"
AUTHORS_FILENAME = "AUTHORS.txt"

# Family name matplotlib reports for the bundled TTF (name-table ID 1).
BUNDLED_FONT_FAMILY = "Vazirmatn"

_TTF_MAGIC = b"\x00\x01\x00\x00"
_OTF_MAGIC = b"OTTO"


def bundled_fonts_dir() -> Path:
    """Return the package's ``fonts/`` directory.

    The path is derived from this module's own location, which both a source
    checkout and an installed wheel preserve.

    Returns
    -------
    pathlib.Path
        Absolute path to ``missingly/fonts``.

    Examples
    --------
    >>> bundled_fonts_dir().name
    'fonts'
    """
    return Path(__file__).resolve().parent.parent / "fonts"


def bundled_font_path() -> Path:
    """Return the candidate path of the bundled font file.

    The returned path may or may not exist on disk; use :func:`find_bundled_font`
    for a validated lookup.

    Returns
    -------
    pathlib.Path
        Path of ``missingly/fonts/Vazirmatn-Regular.ttf``.

    Examples
    --------
    >>> bundled_font_path().name
    'Vazirmatn-Regular.ttf'
    """
    return bundled_fonts_dir() / FONT_FILENAME


def bundled_license_path() -> Path:
    """Return the candidate path of the bundled font license file.

    Returns
    -------
    pathlib.Path
        Path of ``missingly/fonts/OFL.txt``.

    Examples
    --------
    >>> bundled_license_path().name
    'OFL.txt'
    """
    return bundled_fonts_dir() / LICENSE_FILENAME


def is_valid_font_file(path: Path) -> bool:
    """Return *True* when *path* is a readable TrueType/OpenType font file.

    Only the four-byte sfnt header is inspected; a missing, unreadable or
    non-font file yields ``False`` instead of raising.

    Parameters
    ----------
    path:
        Candidate font file.

    Returns
    -------
    bool
        ``True`` for a valid TrueType (``\\x00\\x01\\x00\\x00``) or
        OpenType (``OTTO``) header.

    Examples
    --------
    >>> is_valid_font_file(Path("definitely-not-a-font-file.ttf"))
    False
    """
    try:
        with path.open("rb") as stream:
            header = stream.read(4)
    except OSError:
        return False
    return header in (_TTF_MAGIC, _OTF_MAGIC)


def find_bundled_font() -> Path | None:
    """Return the bundled font path when a valid asset ships with the package.

    Deterministic, local-only lookup: no network access, no user-cache
    writes, and no dependence on the host's installed font set.

    Returns
    -------
    pathlib.Path or None
        The validated font path, or *None* when the asset is absent or
        unreadable (e.g. a stripped or corrupted installation).

    Examples
    --------
    >>> font = find_bundled_font()
    >>> font is None or font.name == FONT_FILENAME
    True
    """
    candidate = bundled_font_path()
    if is_valid_font_file(candidate):
        return candidate
    return None


def bundled_font_properties() -> fm.FontProperties | None:
    """Return font properties bound to the bundled font *file*.

    Attaching a :class:`~matplotlib.font_manager.FontProperties` built with
    ``fname=`` to a text artist renders with the exact bundled file without
    registering anything in matplotlib's font manager at all -- the strictest
    no-cache-write path.

    Returns
    -------
    matplotlib.font_manager.FontProperties or None
        Properties for the bundled font, or *None* when no valid asset is
        available.

    Examples
    --------
    >>> props = bundled_font_properties()
    >>> props is None or Path(props.get_file()).name == FONT_FILENAME
    True
    """
    font_path = find_bundled_font()
    if font_path is None:
        return None
    return fm.FontProperties(fname=str(font_path))
