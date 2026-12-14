"""Executable docstring-quality gate for the missingly public API (issue #60).

Why a focused validator instead of ``numpydoc.validate``:
``numpydoc`` ships in the docs extra, but the CI quality job installs only
the ``quality`` extra.  A stdlib-only validator keeps the gate runnable
there and checks exactly the rules ``CONVENTIONS.md`` prescribes, without
importing numpydoc's full style opinion set into the test dependencies.

Scope and rules
---------------
The gate walks ``missingly.__all__`` — the declared public surface — and
requires every symbol to have:

1. a docstring with a one-line summary followed by a blank line;
2. only recognised numpydoc sections, in numpydoc's canonical order
   (``Parameters``, ``Attributes``, ``Methods``, ``Returns``, ``Yields``,
   ``Other Parameters``, ``Raises``, ``Warns``, ``Warnings``, ``See Also``,
   ``Notes``, ``References``, ``Examples`` — the order used by
   ``numpydoc.validate.SECTIONS``);
3. a ``Parameters`` section for every function that takes real (non-variadic)
   parameters;
4. a ``Returns`` section for every function whose signature annotates a
   non-``None`` return type;
5. an ``Examples`` section for every user-facing symbol;
6. every parameter named inside ``Parameters`` to exist in the live
   signature — the doc-vs-code integrity rule of ``CONVENTIONS.md`` (a
   docstring must not reference parameters the code does not have).

``Raises``/``Notes``/``References`` presence cannot be inferred mechanically,
so those sections are order-checked when present but never required.

Class *methods* are out of scope for this pass: the gate pins the top-level
public surface declared by ``__all__``.  Extending it to public methods is
follow-up work tracked under #60.

Documented exemptions (kept minimal on purpose — add to this mapping only
with a reason, never to silence a real violation):
"""

from __future__ import annotations

import inspect
import re

import pytest

import missingly

# numpydoc's canonical section order (numpydoc.validate.SECTIONS).
CANONICAL_SECTIONS = (
    "Parameters",
    "Attributes",
    "Methods",
    "Returns",
    "Yields",
    "Other Parameters",
    "Raises",
    "Warns",
    "Warnings",
    "See Also",
    "Notes",
    "References",
    "Examples",
)
SECTION_ORDER = {name: index for index, name in enumerate(CANONICAL_SECTIONS)}

# Documented exemptions: symbols excluded from the gate, each with a reason.
EXEMPT: dict[str, str] = {
    "__version__": "string constant; not an object with a docstring contract",
    "config": (
        "an instance of MissinglyConfig; the class is checked under its own "
        "name in __all__"
    ),
}

PUBLIC_NAMES = [name for name in missingly.__all__ if name not in EXEMPT]

# A numpydoc Parameters entry is "name : type" (or "x, y : type", "*args :
# type").  The pre-colon portion must therefore be a list of identifiers,
# which prose lines never are — that is what keeps description text such as
# "Forwarded to :func:`vis_miss`" from being parsed as a parameter name.
_ENTRY_RE = re.compile(
    r"^(?P<names>\*{0,2}[A-Za-z_]\w*(?:\s*,\s*\*{0,2}[A-Za-z_]\w*)*)\s*:\s*"
)


def _is_section_header(lines: list[str], index: int) -> bool:
    """True when ``lines[index]`` starts a recognised numpydoc section."""
    line = lines[index]
    name = line.strip()
    if name not in SECTION_ORDER or line != name:
        return False
    if index + 1 >= len(lines):
        return False
    underline = lines[index + 1].strip()
    return bool(underline) and set(underline) == {"-"} and len(underline) == len(name)


def parse_sections(doc: str) -> list[tuple]:
    """Split a dedented docstring into ``(name, start, end)`` section spans.

    Parameters
    ----------
    doc : str
        Dedented docstring text.

    Returns
    -------
    list of tuple
        One ``(section name, start line, end line)`` tuple per recognised
        section, in document order. ``start`` is the header line and ``end``
        is the first line of the next section (or end of document).
    """
    lines = doc.split("\n")
    spans = []
    index = 0
    total = len(lines)
    while index < total:
        if _is_section_header(lines, index):
            end = index + 2
            while end < total and not _is_section_header(lines, end):
                end += 1
            spans.append((lines[index].strip(), index, end))
            index = end
        else:
            index += 1
    return spans


def _documented_parameter_names(lines: list[str], start: int, end: int) -> set:
    """Parameter names documented in a Parameters section span."""
    names = set()
    for line in lines[start + 2 : end]:
        match = _ENTRY_RE.match(line)
        if match is None:
            continue
        for raw in match.group("names").split(","):
            cleaned = raw.strip().lstrip("*").strip()
            if cleaned:
                names.add(cleaned)
    return names


def _summary_problem(doc: str) -> str | None:
    """Return a violation string when the summary is missing or malformed."""
    lines = doc.split("\n")
    first = None
    for index, line in enumerate(lines):
        if line.strip():
            first = (index, line)
            break
    if first is None:
        return "docstring has no summary line"
    index, line = first
    if not line.strip():
        return "docstring summary is empty"
    following = lines[index + 1] if index + 1 < len(lines) else ""
    if following.strip():
        return "summary line must be a single line followed by a blank line"
    return None


def _check_shape(name: str, doc: str) -> tuple[list[str], list[str]]:
    """Summary-line, section-order and duplicate-section checks.

    Parameters
    ----------
    name : str
        Symbol name used in violation messages.
    doc : str
        Dedented docstring text.

    Returns
    -------
    tuple of (list of str, list of str)
        Violations found, and the section names in document order.
    """
    problems: list[str] = []
    summary = _summary_problem(doc)
    if summary is not None:
        problems.append(f"{name}: {summary}")
    seen = [section for section, _, _ in parse_sections(doc)]
    order = [SECTION_ORDER[section] for section in seen]
    if order != sorted(order):
        problems.append(f"{name}: sections out of numpydoc order: {seen}")
    duplicates = sorted({section for section in seen if seen.count(section) > 1})
    if duplicates:
        problems.append(f"{name}: duplicate sections: {duplicates}")
    return problems, seen


def _check_callable(name: str, obj: object, doc: str) -> list[str]:
    """Parameters/Returns checks for a callable public symbol.

    Parameters
    ----------
    name : str
        Symbol name used in violation messages.
    obj : object
        The resolved public callable.
    doc : str
        Dedented docstring text.

    Returns
    -------
    list of str
        Violations found.
    """
    problems: list[str] = []
    try:
        signature = inspect.signature(obj)
    except (TypeError, ValueError):
        return problems
    seen = [section for section, _, _ in parse_sections(doc)]
    real = [
        parameter
        for parameter in signature.parameters.values()
        if parameter.name not in ("self", "cls")
        and parameter.kind
        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    if real and "Parameters" not in seen:
        problems.append(
            f"{name}: takes parameters {[p.name for p in real]} "
            "but has no Parameters section"
        )
    lines = doc.split("\n")
    for section, start, end in parse_sections(doc):
        if section != "Parameters":
            continue
        documented = _documented_parameter_names(lines, start, end)
        known = {parameter.name for parameter in signature.parameters.values()}
        stale = documented - known
        if stale:
            problems.append(
                f"{name}: Parameters section documents unknown "
                f"parameters: {sorted(stale)}"
            )
        break
    ret = signature.return_annotation
    returns_required = (
        ret is not inspect.Signature.empty and ret is not None and ret != "None"
    )
    if returns_required and "Returns" not in seen:
        problems.append(
            f"{name}: annotates return type {ret!r} but has no Returns section"
        )
    return problems


def validate_symbol(name: str) -> list[str]:
    """Validate the docstring of one ``missingly.__all__`` symbol.

    Parameters
    ----------
    name : str
        Public symbol name exported by :mod:`missingly`.

    Returns
    -------
    list of str
        Violations found; empty when the symbol passes the gate.
    """
    obj = getattr(missingly, name)
    doc = inspect.getdoc(obj)
    if not doc or not doc.strip():
        return [f"{name}: missing docstring"]

    problems, seen = _check_shape(name, doc)

    if inspect.isfunction(obj) or inspect.ismethod(obj) or inspect.isbuiltin(obj):
        problems.extend(_check_callable(name, obj, doc))
    elif not inspect.isclass(obj):
        # Class docstrings: summary/order/Examples apply; __init__ parameter
        # checks are not part of this pass (see module docstring).
        problems.append(f"{name}: unsupported public surface type {type(obj)!r}")

    if "Examples" not in seen:
        problems.append(f"{name}: missing Examples section")

    return problems


def test_exemption_map_is_accurate() -> None:
    """Every exempted name really exists and every reason is documented."""
    for name, reason in EXEMPT.items():
        assert name in missingly.__all__, f"{name} is no longer in __all__"
        assert reason.strip(), f"{name} needs a documented exemption reason"


def test_public_surface_is_not_empty() -> None:
    assert PUBLIC_NAMES, "the gate must cover a non-empty public surface"


@pytest.mark.parametrize("name", PUBLIC_NAMES)
def test_public_symbol_docstring(name: str) -> None:
    problems = validate_symbol(name)
    assert not problems, "\n".join(problems)


def test_validator_detects_out_of_order_sections() -> None:
    doc = "Summary line.\n\nReturns\n-------\nx\n\nParameters\n----------\nx : int\n"
    spans = parse_sections(doc)
    seen = [section for section, _, _ in spans]
    order = [SECTION_ORDER[section] for section in seen]
    assert order != sorted(order), "synthetic docstring must be out of order"


def test_validator_detects_stale_documented_parameters() -> None:
    """The Parameters parser extracts names, including combined entries."""

    def example(df, x=1):
        """Summary.

        Parameters
        ----------
        df : pd.DataFrame
            Input.
        nonexistent : int
            Not in the signature.

        Returns
        -------
        int
            Result.

        Examples
        --------
        >>> example("frame", 2)
        'frame:2'
        """
        return f"{df}:{x}"

    doc = inspect.getdoc(example)
    lines = doc.split("\n")
    spans = parse_sections(doc)
    assert [section for section, _, _ in spans] == [
        "Parameters",
        "Returns",
        "Examples",
    ]
    documented = _documented_parameter_names(lines, spans[0][1], spans[0][2])
    assert documented == {"df", "nonexistent"}
    signature = inspect.signature(example)
    known = {parameter.name for parameter in signature.parameters.values()}
    assert documented - known == {"nonexistent"}
