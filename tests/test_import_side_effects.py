"""Import-time side effects and the DQT dependency boundary.

Importing :mod:`missingly` (or :mod:`missingly.report`) must leave the
process-wide matplotlib backend exactly as the user configured it.  The check
runs in a fresh interpreter because the test process has already imported
matplotlib and may already have a backend selected.

Issue #81 additionally pins the one-way dependency boundary: no missingly
runtime path may import :mod:`data_quality_toolkit`, neither at import time
nor from any source file of the package.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

import missingly

_PROBE = """
import importlib
import matplotlib
before = matplotlib.get_backend()
importlib.import_module("missingly")
importlib.import_module("missingly.report")
after = matplotlib.get_backend()
print(before, after)
"""

# Imports every public module of the installed package in a fresh
# interpreter and rejects any DQT import or leftover removed shim (#81).
_DQT_BOUNDARY_PROBE = """
import importlib
import pkgutil
import sys

import missingly

for module in pkgutil.iter_modules(missingly.__path__):
    importlib.import_module(f"missingly.{module.name}")

dqt = [name for name in sys.modules if name.startswith("data_quality_toolkit")]
assert not dqt, f"data_quality_toolkit was imported: {dqt}"

removed = [
    name
    for name in (
        "clean_names", "remove_empty", "coalesce_columns",
        "memory_usage_mb", "optimize_dtypes", "chunk_apply",
        "hotelling_test",
    )
    if hasattr(missingly, name)
]
assert not removed, f"removed DQT shims still exported: {removed}"
print("CLEAN")
"""


def _run_script(script: str, *, backend: str, timeout: int) -> str:
    """Run *script* in a fresh interpreter and return its stdout."""
    env = dict(os.environ, MPLBACKEND=backend)
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=True,
        timeout=timeout,
    )
    return result.stdout


def _run_probe(backend: str) -> tuple[str, str]:
    before, after = _run_script(_PROBE, backend=backend, timeout=180).split()
    return before, after


@pytest.mark.parametrize("backend", ["svg", "pdf"])
def test_import_missingly_keeps_user_backend(backend: str) -> None:
    before, after = _run_probe(backend)
    assert before == backend
    assert after == before


def _dqt_import_lines(py_file: Path) -> list[int]:
    """Return line numbers of ``data_quality_toolkit`` imports in *py_file*.

    Parses the file with :mod:`ast`, so docstring or comment mentions of
    the migration target are allowed; only actual import statements and
    ``__import__`` calls are reported.
    """
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    offenders: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "__import__"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            modules = [node.args[0].value]
        else:
            continue
        if any(
            name == "data_quality_toolkit" or name.startswith("data_quality_toolkit.")
            for name in modules
        ):
            offenders.append(node.lineno)
    return offenders


def test_no_runtime_module_imports_data_quality_toolkit() -> None:
    """Issue #81: the package source must never import the sister package.

    The forwarding shims were removed; ``data_quality_toolkit`` owns any
    bridge by importing Missingly through a versioned adapter contract,
    never the other way round.
    """
    package_dir = Path(missingly.__file__).resolve().parent
    offenders = {
        str(py_file.relative_to(package_dir)): lines
        for py_file in sorted(package_dir.rglob("*.py"))
        if (lines := _dqt_import_lines(py_file))
    }
    assert not offenders, (
        "data_quality_toolkit imports found in missingly runtime code: "
        + "; ".join(f"{name} line {lines}" for name, lines in offenders.items())
    )


def test_importing_every_public_module_never_loads_dqt() -> None:
    """Issue #81: no missingly import path loads ``data_quality_toolkit``.

    Runs in a fresh interpreter because the test process may already hold
    cached module state.  DQT is not a missingly dependency and is not
    installed in the test environment, so any import attempt would fail
    loudly with :exc:`ModuleNotFoundError`.
    """
    assert "CLEAN" in _run_script(_DQT_BOUNDARY_PROBE, backend="Agg", timeout=300)
