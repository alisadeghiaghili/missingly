"""Generate the deterministic synthetic CSV for the FCS cross-tool fixture.

The output (``fcs_cross_tool.csv``) is committed to version control; this
script exists so the fixture can be regenerated and audited.  It is seeded
and version-stable on the pinned stack; regenerating on a different
numpy/pandas stack may change trailing digits, which would change the CSV
SHA-256 recorded in ``cross_tool_contract.json``.

Columns
-------
x1, x2 : complete numeric predictors.
y      : numeric target, ~20 % missing (``y = 1.2 x1 - 0.8 x2 + N(0, 1)``).
b      : binary target (yes/no), ~20 % missing.
m      : unordered 3-level target (red/green/blue), ~20 % missing.
o      : ordered 3-level target (low/mid/high), ~20 % missing.

Usage::

    python generate_fcs_fixture_csv.py [output.csv]
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd

SEED = 71
N_ROWS = 200
DEFAULT_OUTPUT = Path(__file__).with_name("fcs_cross_tool.csv")


def build_fixture() -> pd.DataFrame:
    """Return the deterministic synthetic frame with missing cells."""
    rng = np.random.default_rng(SEED)
    n = N_ROWS
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 1.2 * x1 - 0.8 * x2 + rng.normal(scale=1.0, size=n)

    b_latent = x1 + 0.5 * x2 + rng.normal(scale=0.5, size=n)
    b = np.where(b_latent > 0, "yes", "no").astype(object)

    m_latent = x1 + x2 + rng.normal(scale=1.0, size=n)
    m_edges = np.quantile(m_latent, [1 / 3, 2 / 3])
    m = np.select(
        [m_latent <= m_edges[0], m_latent <= m_edges[1]],
        ["red", "green"],
        default="blue",
    ).astype(object)

    o_latent = -x1 + rng.normal(scale=1.0, size=n)
    o_edges = np.quantile(o_latent, [1 / 3, 2 / 3])
    o = np.select(
        [o_latent <= o_edges[0], o_latent <= o_edges[1]],
        ["low", "mid"],
        default="high",
    ).astype(object)

    frame = pd.DataFrame({"x1": x1, "x2": x2, "y": y, "b": b, "m": m, "o": o})
    for column in ("y", "b", "m", "o"):
        frame.loc[rng.random(n) < 0.20, column] = np.nan
    return frame


def main(output: Path = DEFAULT_OUTPUT) -> None:
    """Write the fixture CSV and print its SHA-256 digest.

    Parameters
    ----------
    output : pathlib.Path
        Destination path; defaults to the committed fixture location.

    Returns
    -------
    None
        The CSV is written; nothing is returned.
    """
    frame = build_fixture()
    frame.to_csv(output, index=False)
    digest = sha256(output.read_bytes()).hexdigest()
    print(f"wrote {output} ({len(frame)} rows), sha256={digest}")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUTPUT
    main(target)
