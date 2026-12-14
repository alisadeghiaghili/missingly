"""Generate the Missingly subject artifact for the MI inference cross-tool fixture.

Runs :func:`missingly.impute_mice` on the fixture CSV, fits an OLS slope on
each completed dataset, pools the slopes with Rubin's rules and the
Barnard-Rubin degrees of freedom, and writes a scalar-only JSON artifact.  The
artifact records aggregate metrics only and never serializes input rows.

The reference side of the comparison is produced separately in CI (R is not
available locally); see ``README.md`` in this directory.  No parity or
superiority claim is made by this script.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

from missingly._version import __version__
from missingly._mi_inference import mi_t_inference
from missingly.impute import impute_mice

_SEED = 20260811
_N_IMPUTATIONS = 5
_MAX_ITER = 5


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's bytes.

    Parameters
    ----------
    path : pathlib.Path
        File to hash.

    Returns
    -------
    str
        Lowercase hexadecimal SHA-256 digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ols_slope_and_variance(frame: pd.DataFrame) -> tuple[float, float]:
    """Fit y on x by ordinary least squares and return slope and its variance.

    Parameters
    ----------
    frame : pandas.DataFrame
        Completed frame with numeric ``x`` and ``y`` columns.

    Returns
    -------
    tuple of float
        The OLS slope and its sampling variance ``sigma^2 / SS_x``.
    """
    x = frame["x"].to_numpy(dtype=float)
    y = frame["y"].to_numpy(dtype=float)
    centered_x = x - x.mean()
    ss_x = float(np.sum(centered_x**2))
    slope = float(np.sum(centered_x * (y - y.mean())) / ss_x)
    residuals = y - (y.mean() + slope * centered_x)
    sigma2 = float(np.sum(residuals**2) / (len(y) - 2))
    return slope, sigma2 / ss_x


def main(input_path: Path, output_path: Path) -> None:
    """Write pooled MI inference metrics for the fixture to ``output_path``.

    Parameters
    ----------
    input_path : pathlib.Path
        Public synthetic CSV fixture.
    output_path : pathlib.Path
        Destination for scalar-only JSON evidence.

    Returns
    -------
    None
        Writes an auditable JSON artifact containing no source rows.

    Examples
    --------
    >>> from pathlib import Path
    >>> isinstance(Path("mi_inference_fixture.csv"), Path)
    True
    """
    frame = pd.read_csv(input_path)
    completed = impute_mice(
        frame,
        n_imputations=_N_IMPUTATIONS,
        max_iter=_MAX_ITER,
        random_state=_SEED,
    )
    if not isinstance(completed, list):
        msg = "expected impute_mice to return a list of completed DataFrames"
        raise TypeError(msg)
    slopes = []
    variances = []
    for dataset in completed:
        slope, variance = _ols_slope_and_variance(dataset)
        slopes.append(slope)
        variances.append(max(variance, 1e-10))
    u_bar = float(np.mean(variances))
    b = float(np.var(slopes, ddof=1))
    q_bar = float(np.mean(slopes))
    inference = mi_t_inference(q_bar, u_bar, b, _N_IMPUTATIONS)
    metrics: dict[str, Any] = {
        "q_bar_x": inference.q_bar,
        "se_x": inference.se,
        "df_x": inference.df,
        "p_value_x": inference.p_value,
    }
    artifact = {
        "subject_tool": "Missingly",
        "subject_tool_version": __version__,
        "method": (
            "missingly.impute_mice(n_imputations=5, max_iter=5) + OLS + "
            "Rubin pooling with Barnard-Rubin df"
        ),
        "seed": _SEED,
        "dataset_sha256": _sha256_file(input_path),
        "family": "linear",
        "metrics": metrics,
    }
    output_path.write_text(
        json.dumps(artifact, indent=2, sort_keys=True), encoding="utf-8"
    )


if __name__ == "__main__":
    if len(sys.argv) != 3:
        msg = (
            "Usage: generate_missingly_inference_reference.py "
            "<fixture.csv> <output.json>"
        )
        raise SystemExit(msg)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
