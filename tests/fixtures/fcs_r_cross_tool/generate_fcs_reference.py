"""Emit the Missingly aggregate reference artifact for the FCS cross-tool fixture.

Runs :func:`missingly._fcs.impute_fcs` on ``fcs_cross_tool.csv`` with the
pinned settings below and writes a small aggregate JSON (never the completed
data): per-chain and pooled completed-cell means, pooled category
proportions, and a Rubin-pooled slope from ``mi.pool_scalar_estimates``.
``validate_fcs_cross_tool.py`` compares this artifact with the R ``mice``
reference under the tolerances in ``cross_tool_contract.json``.

Default settings mirror the planned R script (``generate_mice_reference.R``):
``m = 3`` chains, ``maxit = 10`` sweeps, seed ``71``.  They can be overridden
on the command line for fast determinism checks::

    python generate_fcs_reference.py [--m 3] [--maxit 10] [--seed 71]
                                     [--out subject.json] [--csv path]

Status: the Missingly side of the comparison is locally runnable; the R side
has NOT been executed yet (R is not installed on the development machine),
so no parity claim is made — see ``README.md``.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

import missingly
from missingly._fcs import impute_fcs
from missingly.mi import pool_scalar_estimates

FIXTURE_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = FIXTURE_DIR / "fcs_cross_tool.csv"
DEFAULT_OUT = FIXTURE_DIR / "fcs_reference_subject.json"

DEFAULT_M = 3
DEFAULT_MAXIT = 10
DEFAULT_SEED = 71

NUMERIC_TARGETS = ("y",)
PREDICTOR_FOR_SLOPE = "x1"
CATEGORICAL_TARGETS = {
    "b": ("yes", "no"),
    "m": ("red", "green", "blue"),
    "o": ("low", "mid", "high"),
}


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's bytes."""
    return sha256(path.read_bytes()).hexdigest()


def build_subject_artifact(csv_path: Path, m: int, maxit: int, seed: int) -> dict:
    """Run the FCS engine on *csv_path* and return the aggregate artifact.

    Parameters
    ----------
    csv_path : pathlib.Path
        Fixture CSV to impute.
    m : int
        Number of chains.
    maxit : int
        Maximum sweeps per chain.
    seed : int
        Base random seed.

    Returns
    -------
    dict
        JSON-serialisable aggregate metrics with identity fields.

    Examples
    --------
    >>> artifact = build_subject_artifact(DEFAULT_CSV, m=2, maxit=2, seed=1)
    >>> artifact["subject_tool"]
    'Missingly'
    >>> sorted(k for k in artifact["metrics"] if k.startswith("pooled_mean_"))
    ['pooled_mean_y']
    """
    frame = pd.read_csv(csv_path)
    chains = impute_fcs(
        frame,
        max_iter=maxit,
        random_state=seed,
        n_imputations=m,
    )
    if isinstance(chains, pd.DataFrame):
        chains = [chains]

    metrics: dict[str, Any] = {}
    for column in NUMERIC_TARGETS:
        # Mean of the *imputed* cells per chain, then pooled across chains.
        missing_mask = frame[column].isna()
        chain_means = [float(frame_[column][missing_mask].mean()) for frame_ in chains]
        metrics[f"pooled_mean_{column}"] = float(np.mean(chain_means))
        for index, value in enumerate(chain_means, start=1):
            metrics[f"chain_{index}_mean_{column}"] = value

    for column, levels in CATEGORICAL_TARGETS.items():
        missing_mask = frame[column].isna()
        chain_props = []
        for frame_ in chains:
            imputed = frame_[column][missing_mask]
            chain_props.append(
                {level: float((imputed == level).mean()) for level in levels}
            )
        for level in levels:
            per_chain = [props[level] for props in chain_props]
            metrics[f"pooled_prop_{column}_{level}"] = float(np.mean(per_chain))
            for index, value in enumerate(per_chain, start=1):
                metrics[f"chain_{index}_prop_{column}_{level}"] = value

    # Rubin-pooled slope of y on x1 across the completed chains.
    estimates: list[float] = []
    variances: list[float] = []
    for frame_ in chains:
        design = np.column_stack(
            [np.ones(len(frame_)), frame_[PREDICTOR_FOR_SLOPE].to_numpy()]
        )
        coefficients, _, _, _ = np.linalg.lstsq(
            design, frame_["y"].to_numpy(), rcond=None
        )
        residuals = frame_["y"].to_numpy() - design @ coefficients
        dof = max(len(frame_) - 2, 1)
        sigma2 = float(residuals @ residuals) / dof
        covariance = sigma2 * np.linalg.inv(design.T @ design)
        estimates.append(float(coefficients[1]))
        variances.append(float(covariance[1, 1]))
    pooled = pool_scalar_estimates(estimates, variances)
    metrics["rubin_qbar_slope_y_x1"] = float(pooled["q_bar"])
    metrics["rubin_df_slope_y_x1"] = float(pooled["df"])
    metrics["rubin_fmi_slope_y_x1"] = float(pooled["fmi"])

    return {
        "subject_tool": "Missingly",
        "subject_tool_version": missingly.__version__,
        "seed": seed,
        "m": m,
        "maxit": maxit,
        "dataset_sha256": _sha256_file(csv_path),
        "metrics": metrics,
    }


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code.

    Parameters
    ----------
    argv : list of str, optional
        Argument vector (defaults to ``sys.argv[1:]``).

    Returns
    -------
    int
        ``0`` after writing the artifact.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--m", type=int, default=DEFAULT_M)
    parser.add_argument("--maxit", type=int, default=DEFAULT_MAXIT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    arguments = parser.parse_args(argv)
    artifact = build_subject_artifact(
        arguments.csv, arguments.m, arguments.maxit, arguments.seed
    )
    arguments.out.write_text(
        json.dumps(artifact, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"wrote {arguments.out} ({len(artifact['metrics'])} metrics)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
