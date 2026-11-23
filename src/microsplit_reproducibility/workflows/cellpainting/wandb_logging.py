"""W&B logging for the prediction step of the Cell Painting experiments."""

from __future__ import annotations

import argparse
import datetime
import os
from typing import Any

import pandas as pd

WANDB_ENTITY = "juglab"
WANDB_PROJECT = "JUMP-MicroSplit"


def add_wandb_args(parser: argparse.ArgumentParser) -> None:
    """Add ``--wandb_entity``, ``--wandb_project`` and ``--no_wandb`` to a parser.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser of a step script.
    """
    parser.add_argument("--wandb_entity", default=WANDB_ENTITY)
    parser.add_argument("--wandb_project", default=WANDB_PROJECT)
    parser.add_argument("--no_wandb", action="store_true", help="Disable W&B logging")


def init_wandb_run(
    args: argparse.Namespace,
    group: str,
    job_type: str,
    name: str,
    run_dir: str,
    config: dict[str, Any],
) -> Any | None:
    """Start a W&B run, or return None when ``args.no_wandb`` is set.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments holding ``wandb_entity``, ``wandb_project`` and ``no_wandb``.
    group : str
        W&B group, the experiment (e.g. ``"cpg0036"``).
    job_type : str
        W&B job type (e.g. ``"predict"``).
    name : str
        Run name; today's date (``YYYYMMDD``) is appended.
    run_dir : str
        Directory for the local ``wandb/`` files, created if needed.
    config : dict
        Run configuration.

    Returns
    -------
    wandb.sdk.wandb_run.Run or None
        The started run.
    """
    if args.no_wandb:
        return None
    import wandb

    os.makedirs(run_dir, exist_ok=True)
    return wandb.init(
        entity=args.wandb_entity,
        project=args.wandb_project,
        group=group,
        job_type=job_type,
        name=f"{name}_{datetime.date.today():%Y%m%d}",
        dir=run_dir,
        config=config,
    )


def log_prediction(
    run: Any, meta: pd.DataFrame | None, channel_names: list[str], hours: float
) -> None:
    """Log per-FOV PSNR / SSIM and per-channel means of a plate, then finish the run.

    Parameters
    ----------
    run : wandb.sdk.wandb_run.Run
        Run started by :func:`init_wandb_run`.
    meta : pandas.DataFrame or None
        The plate's ``metadata.csv`` rows, with ``psnr_{channel}`` and
        ``ssim_{channel}`` columns.
    channel_names : list of str
        Predicted channels.
    hours : float
        Run time of this job.
    """
    import wandb

    if meta is not None and len(meta):
        metric_cols = [f"{m}_{ch}" for ch in channel_names for m in ("psnr", "ssim")]
        cols = [
            c
            for c in ["well", "site", "compound", "control_type", *metric_cols, "seconds"]
            if c in meta.columns
        ]
        run.log({"per_fov_metrics": wandb.Table(dataframe=meta[cols])})
        for ch in channel_names:
            run.summary[f"mean_psnr_{ch}"] = float(meta[f"psnr_{ch}"].mean())
            run.summary[f"mean_ssim_{ch}"] = float(meta[f"ssim_{ch}"].mean())
        run.summary["fovs_predicted"] = len(meta)
    run.summary["hours_this_job"] = round(hours, 2)
    run.finish()
