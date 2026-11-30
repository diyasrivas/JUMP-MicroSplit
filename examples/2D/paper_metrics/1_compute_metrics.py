#!/usr/bin/env python3
"""
Step 5: CARE-PSNR and MicroSSIM of one model's predictions, per FOV and channel.

Reads every plate's load_data_with_illum.csv / load_data_with_illum_original.csv
(written by 4_predict.py) to pair each prediction (MMSE or posterior sample) with its raw image, fits
MicroSSIM per channel on all FOVs (as the MicroSplit paper does), scores every FOV and writes

  {out_dir}/paper_metrics_per_fov.csv        one row per FOV and channel
  {out_dir}/paper_metrics_microssim_fit.csv  MicroSSIM parameters per channel

out_dir defaults to the model's prediction folder. Blank ground truths (constant
image) get NaN metrics and blank_target=True; ground truths with more than 1 % of
pixels at 65535 get saturated_target=True. 2_make_table.py aggregates the results.

Usage:
    python 1_compute_metrics.py --model cpg0036/HepG2 --workers 16
    python 1_compute_metrics.py --model_dir /project/.../predictions/cpg0029-chroma-pilot/chromalive
    python 1_compute_metrics.py --model cpg0039/Huh7 --max_fovs_per_plate 5 --out_dir /tmp/preview
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from models import MODELS, PREDICTIONS_ROOT

from microsplit_reproducibility.workflows.cellpainting import paper_metrics


def model_key(model) -> str:
    """Short key of a model, e.g. ``cpg0000/gene_subset_A549``."""
    return f"{model.experiment}/{model.label.replace(' ', '_')}"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CARE-PSNR and MicroSSIM per FOV for one model")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", choices=[model_key(m) for m in MODELS], help="Model key")
    src.add_argument("--model_dir", help="Model prediction folder (plates below it)")
    p.add_argument("--predictions_root", default=PREDICTIONS_ROOT)
    p.add_argument("--out_dir", default=None, help="Default: the model's prediction folder")
    p.add_argument("--n_fit", type=int, default=0, help="FOVs per channel for the MicroSSIM fit (0 = all, the paper way; >0 only for previews)")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--max_fovs_per_plate", type=int, default=0, help="Preview: first N FOVs per plate (0 = all)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.model:
        model = next(m for m in MODELS if model_key(m) == args.model)
        model_dir = Path(args.predictions_root) / model.folder
    else:
        model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir or model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    per_fov, fit = paper_metrics.evaluate_model(
        model_dir, n_fit=args.n_fit, workers=args.workers, max_fovs_per_plate=args.max_fovs_per_plate,
    )
    if per_fov.empty:
        print(f"ERROR: no FOVs under {model_dir}", file=sys.stderr)
        sys.exit(1)
    per_fov.drop(columns=["gt_path", "pred_path"]).to_csv(out_dir / "paper_metrics_per_fov.csv", index=False)
    fit.to_csv(out_dir / "paper_metrics_microssim_fit.csv", index=False)
    print(f"{len(per_fov)} FOV x channel rows -> {out_dir} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
