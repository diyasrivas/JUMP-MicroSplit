#!/usr/bin/env python3
"""
Step 4: MicroSplit prediction for cpg0039-garcia-fossa-livecellpainting, one plate per job.

Predicts the test FOVs of one plate of the split manifest: MMSE-50 plus, with
--num_posterior_samples N, N posterior samples (the first N of the 50 MMSE samples,
seeded per FOV). Each of these is written as its own dataset (``{variant}`` in
--output_dir: mmse, sample_0, ...), with its own metadata.csv, metrics_summary.csv
and LoadData files. Predictions are saved as float32, as in upstream MicroSplit
(--save_uint16 for the old format); metadata.csv holds CARE-PSNR per channel.
Each FOV is written as soon as it finishes, so rerunning a plate resumes where it
stopped.

Output (one tree per variant, {variant} = mmse, sample_0, ...):
  <output_dir with {variant}>/<cell_line>/<plate_id>/
      {variant}/{variant}_{well}_s{site:02d}_{channel}.tif
      metadata.csv, metrics_summary.csv
      load_data_with_illum.csv           CellProfiler LoadData, this variant's predictions
      load_data_with_illum_original.csv  CellProfiler LoadData, raw images

The LoadData files follow the authors' deposited load_data_with_illum.csv
(image names AOGFP and AOPI, Metadata Well/Site/Plate). Illumination functions
are the deposited ones by default; ``--illum_dir`` points at our own
(``{illum_dir}/{plate_id}/{plate_id}_Illum{AOGFP,AOPI}.npy``, task CP-39-0).
``--load_data_only`` rewrites the CSVs without predicting.

Usage:
    python 4_predict.py --manifest .../splits/cpg0039-garcia-fossa-livecellpainting/Huh7/split_manifest.csv \\
        --plate_id 220607_092050_Plate_1 \\
        --training_dir /project/cell_paint_mono/training_datasets/training_dataset_cpg0039_Huh7 \\
        --output_dir "/project/cell_paint_mono/predictions_posterior/{variant}/cpg0039-garcia-fossa-livecellpainting" \\
        --num_posterior_samples 5 --autocast
"""

import argparse
import os
from pathlib import Path
import sys
import time

import torch

from microsplit_reproducibility.workflows.cellpainting import (
    DEFAULT_POSTERIOR_SEED,
    find_checkpoint,
    load_manifest,
    load_model_and_stats,
    manifest_rows_for_plate,
    predict_manifest_fovs,
    predicted_manifest_rows,
    variant_output_dirs,
    write_load_data_from_manifest,
)
from microsplit_reproducibility.workflows.cellpainting.wandb_logging import (
    add_wandb_args,
    init_wandb_run,
    log_prediction,
)

CHANNELS = ["AO_Green", "AO_Red"]
# Manifest channel -> the authors' CellProfiler image name.
CP_NAMES = {"AO_Green": "AOGFP", "AO_Red": "AOPI"}
LOAD_DATA_METADATA = {"Well": "well", "Site": "site", "Plate": "plate_id"}


def illum_files(row, illum_dir=None) -> dict:
    """Illumination functions of the plate, {} if any is missing.

    Deposited: ``unicamp/images/{batch}/illum/{plate}/{plate}[_Huh7]_Illum{name}.npy``
    (AgNP files carry ``_Huh7``, DILI files do not). Own: ``{illum_dir}/{plate}/{plate}_Illum{name}.npy``.
    """
    plate = row["plate_id"]
    if illum_dir:
        plate_dir = Path(illum_dir) / plate
        files = {f"Illum{n}": str(plate_dir / f"{plate}_Illum{n}.npy") for n in CP_NAMES.values()}
    else:
        data_dir = row["path_AO_Green"].split("/images/")[0]
        plate_dir = Path(data_dir) / "images" / row["batch"] / "illum" / plate
        files = {}
        for n in CP_NAMES.values():
            hits = sorted(plate_dir.glob(f"{plate}*_Illum{n}.npy"))
            files[f"Illum{n}"] = str(hits[0]) if len(hits) == 1 else str(plate_dir / f"{plate}_Illum{n}.npy")
    missing = [f for f in files.values() if not os.path.isfile(f)]
    if missing:
        print(f"WARNING: {len(missing)} illumination functions missing (e.g. {missing[0]}); "
              "load_data CSVs written without Illum columns")
        return {}
    return files


def write_load_data(rows, output_dir: str, variant: str = "mmse", illum_dir=None) -> None:
    """LoadData CSVs over the FOVs already predicted: this variant's predictions and raw images."""
    predicted = predicted_manifest_rows(rows, output_dir)
    if not predicted:
        print("WARNING: no predicted FOVs yet; load_data CSVs not written")
        return
    illum = illum_files(predicted[0], illum_dir)
    for fname, pred_dir in (("load_data_with_illum.csv", output_dir),
                            ("load_data_with_illum_original.csv", None)):
        n = write_load_data_from_manifest(
            predicted, os.path.join(output_dir, fname), CP_NAMES, LOAD_DATA_METADATA,
            predicted_dir=pred_dir, illum_files=illum, variant=variant,
        )
        print(f"{fname}: {n} rows")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MicroSplit plate prediction for cpg0039-garcia-fossa-livecellpainting")
    p.add_argument("--manifest", required=True, help="split_manifest.csv from 0_split.py")
    p.add_argument("--plate_id", required=True, help="plate_id column value of the plate to predict")
    p.add_argument("--training_dir", default=None,
                   help="Training dataset dir (checkpoints/, noise_models/, training_stats.npz)")
    p.add_argument("--output_dir", required=True,
                   help="Root output dir; {cell_line}/{plate_id} is created below it. "
                        "Must contain {variant} when posterior samples are saved")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--mmse_count", type=int, default=50)
    p.add_argument("--num_posterior_samples", type=int, default=0,
                   help="Posterior samples saved as datasets sample_0 ... besides the MMSE")
    p.add_argument("--posterior_seed", type=int, default=DEFAULT_POSTERIOR_SEED,
                   help="Run seed; each FOV's posterior seeds are derived from it")
    p.add_argument("--batch_size", type=int, default=256, help="tiles per forward pass")
    p.add_argument("--autocast", action="store_true", help="bfloat16 autocast on CUDA")
    p.add_argument("--grid_size", type=int, default=32)
    p.add_argument("--max_fovs", type=int, default=0, help="Process only the first N FOVs (0 = all)")
    p.add_argument("--no_resume", action="store_true", help="Recompute FOVs that already exist")
    p.add_argument("--save_uint16", action="store_true",
                   help="Clip and save uint16 TIFFs instead of float32")
    p.add_argument("--load_data_only", action="store_true",
                   help="Skip prediction, only (re)write the load_data CSVs")
    p.add_argument("--illum_dir", default=None,
                   help="Own illumination functions, {illum_dir}/{plate_id}/{plate_id}_Illum{AOGFP,AOPI}.npy "
                        "(default: the deposited ones)")
    add_wandb_args(p)
    args = p.parse_args()
    if not args.load_data_only and not args.training_dir:
        p.error("--training_dir is required unless --load_data_only")
    return args


def main() -> None:
    args = parse_args()
    torch.set_float32_matmul_precision("high")

    rows = manifest_rows_for_plate(load_manifest(args.manifest), args.plate_id, plate_column="plate_id")
    if rows.empty:
        print(f"ERROR: no test rows for {args.plate_id} in {args.manifest}", file=sys.stderr)
        sys.exit(1)
    if args.max_fovs > 0:
        rows = rows.head(args.max_fovs)
    cell_line = rows.cell_line.iloc[0]
    output_dirs = variant_output_dirs(args.output_dir, (cell_line, args.plate_id),
                                      args.num_posterior_samples)
    output_dir = output_dirs["mmse"]
    if args.load_data_only:
        for variant, plate_dir in output_dirs.items():
            write_load_data(rows, plate_dir, variant, args.illum_dir)
        return

    checkpoint = args.checkpoint or find_checkpoint(args.training_dir)
    print(f"Plate:      {args.plate_id} ({cell_line})")
    print(f"Output:     {', '.join(output_dirs.values())}")
    print(f"Checkpoint: {checkpoint}")
    print(f"MMSE:       {args.mmse_count}  posterior samples: {args.num_posterior_samples}  "
          f"tiles/batch: {args.batch_size}  autocast: {args.autocast}  "
          f"dtype: {'uint16' if args.save_uint16 else 'float32'}")
    model, stats = load_model_and_stats(args.training_dir, checkpoint, channel_names=CHANNELS)
    run = init_wandb_run(
        args, "cpg0039", "predict", f"cpg0039_{cell_line}_{args.plate_id}_predict", output_dir,
        {"cell_line": cell_line, "plate_id": args.plate_id, "channels": CHANNELS,
         "checkpoint": checkpoint, "mmse_count": args.mmse_count,
         "num_posterior_samples": args.num_posterior_samples, "posterior_seed": args.posterior_seed,
         "dtype": "uint16" if args.save_uint16 else "float32", "batch_size": args.batch_size,
         "autocast": args.autocast, "grid_size": args.grid_size, "test_fovs": len(rows),
         "output_dirs": output_dirs},
    )

    t0 = time.time()
    metas = predict_manifest_fovs(
        rows, model, stats, CHANNELS, output_dirs,
        mmse_count=args.mmse_count, batch_size=args.batch_size, use_autocast=args.autocast,
        grid_size=args.grid_size, save_uint16=args.save_uint16, resume=not args.no_resume,
        posterior_seed=args.posterior_seed, fov_key_prefix=args.plate_id,
    )
    hours = (time.time() - t0) / 3600
    print(f"Done in {hours:.2f} h")
    if run is not None:
        log_prediction(run, metas, CHANNELS, hours)
    for variant, plate_dir in output_dirs.items():
        write_load_data(rows, plate_dir, variant, args.illum_dir)


if __name__ == "__main__":
    main()
