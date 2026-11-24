#!/usr/bin/env python3
"""
Step 4 — MicroSplit prediction for cpg0000-jump-pilot, one plate per job.

With --manifest, only the test FOVs of that plate (roles test_perturbation and
test_negcon in the split manifest) are predicted; without it, every FOV of the
plate is predicted (legacy behaviour).

For each FOV:
  1. Reads the 5 fluorescence channels from the raw plate images
  2. Combined input = average of the channels (as in training)
  3. Tiles (patch 64, stride 32, inner tiling) with 3 lateral-context scales
  4. Runs the model mmse_count times → MMSE image; with --num_posterior_samples N
     the first N of these samples (seeded per FOV) are saved as well
  5. Writes float32 TIFFs (--save_uint16 for the old format) for every variant
     (mmse, sample_0, ...) and APPENDS one row with CARE-PSNR per channel to
     that variant's metadata.csv immediately (a killed job leaves a usable
     partial result; rerunning resumes)

At the end writes, for every variant, metrics_summary.csv and two CellProfiler
LoadData files in the JUMP load_data_with_illum layout: one pointing the
fluorescence channels at that variant's predictions (load_data_with_illum.csv)
and one at the raw originals (load_data_with_illum_original.csv); brightfield
channels and illumination functions point at the raw plate data in both.

Output (one tree per variant; --output_dir must contain {variant} when
posterior samples are saved):
  <output_dir with {variant}>/<cell_line>/<plate_dir>/
      {variant}/{variant}_{well}_s{site:02d}_{channel}.tif
      metadata.csv, metrics_summary.csv
      load_data_with_illum.csv, load_data_with_illum_original.csv

Usage:
    python 4_predict.py --plate_dir /project/cell_paint_mono/2020_11_04_CPJUMP1/images/BR00117004__... \\
        --training_dir /project/cell_paint_mono/training_datasets/training_dataset_cpg0000_A549 \\
        --manifest /project/cell_paint_mono/splits/cpg0000-jump-pilot/A549/split_manifest.csv \\
        --output_dir "/project/cell_paint_mono/predictions_posterior/{variant}/cpg0000-jump-pilot/gene_subset" \\
        --num_posterior_samples 5 --autocast
"""

import argparse
import gc
import os
import sys
import time

import pandas as pd
import torch

from microsplit_reproducibility.workflows.cellpainting import (
    DEFAULT_POSTERIOR_SEED,
    MMSE_VARIANT,
    completed_fovs_all_variants,
    discover_fovs,
    finalize_plate_outputs,
    find_checkpoint,
    fov_posterior_seeds,
    load_manifest,
    load_model_and_stats,
    manifest_rows_for_plate,
    predict_fov,
    read_fov_channels,
    record_fov_predictions,
    variant_output_dirs,
    write_cellprofiler_load_data,
)
from microsplit_reproducibility.workflows.cellpainting.wandb_logging import (
    add_wandb_args,
    init_wandb_run,
    log_prediction,
)

CHANNELS = ["DNA", "RNA", "ER", "AGP", "Mito"]
CHANNEL_MAPPING = {"DNA": 5, "RNA": 3, "ER": 4, "AGP": 2, "Mito": 1}
# Brightfield channels are not unmixed; CellProfiler reads them from the raw plate.
# Mapping verified against the paper's load_data_with_illum.csv.
BRIGHTFIELD_MAPPING = {"HighZBF": 6, "LowZBF": 7, "Brightfield": 8}
MANIFEST_META_KEYS = ["role", "modality", "timepoint", "time_h", "broad_sample", "gene",
                      "control_type", "pert_type", "cell_line"]


def parse_args():
    p = argparse.ArgumentParser(description="MicroSplit plate prediction for cpg0000-jump-pilot")
    p.add_argument("--plate_dir", required=True, help="Plate directory containing Images/")
    p.add_argument("--training_dir", required=True,
                   help="Training dataset dir (checkpoints/, noise_models/, training_stats.npz)")
    p.add_argument("--output_dir", required=True,
                   help="Root output dir; {cell_line}/{plate_dir} is created below it. "
                        "Must contain {variant} when posterior samples are saved")
    p.add_argument("--manifest", default=None, help="split_manifest.csv from 0_split.py")
    p.add_argument("--design", default=None,
                   help="Test design (gene_subset or random_wells), used to name the W&B run")
    p.add_argument("--cell_line", default=None,
                   help="Output subdirectory (default: from manifest; else none)")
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
    p.add_argument("--metadata_file", default=None, help="experiment-metadata.tsv (plate-level fields)")
    p.add_argument("--batch", default=None, help="Batch name (default: from manifest)")
    p.add_argument("--data_dir", default="/project/cell_paint_mono",
                   help="Root containing {batch}/illum/{barcode}/ for the load_data CSVs")
    add_wandb_args(p)
    return p.parse_args()


def load_plate_metadata(metadata_file, batch, barcode):
    if not metadata_file or not os.path.isfile(metadata_file) or not batch:
        return {}
    df = pd.read_csv(metadata_file, sep="\t")
    m = df[(df["Batch"] == batch) & (df["Assay_Plate_Barcode"] == barcode)]
    if m.empty:
        return {}
    return {f"plate_{k}": v for k, v in m.iloc[0].to_dict().items()}


def main():
    args = parse_args()
    torch.set_float32_matmul_precision("high")

    plate_dir = args.plate_dir.rstrip("/")
    plate_images_dir = os.path.join(plate_dir, "Images")
    if not os.path.isdir(plate_images_dir):
        print(f"ERROR: Images/ not found in {plate_dir}", file=sys.stderr)
        sys.exit(1)
    plate_name = os.path.basename(plate_dir)
    barcode = plate_name.split("__")[0]

    # ---- FOV list ---------------------------------------------------------
    man_rows = None
    batch = args.batch
    cell_line = args.cell_line
    if args.manifest:
        man = load_manifest(args.manifest)
        man_rows = manifest_rows_for_plate(man, plate_name)
        if man_rows.empty:
            print(f"ERROR: no test rows for {plate_name} in {args.manifest}", file=sys.stderr)
            sys.exit(1)
        batch = batch or man_rows.batch.iloc[0]
        cell_line = cell_line or man_rows.cell_line.iloc[0]
        fovs = [((r.well, int(r.site)), r.image_prefix) for r in man_rows.itertuples()]
        row_info = {(r.well, int(r.site)): r._asdict() for r in man_rows.itertuples()}
    else:
        fovs = discover_fovs(plate_images_dir)
        row_info = {}
    if not batch:
        batch = os.path.basename(os.path.dirname(os.path.dirname(plate_dir)))

    sub_path = (cell_line, plate_name) if cell_line else (plate_name,)
    output_dirs = variant_output_dirs(args.output_dir, sub_path, args.num_posterior_samples)
    output_dir = output_dirs[MMSE_VARIANT]
    for d in output_dirs.values():
        os.makedirs(d, exist_ok=True)

    plate_meta = load_plate_metadata(args.metadata_file, batch, barcode)
    plate_meta.setdefault("plate_name", plate_name)
    plate_meta.setdefault("barcode", barcode)
    plate_meta.setdefault("batch", batch)

    total = len(fovs)
    if args.max_fovs > 0:
        fovs = fovs[: args.max_fovs]
    done = set() if args.no_resume else completed_fovs_all_variants(output_dirs, CHANNELS)
    todo = [(ws, pre) for ws, pre in fovs if ws not in done]

    print(f"Plate:      {plate_name}  (batch {batch}, cell line {cell_line})")
    print(f"Output:     {', '.join(output_dirs.values())}")
    print(f"Manifest:   {args.manifest or 'none (whole plate)'}")
    print(f"MMSE:       {args.mmse_count}  posterior samples saved: {args.num_posterior_samples}  "
          f"dtype: {'uint16' if args.save_uint16 else 'float32'}")
    print(f"Tiles/batch:{args.batch_size}  autocast: {args.autocast}")
    print(f"FOVs:       {total} listed, {len(done)} already done, {len(todo)} to process")

    run = None
    if not todo:
        print("Nothing to do.")
    else:
        checkpoint = args.checkpoint or find_checkpoint(args.training_dir)
        print(f"Checkpoint: {checkpoint}")
        model, stats = load_model_and_stats(args.training_dir, checkpoint, channel_names=CHANNELS)
        name = "_".join(x for x in ("cpg0000", args.design, cell_line, barcode, "predict") if x)
        run = init_wandb_run(
            args, "cpg0000", "predict", name, output_dir,
            {"design": args.design, "cell_line": cell_line, "plate": plate_name, "channels": CHANNELS,
             "checkpoint": checkpoint, "mmse_count": args.mmse_count,
             "num_posterior_samples": args.num_posterior_samples, "posterior_seed": args.posterior_seed,
             "dtype": "uint16" if args.save_uint16 else "float32", "batch_size": args.batch_size,
             "autocast": args.autocast, "grid_size": args.grid_size, "test_fovs": total,
             "output_dirs": output_dirs},
        )

    t0 = time.time()
    for i, ((well, site), prefix) in enumerate(todo):
        ft0 = time.time()
        try:
            channel_images = read_fov_channels(plate_images_dir, prefix, CHANNEL_MAPPING)
        except Exception as e:
            print(f"  SKIP {well} s{site}: {e}")
            continue

        seeds = fov_posterior_seeds(args.posterior_seed, f"{plate_name}_{well}_{site}",
                                    args.num_posterior_samples)
        mmse_pred, posteriors = predict_fov(
            model=model, channel_images=channel_images, stats=stats, channel_names=CHANNELS,
            image_size=64, grid_size=args.grid_size, multiscale_lowres_count=3,
            mmse_count=args.mmse_count, num_posterior_samples=args.num_posterior_samples,
            posterior_seeds=seeds, batch_size=args.batch_size, use_autocast=args.autocast,
        )
        base_row = {**plate_meta, "well": well, "site": site, "image_prefix": prefix}
        info = row_info.get((well, site), {})
        for k in MANIFEST_META_KEYS:
            base_row[k] = info.get(k, "")
        seconds = time.time() - ft0
        metrics = record_fov_predictions(
            output_dirs, well, site, mmse_pred, posteriors, seeds, channel_images, CHANNELS,
            base_row, seconds, save_uint16=args.save_uint16,
        )[MMSE_VARIANT]

        el = time.time() - t0
        eta = (len(todo) - i - 1) * el / (i + 1)
        psnr = " ".join(f"{ch}={metrics[f'care_psnr_{ch}']:.1f}" for ch in CHANNELS)
        print(f"[{i + 1}/{len(todo)}] {well} s{site} {seconds:.0f}s | ETA {eta / 3600:.1f}h | MMSE CARE-PSNR {psnr}")
        if (i + 1) % 50 == 0:
            torch.cuda.empty_cache()
            gc.collect()

    # ---- summary + CellProfiler load_data, per variant ----------------------
    metas = finalize_plate_outputs(output_dirs, CHANNELS)
    illum_dir = os.path.join(args.data_dir, batch, "illum", barcode)
    if not os.path.isdir(illum_dir):
        print(f"WARNING: illum dir {illum_dir} not found; load_data CSVs written without Illum columns")
        illum_dir = None
    for variant, plate_out in output_dirs.items():
        meta = metas[variant]
        if meta is None:
            continue
        rows = meta.to_dict("records")
        n1 = write_cellprofiler_load_data(rows, os.path.join(plate_out, "load_data_with_illum.csv"),
                                          barcode, plate_images_dir, CHANNEL_MAPPING, illum_dir=illum_dir,
                                          predicted_dir=plate_out, extra_raw_channels=BRIGHTFIELD_MAPPING,
                                          metadata_keys=MANIFEST_META_KEYS, variant=variant)
        n2 = write_cellprofiler_load_data(rows, os.path.join(plate_out, "load_data_with_illum_original.csv"),
                                          barcode, plate_images_dir, CHANNEL_MAPPING, illum_dir=illum_dir,
                                          predicted_dir=None, extra_raw_channels=BRIGHTFIELD_MAPPING,
                                          metadata_keys=MANIFEST_META_KEYS)
        print(f"{variant}: metadata.csv {len(meta)} FOVs | load_data rows: predicted {n1}, original {n2}")
    hours = (time.time() - t0) / 3600
    print(f"Done in {hours:.2f} h")
    if run is not None:
        log_prediction(run, metas, CHANNELS, hours)


if __name__ == "__main__":
    main()
