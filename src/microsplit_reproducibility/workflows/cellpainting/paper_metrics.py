"""Image-quality metrics of the MicroSplit paper for Cell Painting predictions.

Both metrics call the MicroSplit code directly, as ``compute_high_snr_stats`` in
``microsplit_reproducibility.utils.paper_metrics`` does:

- CARE-PSNR: ``RangeInvariantPsnr`` per image (its mean and standard error over
  images is ``avg_range_inv_psnr``).
- MicroSSIM: one ``microssim.MicroSSIM`` per channel, fitted on all test images of
  that channel and model, then scored per image.

Images are passed as upstream does: ground truth as float64 (``gt * 1.0``),
prediction as float32. The only departure is that blank ground truths (constant
image) are left out of the MicroSSIM fit and get NaN scores, because both metrics
are undefined for them and a single blank image would make the fitted factor NaN.

Image pairs are read from the two CellProfiler LoadData files that prediction
writes per plate: ``load_data_with_illum.csv`` (MMSE predictions) and
``load_data_with_illum_original.csv`` (raw images), row by row.
"""

from __future__ import annotations

import gc
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from microssim import MicroSSIM

from microsplit_reproducibility.utils.paper_metrics import RangeInvariantPsnr

PREDICTED_LOAD_DATA = "load_data_with_illum.csv"
ORIGINAL_LOAD_DATA = "load_data_with_illum_original.csv"
SATURATION_VALUE = 65535
SATURATED_FRACTION = 0.01


def range_invariant_psnr(gt: np.ndarray, pred: np.ndarray) -> float:
    """CARE-PSNR of one image with MicroSplit's ``RangeInvariantPsnr``, NaN if gt is constant.

    Parameters
    ----------
    gt : numpy.ndarray
        Ground-truth image (2D).
    pred : numpy.ndarray
        Predicted image of the same shape.

    Returns
    -------
    float
        PSNR value.
    """
    if gt.std() == 0:
        return float("nan")
    return float(RangeInvariantPsnr(gt[None] * 1.0, pred[None] * 1.0).item())


def model_image_pairs(model_dir: str | Path, max_fovs_per_plate: int = 0) -> pd.DataFrame:
    """All (FOV, channel) image pairs of one model's prediction folder.

    Parameters
    ----------
    model_dir : str or Path
        Folder whose sub-folders are plates holding ``metadata.csv`` and both
        LoadData files.
    max_fovs_per_plate : int, default=0
        Keep only the first N FOVs of each plate (0 keeps all), for previews.

    Returns
    -------
    pandas.DataFrame
        One row per FOV and unmixed channel: plate, well, site, channel,
        gt_path, pred_path, plus ``test_set``, ``control_type`` and ``compound``
        from ``metadata.csv`` when present. Raw-only channels (identical paths
        in both files, e.g. brightfield) are left out.
    """
    frames = []
    for plate_dir in sorted(p for p in Path(model_dir).iterdir() if (p / PREDICTED_LOAD_DATA).is_file()):
        pred = pd.read_csv(plate_dir / PREDICTED_LOAD_DATA, dtype={"Metadata_Well": str})
        orig = pd.read_csv(plate_dir / ORIGINAL_LOAD_DATA, dtype={"Metadata_Well": str})
        meta = pd.read_csv(plate_dir / "metadata.csv", dtype={"well": str})
        keys = ["Metadata_Well", "Metadata_Site"]
        if not pred[keys].equals(orig[keys]):
            raise ValueError(f"{plate_dir}: LoadData files list different FOVs")
        if max_fovs_per_plate > 0:
            pred, orig = pred.head(max_fovs_per_plate), orig.head(max_fovs_per_plate)
        image_cols = [c for c in pred.columns
                      if c.startswith("URL_") and not c.startswith("URL_Illum")
                      and not pred[c].equals(orig[c])]
        extra = [c for c in ("test_set", "control_type", "compound") if c in meta.columns]
        meta = meta[["well", "site", *extra]].rename(columns={"well": "Metadata_Well", "site": "Metadata_Site"})
        for col in image_cols:
            df = pd.DataFrame({
                "plate": plate_dir.name,
                "Metadata_Well": pred.Metadata_Well,
                "Metadata_Site": pred.Metadata_Site.astype(int),
                "channel": col.removeprefix("URL_").removeprefix("Orig"),
                "gt_path": orig[col],
                "pred_path": pred[col],
            })
            frames.append(df.merge(meta, on=keys, how="left"))
    if not frames:
        raise FileNotFoundError(f"no plate with {PREDICTED_LOAD_DATA} under {model_dir}")
    out = pd.concat(frames, ignore_index=True)
    return out.rename(columns={"Metadata_Well": "well", "Metadata_Site": "site"})


def _read_pair(gt_path: str, pred_path: str) -> tuple[np.ndarray, np.ndarray]:
    return tifffile.imread(gt_path) * 1.0, tifffile.imread(pred_path).astype(np.float32)


def fit_microssim(pairs: pd.DataFrame, n_fit: int = 0, seed: int = 0) -> tuple[MicroSSIM, int]:
    """Fit MicroSSIM on the non-blank image pairs of one channel.

    Parameters
    ----------
    pairs : pandas.DataFrame
        Rows of one channel from :func:`model_image_pairs`.
    n_fit : int, default=0
        0 fits on all images, as the MicroSplit paper does. A positive value fits
        on a random subset of that many images (previews only).
    seed : int, default=0
        Seed of the subset choice when ``n_fit`` is positive.

    Returns
    -------
    microssim.MicroSSIM
        Fitted metric.
    int
        Number of images used in the fit.
    """
    order = np.random.default_rng(seed).permutation(len(pairs)) if n_fit > 0 else range(len(pairs))
    gts, preds = [], []
    for i in order:
        gt, pred = _read_pair(pairs.gt_path.iloc[i], pairs.pred_path.iloc[i])
        if gt.std() == 0:
            continue
        gts.append(gt)
        preds.append(pred)
        if len(gts) == n_fit:
            break
    return MicroSSIM().fit(gts, preds), len(gts)


def _score_pair(args: tuple[str, str, MicroSSIM]) -> tuple[float, float, bool, bool]:
    gt_path, pred_path, microssim = args
    gt, pred = _read_pair(gt_path, pred_path)
    blank = bool(gt.std() == 0)
    saturated = bool(np.mean(gt >= SATURATION_VALUE) > SATURATED_FRACTION)
    if blank:
        return float("nan"), float("nan"), blank, saturated
    return range_invariant_psnr(gt, pred), float(microssim.score(gt, pred)), blank, saturated


def evaluate_model(
    model_dir: str | Path, n_fit: int = 0, workers: int = 1, max_fovs_per_plate: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """CARE-PSNR and MicroSSIM of every FOV and channel of one model.

    Parameters
    ----------
    model_dir : str or Path
        Model prediction folder (see :func:`model_image_pairs`).
    n_fit : int, default=0
        FOVs per channel used to fit MicroSSIM; 0 uses all (the paper's way).
    workers : int, default=1
        Processes used for scoring.
    max_fovs_per_plate : int, default=0
        Keep only the first N FOVs of each plate (0 keeps all), for previews.

    Returns
    -------
    per_fov : pandas.DataFrame
        One row per FOV and channel with ``care_psnr``, ``microssim``,
        ``blank_target`` (constant ground truth, metrics undefined) and
        ``saturated_target`` (more than 1 % of pixels at 65535).
    fit_params : pandas.DataFrame
        MicroSSIM parameters per channel.
    """
    pairs = model_image_pairs(model_dir, max_fovs_per_plate)
    results, params = [], []
    for channel, sub in pairs.groupby("channel", sort=False):
        microssim, n_used = fit_microssim(sub, n_fit)
        gc.collect()  # free the fit images before forking the scoring workers
        params.append({"channel": channel, "n_fit": n_used, **microssim.get_parameters()})
        jobs = [(g, p, microssim) for g, p in zip(sub.gt_path, sub.pred_path)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            scores = list(pool.map(_score_pair, jobs, chunksize=8))
        sub = sub.copy()
        sub[["care_psnr", "microssim", "blank_target", "saturated_target"]] = pd.DataFrame(scores, index=sub.index)
        results.append(sub)
        print(f"{os.path.basename(str(model_dir))} {channel}: {len(sub)} FOVs, "
              f"CARE-PSNR {sub.care_psnr.mean():.2f}, MicroSSIM {sub.microssim.mean():.3f}, "
              f"blank {int(sub.blank_target.sum())}, saturated {int(sub.saturated_target.sum())}", flush=True)
    return pd.concat(results, ignore_index=True), pd.DataFrame(params)
