"""
Per-FOV image quality metric written by prediction for Cell Painting MicroSplit runs.

CARE-PSNR is MicroSplit's ``RangeInvariantPsnr`` per image, on the float32
prediction and the float64 ground truth, as ``compute_high_snr_stats`` does.
MicroSSIM needs a fit on all test FOVs of a channel and model, so it is computed
after prediction by ``examples/2D/paper_metrics`` (:mod:`.paper_metrics`).
"""

from typing import Dict, List, Optional

import numpy as np

from microsplit_reproducibility.utils.paper_metrics import RangeInvariantPsnr

DEFAULT_CHANNEL_NAMES = ["DNA", "RNA", "ER", "AGP", "Mito"]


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


def compute_metrics(
    channel_images: Dict[str, np.ndarray],
    prediction: np.ndarray,
    channel_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Compute CARE-PSNR per channel of one predicted FOV.

    Parameters
    ----------
    channel_images : dict
        Mapping channel_name -> ndarray (H, W), raw ground truth.
    prediction : numpy.ndarray
        Denormalized prediction (H, W, C), float32, not clipped.
    channel_names : list of str, optional
        Ordered channel names. Defaults to
        ``["DNA", "RNA", "ER", "AGP", "Mito"]``.

    Returns
    -------
    dict
        Key ``care_psnr_{channel}`` for each channel (NaN for a blank ground truth).
    """
    if channel_names is None:
        channel_names = DEFAULT_CHANNEL_NAMES
    return {
        f"care_psnr_{ch}": range_invariant_psnr(
            channel_images[ch].astype(np.float64), prediction[..., i].astype(np.float32)
        )
        for i, ch in enumerate(channel_names)
    }
