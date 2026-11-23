from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import tifffile
from careamics.lvae_training.dataset import DataSplitType
from careamics.lvae_training.dataset.utils.data_utils import get_datasplit_tuples
from numpy.typing import NDArray


def _tiff_files(directory: Path) -> list[str]:
    """Return the sorted ``.tif``/``.tiff`` file names in ``directory``."""
    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")
    files = sorted(f for f in os.listdir(directory) if f.lower().endswith((".tif", ".tiff")))
    if not files:
        raise ValueError(f"No .tif or .tiff files found in {directory}")
    return files


def load_jump_stack(datadir: str | Path, channel_list: list[str]) -> NDArray:
    """Load a JUMP-style dataset folder into one array.

    Parameters
    ----------
    datadir : str or Path
        Dataset folder with one sub-folder per channel plus ``combined``.
    channel_list : list of str
        Target channel names, in model order.

    Returns
    -------
    numpy.typing.NDArray
        Array of shape (num_images, H, W, len(channel_list) + 1), float32, with the
        ``combined`` input as the last channel.

    Raises
    ------
    ValueError
        If the channel folders do not hold the same number of images.
    """
    datadir = Path(datadir)
    folders = list(channel_list) + ["combined"]
    files = {ch: _tiff_files(datadir / ch) for ch in folders}
    counts = {ch: len(f) for ch, f in files.items()}
    if len(set(counts.values())) != 1:
        raise ValueError(f"Channel folders hold different numbers of images: {counts}")

    first = tifffile.imread(datadir / folders[0] / files[folders[0]][0])
    data = np.empty((counts[folders[0]], *first.shape[:2], len(folders)), dtype=np.float32)
    for c, ch in enumerate(folders):
        for i, name in enumerate(files[ch]):
            data[i, ..., c] = tifffile.imread(datadir / ch / name)
    return data


def split_jump_stack(
    data: NDArray,
    datasplit_type: DataSplitType,
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
) -> NDArray:
    """Return the frames of one data split, using MicroSplit's split rule.

    Parameters
    ----------
    data : numpy.typing.NDArray
        Full array from :func:`load_jump_stack`.
    datasplit_type : DataSplitType
        Which split to return.
    val_fraction, test_fraction : float
        Fractions passed to ``get_datasplit_tuples``.

    Returns
    -------
    numpy.typing.NDArray
        The frames of the requested split (a copy, float32).
    """
    if datasplit_type == DataSplitType.All:
        return data.astype(np.float32)
    train_idx, val_idx, test_idx = get_datasplit_tuples(val_fraction, test_fraction, len(data))
    idx = {
        DataSplitType.Train: train_idx,
        DataSplitType.Val: val_idx,
        DataSplitType.Test: test_idx,
    }.get(datasplit_type)
    if idx is None:
        raise ValueError(f"Invalid datasplit type: {datasplit_type}")
    return data[idx].astype(np.float32)


def get_train_val_data(
    data_config,
    datadir,
    datasplit_type: DataSplitType,
    val_fraction=0.1,
    test_fraction=0.1,
    **kwargs,
) -> NDArray:
    """Load one split of a JUMP dataset (``load_data_fn`` for MicroSplit's datasets).

    Parameters
    ----------
    data_config : JUMPDataConfig
        Its ``channel_idx_list`` gives the target channels.
    datadir : str or Path
        Dataset folder with one sub-folder per channel plus ``combined``.
    datasplit_type : DataSplitType
        Which split to return.
    val_fraction, test_fraction : float
        Fractions passed to ``get_datasplit_tuples``.
    **kwargs
        Ignored (MicroSplit passes extra arguments).

    Returns
    -------
    numpy.typing.NDArray
        Array of shape (num_images, H, W, num_channels + 1), float32.
    """
    data = load_jump_stack(datadir, data_config.channel_idx_list)
    return split_jump_stack(data, datasplit_type, val_fraction, test_fraction)
