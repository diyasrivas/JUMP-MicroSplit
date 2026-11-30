"""
Cell Painting workflow utilities for MicroSplit.

Provides reusable components for all Cell Painting Gallery (CPG) experiments:
- image_io: FOV discovery, image loading, dataset saving
- dataset_builder: generic dataset building from locally downloaded plates
- noise_model: noise model training utilities
- prediction: tiling, stitching, prediction
- metrics: CARE-PSNR per FOV (MicroSSIM in paper_metrics)
- model_io: checkpoint discovery and model loading
"""

from .image_io import (
    discover_fovs,
    read_fov_channels,
    read_channel_paths,
    get_available_sites,
    fov_image_path,
    load_fov_image,
    center_crop,
    combine_channels,
    save_dataset_images,
)

from .dataset_builder import (
    build_dataset_from_paths,
    build_dataset_from_samples,
    build_dataset_from_manifest,
)

from .prediction import (
    generate_tile_positions,
    build_multiscale_frames,
    extract_patch_padded,
    build_input_patch,
    predict_fov,
    save_fov_predictions,
    save_prediction_images,
    predict_manifest_fovs,
    MMSE_VARIANT,
    DEFAULT_POSTERIOR_SEED,
    prediction_variants,
    prediction_file,
    variant_output_dirs,
    fov_posterior_seeds,
    completed_fovs_all_variants,
    record_fov_predictions,
    finalize_plate_outputs,
)

from .metrics import compute_metrics, range_invariant_psnr

from .model_io import find_checkpoint, load_model_and_stats

from .manifest import (
    TRAIN_ROLE,
    TEST_ROLES,
    channel_path_column,
    row_channel_paths,
    load_manifest,
    manifest_rows_for_plate,
    append_metadata_row,
    completed_fovs,
    write_cellprofiler_load_data,
    write_load_data_from_manifest,
    predicted_manifest_rows,
)

__all__ = [
    # image_io
    "discover_fovs",
    "read_fov_channels",
    "read_channel_paths",
    "get_available_sites",
    "fov_image_path",
    "load_fov_image",
    "center_crop",
    "combine_channels",
    "save_dataset_images",
    # dataset_builder
    "build_dataset_from_paths",
    "build_dataset_from_samples",
    "build_dataset_from_manifest",
    # prediction
    "generate_tile_positions",
    "build_multiscale_frames",
    "extract_patch_padded",
    "build_input_patch",
    "predict_fov",
    "save_fov_predictions",
    "save_prediction_images",
    "predict_manifest_fovs",
    "MMSE_VARIANT",
    "DEFAULT_POSTERIOR_SEED",
    "prediction_variants",
    "prediction_file",
    "variant_output_dirs",
    "fov_posterior_seeds",
    "completed_fovs_all_variants",
    "record_fov_predictions",
    "finalize_plate_outputs",
    # metrics
    "compute_metrics",
    "range_invariant_psnr",
    # model_io
    "find_checkpoint",
    "load_model_and_stats",
    # manifest
    "TRAIN_ROLE",
    "TEST_ROLES",
    "channel_path_column",
    "row_channel_paths",
    "load_manifest",
    "manifest_rows_for_plate",
    "append_metadata_row",
    "completed_fovs",
    "write_cellprofiler_load_data",
    "write_load_data_from_manifest",
    "predicted_manifest_rows",
]
