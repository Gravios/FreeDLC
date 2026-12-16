#
# DeepLabCut Toolbox (deeplabcut.org)
# © A. & M.W. Mathis Labs
# https://github.com/DeepLabCut/DeepLabCut
#
# Please see AUTHORS for contributors.
# https://github.com/DeepLabCut/DeepLabCut/blob/master/AUTHORS
#
# Licensed under GNU Lesser General Public License v3.0
#

from __future__ import annotations

import logging
import os
from importlib import import_module
from typing import Any

logger = logging.getLogger(__name__)

# DEBUG="", "0", "false", "no" -> False
DEBUG = os.environ.get("DEBUG", "").strip().lower() not in {"", "0", "false", "no"}

from .version import VERSION, __version__

if DEBUG:
    logger.debug("Loading DLC %s", VERSION)

# -----------------------------------------------------------------------------
# Public API, loaded on first use
# -----------------------------------------------------------------------------
# ``import deeplabcut`` loads nothing but the version: each name below is imported
# the first time it is used (``deeplabcut.analyze_videos(...)``, ``from deeplabcut import
# create_training_dataset``), so a command that needs none of them -- ``fdlc`` and the
# workspace -- starts without torch, statsmodels or the GUI, and does not fail when one
# of them is broken.
# -----------------------------------------------------------------------------

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "analyze_images": (".compat", "analyze_images"),
    "analyze_time_lapse_frames": (".compat", "analyze_time_lapse_frames"),
    "analyze_videos": (".compat", "analyze_videos"),
    "convert_detections2tracklets": (".compat", "convert_detections2tracklets"),
    "create_tracking_dataset": (".compat", "create_tracking_dataset"),
    "evaluate_network": (".compat", "evaluate_network"),
    "export_model": (".compat", "export_model"),
    "extract_maps": (".compat", "extract_maps"),
    "extract_save_all_maps": (".compat", "extract_save_all_maps"),
    "return_evaluate_network_data": (".compat", "return_evaluate_network_data"),
    "return_train_network_path": (".compat", "return_train_network_path"),
    "train_network": (".compat", "train_network"),
    "visualize_locrefs": (".compat", "visualize_locrefs"),
    "visualize_paf": (".compat", "visualize_paf"),
    "visualize_scoremaps": (".compat", "visualize_scoremaps"),
    "Engine": (".core.engine", "Engine"),
    "add_new_videos": (".create_project", "add_new_videos"),
    "create_new_project": (".create_project", "create_new_project"),
    "create_new_project_3d": (".create_project", "create_new_project_3d"),
    "create_pretrained_project": (".create_project", "create_pretrained_project"),
    "load_demo_data": (".create_project", "load_demo_data"),
    "adddatasetstovideolistandviceversa": (".generate_training_dataset", "adddatasetstovideolistandviceversa"),
    "check_labels": (".generate_training_dataset", "check_labels"),
    "comparevideolistsanddatafolders": (".generate_training_dataset", "comparevideolistsanddatafolders"),
    "create_multianimaltraining_dataset": (".generate_training_dataset", "create_multianimaltraining_dataset"),
    "create_training_dataset": (".generate_training_dataset", "create_training_dataset"),
    "create_training_dataset_from_existing_split": (
        ".generate_training_dataset",
        "create_training_dataset_from_existing_split",
    ),
    "create_training_model_comparison": (".generate_training_dataset", "create_training_model_comparison"),
    "dropannotationfileentriesduetodeletedimages": (
        ".generate_training_dataset",
        "dropannotationfileentriesduetodeletedimages",
    ),
    "dropduplicatesinannotatinfiles": (".generate_training_dataset", "dropduplicatesinannotatinfiles"),
    "dropimagesduetolackofannotation": (".generate_training_dataset", "dropimagesduetolackofannotation"),
    "dropunlabeledframes": (".generate_training_dataset", "dropunlabeledframes"),
    "extract_frames": (".generate_training_dataset", "extract_frames"),
    "mergeandsplit": (".generate_training_dataset", "mergeandsplit"),
    "video_inference_superanimal": (".modelzoo.video_inference", "video_inference_superanimal"),
    "calibrate_cameras": (".pose_estimation_3d", "calibrate_cameras"),
    "check_undistortion": (".pose_estimation_3d", "check_undistortion"),
    "create_labeled_video_3d": (".pose_estimation_3d", "create_labeled_video_3d"),
    "triangulate": (".pose_estimation_3d", "triangulate"),
    "analyzeskeleton": (".post_processing", "analyzeskeleton"),
    "filterpredictions": (".post_processing", "filterpredictions"),
    "extract_outlier_frames": (".refine_training_dataset", "extract_outlier_frames"),
    "find_outliers_in_raw_data": (".refine_training_dataset", "find_outliers_in_raw_data"),
    "merge_datasets": (".refine_training_dataset", "merge_datasets"),
    "stitch_tracklets": (".refine_training_dataset.stitch", "stitch_tracklets"),
    "analyze_videos_converth5_to_csv": (".utils", "analyze_videos_converth5_to_csv"),
    "analyze_videos_converth5_to_nwb": (".utils", "analyze_videos_converth5_to_nwb"),
    "auxfun_videos": (".utils", "auxfun_videos"),
    "auxiliaryfunctions": (".utils", "auxiliaryfunctions"),
    "convert2_maDLC": (".utils", "convert2_maDLC"),
    "convertcsv2h5": (".utils", "convertcsv2h5"),
    "create_labeled_video": (".utils", "create_labeled_video"),
    "create_video_with_all_detections": (".utils", "create_video_with_all_detections"),
    "plot_trajectories": (".utils", "plot_trajectories"),
    "CropVideo": (".utils.auxfun_videos", "CropVideo"),
    "DownSampleVideo": (".utils.auxfun_videos", "DownSampleVideo"),
    "ShortenVideo": (".utils.auxfun_videos", "ShortenVideo"),
    "check_video_integrity": (".utils.auxfun_videos", "check_video_integrity"),
    "collect_video_paths": (".utils.auxfun_videos", "collect_video_paths"),
}

# -----------------------------------------------------------------------------
# Optional / lazy public API
# -----------------------------------------------------------------------------
# These names are part of the public API, but importing them may require
# optional GUI or torch dependencies, so we lazy load them.
#
# Example:
#   import deeplabcut as dlc
#   dlc.launch_dlc()           # imports GUI code lazily
#   dlc.transformer_reID(...)  # imports torch-dependent code lazily
# -----------------------------------------------------------------------------

_OPTIONAL_EXPORTS: dict[str, tuple[str, str]] = {
    # GUI
    "launch_dlc": (".gui.launch_script", "launch_dlc"),
    "label_frames": (".gui.tabs.label_frames", "label_frames"),
    "refine_labels": (".gui.tabs.label_frames", "refine_labels"),
    "refine_tracklets": (".gui.tracklet_toolbox", "refine_tracklets"),
    "SkeletonBuilder": (".gui.widgets", "SkeletonBuilder"),
    # Optional torch feature
    "transformer_reID": (".pose_tracking_pytorch", "transformer_reID"),
}


def __getattr__(name: str) -> Any:
    """Load a public name, or a subpackage (``deeplabcut.utils``), on first use."""
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        value = getattr(import_module(module_name, package=__name__), attr_name)
        globals()[name] = value  # later uses find it directly
        return value
    if name not in _OPTIONAL_EXPORTS:
        if not name.startswith("_"):
            try:  # a subpackage, as `import deeplabcut` used to load them all as a side effect
                return import_module(f".{name}", package=__name__)
            except ModuleNotFoundError as exc:
                if exc.name != f"{__name__}.{name}":
                    raise  # the subpackage exists but needs something missing: say so
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attr_name = _OPTIONAL_EXPORTS[name]

    try:
        module = import_module(module_name, package=__name__)
        value = getattr(module, attr_name)
    except (ModuleNotFoundError, ImportError) as exc:
        if name in {
            "launch_dlc",
            "label_frames",
            "refine_labels",
            "refine_tracklets",
            "SkeletonBuilder",
        }:
            raise AttributeError(
                f"{name!r} is unavailable because DeepLabCut was loaded without GUI dependencies."
            ) from exc

        if name == "transformer_reID":
            raise AttributeError(
                f"{name!r} is unavailable because the PyTorch-based tracking dependencies are not installed."
            ) from exc

        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc

    # Cache the resolved object so future access is fast
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Improve IDE / autocomplete discoverability."""
    return sorted(set(globals()) | set(__all__))


# -----------------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------------

_VERSION_EXPORTS = [
    "__version__",
    "VERSION",
    "DEBUG",
]

_CORE_EXPORTS = [
    "Engine",
]

_PROJECT_EXPORTS = [
    "add_new_videos",
    "create_new_project",
    "create_new_project_3d",
    "create_pretrained_project",
    "load_demo_data",
]

_DATASET_EXPORTS = [
    "adddatasetstovideolistandviceversa",
    "check_labels",
    "comparevideolistsanddatafolders",
    "create_multianimaltraining_dataset",
    "create_training_dataset",
    "create_training_dataset_from_existing_split",
    "create_training_model_comparison",
    "dropannotationfileentriesduetodeletedimages",
    "dropduplicatesinannotatinfiles",
    "dropimagesduetolackofannotation",
    "dropunlabeledframes",
    "extract_frames",
    "mergeandsplit",
]

_COMPAT_EXPORTS = [
    "analyze_images",
    "analyze_time_lapse_frames",
    "analyze_videos",
    "convert_detections2tracklets",
    "create_tracking_dataset",
    "evaluate_network",
    "export_model",
    "extract_maps",
    "extract_save_all_maps",
    "return_evaluate_network_data",
    "return_train_network_path",
    "train_network",
    "visualize_locrefs",
    "visualize_paf",
    "visualize_scoremaps",
]

_UTIL_EXPORTS = [
    "analyze_videos_converth5_to_csv",
    "analyze_videos_converth5_to_nwb",
    "auxfun_videos",
    "auxiliaryfunctions",
    "convert2_maDLC",
    "convertcsv2h5",
    "create_labeled_video",
    "create_video_with_all_detections",
    "plot_trajectories",
    "CropVideo",
    "DownSampleVideo",
    "ShortenVideo",
    "check_video_integrity",
]

_POST_PROCESSING_EXPORTS = [
    "analyzeskeleton",
    "filterpredictions",
    "extract_outlier_frames",
    "find_outliers_in_raw_data",
    "merge_datasets",
    "stitch_tracklets",
]

_THREE_D_EXPORTS = [
    "calibrate_cameras",
    "check_undistortion",
    "create_labeled_video_3d",
    "triangulate",
]

_MODELZOO_EXPORTS = [
    "video_inference_superanimal",
]

_OPTIONAL_API_EXPORTS = list(_OPTIONAL_EXPORTS)

__all__ = (
    _VERSION_EXPORTS
    + _CORE_EXPORTS
    + _PROJECT_EXPORTS
    + _DATASET_EXPORTS
    + _COMPAT_EXPORTS
    + _UTIL_EXPORTS
    + _POST_PROCESSING_EXPORTS
    + _THREE_D_EXPORTS
    + _MODELZOO_EXPORTS
    + _OPTIONAL_API_EXPORTS
)
