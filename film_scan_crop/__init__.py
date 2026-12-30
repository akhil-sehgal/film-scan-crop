"""Local film-frame segmentation and edge-snapping auto-cropper."""
from __future__ import annotations

from .edge_snap import apply_roll_consensus, refine_frame_edges
from .geometry import scale_corners, straighten_and_crop
from .io import IMAGE_EXTENSIONS, RAW_EXTENSIONS, find_images, load_detection_proxy, load_rgb
from .segmenter import (
    CLASS_NAMES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MODEL_INPUT_SIZE,
    FilmFrameSegmenter,
    mask_to_rotated_frame,
)

__all__ = [
    "CLASS_NAMES",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "MODEL_INPUT_SIZE",
    "IMAGE_EXTENSIONS",
    "RAW_EXTENSIONS",
    "FilmFrameSegmenter",
    "mask_to_rotated_frame",
    "refine_frame_edges",
    "apply_roll_consensus",
    "scale_corners",
    "straighten_and_crop",
    "find_images",
    "load_rgb",
    "load_detection_proxy",
]
