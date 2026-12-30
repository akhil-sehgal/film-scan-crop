"""Geometry utilities for scaling and rectifying detected film-frame corners."""
from __future__ import annotations

import cv2
import numpy as np


def scale_corners(
    corners: np.ndarray,
    source_shape: tuple[int, int],
    target_shape: tuple[int, int],
) -> np.ndarray:
    """Scale 4 corner coordinates (TL, TR, BR, BL) from source_shape (H, W) to target_shape (H, W)."""
    source_h, source_w = source_shape
    target_h, target_w = target_shape
    scaled = corners.astype(np.float32).copy()
    scaled[:, 0] *= target_w / max(source_w, 1)
    scaled[:, 1] *= target_h / max(source_h, 1)
    return scaled


def straighten_and_crop(
    rgb: np.ndarray,
    corners: np.ndarray,
    margin_percent: float = 0.5,
) -> np.ndarray:
    """Straighten and crop an RGB image to the detected 4-corner frame with optional inward margin."""
    source_corners = corners.astype(np.float32)
    center = source_corners.mean(axis=0)
    scale = 1.0 - (2.0 * float(margin_percent) / 100.0)
    if scale <= 0:
        raise ValueError("margin_percent removes the entire detected frame")
    adjusted_corners = center + (source_corners - center) * scale

    tl, tr, br, bl = adjusted_corners
    width = max(1, int(round((np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2.0)))
    height = max(1, int(round((np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2.0)))
    destination = np.asarray(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(adjusted_corners, destination)
    return cv2.warpPerspective(rgb, transform, (width, height), flags=cv2.INTER_CUBIC)
