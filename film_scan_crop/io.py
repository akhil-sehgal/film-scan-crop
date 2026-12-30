"""Read-only image loading for standard formats and camera/scanner RAW scans."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

RAW_EXTENSIONS = {".arw", ".dng", ".nef", ".cr2", ".cr3", ".orf", ".raf", ".rw2"}
IMAGE_EXTENSIONS = RAW_EXTENSIONS | {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def find_images(target: Path) -> list[Path]:
    """Return a single image file or all supported image files directly inside a folder."""
    if target.is_file():
        return [target]
    return sorted(
        (p for p in target.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda p: p.name.lower(),
    )


def _decode_monochrome_raw(raw, *, half_size: bool = False) -> np.ndarray:
    """Fallback decoder for monochrome / LinearRaw scanner DNGs (e.g. VueScan flatbeds)."""
    arr = np.asarray(raw.raw_image_visible)
    if arr.size == 0:
        raise RuntimeError("RAW file has empty visible sensor data")
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    lo, hi = np.percentile(arr, [0.5, 99.5])
    norm = np.clip((arr.astype(np.float32) - float(lo)) / max(float(hi - lo), 1.0), 0.0, 1.0)
    gray = np.rint(np.power(norm, 1.0 / 2.2) * 255.0).astype(np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1) if gray.ndim == 2 else gray[..., :3].copy()
    if rgb.ndim == 3 and rgb.shape[2] == 1:
        rgb = np.repeat(rgb, 3, axis=2)
    if half_size and min(rgb.shape[:2]) >= 4:
        rgb = cv2.resize(rgb, (rgb.shape[1] // 2, rgb.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return rgb


def load_rgb(path: Path, *, half_raw: bool = False) -> np.ndarray:
    """Load an image or camera RAW file as uint8 RGB (never modifies the input file)."""
    if path.suffix.lower() in RAW_EXTENSIONS:
        try:
            import rawpy
        except ImportError as exc:
            raise RuntimeError(
                f"Reading RAW scan '{path.name}' requires rawpy (pip install rawpy)."
            ) from exc
        with rawpy.imread(str(path)) as raw:
            try:
                rgb = raw.postprocess(
                    half_size=half_raw,
                    use_camera_wb=True,
                    no_auto_bright=False,
                    output_bps=8,
                )
            except rawpy.LibRawError:
                rgb = _decode_monochrome_raw(raw, half_size=half_raw)
        if rgb.ndim == 2:
            rgb = np.stack([rgb, rgb, rgb], axis=-1)
        elif rgb.ndim == 3 and rgb.shape[2] == 1:
            rgb = np.repeat(rgb, 3, axis=2)
        return rgb

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Could not decode image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_detection_proxy(path: Path, max_dimension: int = 1400) -> np.ndarray:
    """Load a scan scaled down to at most max_dimension on its longest edge for fast detection."""
    rgb = load_rgb(path, half_raw=path.suffix.lower() in RAW_EXTENSIONS)
    h, w = rgb.shape[:2]
    scale = min(1.0, max_dimension / max(h, w))
    if scale < 1.0:
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return rgb
