"""Step 1: Run the local ONNX segmentation model and fit a rough rotated box to the photo.

Uses `onnxruntime` when installed, or falls back to OpenCV `cv2.dnn` on CPU (no PyTorch needed).
"""
from __future__ import annotations

import math
from pathlib import Path
import time

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MODEL_INPUT_SIZE = 512
LETTERBOX_PAD_VALUE = 0

CLASS_NAMES: tuple[str, ...] = (
    "background_holder",  # 0: film holder / light table outside strip
    "film_border",        # 1: rebate, sprockets, edge markings, inter-frame gap
    "neighbor_frame",     # 2: adjacent exposed frames on the same strip
    "primary_photo",      # 3: target exposed photograph
)


def letterbox(
    rgb: np.ndarray,
    size: int = MODEL_INPUT_SIZE,
    pad_value: int = LETTERBOX_PAD_VALUE,
) -> tuple[np.ndarray, dict]:
    """Aspect-preserving resize + symmetric padding into a (size, size, 3) canvas."""
    h, w = rgb.shape[:2]
    scale = min(size / max(h, 1), size / max(w, 1))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(
        rgb,
        (nw, nh),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
    )
    pad_x = (size - nw) // 2
    pad_y = (size - nh) // 2
    canvas = np.full((size, size, 3), pad_value, dtype=np.uint8)
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    info = {
        "orig_h": h,
        "orig_w": w,
        "nw": nw,
        "nh": nh,
        "pad_x": pad_x,
        "pad_y": pad_y,
    }
    return canvas, info


def unletterbox_channel(prob_2d: np.ndarray, info: dict) -> np.ndarray:
    """Undo letterbox on a single (size, size) probability map back to (orig_h, orig_w)."""
    px, py = info["pad_x"], info["pad_y"]
    nw, nh = info["nw"], info["nh"]
    cropped = prob_2d[py:py + nh, px:px + nw]
    return cv2.resize(cropped, (info["orig_w"], info["orig_h"]), interpolation=cv2.INTER_LINEAR)


def _fit_robust_line(u: np.ndarray, v: np.ndarray) -> tuple[float, float, float] | None:
    """Outlier-proof line fit v = slope * u + intercept (Theil-Sen init + MAD IRLS)."""
    n = len(u)
    if n < 16:
        return None
    half = n // 2
    du = u[half:2 * half] - u[:half]
    dv = v[half:2 * half] - v[:half]
    valid = np.abs(du) > 1e-6
    if not np.any(valid):
        return None
    slope = float(np.median(dv[valid] / du[valid]))
    intercept = float(np.median(v - slope * u))

    uu, vv = u.astype(np.float64), v.astype(np.float64)
    inliers = np.ones(n, dtype=bool)
    for _ in range(3):
        resid = vv - (slope * uu + intercept)
        med = float(np.median(resid[inliers])) if np.any(inliers) else float(np.median(resid))
        mad = (
            float(np.median(np.abs(resid[inliers] - med)))
            if np.any(inliers)
            else float(np.median(np.abs(resid - med)))
        )
        thresh = max(2.0, 2.5 * mad * 1.4826)
        inliers = np.abs(resid - med) <= thresh
        if int(inliers.sum()) < max(12, int(0.35 * n)):
            break
        slope, intercept = [float(x) for x in np.polyfit(uu[inliers], vv[inliers], 1)]
    return slope, intercept, float(inliers.mean())


def _subpixel_crossings(rot_prob: np.ndarray, rot_comp: np.ndarray, thresh: float = 0.5):
    """Sample sub-pixel 0.5 probability crossings along the middle 76% of each side."""
    ys, xs = np.where(rot_comp > 0)
    if len(xs) < 64:
        return None
    x0, x1 = float(np.percentile(xs, 3)), float(np.percentile(xs, 97))
    y0, y1 = float(np.percentile(ys, 3)), float(np.percentile(ys, 97))
    bw, bh = x1 - x0, y1 - y0
    if bw < 16 or bh < 16:
        return None

    h, w = rot_prob.shape
    row_ys = np.arange(
        max(1, int(y0 + 0.12 * bh)),
        min(h - 1, int(y1 - 0.12 * bh)),
        max(1, int(bh / 160)),
    )
    lu, lv, ru, rv = [], [], [], []
    for y in row_ys:
        cols = np.where(rot_comp[y] > 0)[0]
        if len(cols) < 8:
            continue
        xl, xr = int(cols[0]), int(cols[-1])
        if xl > 0:
            p0, p1 = float(rot_prob[y, xl - 1]), float(rot_prob[y, xl])
            frac = (thresh - p0) / max(p1 - p0, 1e-6) if p1 > p0 else 0.5
            lu.append(float(y))
            lv.append(float(xl - 1) + float(np.clip(frac, 0.0, 1.0)))
        if xr < w - 1:
            p0, p1 = float(rot_prob[y, xr]), float(rot_prob[y, xr + 1])
            frac = (p0 - thresh) / max(p0 - p1, 1e-6) if p0 > p1 else 0.5
            ru.append(float(y))
            rv.append(float(xr) + float(np.clip(frac, 0.0, 1.0)))

    col_xs = np.arange(
        max(1, int(x0 + 0.12 * bw)),
        min(w - 1, int(x1 - 0.12 * bw)),
        max(1, int(bw / 160)),
    )
    tu, tv, bu, bv = [], [], [], []
    for x in col_xs:
        rows = np.where(rot_comp[:, x] > 0)[0]
        if len(rows) < 8:
            continue
        yt, yb = int(rows[0]), int(rows[-1])
        if yt > 0:
            p0, p1 = float(rot_prob[yt - 1, x]), float(rot_prob[yt, x])
            frac = (thresh - p0) / max(p1 - p0, 1e-6) if p1 > p0 else 0.5
            tu.append(float(x))
            tv.append(float(yt - 1) + float(np.clip(frac, 0.0, 1.0)))
        if yb < h - 1:
            p0, p1 = float(rot_prob[yb, x]), float(rot_prob[yb + 1, x])
            frac = (p0 - thresh) / max(p0 - p1, 1e-6) if p0 > p1 else 0.5
            bu.append(float(x))
            bv.append(float(yb) + float(np.clip(frac, 0.0, 1.0)))

    return (
        (np.array(lu), np.array(lv)),
        (np.array(ru), np.array(rv)),
        (np.array(tu), np.array(tv)),
        (np.array(bu), np.array(bv)),
        (x0, y0, x1, y1),
    )


def mask_to_rotated_frame(
    primary_prob: np.ndarray,
    prob_thresh: float = 0.5,
    min_area_frac: float = 0.04,
) -> dict | None:
    """Fit a canonical rotated rectangle to the class-3 probability map.

    Returns None on blank/unexposed frames or empty holders.
    """
    h, w = primary_prob.shape
    binary = (primary_prob >= prob_thresh).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    best_idx = int(np.argmax(areas)) + 1
    best_area = float(areas[best_idx - 1])
    if best_area / max(h * w, 1) < min_area_frac:
        return None

    comp = (labels == best_idx).astype(np.uint8)
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    (rcx, rcy), (rw, rh), raw_angle = cv2.minAreaRect(contour)
    if raw_angle < -45.0:
        raw_angle += 90.0
        rw, rh = rh, rw
    elif raw_angle > 45.0:
        raw_angle -= 90.0
        rw, rh = rh, rw

    angle = float(raw_angle)
    prob_f = primary_prob.astype(np.float32)
    bounds = None
    measured_angle = angle
    for it in range(2):
        rot_m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        rot_prob = cv2.warpAffine(
            prob_f, rot_m, (w, h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
        )
        rot_comp = cv2.warpAffine(
            comp, rot_m, (w, h),
            flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        sides = _subpixel_crossings(rot_prob, rot_comp, thresh=prob_thresh)
        if sides is None:
            break
        s_l, s_r, s_t, s_b, (x0, y0, x1, y1) = sides
        fl = _fit_robust_line(*s_l)
        fr = _fit_robust_line(*s_r)
        ft = _fit_robust_line(*s_t)
        fb = _fit_robust_line(*s_b)
        if not all((fl, fr, ft, fb)):
            break

        deltas = [
            -math.degrees(math.atan(fl[0])),
            -math.degrees(math.atan(fr[0])),
            math.degrees(math.atan(ft[0])),
            math.degrees(math.atan(fb[0])),
        ]
        delta = float(np.median(deltas))
        for pair in ((2, 3), (0, 1)):
            if abs(deltas[pair[0]] - deltas[pair[1]]) < 0.6:
                delta = 0.5 * (deltas[pair[0]] + deltas[pair[1]])
                break

        ym = 0.5 * (y0 + y1)
        xm = 0.5 * (x0 + x1)
        l = fl[0] * ym + fl[1]
        r = fr[0] * ym + fr[1]
        t = ft[0] * xm + ft[1]
        b = fb[0] * xm + fb[1]
        measured_angle = angle
        bounds = (l, t, r, b)
        if it == 0 and 0.05 <= abs(delta) < 6.0:
            angle += delta
        else:
            break

    angle = measured_angle
    rot_m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    if bounds is None or bounds[2] <= bounds[0] + 4 or bounds[3] <= bounds[1] + 4:
        box_pts = cv2.boxPoints(((rcx, rcy), (rw, rh), angle)).astype(np.float32)
        aligned_pts = cv2.transform(box_pts.reshape(1, -1, 2), rot_m)[0]
        l, t = aligned_pts.min(axis=0)
        r, b = aligned_pts.max(axis=0)
    else:
        l, t, r, b = bounds

    l = float(np.clip(l, 0, w - 1))
    t = float(np.clip(t, 0, h - 1))
    r = float(np.clip(r, l + 2, w))
    b = float(np.clip(b, t + 2, h))

    inv_m = cv2.invertAffineTransform(rot_m)
    canonical_aligned = np.array([[[l, t], [r, t], [r, b], [l, b]]], dtype=np.float32)
    corners = cv2.transform(canonical_aligned, inv_m)[0]
    mean_conf = float(primary_prob[comp > 0].mean())

    return {
        "bounds": (l, t, r, b),
        "angle": angle,
        "corners": corners,
        "area_frac": best_area / max(h * w, 1),
        "confidence": mean_conf,
        "aspect": (r - l) / max(b - t, 1e-6),
        "shape": (h, w),
    }


class FilmFrameSegmenter:
    """CPU ONNX runner for 4-class film-frame segmentation.

    Uses `onnxruntime` if available (or requested via `backend="onnxruntime"`),
    falling back to OpenCV `cv2.dnn` otherwise.
    """

    def __init__(self, model_path: str | Path, *, backend: str = "auto") -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {path}")
        self.model_path = path
        self._ort_session = None
        self._ort_input_name = None
        self._cv_net = None

        chosen = backend.lower()
        if chosen not in ("auto", "onnxruntime", "opencv"):
            raise ValueError(f"Unsupported backend: {backend!r} (choose auto, onnxruntime, or opencv)")

        if chosen in ("auto", "onnxruntime"):
            try:
                import onnxruntime as ort

                self._ort_session = ort.InferenceSession(
                    str(path),
                    providers=["CPUExecutionProvider"],
                )
                self._ort_input_name = self._ort_session.get_inputs()[0].name
                self.backend = "onnxruntime"
                return
            except ImportError:
                if chosen == "onnxruntime":
                    raise

        self._cv_net = cv2.dnn.readNetFromONNX(str(path))
        self._cv_net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self._cv_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.backend = "opencv"

    def _forward_logits(self, blob: np.ndarray) -> np.ndarray:
        if self._ort_session is not None:
            return self._ort_session.run(None, {self._ort_input_name: blob})[0][0]
        self._cv_net.setInput(blob)
        return self._cv_net.forward()[0]

    def predict_probs(self, rgb: np.ndarray) -> tuple[np.ndarray, float]:
        """Run the ONNX model and return full-resolution (4, H, W) probabilities and elapsed ms."""
        if rgb.ndim == 2:
            rgb = np.stack([rgb, rgb, rgb], axis=-1)
        t0 = time.perf_counter()
        lb_img, info = letterbox(rgb, MODEL_INPUT_SIZE)
        x = (lb_img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        blob = np.ascontiguousarray(np.transpose(x, (2, 0, 1))[None, ...])
        logits = self._forward_logits(blob)  # (4, 512, 512)
        logits = logits - logits.max(axis=0, keepdims=True)
        exp_l = np.exp(logits)
        probs_512 = exp_l / np.maximum(exp_l.sum(axis=0, keepdims=True), 1e-8)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        full_probs = np.stack(
            [unletterbox_channel(probs_512[c].astype(np.float32), info) for c in range(4)],
            axis=0,
        )
        return full_probs, elapsed_ms

    def predict_primary_prob(self, rgb: np.ndarray) -> tuple[np.ndarray, float]:
        """Faster path when only the class-3 primary-photo probability map is needed."""
        if rgb.ndim == 2:
            rgb = np.stack([rgb, rgb, rgb], axis=-1)
        t0 = time.perf_counter()
        lb_img, info = letterbox(rgb, MODEL_INPUT_SIZE)
        x = (lb_img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        blob = np.ascontiguousarray(np.transpose(x, (2, 0, 1))[None, ...])
        logits = self._forward_logits(blob)
        logits = logits - logits.max(axis=0, keepdims=True)
        exp_l = np.exp(logits)
        primary_512 = exp_l[3] / np.maximum(exp_l.sum(axis=0), 1e-8)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return unletterbox_channel(primary_512.astype(np.float32), info), elapsed_ms
