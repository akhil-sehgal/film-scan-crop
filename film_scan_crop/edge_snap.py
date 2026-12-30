"""Step 2: Snap the rough model box onto the actual film edges and straighten the scan.

Looks in a narrow strip around each side of the box from Step 1 to find the real
frame edge, nudges just past the soft border blur, and can optionally compare frames
across a roll to rescue dark or flared edges. Kept separate from Step 1 so other apps
can swap in their own edge detector.
"""
from __future__ import annotations

import math
from typing import Callable

import cv2
import numpy as np


def _rotate(image: np.ndarray, angle: float) -> np.ndarray:
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(angle), 1.0)
    return cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)


def _gradients(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    return (
        cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3),
    )


def _bounds_at_angle(
    bounds: tuple[float, float, float, float],
    shape: tuple[int, int],
    old_angle: float,
    new_angle: float,
) -> tuple[float, float, float, float]:
    """Transfer edge midpoints between slightly different rotation angles without inflating the box."""
    h, w = shape
    l, t, r, b = bounds
    cx, cy = (l + r) / 2.0, (t + b) / 2.0
    points = np.array([[[l, cy], [cx, t], [r, cy], [cx, b]]], dtype=np.float32)
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), new_angle - old_angle, 1.0)
    points = cv2.transform(points, matrix)[0]
    return tuple(float(v) for v in (points[0, 0], points[1, 1], points[2, 0], points[3, 1]))


def _boundary_evidence(
    gray: np.ndarray,
    bounds: tuple[float, float, float, float],
    gradient_cache: tuple[np.ndarray, np.ndarray, float] | None = None,
) -> dict:
    """Measure edge continuity, polarity, and inside-vs-outside texture transition along each side."""
    h, w = gray.shape
    l, t, r, b = map(float, bounds)
    distance = max(3.0, min(r - l, b - t) * 0.018)
    count = 120
    xs = np.linspace(l + (r - l) * 0.06, r - (r - l) * 0.06, count)
    ys = np.linspace(t + (b - t) * 0.06, b - (b - t) * 0.06, count)
    if gradient_cache is None:
        gx, gy = _gradients(gray)
        noise = max(2.0, float(np.median(np.abs(gx)) + np.median(np.abs(gy))))
    else:
        gx, gy, noise = gradient_cache

    strengths, texture, signs, continuity = [], [], [], []
    for side in range(4):
        if side < 2:
            x = np.full(count, l if side == 0 else r)
            y = ys
            dx = 1 if side == 0 else -1
            dy = 0
            grad = gx
        else:
            x = xs
            y = np.full(count, t if side == 2 else b)
            dx = 0
            dy = 1 if side == 2 else -1
            grad = gy

        def _sample(im: np.ndarray, offset: float) -> np.ndarray:
            xx = np.clip(np.rint(x + offset * dx), 0, w - 1).astype(int)
            yy = np.clip(np.rint(y + offset * dy), 0, h - 1).astype(int)
            return im[yy, xx].astype(float)

        strength = np.max(np.array([np.abs(_sample(grad, o)) for o in (-2, -1, 0, 1, 2)]), axis=0)
        strengths.append(float(np.median(strength) / noise))
        continuity.append(float(np.mean(strength > max(5.0, noise * 1.5))))
        inside = _sample(gray, distance)
        outside = _sample(gray, -distance)
        texture.append(float(np.clip(np.log((np.std(inside) + 3.0) / (np.std(outside) + 3.0)), -2.0, 2.0)))
        signs.append(float(np.mean(np.sign(inside - outside))))

    return {
        "strengths": strengths,
        "continuity": continuity,
        "texture_transition": texture,
        "polarity": 1.0 if float(np.mean(signs)) >= 0.0 else -1.0,
    }


def _signed_edge_support(
    gray: np.ndarray,
    bounds: tuple[float, float, float, float],
    polarity: float,
) -> list[float]:
    """Fraction of each side with a strong gradient pointing in the expected frame polarity."""
    gx, gy = _gradients(gray)
    h, w = gray.shape
    l, t, r, b = bounds
    noise = max(2.0, float(np.median(np.abs(gx)) + np.median(np.abs(gy))))
    xs = np.linspace(l + (r - l) * 0.06, r - (r - l) * 0.06, 120)
    ys = np.linspace(t + (b - t) * 0.06, b - (b - t) * 0.06, 120)
    supports = []
    for side in range(4):
        horizontal = side >= 2
        x = xs if horizontal else np.full(120, l if side == 0 else r)
        y = np.full(120, t if side == 2 else b) if horizontal else ys
        gradient = gy if horizontal else gx
        samples = []
        for offset in (-2, -1, 0, 1, 2):
            xx = np.clip(np.rint(x + (0 if horizontal else offset)), 0, w - 1).astype(int)
            yy = np.clip(np.rint(y + (offset if horizontal else 0)), 0, h - 1).astype(int)
            samples.append(gradient[yy, xx])
        arr = np.asarray(samples)
        strength = np.max(np.abs(arr), axis=0)
        signed = np.max(arr * polarity * (1 if side in (0, 2) else -1), axis=0)
        supports.append(float(np.mean((signed > max(5.0, noise * 1.5)) & (signed >= 0.8 * strength))))
    return supports


def _trace_edges(
    gray: np.ndarray,
    bounds: tuple[float, float, float, float],
    angle: float,
    polarity: float,
    band_fraction: float = 0.026,
) -> tuple[float, float, tuple[float, float, float, float]]:
    """Trace each physical edge inside a narrow band around the model box via MAD-weighted line fits."""
    aligned = _rotate(gray, angle)
    gx, gy = _gradients(aligned)
    h, w = gray.shape
    l, t, r, b = bounds
    band = max(5, int(min(r - l, b - t) * band_fraction))
    estimates = []
    positions = []

    for side in range(4):
        horizontal = side >= 2
        along = np.arange(int((l if horizontal else t) + band), int((r if horizontal else b) - band), 2)
        expected = (l, r, t, b)[side]
        size = h if horizontal else w
        cross = np.arange(max(1, int(expected) - band), min(size - 1, int(expected) + band + 1))
        if len(along) < 25 or len(cross) < 3:
            positions.append(expected)
            continue

        grad = gy[np.ix_(cross, along)].T if horizontal else gx[np.ix_(along, cross)]
        sign = polarity * (1 if side in (0, 2) else -1)
        signed = grad * sign
        picks = np.argmax(signed, axis=1)
        values = cross[picks].astype(float)
        weights = signed[np.arange(len(along)), picks]
        keep = weights >= max(3.0, float(np.percentile(weights, 55)))
        x = along[keep].astype(float)
        y = values[keep]
        wt = np.maximum(weights[keep], 1.0)

        valid = True
        for _ in range(4):
            if len(x) < 25:
                valid = False
                break
            slope, intercept = np.polyfit(x, y, 1, w=wt)
            residual = y - (slope * x + intercept)
            mad = np.median(np.abs(residual - np.median(residual))) + 0.2
            mask = np.abs(residual) < max(1.5, 2.8 * mad)
            x, y, wt = x[mask], y[mask], wt[mask]

        if not valid:
            positions.append(expected)
            continue

        rms = float(np.sqrt(np.average((y - (slope * x + intercept)) ** 2, weights=wt)))
        delta = math.degrees(math.atan(slope)) * (1 if horizontal else -1)
        midpoint = (l + r) / 2.0 if horizontal else (t + b) / 2.0
        positions.append(float(slope * midpoint + intercept))
        if rms < 1.8 and abs(delta) < 1.5 and len(x) > 0.35 * len(along):
            estimates.append((side, float(angle + delta), rms))

    angles = [a for _, a, _ in estimates]
    agreeing = []
    for pair in ((0, 1), (2, 3)):
        values = [a for s, a, _ in estimates if s in pair]
        if len(values) == 2 and abs(values[0] - values[1]) < 0.35:
            agreeing.append((pair, float(np.mean(values))))

    if agreeing:
        preferred = (2, 3) if (r - l) >= (b - t) else (0, 1)
        chosen = next((val for pair, val in agreeing if pair == preferred), agreeing[0][1])
        confidence = 0.95
    elif len(angles) >= 2 and (max(angles) - min(angles)) < 0.35:
        chosen = float(np.median(angles))
        confidence = 0.80
    else:
        chosen = 0.0
        confidence = 0.25

    return chosen, confidence, tuple(positions)


def _refine_inward_edges(
    gray: np.ndarray,
    bounds: tuple[float, float, float, float],
    angle: float,
) -> tuple[tuple[float, float, float, float], list[int]]:
    """Step slightly inward on sides with weak texture transition (e.g. outer film rim)."""
    aligned = _rotate(gray, angle)
    gx, gy = _gradients(aligned)
    noise = max(2.0, float(np.median(np.abs(gx)) + np.median(np.abs(gy))))
    cache = (gx, gy, noise)
    result = list(bounds)
    changed: list[int] = []
    for side, index, direction in ((0, 0, 1), (1, 2, -1), (2, 1, 1), (3, 3, -1)):
        initial = _boundary_evidence(aligned, tuple(result), cache)
        if initial["texture_transition"][side] > 0.3:
            continue

        def _score(ev: dict) -> float:
            return math.log1p(min(ev["strengths"][side], 20.0)) + 1.5 * ev["texture_transition"][side]

        best = _score(initial)
        choice = None
        span = (result[2] - result[0]) if side < 2 else (result[3] - result[1])
        for offset in np.arange(3, min(65, span * 0.06), 3):
            candidate = result.copy()
            candidate[index] += direction * offset
            ev = _boundary_evidence(aligned, tuple(candidate), cache)
            if ev["continuity"][side] < 0.75 or ev["texture_transition"][side] < 0.5:
                continue
            value = _score(ev)
            if value > best + 0.8:
                best = value
                choice = candidate
        if choice is not None:
            result = choice
            changed.append(side)
    return tuple(float(v) for v in result), changed


def _measure_inner_edge_foot(
    gray_raw: np.ndarray,
    bounds: tuple[float, float, float, float],
    angle: float,
    polarity: float,
    snapped: np.ndarray,
) -> tuple[float, float, float, float]:
    """Step each snapped edge from its 50% gradient peak to the inner foot of its optical feather."""
    aligned = _rotate(gray_raw, angle)
    h, w = aligned.shape
    l, t, r, b = bounds
    gx = cv2.Sobel(aligned, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(aligned, cv2.CV_32F, 0, 1, ksize=3)
    out = [l, t, r, b]
    specs = [
        (0, l, False, polarity, 1),
        (2, r, False, -polarity, -1),
        (1, t, True, polarity, 1),
        (3, b, True, -polarity, -1),
    ]
    for b_idx, pos, is_h, sign, inward_dir in specs:
        if not snapped[b_idx]:
            continue
        span = (r - l) if not is_h else (b - t)
        along_span = (b - t) if not is_h else (r - l)
        if span < 20 or along_span < 20:
            continue
        along = np.linspace(
            (t if not is_h else l) + 0.12 * along_span,
            (b if not is_h else r) - 0.12 * along_span,
            80,
        )
        offs = np.arange(-3, 11)
        prof = np.empty(len(offs), dtype=np.float32)
        for k, o in enumerate(offs):
            c = np.clip(np.rint(pos + inward_dir * o), 0, (h if is_h else w) - 1).astype(int)
            a = np.clip(np.rint(along), 0, (w if is_h else h) - 1).astype(int)
            vals = (gy[c, a] if is_h else gx[a, c]) * sign
            prof[k] = float(np.median(vals))

        near = (offs >= -2) & (offs <= 2)
        peak_i = int(np.where(near)[0][np.argmax(prof[near])])
        peak_v = float(prof[peak_i])
        if peak_v <= 10.0:
            continue
        thresh = 0.10 * peak_v
        step = 0.0
        for j in range(peak_i + 1, len(prof)):
            if float(prof[j]) <= thresh:
                prev_v, curr_v = float(prof[j - 1]), float(prof[j])
                frac = (prev_v - thresh) / max(prev_v - curr_v, 1e-6)
                step = float(offs[j - 1] + np.clip(frac, 0.0, 1.0))
                break
        step = float(np.clip(step, 0.0, min(6.0, span * 0.010)))
        out[b_idx] = pos + inward_dir * step

    if out[2] <= out[0] + 4 or out[3] <= out[1] + 4:
        return bounds
    return tuple(float(v) for v in out)


def refine_frame_edges(
    rgb: np.ndarray,
    frame: dict,
    *,
    max_angle: float = 8.0,
) -> dict:
    """Snap each well-supported side of a Stage-1 frame box onto the physical film edge."""
    h, w = rgb.shape[:2]
    gray_raw = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray_raw)
    init_bounds = frame["bounds"]
    init_angle = float(np.clip(frame["angle"], -max_angle, max_angle))

    aligned = _rotate(gray, init_angle)
    ev = _boundary_evidence(aligned, init_bounds)
    polarity = ev["polarity"]

    traced_angle, angle_conf, _ = _trace_edges(gray, init_bounds, init_angle, polarity, band_fraction=0.026)
    if angle_conf >= 0.8 and abs(traced_angle - init_angle) <= 2.5:
        final_angle = float(np.clip(traced_angle, -max_angle, max_angle))
    else:
        final_angle = init_angle
        angle_conf = max(angle_conf, 0.5)

    _, _, pos2 = _trace_edges(gray, init_bounds, final_angle, polarity, band_fraction=0.026)
    pl, pr, pt, pb = pos2
    proposed = np.array([pl, pt, pr, pb], dtype=np.float64)
    original = np.array(init_bounds, dtype=np.float64)
    if abs(final_angle - init_angle) > 1e-4:
        original = np.array(_bounds_at_angle(init_bounds, (h, w), init_angle, final_angle), dtype=np.float64)

    aligned_final = _rotate(gray, final_angle)
    ev_prop = _boundary_evidence(aligned_final, tuple(proposed))
    signed = _signed_edge_support(aligned_final, tuple(proposed), polarity)
    support = np.minimum(ev_prop["continuity"], signed)[[0, 2, 1, 3]]
    delta_frac = np.abs(proposed - original) / np.array([w, h, w, h], dtype=np.float64)
    snap = (delta_frac < 0.026) & (support >= 0.65)
    blended = np.where(snap, proposed, original)
    if blended[2] <= blended[0] + 4 or blended[3] <= blended[1] + 4:
        blended = original
        snap = np.array([False, False, False, False])

    bounds_t = _measure_inner_edge_foot(gray_raw, tuple(float(v) for v in blended), final_angle, polarity, snap)
    inv_m = cv2.invertAffineTransform(cv2.getRotationMatrix2D((w / 2.0, h / 2.0), final_angle, 1.0))
    l, t, r, b = bounds_t
    corners = cv2.transform(np.array([[[l, t], [r, t], [r, b], [l, b]]], dtype=np.float32), inv_m)[0]

    return {
        "bounds": bounds_t,
        "angle": final_angle,
        "angle_confidence": float(angle_conf),
        "corners": corners,
        "snapped_sides": snap.tolist(),
        "support": [round(float(v), 3) for v in support],
        "polarity": float(polarity),
        "shape": (h, w),
        "aspect": (r - l) / max(b - t, 1e-6),
        "confidence": float(frame["confidence"]),
        "area_frac": float(frame["area_frac"]),
    }


def apply_roll_consensus(
    results: list[dict | None],
    load_rgb: Callable[[int], np.ndarray],
) -> tuple[list[dict | None], dict]:
    """Optional zero-config roll consensus across a consistent batch of scans.

    Only activates when >= 4 fully-snapped frames (>= 30% of non-blank frames) agree
    tightly on one physical footprint, leaving mixed-format folders untouched while
    rescuing frames with dark edges, flare, or bright windows touching the frame border.
    """
    non_blank = [r for r in results if r is not None]
    anchors = [r for r in non_blank if sum(r.get("snapped_sides") or []) == 4]
    if len(anchors) < 4 or len(anchors) < 0.30 * max(len(non_blank), 1):
        return results, {
            "active": False,
            "reason": "insufficient_anchors",
            "anchors": len(anchors),
            "non_blank": len(non_blank),
        }

    def _geom(r: dict):
        l, t, r_x, b = r["bounds"]
        h, w = r["shape"]
        bw, bh = max(r_x - l, 1.0), max(b - t, 1.0)
        return bw / w, bh / h, bw / bh, l / w, t / h, r_x / w, b / h

    g = np.array([_geom(a) for a in anchors], dtype=np.float64)
    med_nw, med_nh, med_ratio = [float(np.median(g[:, k])) for k in range(3)]
    inlier_mask = (
        (np.abs(g[:, 2] / med_ratio - 1.0) <= 0.04)
        & (np.abs(g[:, 0] / med_nw - 1.0) <= 0.08)
        & (np.abs(g[:, 1] / med_nh - 1.0) <= 0.08)
    )
    inliers = g[inlier_mask]
    inlier_frac = float(inlier_mask.mean())
    if len(inliers) < 4 or inlier_frac < 0.70:
        return results, {
            "active": False,
            "reason": "mixed_folder",
            "anchors": len(anchors),
            "inliers": int(len(inliers)),
            "inlier_frac": round(inlier_frac, 3),
        }

    roll_nw, roll_nh, roll_ratio, roll_l, roll_t, roll_r, roll_b = [
        float(np.median(inliers[:, k])) for k in range(7)
    ]
    pos_iqr = [float(np.percentile(inliers[:, k], 75) - np.percentile(inliers[:, k], 25)) for k in range(3, 7)]
    fixed_holder = max(pos_iqr) < 0.04

    updated: list[dict | None] = []
    rescued_count = 0
    for idx, res in enumerate(results):
        if res is None:
            updated.append(None)
            continue

        l, t, r_x, b = res["bounds"]
        h, w = res["shape"]
        ang = res["angle"]
        pol = res["polarity"]
        snapped = list(res["snapped_sides"])
        support = list(res["support"])
        bw, bh = max(r_x - l, 1.0), max(b - t, 1.0)
        nw, nh, ratio = bw / w, bh / h, bw / bh

        ratio_err = abs(ratio / roll_ratio - 1.0)
        nw_err = abs(nw / roll_nw - 1.0)
        nh_err = abs(nh / roll_nh - 1.0)
        if sum(snapped) == 4 or (ratio_err <= 0.012 and nw_err <= 0.025 and nh_err <= 0.025):
            updated.append(res)
            continue

        new_bounds = [l, t, r_x, b]
        rescued_sides: list[int] = []
        if nh_err <= 0.045 and (nw_err > 0.015 or ratio_err > 0.012):
            if snapped[0] != snapped[2]:
                culprit = 0 if not snapped[0] else 2
            elif support[0] != support[2]:
                culprit = 0 if support[0] < support[2] else 2
            else:
                culprit = 0 if abs(l / w - roll_l) > abs(r_x / w - roll_r) else 2
            target_w = bh * roll_ratio
            if culprit == 0:
                new_bounds[0] = float(np.clip(r_x - target_w, 0.0, r_x - 8.0))
            else:
                new_bounds[2] = float(np.clip(l + target_w, l + 8.0, float(w)))
            rescued_sides.append(culprit)
        elif nw_err <= 0.045 and (nh_err > 0.015 or ratio_err > 0.012):
            if snapped[1] != snapped[3]:
                culprit = 1 if not snapped[1] else 3
            elif support[1] != support[3]:
                culprit = 1 if support[1] < support[3] else 3
            else:
                culprit = 1 if abs(t / h - roll_t) > abs(b / h - roll_b) else 3
            target_h = bw / roll_ratio
            if culprit == 1:
                new_bounds[1] = float(np.clip(b - target_h, 0.0, b - 8.0))
            else:
                new_bounds[3] = float(np.clip(t + target_h, t + 8.0, float(h)))
            rescued_sides.append(culprit)
        elif fixed_holder:
            roll_px = [roll_l * w, roll_t * h, roll_r * w, roll_b * h]
            for s in range(4):
                if not snapped[s]:
                    new_bounds[s] = roll_px[s]
                    rescued_sides.append(s)

        if not rescued_sides or new_bounds[2] <= new_bounds[0] + 8 or new_bounds[3] <= new_bounds[1] + 8:
            updated.append(res)
            continue

        rgb = load_rgb(idx)
        gray_raw = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray_raw)
        prop_t = tuple(float(v) for v in new_bounds)
        _, _, pos_r = _trace_edges(gray, prop_t, ang, pol, band_fraction=0.032)
        pl, pr, pt, pb = pos_r
        traced_arr = [pl, pt, pr, pb]
        aligned_f = _rotate(gray, ang)
        ev_r = _boundary_evidence(aligned_f, (pl, pt, pr, pb))
        sig_r = _signed_edge_support(aligned_f, (pl, pt, pr, pb), pol)
        sup_r = np.minimum(ev_r["continuity"], sig_r)[[0, 2, 1, 3]]
        dims = [w, h, w, h]

        snap_rescued = np.array([False, False, False, False])
        for s in rescued_sides:
            if abs(traced_arr[s] - new_bounds[s]) / dims[s] < 0.032 and sup_r[s] >= 0.55:
                new_bounds[s] = float(traced_arr[s])
                snap_rescued[s] = True
                snapped[s] = True

        if not np.all(snap_rescued[rescued_sides]):
            inward_b, changed_sides = _refine_inward_edges(gray, tuple(float(v) for v in new_bounds), ang)
            side_to_bidx = {0: 0, 1: 2, 2: 1, 3: 3}
            for cs in changed_sides:
                bidx = side_to_bidx[cs]
                if bidx in rescued_sides and not snap_rescued[bidx]:
                    new_bounds[bidx] = float(inward_b[bidx])
                    snap_rescued[bidx] = True

        final_bounds = _measure_inner_edge_foot(
            gray_raw, tuple(float(v) for v in new_bounds), ang, pol, snap_rescued
        )
        inv_m = cv2.invertAffineTransform(cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0))
        fl, ft, fr, fb = final_bounds
        corners = cv2.transform(np.array([[[fl, ft], [fr, ft], [fr, fb], [fl, fb]]], dtype=np.float32), inv_m)[0]
        rescued_count += 1
        updated.append({
            **res,
            "bounds": final_bounds,
            "corners": corners,
            "snapped_sides": snapped,
            "roll_rescued_sides": rescued_sides,
            "aspect": (fr - fl) / max(fb - ft, 1e-6),
        })

    return updated, {
        "active": True,
        "anchors": len(anchors),
        "inliers": int(len(inliers)),
        "inlier_frac": round(inlier_frac, 3),
        "roll_ratio": round(roll_ratio, 4),
        "fixed_holder": fixed_holder,
        "rescued_frames": rescued_count,
    }
