#!/usr/bin/env python3
"""Physically grounded, domain-randomized synthetic film-scan generator.

Produces convincing backlit camera/flatbed film-negative scans across 35mm and
120 medium formats (645, 6x6, 6x7, 6x9) with exact 4-class segmentation masks
and corner geometry for training a lightweight frame-localization model.

Classes (uint8 mask):
  0 = holder / bare light-table background outside film strip
  1 = film rebate, inter-frame gaps, edge markings, sprocket holes
  2 = neighboring exposed frames on the same film strip
  3 = primary exposed photograph (target)

Standalone procedural data generator with zero external project dependencies.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import random
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Nominal physical geometry (mm). Random per-sample aperture jitter is applied
# during rendering so the model does not overfit exact nominal ratios.
FORMATS = {
    "35mm":       {"gate": (36.0, 24.0),  "strip_w": 35.0,  "pitch": 38.0,  "perforated": True},
    "half_frame": {"gate": (18.0, 24.0),  "strip_w": 35.0,  "pitch": 19.0,  "perforated": True},
    "xpan":       {"gate": (65.0, 24.0),  "strip_w": 35.0,  "pitch": 67.5,  "perforated": True},
    "645":        {"gate": (42.0, 56.0),  "strip_w": 61.5,  "pitch": 45.0,  "perforated": False},
    "66":         {"gate": (56.0, 56.0),  "strip_w": 61.5,  "pitch": 60.0,  "perforated": False},
    "67":         {"gate": (69.0, 56.0),  "strip_w": 61.5,  "pitch": 73.0,  "perforated": False},
    "69":         {"gate": (84.0, 56.0),  "strip_w": 61.5,  "pitch": 88.0,  "perforated": False},
    "612":        {"gate": (112.0, 56.0), "strip_w": 61.5,  "pitch": 118.0, "perforated": False},
    "4x5":        {"gate": (120.0, 96.0), "strip_w": 127.0, "pitch": 200.0, "perforated": False, "single_sheet": True},
}

EDGE_LABELS_C41 = [
    "KODAK PORTRA 400",
    "KODAK GOLD 200",
    "KODAK ULTRAMAX 400",
    "KODAK EKTAR 100",
    "FUJI PRO 400H",
    "FUJICOLOR C200",
    "CINESTILL 800T",
    "KODAK 500T 5219",
]
EDGE_LABELS_BW = [
    "ILFORD HP5 PLUS 400",
    "ILFORD FP4 PLUS",
    "ILFORD DELTA 400",
    "KODAK 400TX",
    "KODAK 400TMY-2",
    "FOMAPAN 400",
    "ACROS 100 II",
]
MOUNT_LABELS = [
    ("KODACHROME", "TRANSPARENCY", "PROCESSED BY KODAK"),
    ("EKTACHROME", "COLOR SLIDE", "MADE IN USA"),
    ("KODACHROME", "DUPLICATE", "MADE BY KODAK"),
    ("AGFACHROME", "COLOR SLIDE", "AGFA-GEVAERT"),
    ("FUJICHROME", "TRANSPARENCY", "FUJI PHOTO FILM"),
    ("ANSCOCHROME", "COLOR SLIDE", "PROCESSED BY ANSCO"),
    ("COLOR SLIDE", "35MM MOUNT", "PAT. PENDING"),
]
HANDWRITING_SNIPPETS = [
    "Humphreys Basin 1968",
    "Chicago Aug 72",
    "Grand Canyon #14",
    "Rome - Summer 64",
    "Mom & Dad Xmas",
    "Alps Trip Roll 3",
    "Maine Coast Jul 71",
    "Yellowstone 1966",
]


def _load_rgb_fit(path: Path, target_w: int, target_h: int, rng: np.random.Generator) -> np.ndarray:
    """Load an interior photo and crop/resize to aperture without distortion."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read photo: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if rng.random() < 0.5:
        img = np.ascontiguousarray(img[:, ::-1])
    h, w = img.shape[:2]
    target_aspect = target_w / max(target_h, 1)
    src_aspect = w / max(h, 1)
    if src_aspect > target_aspect:
        new_w = max(2, int(round(h * target_aspect)))
        x0 = int(rng.integers(0, max(1, w - new_w + 1)))
        crop = img[:, x0:x0 + new_w]
    else:
        new_h = max(2, int(round(w / target_aspect)))
        y0 = int(rng.integers(0, max(1, h - new_h + 1)))
        crop = img[y0:y0 + new_h, :]
    resized = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 255.0


def _rounded_rect_sdf(u: np.ndarray, v: np.ndarray, hw: float, hh: float, radius: float) -> np.ndarray:
    """Signed distance (negative inside, positive outside) to rounded rectangle."""
    r = min(max(radius, 0.0), hw * 0.4, hh * 0.4)
    qx = np.abs(u) - (hw - r)
    qy = np.abs(v) - (hh - r)
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside - r


def _soft_box(u: np.ndarray, v: np.ndarray, hw: float, hh: float, radius: float, softness: float) -> np.ndarray:
    sdf = _rounded_rect_sdf(u, v, hw, hh, radius)
    return np.clip(0.5 - sdf / max(softness, 1e-4), 0.0, 1.0).astype(np.float32)


def _sample_photo_in_frame(
    photo: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    fw: float,
    fh: float,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Bilinear sample photo RGB onto (eu, ev) frame-local mm coordinates."""
    th, tw = photo.shape[:2]
    out = np.zeros((*eu.shape, 3), dtype=np.float32)
    if not np.any(valid_mask):
        return out
    map_x = ((eu[valid_mask] / fw + 0.5) * (tw - 1)).astype(np.float32)
    map_y = ((ev[valid_mask] / fh + 0.5) * (th - 1)).astype(np.float32)
    np.clip(map_x, 0.0, tw - 1.001, out=map_x)
    np.clip(map_y, 0.0, th - 1.001, out=map_y)
    x0 = map_x.astype(np.int32)
    y0 = map_y.astype(np.int32)
    x1 = np.minimum(x0 + 1, tw - 1)
    y1 = np.minimum(y0 + 1, th - 1)
    fx = (map_x - x0)[:, None]
    fy = (map_y - y0)[:, None]
    top = photo[y0, x0] * (1.0 - fx) + photo[y0, x1] * fx
    bot = photo[y1, x0] * (1.0 - fx) + photo[y1, x1] * fx
    out[valid_mask] = top * (1.0 - fy) + bot * fy
    return out


def _render_edge_markings(
    u: np.ndarray,
    v: np.ndarray,
    strip_w: float,
    fh: float,
    pitch: float,
    stock: str,
    perforated: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Render realistic dense film-edge text, arrows, frame numbers, and DX ticks."""
    h, w = u.shape
    # Render in a lightweight strip-local texture (mm coords mapped to px)
    u_min, u_max = float(u.min()), float(u.max())
    v_min, v_max = float(v.min()), float(v.max())
    # Only draw if top or bottom rebate is visible
    rebate_inner = fh * 0.5 + 0.35
    rebate_outer = strip_w * 0.5 - 0.35
    if rebate_outer - rebate_inner < 0.8:
        return np.zeros((h, w), dtype=np.float32)

    # Coarse strip texture at 6 px/mm
    ppm = 6.0
    span_u = max(10.0, min(260.0, u_max - u_min + 4.0))
    span_v = strip_w
    tw = int(round(span_u * ppm))
    th = int(round(span_v * ppm))
    if tw < 32 or th < 32:
        return np.zeros((h, w), dtype=np.float32)

    canvas = Image.new("L", (tw, th), 0)
    draw = ImageDraw.Draw(canvas)
    try:
        font_sz = max(7, int(round((1.55 if perforated else 1.7) * ppm)))
        font = ImageFont.load_default(size=font_sz)
    except TypeError:
        font = ImageFont.load_default()

    label = str(rng.choice(EDGE_LABELS_BW if stock == "bw" else EDGE_LABELS_C41))
    frame_base = int(rng.integers(1, 34))
    phase_u = float(rng.uniform(-pitch * 0.4, pitch * 0.4))

    # Y positions in mm relative to strip center
    if perforated:
        # 35mm text sits near outer edge outside sprockets or between sprockets
        top_y_mm = -strip_w * 0.5 + 1.05
        bot_y_mm = strip_w * 0.5 - 2.35
    else:
        top_y_mm = -(fh * 0.5 + (strip_w * 0.5 - fh * 0.5) * 0.52)
        bot_y_mm = +(fh * 0.5 + (strip_w * 0.5 - fh * 0.5) * 0.18)

    u_origin = u_min - 2.0
    v_origin = -strip_w * 0.5

    def to_px(um: float, vm: float) -> tuple[int, int]:
        return int(round((um - u_origin) * ppm)), int(round((vm - v_origin) * ppm))

    start_k = int(math.floor((u_min - phase_u) / pitch)) - 1
    end_k = int(math.ceil((u_max - phase_u) / pitch)) + 1
    for k in range(start_k, end_k + 1):
        base_u = phase_u + k * pitch
        fn = max(1, (frame_base + k) % 36 + 1)
        tx, ty = to_px(base_u - pitch * 0.35, top_y_mm)
        draw.text((tx, ty), f"{fn}   {fn}A   {label}", fill=230, font=font)
        bx, by = to_px(base_u - pitch * 0.30, bot_y_mm)
        draw.text((bx, by), f"{label}   {fn}A", fill=220, font=font)
        # Small DX barcode ticks on 35mm
        if perforated and rng.random() < 0.7:
            for tick in range(8):
                if rng.random() < 0.55:
                    x0, y0 = to_px(base_u + tick * 1.4, bot_y_mm + 0.2)
                    x1, y1 = to_px(base_u + tick * 1.4 + 0.7, bot_y_mm + 1.3)
                    draw.rectangle((x0, y0, x1, y1), fill=210)

    tex = np.asarray(canvas, dtype=np.float32) / 255.0
    tex = cv2.GaussianBlur(tex, (3, 3), 0.6)
    mx = ((u - u_origin) * ppm).astype(np.float32)
    my = ((v - v_origin) * ppm).astype(np.float32)
    sampled = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    # Restrict markings strictly to rebate area outside exposures
    in_rebate = (np.abs(v) > fh * 0.5 + 0.2) & (np.abs(v) < strip_w * 0.5 - 0.15)
    return sampled * in_rebate.astype(np.float32)


def _photometry_to_emulsion(
    scene_rgb: np.ndarray,
    stock: str,
    base_rgb: np.ndarray,
    rng: np.random.Generator,
    mode: str,
) -> np.ndarray:
    """Convert positive linear-ish RGB [0, 1] into realistic film transmission."""
    # Optional scene-level dark-edge / bright-wall / doorway-trap / vanishing-edge manipulation
    s = scene_rgb.copy()
    h, w = s.shape[:2]
    edge_aug = rng.random()
    if edge_aug < 0.22:
        # Soft ramp darkening one edge of positive scene -> negative fades smoothly into rebate
        side = int(rng.integers(0, 4))
        depth = float(rng.uniform(0.08, 0.28))
        strength = float(rng.uniform(0.55, 0.96))
        if side == 0:
            ramp = np.clip(np.linspace(0, 1, w)[None, :] / depth, 0, 1)
        elif side == 1:
            ramp = np.clip(np.linspace(1, 0, w)[None, :] / depth, 0, 1)
        elif side == 2:
            ramp = np.clip(np.linspace(0, 1, h)[:, None] / depth, 0, 1)
        else:
            ramp = np.clip(np.linspace(1, 0, h)[:, None] / depth, 0, 1)
        s *= (1.0 - strength * (1.0 - ramp))[..., None]
    elif edge_aug < 0.46:
        # Sharp architectural doorway / white-wall / window / burned-edge strip touching 1 edge!
        # In negative film, low positive luminance (0..0.06) becomes bright clear base matching rebate,
        # while high positive luminance (0.88..1.0) becomes pitch black matching a dark holder/leader.
        side = int(rng.integers(0, 4))
        strip_frac = float(rng.uniform(0.05, 0.20))
        is_clear_strip = rng.random() < 0.72  # clear-base white wall/doorway trap is most common!
        target_val = float(rng.uniform(0.0, 0.055)) if is_clear_strip else float(rng.uniform(0.88, 1.0))
        blend = float(rng.uniform(0.75, 0.98))
        soft_px = max(1, int(rng.integers(1, 5)))
        if side == 0:
            cut = max(2, int(round(w * strip_frac)))
            alpha = np.clip((cut - np.arange(w)[None, :]) / soft_px, 0.0, 1.0)
        elif side == 1:
            cut = max(2, int(round(w * (1.0 - strip_frac))))
            alpha = np.clip((np.arange(w)[None, :] - cut) / soft_px, 0.0, 1.0)
        elif side == 2:
            cut = max(2, int(round(h * strip_frac)))
            alpha = np.clip((cut - np.arange(h)[:, None]) / soft_px, 0.0, 1.0)
        else:
            cut = max(2, int(round(h * (1.0 - strip_frac))))
            alpha = np.clip((np.arange(h)[:, None] - cut) / soft_px, 0.0, 1.0)
        m = (alpha * blend).astype(np.float32)[..., None]
        s = s * (1.0 - m) + target_val * m
    elif stock != "slide" and edge_aug < 0.44:
        # Realistic overcast bright sky gradient across top 16-36% of negative scene
        # (retains organic cloud/detail modulation so it NEVER mimics flat cardboard/rebate!).
        sky_frac = float(rng.uniform(0.16, 0.36))
        sky_cut = max(4, int(round(h * sky_frac)))
        grad_h = max(4, int(round(h * float(rng.uniform(0.03, 0.09)))))
        yy = np.arange(h, dtype=np.float32)[:, None]
        alpha = np.clip((sky_cut - yy) / grad_h, 0.0, 1.0)
        # Subtle vertical luminance falloff + soft cloud wisps so sky keeps natural variation
        cloud = cv2.GaussianBlur(rng.normal(0.0, 0.06, (max(8, h // 10), max(8, w // 10))).astype(np.float32), (5, 5), 1.5)
        cloud = cv2.resize(cloud, (w, h), interpolation=cv2.INTER_LINEAR)
        sky_grad = np.linspace(0.95, 0.80, h, dtype=np.float32)[:, None]
        sky_rgb = np.clip((sky_grad + cloud)[..., None] * np.array([
            float(rng.uniform(0.92, 1.00)),
            float(rng.uniform(0.94, 1.00)),
            float(rng.uniform(0.95, 1.02)),
        ], dtype=np.float32)[None, None, :], 0.65, 1.0)
        blend = float(rng.uniform(0.45, 0.74))
        m = (alpha * blend)[..., None]
        s = s * (1.0 - m) + sky_rgb * m

    # Linearize roughly
    lin = np.power(np.clip(s, 0.0, 1.0), float(rng.uniform(1.8, 2.4)))

    if stock == "slide":
        # Positive E-6 / Kodachrome transparency: bright scene -> high transmission!
        # Cover rich saturated slides, vintage slightly faded/cool/warm slides, and dark-edge scenes.
        gamma = float(rng.uniform(0.75, 1.25))
        gain = float(rng.uniform(0.84, 1.12))
        lift = float(rng.uniform(0.0, 0.08))  # subtle vintage faded shadow lift
        cast = np.array([
            float(rng.uniform(0.90, 1.10)),
            float(rng.uniform(0.92, 1.08)),
            float(rng.uniform(0.88, 1.16)),  # occasional vintage blue/magenta shift
        ], dtype=np.float32)
        trans = np.clip((lift + np.power(lin, 1.0 / (2.2 * gamma)) * (1.0 - lift)) * gain * cast[None, None, :], 0.012, 0.99)
        return trans.astype(np.float32)

    if stock == "bw":
        weights = np.array([
            float(rng.uniform(0.15, 0.35)),
            float(rng.uniform(0.50, 0.72)),
            float(rng.uniform(0.05, 0.22)),
        ], dtype=np.float32)
        weights /= weights.sum()
        lum = np.sum(lin * weights[None, None, :], axis=2, keepdims=True)
        lin = np.repeat(lum, 3, axis=2)

    # Nonlinear H&D sensitometric density model:
    # thin = low exposure_gain (dark scene melts into film base!)
    # normal = balanced density
    # dense = high fog + high gain
    if mode == "thin":
        exp_gain = float(rng.uniform(1.2, 3.2))
        gamma = float(rng.uniform(0.55, 0.90))
        fog = float(rng.uniform(0.0, 0.06))
    elif mode == "dense":
        exp_gain = float(rng.uniform(10.0, 22.0))
        gamma = float(rng.uniform(1.10, 1.60))
        fog = float(rng.uniform(0.20, 0.55))
    else:
        exp_gain = float(rng.uniform(4.0, 12.0))
        gamma = float(rng.uniform(0.80, 1.30))
        fog = float(rng.uniform(0.02, 0.16))

    # Channel-specific gamma & mild C-41 dye cross-talk
    if stock == "c41":
        ch_gamma = np.array([
            gamma * float(rng.uniform(0.90, 1.12)),
            gamma * float(rng.uniform(0.92, 1.10)),
            gamma * float(rng.uniform(0.88, 1.14)),
        ], dtype=np.float32)
        # Mild dye crosstalk matrix
        crosstalk = np.array([
            [1.0, 0.08, 0.03],
            [0.05, 1.0, 0.06],
            [0.02, 0.07, 1.0],
        ], dtype=np.float32)
        crosstalk /= crosstalk.sum(axis=1, keepdims=True)
        lin_mix = lin @ crosstalk.T
        density = fog + ch_gamma[None, None, :] * np.log1p(exp_gain * lin_mix)
    else:
        density = fog + gamma * np.log1p(exp_gain * lin)

    # Beer-Lambert optical transmission through film base + emulsion dye/silver
    trans = base_rgb[None, None, :] * np.exp(-np.clip(density, 0.0, 4.5))
    return trans.astype(np.float32)


def _holder_texture(h: int, w: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Create realistic holder/surface appearance (never just flat 0.006)."""
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    nx, ny = xx / max(w, 1), yy / max(h, 1)

    if kind == "bare_lightpad":
        # Bright backlit diffuser outside the film strip!
        tint = np.array([
            float(rng.uniform(0.90, 1.02)),
            float(rng.uniform(0.90, 1.00)),
            float(rng.uniform(0.86, 1.02)),
        ], dtype=np.float32)
        base = float(rng.uniform(0.86, 0.99)) * tint
        grad = 1.0 + float(rng.uniform(-0.07, 0.07)) * (nx - 0.5) + float(rng.uniform(-0.07, 0.07)) * (ny - 0.5)
        surf = np.clip(base[None, None, :] * grad[..., None], 0.0, 1.0)
        return surf.astype(np.float32)

    if kind == "cardboard_mount":
        # Strictly warm cream / ivory / tan / kraft / brown / amber cardboard mounts
        # (never black or neutral cool-gray, so zero collision with black negative holders or gray bokeh!)
        palette_roll = rng.random()
        if palette_roll < 0.36:
            # Bright cream / off-white / ivory Kodachrome cardboard
            base_c = np.array([
                float(rng.uniform(0.78, 0.96)),
                float(rng.uniform(0.68, 0.87)),
                float(rng.uniform(0.50, 0.72)),
            ], dtype=np.float32)
        elif palette_roll < 0.74:
            # Warm tan / kraft / ochre / brown cardboard (the C-41 lookalike trap!)
            r_c = float(rng.uniform(0.42, 0.84))
            g_c = r_c * float(rng.uniform(0.62, 0.82))
            b_c = r_c * float(rng.uniform(0.32, 0.58))
            base_c = np.array([r_c, g_c, b_c], dtype=np.float32)
        else:
            # Translucent backlit warm-orange / dark-amber glowing cardboard
            r_c = float(rng.uniform(0.32, 0.78))
            g_c = r_c * float(rng.uniform(0.42, 0.68))
            b_c = r_c * float(rng.uniform(0.14, 0.38))
            base_c = np.array([r_c, g_c, b_c], dtype=np.float32)

        grad = 1.0 + float(rng.uniform(-0.22, 0.22)) * (nx - 0.5) + float(rng.uniform(-0.22, 0.22)) * (ny - 0.5)
        coarse = cv2.GaussianBlur(rng.normal(0.0, 0.022, (max(8, h // 6), max(8, w // 6))).astype(np.float32), (5, 5), 1.4)
        coarse = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_LINEAR)
        fibers = rng.normal(0.0, 0.016, (h, w)).astype(np.float32)
        surf = np.clip(base_c[None, None, :] * grad[..., None] + (coarse + fibers)[..., None], 0.04, 0.99)
        return surf.astype(np.float32)

    if kind == "plastic_mount":
        # Dark matte plastic or off-white/gray Gepe/Kodak slide mounts
        if rng.random() < 0.55:
            lvl = float(rng.uniform(0.02, 0.14))
        else:
            lvl = float(rng.uniform(0.65, 0.92))
        tint = np.array([
            lvl * float(rng.uniform(0.94, 1.06)),
            lvl * float(rng.uniform(0.95, 1.05)),
            lvl * float(rng.uniform(0.94, 1.08)),
        ], dtype=np.float32)
        sheen = 1.0 + float(rng.uniform(-0.25, 0.25)) * (nx - 0.5) + float(rng.uniform(-0.25, 0.25)) * (ny - 0.5)
        fine = rng.normal(0.0, 0.008, (h, w)).astype(np.float32)
        return np.clip(tint[None, None, :] * sheen[..., None] + fine[..., None], 0.0, 0.98).astype(np.float32)

    if kind == "scanner_tight_black":
        # Dedicated film scanner (Plustek OpticFilm, Nikon Coolscan, SilverFast):
        # dead-flat jet-black opaque carrier mask (very low luminance, subtle sensor noise)
        level = float(rng.uniform(0.002, 0.032))
        tint = np.array([level, level * float(rng.uniform(0.96, 1.04)), level * float(rng.uniform(0.96, 1.06))], dtype=np.float32)
        noise = rng.normal(0.0, 0.004, (h, w, 1)).astype(np.float32)
        return np.clip(tint[None, None, :] + noise, 0.0, 0.15).astype(np.float32)

    if kind == "epson_flatbed_tray":
        # Real Epson V550/V600/V700/V800/V850 molded charcoal-black plastic tray rails
        # with pebbled texture and longitudinal molded grooves/ribs!
        level = float(rng.uniform(0.05, 0.17))
        tint = np.array([
            level * float(rng.uniform(0.94, 1.06)),
            level * float(rng.uniform(0.94, 1.06)),
            level * float(rng.uniform(0.94, 1.08)),
        ], dtype=np.float32)
        # Longitudinal molded plastic channels/ribs along x (and subtle across y)
        ribs = np.zeros((h, w), dtype=np.float32)
        for _ in range(int(rng.integers(4, 10))):
            pos = float(rng.uniform(0.02, 0.98))
            rw = float(rng.uniform(0.006, 0.035))
            amp = float(rng.uniform(-0.055, 0.065))
            if rng.random() < 0.78:
                ribs += amp * np.exp(-0.5 * ((nx - pos) / rw) ** 2)
            else:
                ribs += amp * np.exp(-0.5 * ((ny - pos) / rw) ** 2)
        # Crisp stepped molded ridge lines
        for _ in range(int(rng.integers(2, 6))):
            px_x = int(rng.integers(max(1, int(w * 0.03)), max(2, int(w * 0.97))))
            bw = int(rng.integers(2, max(3, w // 90)))
            step = float(rng.uniform(-0.04, 0.05))
            ribs[:, max(0, px_x - bw):min(w, px_x + bw)] += step
        pebble = rng.normal(0.0, float(rng.uniform(0.012, 0.026)), (h, w)).astype(np.float32)
        sheen = 1.0 + float(rng.uniform(-0.22, 0.22)) * (nx - 0.5) + float(rng.uniform(-0.22, 0.22)) * (ny - 0.5)
        surf = np.clip(tint[None, None, :] * sheen[..., None] + (ribs + pebble)[..., None], 0.005, 0.36)
        return surf.astype(np.float32)

    if kind == "flatbed_tray":
        level = float(rng.uniform(0.05, 0.16))
        tint = np.array([
            level * float(rng.uniform(0.92, 1.08)),
            level * float(rng.uniform(0.92, 1.08)),
            level * float(rng.uniform(0.92, 1.12)),
        ], dtype=np.float32)
    elif kind == "glossy_metal":
        level = float(rng.uniform(0.03, 0.12))
        tint = np.array([level, level * 1.02, level * 1.06], dtype=np.float32)
    else:
        level = float(rng.uniform(0.005, 0.045))
        tint = np.array([
            level * float(rng.uniform(0.9, 1.1)),
            level * float(rng.uniform(0.9, 1.1)),
            level * float(rng.uniform(0.9, 1.15)),
        ], dtype=np.float32)

    # Subtle directional reflection + fine surface texture
    sheen = 1.0 + float(rng.uniform(-0.35, 0.35)) * (nx - 0.5) + float(rng.uniform(-0.35, 0.35)) * (ny - 0.5)
    fine = cv2.GaussianBlur(rng.normal(0.0, 0.012, (h // 4, w // 4)).astype(np.float32), (5, 5), 1.2)
    fine = cv2.resize(fine, (w, h), interpolation=cv2.INTER_LINEAR)
    surf = np.clip(tint[None, None, :] * sheen[..., None] + fine[..., None], 0.0, 0.45)
    return surf.astype(np.float32)


def _apply_perspective_and_bow(
    img: np.ndarray,
    mask: np.ndarray,
    corners: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Optional mild camera keystone and/or subtle film bow."""
    h, w = img.shape[:2]
    if rng.random() < 0.35:
        src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        jitter = np.array([
            [rng.uniform(-0.018, 0.018) * w, rng.uniform(-0.018, 0.018) * h]
            for _ in range(4)
        ], dtype=np.float32)
        dst = src + jitter
        H = cv2.getPerspectiveTransform(src, dst)
        img = cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mask = cv2.warpPerspective(mask, H, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if corners is not None:
            pts = corners.reshape(1, 4, 2).astype(np.float32)
            corners = cv2.perspectiveTransform(pts, H).reshape(4, 2)

    if rng.random() < 0.20:
        # Very subtle barrel/pincushion or film curl
        k1 = float(rng.uniform(-0.04, 0.04))
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        xn = (xx - w * 0.5) / (w * 0.5)
        yn = (yy - h * 0.5) / (h * 0.5)
        r2 = xn * xn + yn * yn
        map_x = (xn * (1.0 + k1 * r2)) * (w * 0.5) + w * 0.5
        map_y = (yn * (1.0 + k1 * r2)) * (h * 0.5) + h * 0.5
        img = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mask = cv2.remap(mask, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        # Corners approximated under tiny k1 (mask remains exact!)
    return img, mask, corners


def _decorate_cardboard_mount(
    mount_surf: np.ndarray,
    hu: np.ndarray,
    hv: np.ndarray,
    ow: float,
    oh: float,
    mount_w: float,
    mount_h: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Stamp authentic Kodak-style printed text, stripes, or cursive handwriting onto a cardboard mount."""
    h, w = hu.shape
    margin_v = (mount_h - oh) * 0.5
    margin_u = (mount_w - ow) * 0.5
    if margin_v < 3.5 and margin_u < 3.5:
        return mount_surf

    ppm = 5.0
    tw = max(48, int(round(mount_w * ppm)))
    th = max(48, int(round(mount_h * ppm)))
    if tw > 1200 or th > 1200:
        scale_c = 1200.0 / max(tw, th)
        ppm *= scale_c
        tw = max(48, int(round(mount_w * ppm)))
        th = max(48, int(round(mount_h * ppm)))

    canvas = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    def to_px(um: float, vm: float) -> tuple[int, int]:
        return int(round((um + mount_w * 0.5) * ppm)), int(round((vm + mount_h * 0.5) * ppm))

    # Optional colored edge stripes along outer mount rim (like classic red/yellow/blue Kodachrome mounts)
    if rng.random() < 0.45 and margin_v > 5.0:
        stripe_col = rng.choice([
            (205, 52, 42, int(rng.integers(140, 235))),   # Kodak red
            (195, 130, 30, int(rng.integers(120, 210))),  # amber/gold
            (40, 75, 145, int(rng.integers(120, 210))),   # blue
            (45, 45, 48, int(rng.integers(120, 210))),    # black border bar
        ])
        st = max(2, int(round(float(rng.uniform(1.2, 3.2)) * ppm)))
        draw.rectangle((0, 0, tw, st), fill=tuple(int(c) for c in stripe_col))
        draw.rectangle((0, th - st, tw, th), fill=tuple(int(c) for c in stripe_col))

    # Stamped print text on top and/or bottom mount margins (~75%)
    if rng.random() < 0.78 and margin_v > 4.0:
        lines = MOUNT_LABELS[int(rng.integers(0, len(MOUNT_LABELS)))]
        lum_est = float(np.mean(mount_surf))
        # Dark red, faded brown, dark charcoal, or dark navy ink on light mounts; dark stamp on darker mounts
        if lum_est > 0.42:
            ink_choices = [
                (198, 52, 44),   # Kodak red lettering
                (72, 48, 34),    # warm sepia/brown stamp
                (38, 38, 44),    # charcoal ink
                (44, 62, 118),   # navy stamp
            ]
        else:
            ink_choices = [
                (20, 14, 10),
                (55, 22, 16),
                (15, 18, 22),
            ]
        ink = ink_choices[int(rng.integers(0, len(ink_choices)))]
        alpha = int(rng.integers(120, 240))
        font_sz = max(10, int(round(float(rng.uniform(2.8, 4.8)) * ppm)))
        stroke_w = max(1, int(round(font_sz / 18.0)))
        try:
            font = ImageFont.load_default(size=font_sz)
        except TypeError:
            font = ImageFont.load_default()

        # Top margin text
        top_center_v = -(oh * 0.5 + margin_v * 0.52)
        for li, txt in enumerate(lines[:3]):
            vx = top_center_v + (li - 1.0) * (font_sz / ppm * 1.18)
            if abs(vx) < oh * 0.5 + 0.8 or abs(vx) > mount_h * 0.5 - 1.0:
                continue
            tx, ty = to_px(-ow * 0.44 + float(rng.uniform(-2.0, 2.0)), vx)
            draw.text((tx, ty), txt, fill=(*ink, alpha), font=font, stroke_width=stroke_w, stroke_fill=(*ink, alpha))

        # Bottom margin text (often upside down or rotated 180 deg, just like real Kodak mounts!)
        if rng.random() < 0.82:
            sub = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
            sdraw = ImageDraw.Draw(sub)
            bot_center_v = -(oh * 0.5 + margin_v * 0.52)
            for li, txt in enumerate(lines[:3]):
                vx = bot_center_v + (li - 1.0) * (font_sz / ppm * 1.18)
                if abs(vx) < oh * 0.5 + 0.8 or abs(vx) > mount_h * 0.5 - 1.0:
                    continue
                tx, ty = to_px(-ow * 0.44 + float(rng.uniform(-2.0, 2.0)), vx)
                sdraw.text((tx, ty), txt, fill=(*ink, alpha), font=font, stroke_width=stroke_w, stroke_fill=(*ink, alpha))
            if rng.random() < 0.75:
                sub = sub.rotate(180)
            else:
                sub = sub.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            canvas = Image.alpha_composite(canvas, sub)
            draw = ImageDraw.Draw(canvas)

    # Occasional handwritten pencil / pen notes across mount margin (~38%)
    if rng.random() < 0.38 and margin_v > 4.2:
        note = HANDWRITING_SNIPPETS[int(rng.integers(0, len(HANDWRITING_SNIPPETS)))]
        pen_col = (38, 38, 48, int(rng.integers(145, 235)))
        h_sz = max(12, int(round(float(rng.uniform(3.8, 6.2)) * ppm)))
        h_sw = max(1, int(round(h_sz / 20.0)))
        try:
            hfont = ImageFont.load_default(size=h_sz)
        except TypeError:
            hfont = ImageFont.load_default()
        for sign in (-1.0, 1.0):
            if rng.random() < 0.68:
                vx = sign * (oh * 0.5 + margin_v * float(rng.uniform(0.32, 0.65)))
                tx, ty = to_px(-ow * 0.45 + float(rng.uniform(-2.0, 3.0)), vx - (h_sz / ppm) * 0.5)
                draw.text((tx, ty), note, fill=pen_col, font=hfont, stroke_width=h_sw, stroke_fill=pen_col)

    rgba = np.asarray(canvas, dtype=np.float32) / 255.0
    rgb_tex = cv2.GaussianBlur(rgba[:, :, :3], (3, 3), 0.7)
    a_tex = cv2.GaussianBlur(rgba[:, :, 3], (3, 3), 0.7)
    mx = ((hu + mount_w * 0.5) * ppm).astype(np.float32)
    my = ((hv + mount_h * 0.5) * ppm).astype(np.float32)
    s_rgb = cv2.remap(rgb_tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    s_a = cv2.remap(a_tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)[..., None]
    return np.clip(mount_surf * (1.0 - s_a) + s_rgb * s_a, 0.0, 1.0).astype(np.float32)


def _pick_canvas(rng: np.random.Generator, long_edge: int) -> tuple[int, int]:
    r = rng.random()
    if r < 0.62:
        w, h = long_edge, int(round(long_edge * 2 / 3))  # 3:2 landscape
    elif r < 0.75:
        w, h = long_edge, int(round(long_edge * 3 / 4))  # 4:3 landscape (MFT)
    elif r < 0.88:
        h, w = long_edge, int(round(long_edge * 3 / 4))  # 3:4 portrait phone/camera scan!
    else:
        h, w = long_edge, int(round(long_edge * 2 / 3))  # 2:3 portrait sensor
    return w, h


def _pick_base_color(
    stock: str,
    rng: np.random.Generator,
    holder_kind: str = "masked_black",
    special_color: str | None = None,
) -> np.ndarray:
    if special_color == "dichroic_blue":
        # Real dichroic enlarger blue-filtered backlight neutralizing C-41 orange mask -> cyan/blue negative!
        return np.array([
            float(rng.uniform(0.38, 0.68)),
            float(rng.uniform(0.70, 0.92)),
            float(rng.uniform(0.76, 0.96)),
        ], dtype=np.float32)
    if special_color == "cross_proc":
        # Cross-processed slide-in-C41 magenta/rose film base (e.g., Kodak E100 x-proc)
        return np.array([
            float(rng.uniform(0.74, 0.92)),
            float(rng.uniform(0.48, 0.68)),
            float(rng.uniform(0.56, 0.80)),
        ], dtype=np.float32)
    if stock == "bw":
        if holder_kind in ("flatbed_tray", "epson_flatbed_tray") and rng.random() < 0.45:
            lum = float(rng.uniform(0.36, 0.72))  # dimmer flatbed B&W rebate
        else:
            lum = float(rng.uniform(0.70, 0.90))
        # Subtle real B&W base casts (neutral, slightly bluish Fomapan/Ilford, warm Tri-X)
        cast = np.array([
            float(rng.uniform(0.95, 1.04)),
            float(rng.uniform(0.97, 1.03)),
            float(rng.uniform(0.96, 1.07)),
        ], dtype=np.float32)
        return np.clip(lum * cast, 0.30, 0.95)
    if stock == "slide":
        # Real E-6 slide film has a very dark/black unexposed rebate!
        lum = float(rng.uniform(0.025, 0.08))
        return np.array([lum, lum, lum * 1.05], dtype=np.float32)
    # C-41 color negative base across wide real-world camera WB + flatbed settings.
    # Enforce physically plausible R >= G >= B (orange/amber mask, never unnatural magenta!).
    if holder_kind in ("flatbed_tray", "epson_flatbed_tray") and rng.random() < 0.60:
        # Dimmer dark-brown/amber flatbed rebate (e.g., Epson V600/V700 VueScan/Epson Scan linear TIFF!)
        r = float(rng.uniform(0.36, 0.70))
        g = float(rng.uniform(0.16, min(0.42, r - 0.11)))
        b = float(rng.uniform(0.08, min(0.26, g - 0.05)))
        return np.array([r, g, b], dtype=np.float32)
    wb_regime = rng.random()
    if wb_regime < 0.60:
        # Classic raw daylight-WB orange mask (Kodak/Fuji)
        r = float(rng.uniform(0.80, 0.94))
        g = float(rng.uniform(0.42, min(0.62, r - 0.18)))
        b = float(rng.uniform(0.16, min(0.36, g - 0.12)))
        return np.array([r, g, b], dtype=np.float32)
    if wb_regime < 0.88:
        # Camera WB partially neutralised on backlight -> pale salmon / peach / warm gray
        r = float(rng.uniform(0.80, 0.93))
        g = float(rng.uniform(0.64, min(0.82, r - 0.05)))
        b = float(rng.uniform(0.52, min(0.74, g - 0.04)))
        return np.array([r, g, b], dtype=np.float32)
    # Warm tungsten or slightly cool-greenish LED shift, still R >= G >= B
    r = float(rng.uniform(0.76, 0.95))
    g = float(rng.uniform(0.40, min(0.76, r - 0.04)))
    b = float(rng.uniform(0.14, min(0.58, g - 0.04)))
    return np.array([r, g, b], dtype=np.float32)


def _sample_recipe_cfg(recipe: str, rng: np.random.Generator) -> dict:
    """Sample high-level format/stock/holder recipe cleanly without conflicting mount labels."""
    if recipe == "v31_addon":
        # Targeted add-on pack (~1,800 train) designed to combine with ~3,500 proven dataset_v2 negatives:
        #   36% warm cardboard mounts & slides (zero black/gray plastic mounts!)
        #   34% real long-tail film formats (half-frame, 4x5 single-sheet, XPan, 6x12, dichroic/x-proc)
        #   30% fresh bread-and-butter 35mm & 120 negatives (incl. dim flatbed trays)
        r = rng.random()
        if r < 0.25:
            return {
                "format": str(rng.choice(["35mm", "66"], p=[0.55, 0.45])),
                "stock": "slide",
                "holder_kind": "cardboard_mount",
                "blank": False,
            }
        if r < 0.31:
            return {
                "format": str(rng.choice(["35mm", "66", "645"], p=[0.60, 0.25, 0.15])),
                "stock": "slide",
                "holder_kind": str(rng.choice(["masked_black", "universal_black", "bare_lightpad"], p=[0.45, 0.30, 0.25])),
                "blank": False,
            }
        if r < 0.36:
            return {
                "format": str(rng.choice(["35mm", "66"], p=[0.75, 0.25])),
                "stock": str(rng.choice(["c41", "bw"], p=[0.75, 0.25])),
                "holder_kind": "cardboard_mount",
                "blank": False,
            }
        if r < 0.445:
            return {
                "format": "half_frame",
                "stock": str(rng.choice(["c41", "bw"], p=[0.60, 0.40])),
                "holder_kind": str(rng.choice(["masked_black", "universal_black", "bare_lightpad"], p=[0.45, 0.35, 0.20])),
                "blank": False,
            }
        if r < 0.530:
            return {
                "format": "4x5",
                "stock": str(rng.choice(["c41", "bw", "slide"], p=[0.45, 0.45, 0.10])),
                "holder_kind": str(rng.choice(["masked_black", "flatbed_tray", "bare_lightpad"], p=[0.35, 0.35, 0.30])),
                "blank": False,
            }
        if r < 0.585:
            return {
                "format": "xpan",
                "stock": str(rng.choice(["c41", "bw"], p=[0.60, 0.40])),
                "holder_kind": str(rng.choice(["masked_black", "universal_black", "bare_lightpad"], p=[0.40, 0.35, 0.25])),
                "blank": False,
            }
        if r < 0.630:
            return {
                "format": "612",
                "stock": str(rng.choice(["c41", "bw"], p=[0.55, 0.45])),
                "holder_kind": str(rng.choice(["masked_black", "flatbed_tray", "bare_lightpad"], p=[0.40, 0.30, 0.30])),
                "blank": False,
            }
        if r < 0.700:
            return {
                "format": str(rng.choice(["35mm", "66", "67"], p=[0.70, 0.15, 0.15])),
                "stock": "c41",
                "special_color": str(rng.choice(["dichroic_blue", "cross_proc"], p=[0.55, 0.45])),
                "holder_kind": str(rng.choice(["masked_black", "universal_black", "bare_lightpad"], p=[0.45, 0.35, 0.20])),
                "blank": False,
            }
        return {
            "format": str(rng.choice(["35mm", "645", "66", "67", "69"], p=[0.36, 0.14, 0.20, 0.15, 0.15])),
            "stock": str(rng.choice(["c41", "bw"], p=[0.58, 0.42])),
            "holder_kind": str(rng.choice(["masked_black", "universal_black", "flatbed_tray", "glossy_metal", "bare_lightpad"], p=[0.28, 0.22, 0.26, 0.10, 0.14])),
        }
    if recipe == "v4_scanner_addon":
        # Clean Epson flatbed & dim linear-raw TIFF addon (ZERO 0mm mask, ALWAYS real film rebate!):
        #   72% Epson V550/V600/V700/V800/V850 flatbed trays (ribbed charcoal rails, snap-in tabs, dim raw gamma, 1:1 6x6)
        #   28% Direct-on-glass / ANR flatbed & dim-raw camera negatives (35mm & 120 + 4x5)
        r = rng.random()
        if r < 0.72:
            fmt = str(rng.choice(["66", "35mm", "67", "69", "645", "4x5"], p=[0.34, 0.28, 0.14, 0.10, 0.08, 0.06]))
            return {
                "format": fmt,
                "stock": str(rng.choice(["c41", "bw", "slide"], p=[0.60, 0.32, 0.08])),
                "holder_kind": "epson_flatbed_tray",
                "density_mode": str(rng.choice(["normal", "dense", "thin"], p=[0.48, 0.36, 0.16])),
                "scanner_raw_gamma": bool(rng.random() < 0.65),
                "blank": False,
            }
        return {
            "format": str(rng.choice(["35mm", "66", "69", "67", "4x5"], p=[0.38, 0.26, 0.14, 0.12, 0.10])),
            "stock": str(rng.choice(["c41", "bw"], p=[0.64, 0.36])),
            "holder_kind": str(rng.choice(["flatbed_tray", "universal_black", "bare_lightpad"], p=[0.46, 0.32, 0.22])),
            "density_mode": str(rng.choice(["dense", "normal"], p=[0.55, 0.45])),
            "scanner_raw_gamma": bool(rng.random() < 0.55),
        }
    return {}


def generate_one(
    sample_id: str,
    seed: int,
    photo_pool: list[Path],
    hard_pool: list[Path],
    long_edge: int = 768,
    forced_config: dict | None = None,
    recipe: str = "default",
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Render one synthetic film scan (uint8 RGB), exact 4-class mask, and metadata."""
    rng = np.random.default_rng(seed)
    cfg = dict(forced_config) if forced_config else _sample_recipe_cfg(recipe, rng)

    w, h = cfg.get("canvas") or _pick_canvas(rng, long_edge)
    fmt_name = cfg.get("format") or str(rng.choice(
        ["35mm", "645", "66", "67", "69", "half_frame", "4x5", "xpan", "612"],
        p=[0.36, 0.13, 0.16, 0.13, 0.12, 0.03, 0.03, 0.02, 0.02],
    ))
    spec = FORMATS[fmt_name]

    # Small physical aperture variation (±3.5% real camera gate differences)
    fw = spec["gate"][0] * float(rng.uniform(0.965, 1.035))
    fh = spec["gate"][1] * float(rng.uniform(0.965, 1.035))
    strip_w = spec["strip_w"] * float(rng.uniform(0.98, 1.02))
    single_sheet = bool(spec.get("single_sheet", False))
    if single_sheet:
        pitch = 300.0
    elif not spec["perforated"] and rng.random() < 0.38:
        # Wide flat 120 inter-frame gaps (common on 645/6x6/6x7 backs and hinged carriers)
        pitch = fw + float(rng.uniform(5.0, 12.5))
    else:
        pitch = max(fw + 1.0, spec["pitch"] * float(rng.uniform(0.96, 1.04)))
    perforated = spec["perforated"]

    # Blank / empty frame negative examples (~4%)
    is_blank = bool(cfg.get("blank", rng.random() < 0.04))
    blank_kind = cfg.get("blank_kind") or (str(rng.choice(["unexposed_film", "empty_holder"])) if is_blank else None)

    stock = cfg.get("stock") or str(rng.choice(["c41", "bw", "slide"], p=[0.48, 0.39, 0.13]))
    special_color = cfg.get("special_color")
    if special_color is None and stock == "c41" and rng.random() < 0.025:
        special_color = str(rng.choice(["dichroic_blue", "cross_proc"]))

    if "holder_kind" in cfg:
        holder_kind = cfg["holder_kind"]
    elif stock == "slide":
        # Strictly warm cardboard mounts or real backlit holders — NO zero-rebate black/gray plastic_mount!
        holder_kind = str(rng.choice(
            ["cardboard_mount", "masked_black", "universal_black", "bare_lightpad"],
            p=[0.70, 0.12, 0.08, 0.10],
        ))
    else:
        holder_kind = str(rng.choice(
            ["masked_black", "universal_black", "flatbed_tray", "glossy_metal", "bare_lightpad", "cardboard_mount"],
            p=[0.32, 0.25, 0.16, 0.10, 0.14, 0.03],
        ))
    is_slide_mount = holder_kind == "cardboard_mount"
    is_scanner_tight = holder_kind == "scanner_tight_black"
    is_epson_tray = holder_kind == "epson_flatbed_tray"
    # For mounted slides/cardboard holders, frequently match real vertical 3:4 phone/camera framing
    # where the 50x50mm slide mount spans nearly the full width with big top/bottom cardboard margins!
    if is_slide_mount and "canvas" not in cfg and rng.random() < 0.55:
        h, w = long_edge, int(round(long_edge * 3 / 4))
    elif (is_epson_tray or is_scanner_tight) and fmt_name == "66" and "canvas" not in cfg and rng.random() < 0.65:
        # Real Epson V600/V700 6x6 marquee scans are frequently square 1:1 (like Public #01 & V700 DNG!)
        w, h = long_edge, long_edge
    density_mode = cfg.get("density_mode") or str(rng.choice(["normal", "thin", "dense"], p=[0.62, 0.24, 0.14]))

    # Strip travel direction: mostly horizontal, sometimes rotated 90 deg
    vertical_strip = bool(cfg.get("vertical_strip", rng.random() < (0.24 if is_slide_mount else (0.20 if is_epson_tray else 0.14))))
    if is_scanner_tight and "canvas" not in cfg and fmt_name != "66":
        # Dedicated film scanners (Plustek / Coolscan / SilverFast) output canvas matching frame orientation!
        frame_portrait = (fh > fw) ^ vertical_strip
        if frame_portrait:
            h, w = long_edge, int(round(long_edge * 2 / 3))
        else:
            w, h = long_edge, int(round(long_edge * 2 / 3))
    base_angle = 90.0 if vertical_strip else 0.0
    if is_scanner_tight or is_epson_tray:
        # Dedicated film scanners & flatbeds have tiny mechanical tilt (-1.8 to +1.8 deg, often near 0!)
        tilt_deg = float(cfg.get("tilt_deg", 0.0 if rng.random() < 0.30 else rng.uniform(-1.8, 1.8)))
    else:
        tilt_deg = float(cfg.get("tilt_deg", rng.uniform(-5.5, 5.5) if rng.random() < 0.85 else rng.uniform(-11.0, 11.0)))
        if rng.random() < 0.08 and "tilt_deg" not in cfg:
            tilt_deg = 0.0
    angle_deg = base_angle + tilt_deg

    # Fit framing across wide real-world magnification spectrum (tight to loose!)
    a_rad = math.radians(angle_deg)
    ca, sa = math.cos(a_rad), math.sin(a_rad)
    # Axis-aligned extent of the exposure in mm
    bbox_w_mm = abs(fw * ca) + abs(fh * sa)
    bbox_h_mm = abs(fw * sa) + abs(fh * ca)
    max_fit_scale = min(w / bbox_w_mm, h / bbox_h_mm)

    if is_slide_mount:
        framing_tier = cfg.get("framing_tier") or str(
            rng.choice(["tight", "medium", "loose", "slide_mount_loose"], p=[0.28, 0.38, 0.20, 0.14])
        )
    else:
        framing_tier = cfg.get("framing_tier") or str(
            rng.choice(["ultra_tight", "tight", "medium", "loose"], p=[0.22, 0.28, 0.34, 0.16])
        )
    if framing_tier == "scanner_tight":
        # Dedicated film scanner (Plustek / Coolscan / SilverFast): tight 87-97% fill inside dead-black mask!
        fill_frac = float(rng.uniform(0.87, 0.97))
    elif framing_tier == "ultra_tight":
        # 1:1 macro camera-scanning rigs (e.g. NEX-6 / Valoi / EFH): frame fills 88-96%,
        # often slicing 35mm sprocket holes in half along the top & bottom sensor edges!
        fill_frac = float(rng.uniform(0.88, 0.96))
    elif framing_tier == "tight":
        fill_frac = float(rng.uniform(0.80, 0.90))
    elif framing_tier == "medium":
        fill_frac = float(rng.uniform(0.65, 0.80))
    elif framing_tier == "slide_mount_loose":
        # Phone/camera scan of full 50x50mm mounted slide showing wide cardboard mount + outer backlight!
        fill_frac = float(rng.uniform(0.38, 0.62))
    else:
        fill_frac = float(rng.uniform(0.48, 0.65))

    scale = max_fit_scale * fill_frac  # pixels per mm

    # Keep the primary exposure unambiguously near the center (even when zoomed out
    # with neighbors visible) so primary vs neighbor is never geometrically ambiguous!
    avail_x = min(w * 0.08, max(0.0, (w - bbox_w_mm * scale) * 0.25))
    avail_y = min(h * 0.08, max(0.0, (h - bbox_h_mm * scale) * 0.25))
    cx = w * 0.5 + float(rng.uniform(-avail_x, avail_x))
    cy = h * 0.5 + float(rng.uniform(-avail_y, avail_y))

    # Coordinate grids in film-strip local mm (u along strip, v across strip)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    dx = xx + 0.5 - cx
    dy = yy + 0.5 - cy
    u = (dx * ca + dy * sa) / scale
    v = (-dx * sa + dy * ca) / scale

    # Film strip (or single 4x5 sheet) mask
    film_soft = float(rng.uniform(0.04, 0.14))
    if single_sheet:
        sheet_half_u = fw * 0.5 + float(rng.uniform(3.0, 8.0))
        sheet_half_v = fh * 0.5 + float(rng.uniform(3.0, 8.0))
        film_mask = _soft_box(u, v, sheet_half_u, sheet_half_v, 0.35, film_soft)
    else:
        film_mask = _soft_box(u, v, 300.0, strip_w * 0.5, 0.0, film_soft)
    if blank_kind == "empty_holder":
        film_mask[:] = 0.0

    # Holder opening geometry (independent angle, offset, corner radius, blur!)
    mount_meta_geom = None
    if holder_kind == "bare_lightpad":
        opening_mask = np.ones((h, w), dtype=np.float32)
        outer_pad_mask = np.zeros((h, w), dtype=np.float32)
        # Optionally add a dark table edge peeking into one far edge (~30%)
        if rng.random() < 0.30:
            edge_side = int(rng.integers(0, 4))
            edge_depth = float(rng.uniform(0.03, 0.12))
            if edge_side == 0:
                opening_mask *= np.clip((xx - w * edge_depth) / 4.0, 0.0, 1.0)
            elif edge_side == 1:
                opening_mask *= np.clip((w * (1.0 - edge_depth) - xx) / 4.0, 0.0, 1.0)
            elif edge_side == 2:
                opening_mask *= np.clip((yy - h * edge_depth) / 4.0, 0.0, 1.0)
            else:
                opening_mask *= np.clip((h * (1.0 - edge_depth) - yy) / 4.0, 0.0, 1.0)
    elif is_slide_mount:
        # Slide/cardboard mount tightly frames the photo cutout itself (no rebate/sprockets outside!),
        # with rounded inner corners, beveled inner cutout shadow, and optional outer mount rim over backlight/dark table!
        hu, hv = u, v
        ow = fw + float(rng.uniform(-1.0, 0.25))
        oh = fh + float(rng.uniform(-1.0, 0.25))
        holder_radius = float(rng.uniform(0.8, 2.4))
        holder_soft = float(rng.uniform(0.05, 0.24))
        opening_mask = _soft_box(hu, hv, ow * 0.5, oh * 0.5, holder_radius, holder_soft)
        # Outer physical mount card (e.g. classic 50x50mm square card around a 36x24mm slide -> large vertical margin!)
        if rng.random() < 0.72:
            side_max = max(ow, oh)
            mount_w = side_max * float(rng.uniform(1.22, 1.55))
            mount_h = side_max * float(rng.uniform(1.22, 1.65))
        else:
            mount_w = ow + float(rng.uniform(10.0, 26.0))
            mount_h = oh + float(rng.uniform(12.0, 32.0))
        holder_outer = _soft_box(hu, hv, mount_w * 0.5, mount_h * 0.5, float(rng.uniform(0.5, 2.0)), holder_soft)
        outer_pad_mask = 1.0 - holder_outer if rng.random() < 0.75 else np.zeros((h, w), dtype=np.float32)
        mount_meta_geom = (hu, hv, ow, oh, mount_w, mount_h, holder_radius)
    else:
        holder_angle_deg = base_angle + tilt_deg * float(rng.uniform(-0.3, 0.6)) + float(rng.uniform(-2.0, 2.0))
        ha = math.radians(holder_angle_deg)
        cha, sha = math.cos(ha), math.sin(ha)
        hdx = xx + 0.5 - (cx + float(rng.uniform(-0.015, 0.015)) * w)
        hdy = yy + 0.5 - (cy + float(rng.uniform(-0.015, 0.015)) * h)
        hu = (hdx * cha + hdy * sha) / scale
        hv = (-hdx * sha + hdy * cha) / scale

        if holder_kind == "masked_black":
            # Tight mask around exposure + small rebate margin (or wide enough to half-expose sprockets on ultra_tight)
            ow = fw + float(rng.uniform(1.6, 8.5))
            if perforated and framing_tier == "ultra_tight":
                oh = strip_w - float(rng.uniform(3.5, 6.5))  # slices top/bottom sprockets cleanly!
            else:
                oh = fh + float(rng.uniform(1.6, 9.5 if perforated else 6.5))
        elif holder_kind == "universal_black":
            # Wide slot exposing neighbors along strip
            ow = max(fw + 22.0, 95.0 if not perforated else 75.0)
            oh = strip_w + float(rng.uniform(-3.0, 3.0))
        elif holder_kind == "scanner_tight_black":
            # Dedicated film scanner (Plustek OpticFilm / Nikon Coolscan / SilverFast):
            # Dead-black opaque carrier hugs the frame tightly (0.0 to 1.8 mm margin, covering sprockets!),
            # occasionally with a tiny bright scanner registration notch along one edge.
            ow = fw + float(rng.uniform(-0.2, 1.8))
            oh = fh + float(rng.uniform(-0.2, 1.8))
        elif holder_kind == "epson_flatbed_tray":
            # Real Epson V550/V600/V700/V850 tray: plastic rails tightly frame the sides of the film strip
            # (leaving narrow rebate + optional white backlit open slot above/below the film strip!).
            if rng.random() < 0.65:
                ow = fw + float(rng.uniform(1.8, 9.5))
                oh = strip_w + float(rng.uniform(3.0, 18.0))  # open white backlit slot beyond strip ends!
            else:
                ow = max(fw + 14.0, 82.0)
                oh = fh + float(rng.uniform(2.0, 8.5))
        else:
            # Flatbed tray or glossy metal carrier
            if rng.random() < 0.55:
                ow = max(fw + 18.0, 92.0)
            else:
                ow = fw + float(rng.uniform(2.5, 10.0))
            oh = fh + float(rng.uniform(2.2, 8.0))

        holder_radius = float(rng.uniform(0.05, 0.7) if is_scanner_tight else rng.uniform(0.1, 1.8))
        # Macro DOF: holder sits slightly above film plane -> often softer than film!
        holder_soft = float(rng.uniform(0.03, 0.16) if (is_scanner_tight or is_epson_tray) else rng.uniform(0.06, 0.45))
        opening_mask = _soft_box(hu, hv, ow * 0.5, oh * 0.5, holder_radius, holder_soft)
        # Real Epson flatbed tray snap-in plastic clip tabs protruding slightly into the rebate margin (never the photo!)
        if is_epson_tray and rng.random() < 0.65 and (ow - fw) > 2.2:
            tab_depth = min((ow - fw) * 0.38, float(rng.uniform(1.0, 2.6)))
            tab_len = float(rng.uniform(4.5, 11.0))
            for side_s in (-1.0, 1.0):
                for pos_v in (-fh * 0.28, fh * 0.28):
                    tab = _soft_box(hu - side_s * (ow * 0.5 - tab_depth * 0.4), hv - pos_v, tab_depth * 0.6, tab_len * 0.5, 0.4, 0.12)
                    opening_mask = opening_mask * (1.0 - tab)
        # Real film-scanner registration notch (tiny white/gray notch along top/bottom carrier rim like SilverFast #04!)
        if is_scanner_tight and rng.random() < 0.40:
            notch_u = float(rng.uniform(-fw * 0.35, fw * 0.35))
            notch_side = float(rng.choice([-1.0, 1.0]))
            notch = _soft_box(hu - notch_u, hv - notch_side * (oh * 0.5 + 0.5), float(rng.uniform(1.8, 5.5)), 0.9, 0.2, 0.1)
            opening_mask = np.maximum(opening_mask, notch)
        # On ~35% of universal/medium/loose black holders (not tight dedicated scanners), white light pad visible outside rim
        outer_pad_mask = np.zeros((h, w), dtype=np.float32)
        if not is_scanner_tight and not is_epson_tray and rng.random() < 0.35:
            rim_w = float(rng.uniform(5.0, 18.0))
            rim_h = float(rng.uniform(4.5, 14.0))
            holder_outer = _soft_box(hu, hv, ow * 0.5 + rim_w, oh * 0.5 + rim_h, holder_radius + 0.8, holder_soft)
            outer_pad_mask = 1.0 - holder_outer
        elif is_scanner_tight and rng.random() < 0.25:
            # Occasional thin gray or bright white outer flatbed/scanner trim strip (like DNG #05 & V700 #06!)
            rim_w = float(rng.uniform(1.5, 4.5))
            rim_h = float(rng.uniform(1.2, 4.0))
            holder_outer = _soft_box(hu, hv, ow * 0.5 + rim_w, oh * 0.5 + rim_h, 0.2, 0.1)
            outer_pad_mask = 1.0 - holder_outer

    base_rgb = _pick_base_color(stock, rng, holder_kind=holder_kind, special_color=special_color)
    trans = np.broadcast_to(base_rgb, (h, w, 3)).copy()

    # Film edge markings on rebate (present on ~70% of scans)
    if blank_kind != "empty_holder" and rng.random() < 0.72:
        markings = _render_edge_markings(u, v, strip_w, fh, pitch, stock, perforated, rng)
        mark_strength = float(rng.uniform(0.35, 0.82))
        if stock == "slide":
            # Slide film markings can be brighter/yellowish on dark rebate
            trans = trans * (1.0 - markings[..., None] * 0.5) + np.array([0.85, 0.80, 0.45], dtype=np.float32) * (markings[..., None] * 0.5)
        else:
            trans *= (1.0 - mark_strength * markings[..., None])

    # Render exposures: -1 (left neighbor), 0 (primary), +1 (right neighbor)
    gate_radius = float(rng.uniform(0.05, 0.85))
    gate_soft = float(rng.uniform(0.035, 0.36))

    # Pick 3 distinct source photographs
    use_hard = bool(hard_pool) and (rng.random() < 0.12)
    pool_size = len(photo_pool)
    chosen_indices = rng.choice(pool_size, size=min(3, pool_size), replace=False)
    frame_photos = [photo_pool[int(idx)] for idx in chosen_indices]
    if use_hard:
        frame_photos[1] = hard_pool[int(rng.integers(0, len(hard_pool)))]

    primary_mask = np.zeros((h, w), dtype=np.float32)
    neighbor_mask = np.zeros((h, w), dtype=np.float32)

    if not is_blank:
        # Occasionally simulate start/end of roll where one neighbor is unexposed clear rebate!
        skip_left = rng.random() < 0.14
        skip_right = rng.random() < 0.14
        for slot, frame_idx in enumerate((-1, 0, 1)):
            if single_sheet and frame_idx != 0:
                continue
            if frame_idx == -1 and skip_left:
                continue
            if frame_idx == 1 and skip_right:
                continue
            eu = u - frame_idx * pitch
            ev = v
            # Quick visibility check before loading image
            fmask = _soft_box(eu, ev, fw * 0.5, fh * 0.5, gate_radius, gate_soft)
            vis = fmask * film_mask * opening_mask
            if float(vis.max()) < 0.05:
                continue
            # Slight independent per-frame exposure variation for neighbors
            f_mode = density_mode if frame_idx == 0 else str(rng.choice(["normal", "thin", "dense"], p=[0.70, 0.18, 0.12]))
            tw = max(96, int(round(fw * scale * 1.15)))
            th = max(96, int(round(fh * scale * 1.15)))
            photo = _load_rgb_fit(frame_photos[slot], tw, th, rng)
            emulsion = _photometry_to_emulsion(photo, stock, base_rgb, rng, f_mode)
            valid = fmask > 1e-3
            sampled = _sample_photo_in_frame(emulsion, eu, ev, fw, fh, valid)
            trans = trans * (1.0 - fmask[..., None]) + sampled * fmask[..., None]
            if frame_idx == 0:
                primary_mask = fmask
            else:
                neighbor_mask = np.maximum(neighbor_mask, fmask)

    # Occasional subtle film light leak (orange/white/red streak near an edge)
    if not is_blank and rng.random() < 0.08:
        leak_x = float(rng.uniform(-fw * 0.55, fw * 0.55))
        leak_w = float(rng.uniform(1.5, 6.0))
        leak = np.exp(-0.5 * ((u - leak_x) / leak_w) ** 2).astype(np.float32)
        leak_strength = float(rng.uniform(0.18, 0.55))
        if stock == "bw":
            trans *= (1.0 - leak_strength * leak[..., None])
        else:
            leak_col = np.array([0.3, 0.65, 0.90], dtype=np.float32)  # dark blue-cyan on negative = orange leak!
            trans = trans * (1.0 - leak_strength * leak[..., None]) + (trans * leak_col[None, None, :]) * (leak_strength * leak[..., None])

    # Correlated multi-scale film grain applied across the ENTIRE film strip (including borders!)
    grain_sigma = float(rng.uniform(0.008, 0.032))
    coarse_g = cv2.resize(
        rng.normal(0.0, grain_sigma * 0.65, (max(8, h // 2), max(8, w // 2))).astype(np.float32),
        (w, h),
        interpolation=cv2.INTER_LINEAR,
    )
    fine_g = rng.normal(0.0, grain_sigma * 0.75, (h, w)).astype(np.float32)
    grain_lum = (coarse_g + fine_g)[..., None]
    if stock == "c41":
        grain_rgb = grain_lum + rng.normal(0.0, grain_sigma * 0.35, (h, w, 3)).astype(np.float32)
    else:
        grain_rgb = grain_lum
    trans = np.clip(trans + grain_rgb * film_mask[..., None], 0.0, 1.0)

    # 35mm sprocket holes (bright raw backlight shining straight through!)
    bright_backlight = np.array([
        float(rng.uniform(0.95, 1.0)),
        float(rng.uniform(0.95, 1.0)),
        float(rng.uniform(0.92, 1.0)),
    ], dtype=np.float32)

    sprocket_mask = np.zeros((h, w), dtype=np.float32)
    if perforated and blank_kind != "empty_holder":
        sp_phase = float(rng.uniform(0.0, 4.75))
        u_lo = float(u.min()) - 5.0
        u_hi = float(u.max()) + 5.0
        sp_xs = np.arange(math.floor(u_lo / 4.75) * 4.75 + sp_phase, u_hi, 4.75)
        sp_y = float(rng.uniform(13.8, 14.6))
        for sx in sp_xs:
            for sy in (-sp_y, sp_y):
                sm = _soft_box(u - sx, v - sy, 0.99, 1.40, 0.32, 0.08)
                sprocket_mask = np.maximum(sprocket_mask, sm)
        trans = trans * (1.0 - sprocket_mask[..., None]) + bright_backlight[None, None, :] * sprocket_mask[..., None]

    # Occasional thin black holder retention rails running across 35mm sprockets (~15% of black holders)
    if perforated and holder_kind in ("masked_black", "universal_black", "glossy_metal") and rng.random() < 0.18:
        rail_y = float(rng.uniform(13.8, 15.6))
        rail_thick = float(rng.uniform(0.7, 1.4))
        rails = (np.abs(np.abs(v) - rail_y) < rail_thick * 0.5).astype(np.float32)
        rails = cv2.GaussianBlur(rails, (3, 3), 0.7)
        opening_mask = opening_mask * (1.0 - rails)

    # Compose film strip over backlight diffuser inside holder opening
    if holder_kind == "bare_lightpad":
        bg_pad = _holder_texture(h, w, "bare_lightpad", rng)
        inside_opening = trans * film_mask[..., None] + bg_pad * (1.0 - film_mask[..., None])
        # Subtle dark table edge if opening_mask < 1
        table = _holder_texture(h, w, "masked_black", rng)
        pixels = inside_opening * opening_mask[..., None] + table * (1.0 - opening_mask[..., None])
    else:
        holder_surf = _holder_texture(h, w, holder_kind, rng)
        if holder_kind == "cardboard_mount" and mount_meta_geom is not None:
            m_hu, m_hv, m_ow, m_oh, m_mw, m_mh, m_rad = mount_meta_geom
            holder_surf = _decorate_cardboard_mount(holder_surf, m_hu, m_hv, m_ow, m_oh, m_mw, m_mh, rng)
            # Subtle dark inner bevel shadow along the die-cut cardboard cutout rim
            sdf_inner = _rounded_rect_sdf(m_hu, m_hv, m_ow * 0.5, m_oh * 0.5, m_rad)
            bevel = np.exp(-0.5 * ((np.maximum(sdf_inner, 0.0) - 0.15) / float(rng.uniform(0.25, 0.75))) ** 2)
            bevel_dark = float(rng.uniform(0.30, 0.72))
            holder_surf = holder_surf * (1.0 - bevel_dark * bevel[..., None])
        if float(outer_pad_mask.max()) > 0.05:
            if is_slide_mount and rng.random() < 0.45:
                # Warm yellow/white backlight or dark desk outside the cardboard slide mount!
                outer_pad = _holder_texture(h, w, "masked_black" if rng.random() < 0.45 else "bare_lightpad", rng)
                if float(outer_pad.mean()) > 0.5 and rng.random() < 0.55:
                    # Warm tungsten/yellow lightpad strip peeking past outer edges of brown slide mount!
                    outer_pad *= np.array([1.0, float(rng.uniform(0.84, 0.96)), float(rng.uniform(0.45, 0.80))], dtype=np.float32)[None, None, :]
            else:
                outer_pad = _holder_texture(h, w, "bare_lightpad", rng)
            holder_surf = holder_surf * (1.0 - outer_pad_mask[..., None]) + outer_pad * outer_pad_mask[..., None]
        # Open diffuser behind strip (visible as bright slit if film narrower than holder)
        inside_opening = trans * film_mask[..., None] + bright_backlight[None, None, :] * (1.0 - film_mask[..., None])
        pixels = inside_opening * opening_mask[..., None] + holder_surf * (1.0 - opening_mask[..., None])
        # Authentic optical halation bloom bleeding out from bright backlit positive slides onto the mount!
        if stock == "slide" and is_slide_mount and rng.random() < 0.65:
            slide_glow = cv2.GaussianBlur(inside_opening * opening_mask[..., None], (0, 0), float(rng.uniform(10.0, 32.0)))
            glow_str = float(rng.uniform(0.10, 0.34))
            pixels = np.clip(pixels + slide_glow * glow_str * (1.0 - opening_mask[..., None]), 0.0, 1.0)

    # Realistic uneven LED illumination + radial lens vignetting
    nx = (xx / max(w, 1)) - 0.5
    ny = (yy / max(h, 1)) - 0.5
    illum = (
        1.0
        + float(rng.uniform(-0.14, 0.14)) * nx
        + float(rng.uniform(-0.14, 0.14)) * ny
        - float(rng.uniform(0.0, 0.22)) * (nx * nx + ny * ny)
    )
    pixels = np.clip(pixels * illum[..., None], 0.0, 1.0)

    # Realistic optical halation / bloom from bright sprockets & bare backlight slits!
    # (Matches real backlight washout bleeding over film borders.)
    bright_sources = np.maximum(sprocket_mask * opening_mask, (1.0 - film_mask) * opening_mask)
    if float(bright_sources.max()) > 0.1 and rng.random() < 0.75:
        bloom_sigma = float(rng.uniform(5.0, 22.0))
        bloom_strength = float(rng.uniform(0.06, 0.28))
        bloom = cv2.GaussianBlur(bright_sources, (0, 0), bloom_sigma)
        pixels = np.clip(pixels + bloom[..., None] * bloom_strength * bright_backlight[None, None, :], 0.0, 1.0)

    # Occasional localized bright backlight glare/washout across a border edge or corner (~30%)
    if rng.random() < 0.30:
        if rng.random() < 0.55 and not is_blank:
            # Place glare right across one of the 4 frame corners/edges!
            corner_u = rng.choice([-fw * 0.5, 0.0, fw * 0.5])
            corner_v = rng.choice([-fh * 0.5, fh * 0.5])
            gx = cx + (corner_u * ca - corner_v * sa) * scale + float(rng.uniform(-0.05, 0.05)) * w
            gy = cy + (corner_u * sa + corner_v * ca) * scale + float(rng.uniform(-0.05, 0.05)) * h
            f_strength = float(rng.uniform(0.18, 0.58))
        else:
            gx = float(rng.uniform(0.15, 0.85)) * w
            gy = float(rng.uniform(0.10, 0.90)) * h
            f_strength = float(rng.uniform(0.12, 0.42))
        sx = float(rng.uniform(0.08, 0.24)) * w
        sy = float(rng.uniform(0.05, 0.17)) * h
        flare = np.exp(-0.5 * (((xx - gx) / sx) ** 2 + ((yy - gy) / sy) ** 2)).astype(np.float32)
        pixels = np.clip(pixels + flare[..., None] * f_strength * bright_backlight[None, None, :], 0.0, 1.0)

    # Dust specks & occasional fine hair across scan
    if rng.random() < 0.65:
        n_dust = int(rng.integers(5, 45))
        for _ in range(n_dust):
            dx_p = int(rng.integers(0, w))
            dy_p = int(rng.integers(0, h))
            rad = int(rng.integers(1, 3))
            # Dust blocks backlight -> dark spot on negative scan!
            val = float(rng.uniform(0.02, 0.20))
            cv2.circle(pixels, (dx_p, dy_p), rad, (val, val, val), -1, lineType=cv2.LINE_AA)
        if rng.random() < 0.25:
            # Fine hair
            x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
            x1 = int(np.clip(x0 + rng.integers(-35, 35), 0, w - 1))
            y1 = int(np.clip(y0 + rng.integers(-35, 35), 0, h - 1))
            cv2.line(pixels, (x0, y0), (x1, y1), (0.08, 0.08, 0.08), 1, lineType=cv2.LINE_AA)

    # Global macro lens PSF blur + subtle chromatic aberration + sensor read noise
    psf_sigma = float(rng.uniform(0.25, 1.05))
    pixels = cv2.GaussianBlur(pixels, (0, 0), psf_sigma)
    if rng.random() < 0.35:
        shift = float(rng.uniform(-0.6, 0.6))
        M_r = np.array([[1, 0, shift], [0, 1, 0]], dtype=np.float32)
        M_b = np.array([[1, 0, -shift], [0, 1, 0]], dtype=np.float32)
        pixels[:, :, 0] = cv2.warpAffine(pixels[:, :, 0], M_r, (w, h), borderMode=cv2.BORDER_REPLICATE)
        pixels[:, :, 2] = cv2.warpAffine(pixels[:, :, 2], M_b, (w, h), borderMode=cv2.BORDER_REPLICATE)

    pixels += rng.normal(0.0, float(rng.uniform(0.002, 0.010)), pixels.shape).astype(np.float32)

    # Exposure / gamma variation (incl. authentic dim linear-ish VueScan / Epson Scan flatbed raw TIFFs!)
    if cfg.get("scanner_raw_gamma", False):
        exp_mult = float(rng.uniform(0.56, 0.88))
        cam_gamma = float(rng.uniform(1.05, 1.42))
    else:
        exp_mult = float(rng.uniform(0.84, 1.15))
        cam_gamma = float(rng.uniform(0.88, 1.15))
    pixels = np.power(np.clip(pixels * exp_mult, 0.0, 1.0), cam_gamma)
    img_u8 = np.rint(np.clip(pixels, 0.0, 1.0) * 255.0).astype(np.uint8)

    # Exact 4-class segmentation mask:
    # 0 = holder/background, 1 = film rebate/sprockets, 2 = neighbor exposure, 3 = primary exposure
    mask = np.zeros((h, w), dtype=np.uint8)
    vis_film = (film_mask >= 0.5) & (opening_mask >= 0.5)
    mask[vis_film] = 1
    if not is_blank:
        mask[vis_film & (neighbor_mask >= 0.5)] = 2
        mask[vis_film & (primary_mask >= 0.5)] = 3

    # Exact local TL, TR, BR, BL corners in pixel coords
    if is_blank or int(np.count_nonzero(mask == 3)) < 64:
        corners = None
    else:
        local_pts = np.array([
            [-fw * 0.5, -fh * 0.5],
            [+fw * 0.5, -fh * 0.5],
            [+fw * 0.5, +fh * 0.5],
            [-fw * 0.5, +fh * 0.5],
        ], dtype=np.float32) * scale
        rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
        corners = (local_pts @ rot.T) + np.array([cx, cy], dtype=np.float32)

    # Optional mild perspective keystone / film bow (applied jointly to image & mask!)
    img_u8, mask, corners = _apply_perspective_and_bow(img_u8, mask, corners, rng)

    meta = {
        "id": sample_id,
        "seed": seed,
        "width": w,
        "height": h,
        "format": fmt_name,
        "stock": stock,
        "holder_kind": holder_kind,
        "density_mode": density_mode,
        "framing_tier": framing_tier,
        "vertical_strip": vertical_strip,
        "angle_deg": round(angle_deg, 3),
        "tilt_deg": round(tilt_deg, 3),
        "is_blank": is_blank,
        "primary_area_frac": round(float(np.mean(mask == 3)), 4),
        "corners_xy": corners.tolist() if corners is not None else None,
        "primary_photo": frame_photos[1].name if not is_blank else None,
    }
    return img_u8, mask, meta


def render_contact_sheet(samples: list[tuple[np.ndarray, np.ndarray, dict]], out_path: Path, cols: int = 5) -> None:
    """Save a side-by-side raw scan + color-coded mask overlay review sheet."""
    tw, th = 360, 240
    header_h = 34
    rows = math.ceil(len(samples) / cols)
    # Two sheets: raw scans and mask overlays
    raw_sheet = np.full((rows * (th + header_h), cols * tw, 3), 24, dtype=np.uint8)
    ov_sheet = np.full((rows * (th + header_h), cols * tw, 3), 24, dtype=np.uint8)
    palette = np.array([
        [30, 30, 40],     # 0 holder/bg
        [255, 200, 40],   # 1 rebate (amber)
        [255, 90, 90],    # 2 neighbor (red)
        [60, 240, 120],   # 3 primary (green)
    ], dtype=np.uint8)

    for idx, (img, mask, meta) in enumerate(samples):
        r, c = divmod(idx, cols)
        y0 = r * (th + header_h)
        x0 = c * tw
        # Fit aspect-preserving inside (tw, th)
        h, w = img.shape[:2]
        sc = min(tw / w, th / h)
        nw, nh = int(round(w * sc)), int(round(h * sc))
        ox = x0 + (tw - nw) // 2
        oy = y0 + header_h + (th - nh) // 2

        small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        raw_sheet[oy:oy + nh, ox:ox + nw] = small

        colored = palette[mask]
        blend = np.rint(img.astype(np.float32) * 0.55 + colored.astype(np.float32) * 0.45).astype(np.uint8)
        small_ov = cv2.resize(blend, (nw, nh), interpolation=cv2.INTER_AREA)
        ov_sheet[oy:oy + nh, ox:ox + nw] = small_ov

        label = f"{meta['format']} {meta['stock']} {meta['holder_kind'][:9]} {meta['tilt_deg']:+.1f}d"
        if meta["is_blank"]:
            label = f"BLANK {meta['holder_kind'][:10]}"
        for sheet in (raw_sheet, ov_sheet):
            cv2.putText(sheet, label, (x0 + 6, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 235, 235), 1, cv2.LINE_AA)

    cv2.imwrite(str(out_path), cv2.cvtColor(raw_sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    ov_path = out_path.with_name(out_path.stem + "-masks.jpg")
    cv2.imwrite(str(ov_path), cv2.cvtColor(ov_sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])


def _worker(args):
    idx, seed, photo_pool, hard_pool, out_dir, long_edge, split, recipe = args
    sid = f"{split}_{idx:05d}"
    img, mask, meta = generate_one(sid, seed, photo_pool, hard_pool, long_edge=long_edge, recipe=recipe)
    meta["split"] = split
    img_path = out_dir / "images" / f"{sid}.jpg"
    mask_path = out_dir / "masks" / f"{sid}.png"
    cv2.imwrite(str(img_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])
    cv2.imwrite(str(mask_path), mask)
    return meta


def collect_photos(folder: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", type=Path, required=True, help="Directory of real interior photos (e.g., COCO val2017)")
    parser.add_argument("--hard-photos", type=Path, help="Optional directory of additional hard positive scenes")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview", type=int, default=0, help="Generate N preview scans + contact sheet and exit")
    parser.add_argument("--train-count", type=int, default=8000)
    parser.add_argument("--val-count", type=int, default=800)
    parser.add_argument("--long-edge", type=int, default=768)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--sample-seed-offset", type=int, default=0, help="Offset per-sample seeds while keeping identical train/val photo split")
    parser.add_argument("--recipe", choices=("default", "v31_addon", "v4_scanner_addon"), default="default", help="Dataset composition recipe")
    args = parser.parse_args()

    all_photos = collect_photos(args.photos)
    if len(all_photos) < 3:
        raise SystemExit(f"Need at least 3 source photos in {args.photos}, found {len(all_photos)}")
    hard_photos = collect_photos(args.hard_photos) if args.hard_photos and args.hard_photos.exists() else []

    args.output.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if args.preview > 0:
        samples = []
        # Curate a rich representative grid across ALL real formats, warm cardboard mounts, color shifts, and blanks
        if args.recipe == "v4_scanner_addon":
            presets = [
                {"format": "66", "stock": "c41", "holder_kind": "epson_flatbed_tray", "density_mode": "dense", "scanner_raw_gamma": True, "tilt_deg": 0.2},
                {"format": "66", "stock": "c41", "holder_kind": "epson_flatbed_tray", "density_mode": "normal", "scanner_raw_gamma": True, "tilt_deg": -0.6},
                {"format": "35mm", "stock": "c41", "holder_kind": "epson_flatbed_tray", "density_mode": "dense", "scanner_raw_gamma": True, "tilt_deg": 0.4},
                {"format": "67", "stock": "bw", "holder_kind": "epson_flatbed_tray", "density_mode": "normal", "scanner_raw_gamma": True, "tilt_deg": -0.5},
                {"format": "69", "stock": "c41", "holder_kind": "epson_flatbed_tray", "density_mode": "normal", "scanner_raw_gamma": False, "tilt_deg": 0.8},
                {"format": "4x5", "stock": "bw", "holder_kind": "epson_flatbed_tray", "density_mode": "dense", "scanner_raw_gamma": True, "tilt_deg": -0.4},
                {"format": "35mm", "stock": "bw", "holder_kind": "scanner_tight_black", "framing_tier": "scanner_tight", "density_mode": "dense", "scanner_raw_gamma": False, "tilt_deg": 0.0},
                {"format": "35mm", "stock": "bw", "holder_kind": "scanner_tight_black", "framing_tier": "scanner_tight", "density_mode": "dense", "scanner_raw_gamma": True, "tilt_deg": 0.5},
                {"format": "35mm", "stock": "c41", "holder_kind": "scanner_tight_black", "framing_tier": "scanner_tight", "density_mode": "dense", "scanner_raw_gamma": True, "tilt_deg": -0.6},
                {"format": "35mm", "stock": "slide", "holder_kind": "scanner_tight_black", "framing_tier": "scanner_tight", "tilt_deg": -0.3},
                {"format": "66", "stock": "bw", "holder_kind": "scanner_tight_black", "framing_tier": "scanner_tight", "density_mode": "dense", "tilt_deg": 0.2},
                {"format": "66", "stock": "c41", "holder_kind": "scanner_tight_black", "framing_tier": "scanner_tight", "density_mode": "normal", "scanner_raw_gamma": True, "tilt_deg": -0.4},
                {"format": "35mm", "stock": "c41", "holder_kind": "universal_black", "density_mode": "dense", "scanner_raw_gamma": True, "tilt_deg": -0.8},
                {"format": "66", "stock": "c41", "holder_kind": "flatbed_tray", "density_mode": "dense", "scanner_raw_gamma": True, "tilt_deg": 0.3},
                {"format": "69", "stock": "bw", "holder_kind": "bare_lightpad", "density_mode": "normal", "scanner_raw_gamma": False, "tilt_deg": -1.2},
            ]
        else:
            presets = [
                {"format": "35mm", "stock": "slide", "holder_kind": "cardboard_mount", "framing_tier": "tight", "tilt_deg": 1.4},
                {"format": "66",   "stock": "slide", "holder_kind": "cardboard_mount", "framing_tier": "medium", "tilt_deg": -0.8},
                {"format": "35mm", "stock": "c41", "holder_kind": "cardboard_mount", "framing_tier": "medium", "tilt_deg": -0.5},
                {"format": "half_frame", "stock": "c41", "holder_kind": "universal_black", "framing_tier": "medium", "tilt_deg": -1.2},
                {"format": "half_frame", "stock": "bw", "holder_kind": "bare_lightpad", "framing_tier": "loose", "tilt_deg": 2.0},
                {"format": "xpan", "stock": "c41", "holder_kind": "universal_black", "framing_tier": "medium", "tilt_deg": 1.0},
                {"format": "xpan", "stock": "bw", "holder_kind": "bare_lightpad", "framing_tier": "loose", "tilt_deg": -1.5},
                {"format": "612",  "stock": "c41", "holder_kind": "flatbed_tray", "framing_tier": "medium", "tilt_deg": 0.6},
                {"format": "4x5",  "stock": "bw", "holder_kind": "bare_lightpad", "framing_tier": "medium", "tilt_deg": -1.0},
                {"format": "4x5",  "stock": "c41", "holder_kind": "flatbed_tray", "framing_tier": "tight", "tilt_deg": 0.5},
                {"format": "35mm", "stock": "c41", "special_color": "dichroic_blue", "holder_kind": "masked_black", "framing_tier": "ultra_tight", "tilt_deg": -0.4},
                {"format": "35mm", "stock": "c41", "special_color": "cross_proc", "holder_kind": "universal_black", "framing_tier": "medium", "tilt_deg": -0.9},
                {"format": "66",   "stock": "c41", "holder_kind": "flatbed_tray", "framing_tier": "tight", "tilt_deg": 0.4},
                {"format": "67",   "stock": "c41", "holder_kind": "masked_black", "framing_tier": "medium", "tilt_deg": 1.2},
                {"format": "35mm", "stock": "bw", "holder_kind": "masked_black", "blank": True, "blank_kind": "unexposed_film"},
            ]
        (args.output / "images").mkdir(exist_ok=True)
        (args.output / "masks").mkdir(exist_ok=True)
        metas = []
        for i in range(args.preview):
            cfg = presets[i] if i < len(presets) else None
            img, mask, meta = generate_one(f"preview_{i:03d}", args.seed + i, all_photos, hard_photos, args.long_edge, cfg, recipe=args.recipe)
            cv2.imwrite(str(args.output / "images" / f"preview_{i:03d}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])
            cv2.imwrite(str(args.output / "masks" / f"preview_{i:03d}.png"), mask)
            samples.append((img, mask, meta))
            metas.append(meta)
        render_contact_sheet(samples, args.output / "preview-contact-sheet.jpg", cols=5)
        (args.output / "manifest.json").write_text(json.dumps({"samples": metas}, indent=2) + "\n")
        print(f"Rendered {args.preview} preview scans in {time.perf_counter() - t0:.1f}s -> {args.output}")
        return

    # Strict photo-ID train/val split so no source photo leaks across splits!
    shuf = list(all_photos)
    random.Random(args.seed).shuffle(shuf)
    n_val_photos = max(3, int(round(len(shuf) * 0.12)))
    val_photos = shuf[:n_val_photos]
    train_photos = shuf[n_val_photos:]

    hard_shuf = list(hard_photos)
    random.Random(args.seed + 1).shuffle(hard_shuf)
    n_val_hard = max(1, int(round(len(hard_shuf) * 0.15))) if len(hard_shuf) >= 2 else 0
    val_hard = hard_shuf[:n_val_hard]
    train_hard = hard_shuf[n_val_hard:]

    (args.output / "images").mkdir(exist_ok=True)
    (args.output / "masks").mkdir(exist_ok=True)

    jobs = []
    for i in range(args.train_count):
        jobs.append((i, args.seed + args.sample_seed_offset + 10000 + i, train_photos, train_hard, args.output, args.long_edge, "train", args.recipe))
    for i in range(args.val_count):
        jobs.append((i, args.seed + args.sample_seed_offset + 900000 + i, val_photos, val_hard, args.output, args.long_edge, "val", args.recipe))

    metas = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, meta in enumerate(pool.map(_worker, jobs), 1):
            metas.append(meta)
            if k % 500 == 0 or k == len(jobs):
                print(f"Generated {k}/{len(jobs)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    manifest = {
        "train_count": args.train_count,
        "val_count": args.val_count,
        "train_source_photos": len(train_photos),
        "val_source_photos": len(val_photos),
        "hard_photos": len(hard_photos),
        "long_edge": args.long_edge,
        "samples": metas,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Done in {time.perf_counter() - t0:.1f}s -> {args.output}")


if __name__ == "__main__":
    main()
