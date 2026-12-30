#!/usr/bin/env python3
"""CLI for running local film-frame segmentation and edge-snapping auto-crop on scans."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from film_scan_crop import (
    FilmFrameSegmenter,
    apply_roll_consensus,
    find_images,
    load_detection_proxy,
    mask_to_rotated_frame,
    refine_frame_edges,
    straighten_and_crop,
)


def render_overlay(rgb: np.ndarray, probs: np.ndarray, corners: np.ndarray | None) -> np.ndarray:
    cls = np.argmax(probs, axis=0)
    overlay = rgb.astype(np.float32).copy()
    m1 = cls == 1
    m2 = cls == 2
    m3 = cls == 3
    overlay[m1] = overlay[m1] * 0.65 + np.array([60, 155, 245], dtype=np.float32) * 0.35
    overlay[m2] = overlay[m2] * 0.60 + np.array([175, 95, 235], dtype=np.float32) * 0.40
    overlay[m3] = overlay[m3] * 0.68 + np.array([65, 225, 130], dtype=np.float32) * 0.32
    vis = np.rint(np.clip(overlay, 0, 255)).astype(np.uint8)
    if corners is not None:
        poly = np.rint(corners).astype(np.int32).reshape(-1, 1, 2)
        thick = max(2, int(round(max(rgb.shape[:2]) / 260.0)))
        cv2.polylines(vis, [poly], True, (255, 180, 40), thick, cv2.LINE_AA)
    return vis


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Single scan image or folder of scans")
    parser.add_argument("--model", type=Path, required=True, help="Path to film_seg_v4.onnx")
    parser.add_argument("--out", type=Path, default=Path("results"), help="Output directory")
    parser.add_argument("--margin", type=float, default=0.5, help="Inward crop margin in percent (default: 0.5)")
    parser.add_argument("--max-angle", type=float, default=8.0, help="Max straightening angle in degrees")
    parser.add_argument("--mask-only", action="store_true", help="Skip Stage 2 edge snapping (pure neural box)")
    parser.add_argument("--roll-consensus", action="store_true", help="Apply roll consensus across consistent batches")
    parser.add_argument("--backend", choices=("auto", "onnxruntime", "opencv"), default="auto")
    parser.add_argument("--no-overlays", action="store_true", help="Skip saving mask/box debug overlays")
    args = parser.parse_args()

    files = find_images(args.input)
    if not files:
        raise SystemExit(f"No supported images found in {args.input}")

    seg = FilmFrameSegmenter(args.model, backend=args.backend)
    print(f"Loaded {args.model.name} (backend={seg.backend}) | {len(files)} scan(s)")

    crops_dir = args.out / "crops"
    overlays_dir = args.out / "overlays"
    crops_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_overlays:
        overlays_dir.mkdir(parents=True, exist_ok=True)

    proxies: list[np.ndarray] = []
    probs_list: list[np.ndarray | None] = []
    detections: list[dict | None] = []

    for path in files:
        rgb = load_detection_proxy(path)
        proxies.append(rgb)
        if args.no_overlays:
            primary_prob, ms = seg.predict_primary_prob(rgb)
            probs = None
        else:
            probs, ms = seg.predict_probs(rgb)
            primary_prob = probs[3]
        probs_list.append(probs)

        frame = mask_to_rotated_frame(primary_prob)
        if frame is None:
            detections.append(None)
            print(f"  [BLANK] {path.name} ({ms:.1f}ms)")
            continue

        if args.mask_only:
            res = {**frame, "onnx_ms": ms, "snapped_sides": [False, False, False, False]}
        else:
            res = refine_frame_edges(rgb, frame, max_angle=args.max_angle)
            res["onnx_ms"] = ms
        detections.append(res)

    roll_info = None
    if args.roll_consensus and not args.mask_only and len(files) >= 4:
        detections, roll_info = apply_roll_consensus(detections, lambda idx: proxies[idx])

    summary = []
    for path, rgb, probs, res in zip(files, proxies, probs_list, detections):
        h, w = rgb.shape[:2]
        if res is None:
            summary.append({"file": path.name, "detected": False})
            if probs is not None:
                vis = render_overlay(rgb, probs, None)
                cv2.imwrite(str(overlays_dir / f"{path.stem}_overlay.jpg"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            continue

        corners = res["corners"]
        l, t, r, b = res["bounds"]
        cropped = straighten_and_crop(rgb, corners, margin_percent=args.margin)
        cv2.imwrite(str(crops_dir / f"{path.stem}_crop.jpg"), cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 94])

        if probs is not None:
            vis = render_overlay(rgb, probs, corners)
            cv2.imwrite(str(overlays_dir / f"{path.stem}_overlay.jpg"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90])

        snapped_n = sum(res.get("snapped_sides") or [])
        print(
            f"  [OK] {path.name:34s} | {res['onnx_ms']:5.1f}ms | "
            f"angle={res['angle']:+5.2f} deg | aspect={res['aspect']:.2f} | snapped={snapped_n}/4"
        )
        summary.append({
            "file": path.name,
            "detected": True,
            "angle_deg": round(float(res["angle"]), 3),
            "aspect": round(float(res["aspect"]), 4),
            "confidence": round(float(res["confidence"]), 4),
            "snapped_sides": list(res.get("snapped_sides") or []),
            "onnx_ms": round(float(res["onnx_ms"]), 1),
            "proxy_shape": [h, w],
            "bounds_norm": [round(l / w, 5), round(t / h, 5), round(r / w, 5), round(b / h, 5)],
            "corners_norm": [[round(float(x) / w, 5), round(float(y) / h, 5)] for x, y in corners],
        })

    payload = {"model": args.model.name, "backend": seg.backend, "roll_consensus": roll_info, "results": summary}
    (args.out / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved crops & results -> {args.out}")


if __name__ == "__main__":
    main()
