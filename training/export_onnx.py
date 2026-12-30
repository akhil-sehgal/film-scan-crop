#!/usr/bin/env python3
"""Export a trained PyTorch segmentation checkpoint (.pt) to ONNX (opset 17) and verify parity."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from train_seg import create_model


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained best.pt checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="Destination .onnx path")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = create_model(ckpt["arch"], ckpt["encoder"], pretrained=False).to("cpu").eval()
    model.load_state_dict(ckpt["state_dict"])
    size = int(ckpt.get("size", 512))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, size, size, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(args.output),
        input_names=["input"],
        output_names=["logits"],
        opset_version=args.opset,
        dynamo=False,
    )

    with torch.no_grad():
        pt_out = model(dummy).numpy()

    net = cv2.dnn.readNetFromONNX(str(args.output))
    net.setInput(dummy.numpy())
    _ = net.forward()
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        net.setInput(dummy.numpy())
        cv_out = net.forward()
        times.append((time.perf_counter() - t0) * 1000.0)

    max_diff = float(np.max(np.abs(cv_out - pt_out)))
    size_mb = args.output.stat().st_size / (1024 * 1024)
    digest = sha256_file(args.output)
    print(f"Exported: {args.output} ({size_mb:.2f} MiB)")
    print(f"SHA256:   {digest}")
    print(f"Parity:   max_abs_diff={max_diff:.6f} | cv2.dnn CPU median={float(np.median(times)):.1f} ms")


if __name__ == "__main__":
    main()
