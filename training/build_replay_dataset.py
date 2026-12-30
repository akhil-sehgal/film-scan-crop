#!/usr/bin/env python3
"""Assemble the balanced v4.1 symlinked replay dataset from generated synthetic splits.

Default v4.1 mix (6,200 train / 700 val):
  - 3,600 train / 350 val from core 35mm + 120 + blanks (`default` recipe)
  - 1,600 train / 200 val from slides + extra formats (`v31_addon` recipe)
  - 1,000 train / 150 val from ribbed flatbed trays + dim raw gamma (`v4_scanner_addon` recipe)
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import shutil


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, required=True, help="Core dataset folder (synth_generator --recipe default)")
    parser.add_argument("--slides-formats", type=Path, required=True, help="Slides & extra formats folder (--recipe v31_addon)")
    parser.add_argument("--scanner-addon", type=Path, required=True, help="Flatbed/scanner addon folder (--recipe v4_scanner_addon)")
    parser.add_argument("--output", type=Path, required=True, help="Output replay dataset folder")
    parser.add_argument("--seed", type=int, default=20261224)
    args = parser.parse_args()

    sources = [
        ("core", args.core.resolve(), 3600, 350),
        ("v31", args.slides_formats.resolve(), 1600, 200),
        ("v41", args.scanner_addon.resolve(), 1000, 150),
    ]

    if args.output.exists():
        shutil.rmtree(args.output)
    (args.output / "images").mkdir(parents=True)
    (args.output / "masks").mkdir(parents=True)

    rng = random.Random(args.seed)
    all_samples = []
    train_n = val_n = 0

    for tag, src_dir, tr_limit, va_limit in sources:
        manifest = json.loads((src_dir / "manifest.json").read_text())
        by_split = {"train": [], "val": []}
        for s in manifest["samples"]:
            by_split[s["split"]].append(s)
        rng.shuffle(by_split["train"])
        rng.shuffle(by_split["val"])
        chosen = by_split["train"][:tr_limit] + by_split["val"][:va_limit]
        for s in chosen:
            old_id = s["id"]
            new_id = f"{tag}_{old_id}"
            os.symlink(src_dir / "images" / f"{old_id}.jpg", args.output / "images" / f"{new_id}.jpg")
            os.symlink(src_dir / "masks" / f"{old_id}.png", args.output / "masks" / f"{new_id}.png")
            ns = dict(s)
            ns["id"] = new_id
            ns["source_dataset"] = tag
            all_samples.append(ns)
            if s["split"] == "train":
                train_n += 1
            else:
                val_n += 1

    (args.output / "manifest.json").write_text(json.dumps({
        "train_count": train_n,
        "val_count": val_n,
        "samples": all_samples,
    }, indent=2) + "\n")

    tr = [s for s in all_samples if s["split"] == "train"]
    print(f"Assembled {args.output}: {train_n} train / {val_n} val")
    print("Sources:", Counter(s["source_dataset"] for s in tr).most_common())
    print("Holders:", Counter(s["holder_kind"] for s in tr).most_common())
    print("Stocks:", Counter(s["stock"] for s in tr).most_common())
    print("Formats:", Counter(s["format"] for s in tr).most_common())


if __name__ == "__main__":
    main()
