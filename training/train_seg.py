#!/usr/bin/env python3
"""Train a lightweight 4-class film-scan segmentation model locally on Apple MPS / CUDA / CPU.

Classes:
  0 = holder / background outside film strip
  1 = film rebate / inter-frame gaps / sprockets
  2 = neighboring exposed frames
  3 = primary exposed photograph (target)

Uses aspect-preserving letterbox to 512x512, boundary-weighted CrossEntropy + Dice loss,
and strong photometric/geometric augmentation for sim-to-real transfer.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import albumentations as A
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def letterbox(img: np.ndarray, mask: np.ndarray | None, size: int) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Aspect-preserving resize + symmetric zero padding to (size, size)."""
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    pad_x = size - nw
    pad_y = size - nh
    left = pad_x // 2
    right = pad_x - left
    top = pad_y // 2
    bottom = pad_y - top
    padded_img = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    padded_mask = None
    if mask is not None:
        rm = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
        padded_mask = cv2.copyMakeBorder(rm, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
    info = {"orig_h": h, "orig_w": w, "scale": scale, "nw": nw, "nh": nh, "left": left, "top": top, "size": size}
    return padded_img, padded_mask, info


def unletterbox_probs(probs: np.ndarray, info: dict) -> np.ndarray:
    """Undo letterbox on (C, S, S) probability map -> (C, orig_h, orig_w)."""
    c = probs.shape[0]
    top, left, nh, nw = info["top"], info["left"], info["nh"], info["nw"]
    cropped = probs[:, top:top + nh, left:left + nw]
    out = np.empty((c, info["orig_h"], info["orig_w"]), dtype=np.float32)
    for ch in range(c):
        out[ch] = cv2.resize(cropped[ch], (info["orig_w"], info["orig_h"]), interpolation=cv2.INTER_LINEAR)
    return out


def compute_boundary_weight(mask: np.ndarray, band_px: int = 7, edge_weight: float = 3.0) -> np.ndarray:
    """Upweight pixels near the primary_exposure (class 3) boundary."""
    primary = (mask == 3).astype(np.uint8)
    if primary.max() == 0:
        return np.ones_like(mask, dtype=np.float32)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (band_px, band_px))
    dil = cv2.dilate(primary, k, iterations=1)
    ero = cv2.erode(primary, k, iterations=1)
    band = (dil - ero) > 0
    weights = np.ones_like(mask, dtype=np.float32)
    weights[band] = edge_weight
    return weights


def build_transforms(is_train: bool) -> A.Compose | None:
    if not is_train:
        return None
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Affine(
            scale=(0.88, 1.08),
            translate_percent=(-0.05, 0.05),
            rotate=(-6.0, 6.0),
            interpolation=cv2.INTER_LINEAR,
            mask_interpolation=cv2.INTER_NEAREST,
            border_mode=cv2.BORDER_CONSTANT,
            fill=0,
            fill_mask=0,
            p=0.65,
        ),
        A.OneOf([
            A.RGBShift(r_shift_limit=22, g_shift_limit=22, b_shift_limit=22, p=1.0),
            A.ColorJitter(brightness=0.22, contrast=0.25, saturation=0.28, hue=0.06, p=1.0),
            A.ChannelShuffle(p=0.15),
        ], p=0.75),
        A.RandomGamma(gamma_limit=(75, 130), p=0.45),
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
            A.GaussNoise(std_range=(0.01, 0.045), p=1.0),
            A.ImageCompression(quality_range=(55, 96), p=1.0),
        ], p=0.45),
    ])


class FilmScanDataset(Dataset):
    def __init__(self, root: Path, samples: list[dict], size: int = 512, is_train: bool = True):
        self.root = root
        self.samples = samples
        self.size = size
        self.transform = build_transforms(is_train)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        row = self.samples[idx]
        sid = row["id"]
        img_bgr = cv2.imread(str(self.root / "images" / f"{sid}.jpg"), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise RuntimeError(f"Missing image for {sid}")
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(self.root / "masks" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"Missing mask for {sid}")

        img, mask, _ = letterbox(img, mask, self.size)
        if self.transform is not None:
            aug = self.transform(image=img, mask=mask)
            img, mask = aug["image"], aug["mask"]

        bweight = compute_boundary_weight(mask, band_px=7, edge_weight=3.0)
        x = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        x = np.transpose(x, (2, 0, 1))
        return (
            torch.from_numpy(np.ascontiguousarray(x)),
            torch.from_numpy(np.ascontiguousarray(mask.astype(np.int64))),
            torch.from_numpy(np.ascontiguousarray(bweight)),
        )


class BoundaryCEDiceLoss(nn.Module):
    def __init__(self, class_weights=(0.8, 1.1, 1.4, 1.8)):
        super().__init__()
        self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, bweights: torch.Tensor) -> torch.Tensor:
        # Per-pixel cross-entropy weighted by both class importance and primary-edge band
        ce_map = F.cross_entropy(logits, targets, weight=self.class_weights, reduction="none")
        ce_loss = (ce_map * bweights).mean()

        # Multi-class soft Dice loss (extra focus on primary & neighbor separation)
        probs = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(targets, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        inter = (probs * one_hot).sum(dim=dims)
        denom = probs.sum(dim=dims) + one_hot.sum(dim=dims) + 1e-5
        dice_per_class = 1.0 - (2.0 * inter + 1e-5) / denom
        dice_weights = self.class_weights / self.class_weights.sum()
        dice_loss = (dice_per_class * dice_weights).sum()
        return 0.55 * ce_loss + 0.45 * dice_loss


def create_model(arch: str, encoder: str, pretrained: bool = True) -> nn.Module:
    weights = "imagenet" if pretrained else None
    arch_l = arch.lower()
    if arch_l == "unet":
        return smp.Unet(encoder_name=encoder, encoder_weights=weights, in_channels=3, classes=4)
    if arch_l == "fpn":
        return smp.FPN(encoder_name=encoder, encoder_weights=weights, in_channels=3, classes=4)
    if arch_l == "deeplabv3plus":
        return smp.DeepLabV3Plus(encoder_name=encoder, encoder_weights=weights, in_channels=3, classes=4)
    raise ValueError(f"Unsupported arch: {arch}")


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> dict:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    inter = np.zeros(4, dtype=np.float64)
    union = np.zeros(4, dtype=np.float64)
    blank_total = 0
    blank_fp = 0

    for x, y, bw in loader:
        x, y, bw = x.to(device), y.to(device), bw.to(device)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
            logits = model(x)
        loss = criterion(logits.float(), y, bw)
        total_loss += float(loss.item())
        n_batches += 1

        preds = logits.argmax(dim=1).cpu().numpy()
        gt = y.cpu().numpy()
        for c in range(4):
            p_c = preds == c
            g_c = gt == c
            inter[c] += float(np.logical_and(p_c, g_c).sum())
            union[c] += float(np.logical_or(p_c, g_c).sum())
        for b in range(gt.shape[0]):
            if (gt[b] == 3).sum() == 0:
                blank_total += 1
                if (preds[b] == 3).mean() > 0.03:
                    blank_fp += 1

    ious = inter / np.maximum(union, 1.0)
    return {
        "loss": round(total_loss / max(n_batches, 1), 5),
        "mean_iou": round(float(ious.mean()), 4),
        "holder_iou": round(float(ious[0]), 4),
        "rebate_iou": round(float(ious[1]), 4),
        "neighbor_iou": round(float(ious[2]), 4),
        "primary_iou": round(float(ious[3]), 4),
        "blank_fp": blank_fp,
        "blank_total": blank_total,
    }


@torch.no_grad()
def save_val_visuals(model: nn.Module, dataset: FilmScanDataset, out_path: Path, device: torch.device, count: int = 16) -> None:
    model.eval()
    palette = np.array([[25, 25, 35], [255, 200, 40], [255, 80, 80], [60, 240, 120]], dtype=np.uint8)
    tiles = []
    for idx in range(min(count, len(dataset))):
        x, y, _ = dataset[idx]
        logits = model(x.unsqueeze(0).to(device))
        pred = logits.argmax(dim=1)[0].cpu().numpy()
        gt = y.numpy()
        img = np.clip((np.transpose(x.numpy(), (1, 2, 0)) * IMAGENET_STD + IMAGENET_MEAN) * 255.0, 0, 255).astype(np.uint8)
        gt_ov = np.rint(img * 0.55 + palette[gt] * 0.45).astype(np.uint8)
        pr_ov = np.rint(img * 0.55 + palette[pred] * 0.45).astype(np.uint8)
        pair = np.concatenate([
            cv2.resize(gt_ov, (256, 256)),
            cv2.resize(pr_ov, (256, 256)),
        ], axis=1)
        cv2.putText(pair, "GT", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(pair, "PRED", (264, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(pair)
    cols = 2
    rows = math.ceil(len(tiles) / cols)
    while len(tiles) < rows * cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.concatenate([np.concatenate(tiles[r * cols:(r + 1) * cols], axis=1) for r in range(rows)], axis=0)
    cv2.imwrite(str(out_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Synthetic dataset folder with manifest.json")
    parser.add_argument("--output", type=Path, required=True, help="Run output folder for checkpoints & metrics")
    parser.add_argument("--arch", default="unet", choices=["unet", "fpn", "deeplabv3plus"])
    parser.add_argument("--encoder", default="mobilenet_v2", help="Backbone (e.g., mobilenet_v2, resnet34, timm-mobilenetv3_large_100)")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", choices=["none", "bf16", "fp16"], default="none", help="Mixed precision dtype for GPU forward pass")
    parser.add_argument("--resume", type=Path, default=None, help="Optional checkpoint .pt to warm-start weights from")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    amp_dtype = {"none": None, "bf16": torch.bfloat16, "fp16": torch.float16}[args.amp]
    manifest = json.loads((args.data / "manifest.json").read_text())
    train_rows = [r for r in manifest["samples"] if r["split"] == "train"]
    val_rows = [r for r in manifest["samples"] if r["split"] == "val"]
    print(
        f"Device: {device} | amp={args.amp} | bs={args.batch_size} | "
        f"Train: {len(train_rows)} | Val: {len(val_rows)} | Arch: {args.arch}/{args.encoder}",
        flush=True,
    )

    train_ds = FilmScanDataset(args.data, train_rows, size=args.size, is_train=True)
    val_ds = FilmScanDataset(args.data, val_rows, size=args.size, is_train=False)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, drop_last=True, persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, persistent_workers=args.workers > 0,
    )

    model = create_model(args.arch, args.encoder, pretrained=(args.resume is None)).to(device)
    best_iou = -1.0
    if args.resume is not None and args.resume.exists():
        prev = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(prev["state_dict"])
        same_run = (args.output / "best.pt").resolve() == args.resume.resolve()
        if same_run:
            best_iou = float(prev.get("val_metrics", {}).get("primary_iou", -1.0))
        print(
            f"Resumed weights from {args.resume} "
            f"(prior primary_IoU={float(prev.get('val_metrics', {}).get('primary_iou', -1.0)):.4f}, "
            f"same_run={same_run})",
            flush=True,
        )
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model parameters: {params_m:.2f}M", flush=True)

    criterion = BoundaryCEDiceLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.02)

    args.output.mkdir(parents=True, exist_ok=True)
    history = []
    started = time.perf_counter()
    n_steps = len(train_loader)

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tr_loss_acc = torch.zeros((), device=device, dtype=torch.float32)
        for step, (x, y, bw) in enumerate(train_loader, 1):
            x, y, bw = x.to(device), y.to(device), bw.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                logits = model(x)
            loss = criterion(logits.float(), y, bw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss_acc += loss.detach()
            if step % 50 == 0 or step == n_steps:
                if device.type == "mps":
                    torch.mps.synchronize()
                elapsed = time.perf_counter() - ep_t0
                eta_ep = elapsed * (n_steps - step) / step
                print(
                    f"  [Ep {epoch:02d}/{args.epochs}] step {step:03d}/{n_steps} | "
                    f"loss={float(tr_loss_acc.item()) / step:.4f} | {elapsed:.0f}s (ep ETA {eta_ep:.0f}s)",
                    flush=True,
                )
        scheduler.step()
        tr_loss = float(tr_loss_acc.item()) / max(n_steps, 1)

        val_metrics = evaluate(model, val_loader, criterion, device, amp_dtype=amp_dtype)
        ep_sec = time.perf_counter() - ep_t0
        row = {
            "epoch": epoch,
            "train_loss": round(tr_loss, 5),
            "lr": round(optimizer.param_groups[0]["lr"], 7),
            "seconds": round(ep_sec, 1),
            **val_metrics,
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({ep_sec:.1f}s) | "
            f"tr_loss={tr_loss:.4f} val_loss={val_metrics['loss']:.4f} | "
            f"primary_IoU={val_metrics['primary_iou']:.4f} mean_IoU={val_metrics['mean_iou']:.4f} "
            f"(nb={val_metrics['neighbor_iou']:.3f} reb={val_metrics['rebate_iou']:.3f}) "
            f"blank_fp={val_metrics['blank_fp']}/{val_metrics['blank_total']}",
            flush=True,
        )

        if val_metrics["primary_iou"] > best_iou:
            best_iou = val_metrics["primary_iou"]
            torch.save({
                "arch": args.arch,
                "encoder": args.encoder,
                "size": args.size,
                "epoch": epoch,
                "val_metrics": val_metrics,
                "state_dict": model.state_dict(),
            }, args.output / "best.pt")

        (args.output / "history.json").write_text(json.dumps({
            "config": vars(args) | {
                "data": str(args.data),
                "output": str(args.output),
                "resume": str(args.resume) if args.resume else None,
                "params_m": round(params_m, 2),
            },
            "best_primary_iou": best_iou,
            "total_seconds": round(time.perf_counter() - started, 1),
            "history": history,
        }, indent=2) + "\n")

    # Reload best weights and save visual validation sheet
    ckpt = torch.load(args.output / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    save_val_visuals(model, val_ds, args.output / "val-predictions.jpg", device, count=16)
    print(f"Training complete in {time.perf_counter() - started:.1f}s | Best primary_IoU={best_iou:.4f}", flush=True)


if __name__ == "__main__":
    main()
