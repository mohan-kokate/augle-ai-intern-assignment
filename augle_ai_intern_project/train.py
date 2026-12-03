#!/usr/bin/env python3
"""Phase 2: custom CNN object detector trained from scratch.

Model     : residual encoder + top-down skip-connection neck + CenterNet-style
            heads (class heat-map and box regression at stride 4).
Loss      : penalty-reduced focal loss (heat-map) + GIoU loss + L1 offset loss.
Training  : hand-written loop, warm-up + cosine LR schedule, gradient clipping,
            optional AMP, early stopping, best/last checkpoints.
Tracking  : TensorBoard or Weights & Biases - scalar curves plus the augmented
            training samples and validation predictions at every epoch.

Example:
    python train.py --train-ann data/annotations/train.json \
        --val-ann data/annotations/val.json --images data/images
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR

from dataset import (CocoDetectionDataset, build_dataloader, draw_boxes,
                     sample_to_image)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class ConvBNAct(nn.Sequential):
    """Conv -> BatchNorm -> SiLU."""

    def __init__(self, c_in: int, c_out: int, kernel: int = 3,
                 stride: int = 1):
        super().__init__(
            nn.Conv2d(c_in, c_out, kernel, stride, kernel // 2, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True))


class ResidualBlock(nn.Module):
    """Basic two-conv residual block with a projection shortcut if needed."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.conv1 = ConvBNAct(c_in, c_out, 3, stride)
        self.conv2 = nn.Sequential(
            nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False),
            nn.BatchNorm2d(c_out))
        if stride == 1 and c_in == c_out:
            self.shortcut: nn.Module = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride, bias=False),
                nn.BatchNorm2d(c_out))
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.conv1(x)) + self.shortcut(x))


def make_stage(c_in: int, c_out: int, depth: int) -> nn.Sequential:
    """First block down-samples by 2, the rest keep the resolution."""
    blocks = [ResidualBlock(c_in, c_out, stride=2)]
    blocks += [ResidualBlock(c_out, c_out) for _ in range(depth - 1)]
    return nn.Sequential(*blocks)


class TinyCenterNet(nn.Module):
    """From-scratch backbone + FPN-style neck + anchor-free heads.

    Output strides: stem /2, stages /4 /8 /16 /32; the heads run on the /4
    fused feature map.  ``forward`` returns ``(heat_logits [B,C,H/4,W/4],
    reg [B,4,H/4,W/4])`` with ``reg = (off_x, off_y, log_w, log_h)``.
    """

    def __init__(self, num_classes: int,
                 widths: Sequence[int] = (32, 64, 128, 256),
                 depths: Sequence[int] = (1, 2, 2, 2), neck_channels: int = 64,
                 stem_channels: int = 24):
        super().__init__()
        self.stem = nn.Sequential(ConvBNAct(3, stem_channels, 5, 2),
                                  ConvBNAct(stem_channels, stem_channels, 3))
        c_in, stages = stem_channels, []
        for width, depth in zip(widths, depths):
            stages.append(make_stage(c_in, width, depth))
            c_in = width
        self.stages = nn.ModuleList(stages)
        self.lateral = nn.ModuleList(
            [nn.Conv2d(w, neck_channels, 1) for w in widths])
        self.smooth = nn.ModuleList(
            [ConvBNAct(neck_channels, neck_channels, 3)
             for _ in widths[:-1]])
        self.heat_tower = ConvBNAct(neck_channels, neck_channels, 3)
        self.reg_tower = ConvBNAct(neck_channels, neck_channels, 3)
        self.heat_out = nn.Conv2d(neck_channels, num_classes, 1)
        self.reg_out = nn.Conv2d(neck_channels, 4, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out",
                                        nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        # Focal-loss prior: start with p(object) ~ 0.1 so the huge number of
        # negative cells does not dominate the first iterations.
        nn.init.constant_(self.heat_out.bias, -2.19)
        nn.init.normal_(self.heat_out.weight, std=0.01)
        nn.init.normal_(self.reg_out.weight, std=0.01)
        nn.init.zeros_(self.reg_out.bias)
        with torch.no_grad():
            self.reg_out.bias[2:] = 1.5  # exp(1.5) ~ 4.5 cells initial size

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        feats = []
        for stage in self.stages:
            x = stage(x)
            feats.append(x)  # strides 4, 8, 16, 32
        top = self.lateral[-1](feats[-1])
        for level in range(len(feats) - 2, -1, -1):  # top-down + skips
            lat = self.lateral[level](feats[level])
            up = F.interpolate(top, size=lat.shape[-2:], mode="nearest")
            top = self.smooth[level](lat + up)
        return (self.heat_out(self.heat_tower(top)),
                self.reg_out(self.reg_tower(top)))


# --------------------------------------------------------------------------
# Loss
# --------------------------------------------------------------------------
def heatmap_focal_loss(logits: torch.Tensor, target: torch.Tensor,
                       alpha: float = 2.0, beta: float = 4.0,
                       eps: float = 1e-6) -> torch.Tensor:
    """Penalty-reduced focal loss of CornerNet / CenterNet."""
    pred = torch.sigmoid(logits.float()).clamp(eps, 1 - eps)
    pos = target.eq(1.0).float()
    pos_loss = -(torch.log(pred) * (1 - pred) ** alpha * pos).sum()
    neg_loss = -(torch.log(1 - pred) * pred ** alpha
                 * (1 - target) ** beta * (1 - pos)).sum()
    return (pos_loss + neg_loss) / pos.sum().clamp(min=1.0)


def giou_loss(pred: torch.Tensor, target: torch.Tensor,
              eps: float = 1e-7) -> torch.Tensor:
    """1 - Generalised IoU for matching ``[N, 4]`` xyxy boxes."""
    ix0 = torch.max(pred[:, 0], target[:, 0])
    iy0 = torch.max(pred[:, 1], target[:, 1])
    ix1 = torch.min(pred[:, 2], target[:, 2])
    iy1 = torch.min(pred[:, 3], target[:, 3])
    inter = (ix1 - ix0).clamp(min=0) * (iy1 - iy0).clamp(min=0)
    area_p = (pred[:, 2] - pred[:, 0]).clamp(min=0) * (
        pred[:, 3] - pred[:, 1]).clamp(min=0)
    area_t = (target[:, 2] - target[:, 0]) * (target[:, 3] - target[:, 1])
    union = area_p + area_t - inter + eps
    iou = inter / union
    ex0 = torch.min(pred[:, 0], target[:, 0])
    ey0 = torch.min(pred[:, 1], target[:, 1])
    ex1 = torch.max(pred[:, 2], target[:, 2])
    ey1 = torch.max(pred[:, 3], target[:, 3])
    enclose = (ex1 - ex0) * (ey1 - ey0) + eps
    return 1.0 - (iou - (enclose - union) / enclose)


def gather_at(feature: torch.Tensor, ind: torch.Tensor) -> torch.Tensor:
    """Pick per-object vectors: [B,C,H,W] x [B,K] -> [B,K,C]."""
    flat = feature.flatten(2).permute(0, 2, 1)  # [B, HW, C]
    return flat.gather(1, ind.unsqueeze(-1).expand(-1, -1, flat.size(-1)))


def decode_boxes(reg_at_obj: torch.Tensor, ind: torch.Tensor, width: int
                 ) -> torch.Tensor:
    """Turn raw regression at centre cells into xyxy boxes (feature units)."""
    ix = (ind % width).float()
    iy = torch.div(ind, width, rounding_mode="floor").float()
    cx = ix + torch.sigmoid(reg_at_obj[..., 0])
    cy = iy + torch.sigmoid(reg_at_obj[..., 1])
    w = torch.exp(reg_at_obj[..., 2].clamp(-4.0, 5.0))
    h = torch.exp(reg_at_obj[..., 3].clamp(-4.0, 5.0))
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)


class DetectionLoss(nn.Module):
    """Weighted sum of focal (heat-map), GIoU (box) and L1 (offset) terms."""

    def __init__(self, stride: int, hm_weight: float = 1.0,
                 giou_weight: float = 2.0, offset_weight: float = 1.0):
        super().__init__()
        self.stride = stride
        self.weights = (hm_weight, giou_weight, offset_weight)

    def forward(self, heat_logits: torch.Tensor, reg: torch.Tensor,
                batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        ind, valid = batch["ind"], batch["reg_mask"] > 0
        gt = batch["boxes"] / self.stride
        hm = heatmap_focal_loss(heat_logits, batch["heatmap"])
        if not valid.any():
            zero = reg.sum() * 0.0
            giou = off = zero
        else:
            pred_raw = gather_at(reg.float(), ind)
            pred_box = decode_boxes(pred_raw, ind, reg.size(-1))
            giou = giou_loss(pred_box[valid], gt[valid]).mean()
            ix = (ind % reg.size(-1)).float()
            iy = torch.div(ind, reg.size(-1), rounding_mode="floor").float()
            tgt_off = torch.stack([(gt[..., 0] + gt[..., 2]) / 2 - ix,
                                   (gt[..., 1] + gt[..., 3]) / 2 - iy], -1)
            off = (torch.sigmoid(pred_raw[..., :2]) - tgt_off).abs()[
                valid].mean()
        w_hm, w_giou, w_off = self.weights
        total = w_hm * hm + w_giou * giou + w_off * off
        return {"total": total, "heatmap": hm, "giou": giou, "offset": off}


# --------------------------------------------------------------------------
# Decoding + metric (mAP@0.5)
# --------------------------------------------------------------------------
@torch.no_grad()
def decode_predictions(heat_logits: torch.Tensor, reg: torch.Tensor,
                       stride: int, topk: int = 100, score_thr: float = 0.05
                       ) -> List[Dict[str, np.ndarray]]:
    """Heat-map peaks (3x3 max-pool NMS) -> boxes in canvas pixels."""
    batch, classes, height, width = heat_logits.shape
    heat = torch.sigmoid(heat_logits.float())
    heat = heat * (F.max_pool2d(heat, 3, 1, 1) == heat).float()
    scores, idx = heat.view(batch, -1).topk(min(topk, classes * height * width))
    cls = torch.div(idx, height * width, rounding_mode="floor")
    pix = idx % (height * width)
    raw = gather_at(reg.float(), pix)
    boxes = decode_boxes(raw, pix, width) * stride
    out = []
    for b in range(batch):
        keep = scores[b] >= score_thr
        out.append({"boxes": boxes[b][keep].cpu().numpy(),
                    "scores": scores[b][keep].cpu().numpy(),
                    "labels": cls[b][keep].cpu().numpy()})
    return out


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of xyxy boxes: [N,4] x [M,4] -> [N,M]."""
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None] - inter, 1e-9)


def average_precision(preds: List[Tuple[int, float, np.ndarray]],
                      gts: Dict[int, np.ndarray], iou_thr: float = 0.5
                      ) -> float:
    """VOC all-point AP for one class (greedy matching by score)."""
    n_gt = sum(len(v) for v in gts.values())
    if n_gt == 0:
        return float("nan")
    preds = sorted(preds, key=lambda p: -p[1])
    used = {k: np.zeros(len(v), bool) for k, v in gts.items()}
    tp = np.zeros(len(preds))
    for i, (img, _, box) in enumerate(preds):
        if img not in gts or len(gts[img]) == 0:
            continue
        ious = box_iou_matrix(box[None], gts[img])[0]
        ious[used[img]] = -1.0
        j = int(ious.argmax())
        if ious[j] >= iou_thr:
            tp[i], used[img][j] = 1.0, True
    tp_c, fp_c = np.cumsum(tp), np.cumsum(1.0 - tp)
    recall = tp_c / n_gt
    precision = tp_c / np.maximum(tp_c + fp_c, 1e-9)
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):  # monotone envelope
        mpre[i] = max(mpre[i], mpre[i + 1])
    steps = np.flatnonzero(mrec[1:] != mrec[:-1])
    return float(((mrec[steps + 1] - mrec[steps]) * mpre[steps + 1]).sum())


def mean_average_precision(all_preds: List[dict], all_gts: List[dict],
                           num_classes: int, iou_thr: float = 0.5) -> float:
    """mAP over classes that have at least one ground-truth box."""
    aps = []
    for c in range(num_classes):
        preds = [(i, float(s), b) for i, p in enumerate(all_preds)
                 for b, s, l in zip(p["boxes"], p["scores"], p["labels"])
                 if l == c]
        gts = {i: g["boxes"][g["labels"] == c]
               for i, g in enumerate(all_gts)}
        ap = average_precision(preds, gts, iou_thr)
        if not math.isnan(ap):
            aps.append(ap)
    return float(np.mean(aps)) if aps else 0.0


# --------------------------------------------------------------------------
# Schedulers / early stopping / seeding / logging
# --------------------------------------------------------------------------
def build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int,
                    warmup_steps: int, min_lr_ratio: float = 0.01
                    ) -> LambdaLR:
    """Linear warm-up followed by cosine decay to ``min_lr_ratio * lr``."""
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine
    return LambdaLR(optimizer, lr_lambda)


class EarlyStopping:
    """Stop when the monitored value has not improved for ``patience`` epochs."""

    def __init__(self, patience: int, min_delta: float = 0.0,
                 mode: str = "min"):
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        self.patience, self.min_delta, self.mode = patience, min_delta, mode
        self.best: Optional[float] = None
        self.best_epoch = -1
        self.bad_epochs = 0
        self.should_stop = False

    def step(self, value: float, epoch: int) -> bool:
        """Register a value; returns True if it is a new best."""
        sign = 1.0 if self.mode == "min" else -1.0
        improved = (self.best is None
                    or sign * (value - self.best) < -self.min_delta)
        if improved:
            self.best, self.best_epoch, self.bad_epochs = value, epoch, 0
        else:
            self.bad_epochs += 1
            self.should_stop = self.bad_epochs >= self.patience
        return improved


def seed_everything(seed: int, deterministic: bool = True) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


class ExperimentLogger:
    """Thin wrapper over TensorBoard / Weights & Biases / nothing."""

    def __init__(self, backend: str, run_dir: Path, run_name: str,
                 config: dict, project: str = "augle-pcb-detector"):
        self.backend = backend
        self._writer = self._wandb = None
        if backend == "tensorboard":
            from torch.utils.tensorboard import SummaryWriter
            self._writer = SummaryWriter(str(run_dir / "tb"))
        elif backend == "wandb":
            import wandb
            wandb.init(project=project, name=run_name, config=config,
                       dir=str(run_dir))
            self._wandb = wandb

    def scalars(self, values: Dict[str, float], step: int) -> None:
        if self._writer is not None:
            for key, value in values.items():
                self._writer.add_scalar(key, value, step)
        elif self._wandb is not None:
            self._wandb.log(dict(values), step=step)

    def image(self, tag: str, image_bgr: np.ndarray, step: int) -> None:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        if self._writer is not None:
            self._writer.add_image(tag, rgb, step, dataformats="HWC")
        elif self._wandb is not None:
            self._wandb.log({tag: self._wandb.Image(rgb)}, step=step)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
        if self._wandb is not None:
            self._wandb.finish()


# --------------------------------------------------------------------------
# Train / evaluate
# --------------------------------------------------------------------------
def to_device(batch: Dict[str, torch.Tensor], device: torch.device
              ) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def train_one_epoch(model: nn.Module, loader, criterion: DetectionLoss,
                    optimizer: torch.optim.Optimizer, scheduler: LambdaLR,
                    scaler: "torch.amp.GradScaler", device: torch.device,
                    grad_clip: float, use_amp: bool) -> Dict[str, float]:
    model.train()
    sums: Dict[str, float] = defaultdict(float)
    seen = 0
    for batch in loader:
        batch = to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=use_amp):
            heat, reg = model(batch["image"])
        losses = criterion(heat.float(), reg.float(), batch)
        if not torch.isfinite(losses["total"]):
            print("warning: non-finite loss, skipping batch")
            continue
        scaler.scale(losses["total"]).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        n = batch["image"].size(0)
        seen += n
        for key, value in losses.items():
            sums[key] += value.item() * n
    return {k: v / max(seen, 1) for k, v in sums.items()}


@torch.no_grad()
def evaluate(model: nn.Module, loader, criterion: DetectionLoss,
             device: torch.device, num_classes: int, stride: int
             ) -> Dict[str, float]:
    model.eval()
    sums: Dict[str, float] = defaultdict(float)
    seen = 0
    all_preds, all_gts = [], []
    for batch in loader:
        batch = to_device(batch, device)
        heat, reg = model(batch["image"])
        losses = criterion(heat.float(), reg.float(), batch)
        n = batch["image"].size(0)
        seen += n
        for key, value in losses.items():
            sums[key] += value.item() * n
        all_preds += decode_predictions(heat, reg, stride)
        mask = batch["reg_mask"].cpu().numpy() > 0
        boxes, labels = batch["boxes"].cpu().numpy(), batch[
            "labels"].cpu().numpy()
        for i in range(n):
            all_gts.append({"boxes": boxes[i][mask[i]],
                            "labels": labels[i][mask[i]]})
    out = {k: v / max(seen, 1) for k, v in sums.items()}
    out["map50"] = mean_average_precision(all_preds, all_gts, num_classes)
    return out


def contact_sheet(tiles: List[np.ndarray], columns: int = 4) -> np.ndarray:
    tiles = tiles + [np.zeros_like(tiles[0])] * (-len(tiles) % columns)
    rows = [np.hstack(tiles[i:i + columns])
            for i in range(0, len(tiles), columns)]
    return np.vstack(rows)


def log_augmented_samples(logger: ExperimentLogger,
                          dataset: CocoDetectionDataset, epoch: int,
                          count: int = 8) -> None:
    """Show what the network actually sees this epoch (after augmentation)."""
    dataset.set_epoch(epoch)
    tiles = [sample_to_image(dataset[i], dataset.class_names)
             for i in range(min(count, len(dataset.samples)))]
    logger.image("samples/augmented_train", contact_sheet(tiles), epoch)


@torch.no_grad()
def log_val_predictions(logger: ExperimentLogger, model: nn.Module,
                        dataset: CocoDetectionDataset, device: torch.device,
                        epoch: int, stride: int, count: int = 8) -> None:
    model.eval()
    items = [dataset[i] for i in range(min(count, len(dataset.samples)))]
    images = torch.stack([it["image"] for it in items]).to(device)
    heat, reg = model(images)
    preds = decode_predictions(heat, reg, stride, topk=30, score_thr=0.3)
    tiles = []
    for item, pred in zip(items, preds):
        tile = sample_to_image(item, dataset.class_names)  # GT in green
        tile = draw_boxes(tile, pred["boxes"], pred["labels"],
                          dataset.class_names, pred["scores"],
                          color=(0, 0, 255))  # predictions in red
        tiles.append(tile)
    logger.image("samples/val_predictions", contact_sheet(tiles), epoch)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--train-ann", type=Path, required=True)
    p.add_argument("--val-ann", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("runs"))
    p.add_argument("--run-name", default=time.strftime("run_%Y%m%d_%H%M%S"))
    p.add_argument("--img-size", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--repeat", type=int, default=4,
                   help="augmented passes over the train set per epoch")
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--grad-clip", type=float, default=10.0)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--monitor", choices=["val_loss", "val_map50"],
                   default="val_loss")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--logger", choices=["tensorboard", "wandb", "none"],
                   default="tensorboard")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", action="store_true",
                   help="mixed precision (CUDA only)")
    p.add_argument("--device", default="auto")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    stride = 4
    seed_everything(args.seed)
    device = torch.device("cuda" if args.device == "auto"
                          and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    use_amp = args.amp and device.type == "cuda"
    run_dir = args.out_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v
              for k, v in vars(args).items()}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    train_ds = CocoDetectionDataset(args.train_ann, args.images, args.img_size,
                                    train=True, stride=stride,
                                    repeat=args.repeat, seed=args.seed)
    val_ds = CocoDetectionDataset(args.val_ann, args.images, args.img_size,
                                  train=False, stride=stride, seed=args.seed)
    if train_ds.class_names != val_ds.class_names:
        raise ValueError("train / val categories differ")
    num_classes = len(train_ds.class_names)
    train_loader = build_dataloader(train_ds, args.batch_size, True,
                                    args.workers, args.seed)
    val_loader = build_dataloader(val_ds, args.batch_size, False,
                                  args.workers, args.seed)

    model = TinyCenterNet(num_classes).to(device)
    criterion = DetectionLoss(stride)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    steps_per_epoch = len(train_loader)
    if steps_per_epoch == 0:
        raise ValueError("no training batches: lower --batch-size or raise "
                         "--repeat")
    scheduler = build_scheduler(optimizer, args.epochs * steps_per_epoch,
                                args.warmup_epochs * steps_per_epoch)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    mode = "min" if args.monitor == "val_loss" else "max"
    stopper = EarlyStopping(args.patience, min_delta=1e-4, mode=mode)
    logger = ExperimentLogger(args.logger, run_dir, args.run_name, config)
    print(f"device={device} params={count_parameters(model):,} "
          f"train_imgs={len(train_ds.samples)} val_imgs={len(val_ds.samples)} "
          f"classes={train_ds.class_names}")

    metrics_path = run_dir / "metrics.jsonl"
    metrics_path.write_text("")
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_ds.set_epoch(epoch)
        train = train_one_epoch(model, train_loader, criterion, optimizer,
                                scheduler, scaler, device, args.grad_clip,
                                use_amp)
        val = evaluate(model, val_loader, criterion, device, num_classes,
                       stride)
        row = {"epoch": epoch,
               "train_loss": train["total"], "train_heatmap": train["heatmap"],
               "train_giou": train["giou"], "train_offset": train["offset"],
               "val_loss": val["total"], "val_heatmap": val["heatmap"],
               "val_giou": val["giou"], "val_map50": val["map50"],
               "lr": optimizer.param_groups[0]["lr"],
               "seconds": round(time.time() - start, 2)}
        with open(metrics_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        # "train_loss" -> "train/loss", "val_map50" -> "val/map50", "lr" -> "lr"
        logger.scalars({k.replace("_", "/", 1): v for k, v in row.items()
                        if k != "epoch"}, epoch)
        log_augmented_samples(logger, train_ds, epoch)
        log_val_predictions(logger, model, val_ds, device, epoch, stride)

        improved = stopper.step(row[args.monitor], epoch)
        state = {"model": model.state_dict(), "epoch": epoch, "config": config,
                 "class_names": train_ds.class_names, "metrics": row}
        torch.save(state, run_dir / "last.pt")
        if improved:
            torch.save(state, run_dir / "best.pt")
        print(f"epoch {epoch:03d} train {row['train_loss']:.4f} "
              f"val {row['val_loss']:.4f} mAP50 {row['val_map50']:.3f} "
              f"lr {row['lr']:.2e} {'*' if improved else ''}")
        if stopper.should_stop:
            print(f"early stopping at epoch {epoch} "
                  f"(best epoch {stopper.best_epoch})")
            break

    summary = {"best_epoch": stopper.best_epoch, "monitor": args.monitor,
               "best_value": stopper.best, "epochs_run": epoch,
               "early_stopped": stopper.should_stop}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.close()
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
