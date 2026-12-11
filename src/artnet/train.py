import argparse
import csv
import dataclasses
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from . import data
from .evaluate import compute_metrics, predict
from .model import build_model
from .utils import get_device, save_json, seed_everything


@dataclass
class TrainConfig:
    data_dir: str = "/kaggle/input/datasets/ikarus777/best-artworks-of-all-time/images/images"
    cache_dir: str = "cache/artworks_384"
    out_dir: str = "runs/artnet"
    cache_short_side: int = 384
    crop_size: int = 224
    eval_resize: int = 288
    epochs: int = 100
    batch_size: int = 64
    lr: float = 2e-3
    weight_decay: float = 0.05
    warmup_pct: float = 0.1
    label_smoothing: float = 0.1
    class_weight_power: float = 0.5
    cutmix_prob: float = 0.5
    cutmix_alpha: float = 1.0
    ema_decay: float = 0.999
    grad_clip: float = 2.0
    dropout: float = 0.3
    val_frac: float = 0.15
    test_frac: float = 0.15
    num_workers: int = 4
    seed: int = 42


def cutmix(images, targets, alpha=1.0):
    """Paste a random rectangle from another painting in the batch.

    Preferred over Mixup here: Mixup blends two paintings pixel by pixel and
    creates brush textures that exist in neither, while CutMix keeps every
    local patch a real piece of a real painting.
    """
    lam = np.random.beta(alpha, alpha)
    index = torch.randperm(images.size(0), device=images.device)
    h, w = images.shape[2:]
    cut_h, cut_w = int(h * np.sqrt(1 - lam)), int(w * np.sqrt(1 - lam))
    cy, cx = np.random.randint(h), np.random.randint(w)
    y1, y2 = np.clip([cy - cut_h // 2, cy + cut_h // 2], 0, h)
    x1, x2 = np.clip([cx - cut_w // 2, cx + cut_w // 2], 0, w)

    images = images.clone()
    images[:, :, y1:y2, x1:x2] = images[index, :, y1:y2, x1:x2]
    lam = 1 - (y2 - y1) * (x2 - x1) / (h * w)
    return images, targets[index], lam


def param_groups(model, weight_decay):
    """Apply weight decay to conv/linear weights only, not to biases or BatchNorm."""
    decay, no_decay = [], []
    for p in model.parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def make_loaders(cfg, rows, artist_to_idx, device):
    train_paths, train_labels = data.subset(rows, "train", artist_to_idx)
    val_paths, val_labels = data.subset(rows, "val", artist_to_idx)

    train_ds = data.ArtworkDataset(train_paths, train_labels, data.train_transform(cfg.crop_size))
    val_ds = data.ArtworkDataset(val_paths, val_labels, data.eval_transform(cfg.crop_size, cfg.eval_resize))

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
                              pin_memory=pin, drop_last=True, persistent_workers=cfg.num_workers > 0)
    val_loader = DataLoader(val_ds, cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=pin)
    return train_loader, val_loader, train_labels


def train(cfg: TrainConfig):
    seed_everything(cfg.seed)
    device = get_device()
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = data.build_cache(cfg.data_dir, cfg.cache_dir, cfg.cache_short_side)
    rows = data.split_samples(samples, cfg.val_frac, cfg.test_frac, cfg.seed)
    classes = sorted({artist for _, artist in samples})
    artist_to_idx = {a: i for i, a in enumerate(classes)}

    data.save_split(rows, out_dir / "split.csv")
    save_json(classes, out_dir / "classes.json")
    model_kwargs = {"dropout": cfg.dropout}
    save_json({**dataclasses.asdict(cfg), "model_kwargs": model_kwargs}, out_dir / "config.json")

    train_loader, val_loader, train_labels = make_loaders(cfg, rows, artist_to_idx, device)
    print(f"{len(classes)} artists | train {len(train_loader.dataset)} | val {len(val_loader.dataset)} | device {device}")

    model = build_model(len(classes), **model_kwargs).to(device, memory_format=torch.channels_last)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(cfg.ema_decay), use_buffers=True)
    train_model = nn.DataParallel(model) if torch.cuda.device_count() > 1 else model

    weights = data.class_weights(train_labels, len(classes), cfg.class_weight_power).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg.lr, epochs=cfg.epochs, steps_per_epoch=len(train_loader), pct_start=cfg.warmup_pct
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    best_score = -1.0
    history = []
    for epoch in range(1, cfg.epochs + 1):
        start = time.time()
        train_model.train()
        running_loss, seen = 0.0, 0

        for images, targets in train_loader:
            images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
            targets = targets.to(device, non_blocking=True)

            with torch.autocast(device.type, enabled=use_amp):
                if np.random.rand() < cfg.cutmix_prob:
                    images, targets_b, lam = cutmix(images, targets, cfg.cutmix_alpha)
                    logits = train_model(images)
                    loss = lam * criterion(logits, targets) + (1 - lam) * criterion(logits, targets_b)
                else:
                    loss = criterion(train_model(images), targets)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update_parameters(model)

            running_loss += loss.item() * images.size(0)
            seen += images.size(0)

        # The EMA copy of the weights is smoother and usually generalises better
        # than the raw weights, so it is the one we validate and keep.
        probs, labels = predict(ema.module, val_loader, device)
        metrics = compute_metrics(probs, labels)
        row = {"epoch": epoch, "train_loss": running_loss / seen, **metrics, "seconds": time.time() - start}
        history.append(row)
        print(f"epoch {epoch:3d}/{cfg.epochs} | loss {row['train_loss']:.3f} | "
              f"val acc {metrics['top1']:.2%} | val balanced acc {metrics['balanced_acc']:.2%} | {row['seconds']:.0f}s")

        # Balanced accuracy weights every artist equally, so a model cannot look
        # good just by being right about van Gogh (877 paintings) and Degas (702).
        if metrics["balanced_acc"] > best_score:
            best_score = metrics["balanced_acc"]
            torch.save({"model": ema.module.state_dict(), "epoch": epoch, "val": metrics}, out_dir / "best.pt")

        with open(out_dir / "history.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)

    torch.save({"model": ema.module.state_dict(), "epoch": cfg.epochs}, out_dir / "last.pt")
    print(f"Best val balanced accuracy: {best_score:.2%}. Run `python -m artnet.evaluate --run {out_dir}` for test results.")
    return out_dir


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train ArtNet from scratch on the Best Artworks of All Time dataset.")
    for field in dataclasses.fields(TrainConfig):
        parser.add_argument(f"--{field.name.replace('_', '-')}", type=field.type, default=field.default)
    return TrainConfig(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    train(parse_args())
