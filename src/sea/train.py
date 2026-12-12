"""Train the source model (resnet1d_wang) and the helpers shared by evaluation code.

Training uses BCE-with-logits (multi-label), AdamW, a cosine learning-rate
schedule and early stopping on validation macro-AUROC. The best epoch is
saved as ``<output_dir>/checkpoints/<tag>.pt``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from .metrics import metric_bundle
from .models.resnet1d import resnet1d_wang


def resolve_device(name: str = "auto") -> torch.device:
    """Return the torch device: ``"auto"`` picks CUDA if available, else CPU."""
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_loader(
    dataset,
    indices,
    cfg: dict[str, Any],
    shuffle: bool = False,
    drop_last: bool = False,
) -> DataLoader:
    """Build a DataLoader over ``dataset[indices]`` using the batch size from the config."""
    train_cfg = cfg["train"]
    device = resolve_device(cfg.get("device", "auto"))
    return DataLoader(
        Subset(dataset, np.asarray(indices).tolist()),
        batch_size=train_cfg["batch_size"],
        shuffle=shuffle,
        num_workers=train_cfg.get("num_workers", 0),
        pin_memory=device.type == "cuda",
        drop_last=drop_last,
    )


def collect_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Run the model in eval mode over ``loader`` and return ``(y_true, logits)`` as numpy arrays."""
    model.eval()
    logits_all, y_all = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            logits_all.append(model(x).cpu().numpy())
            y_all.append(y.numpy())
    return np.concatenate(y_all), np.concatenate(logits_all)


def collect_logits_and_pooled_features(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One eval pass that returns labels, source logits and frozen pooled features.

    The pooled features (input to the final BN + dropout + linear layer) are
    cached so that linear probing can be repeated many times on the target
    without running the ResNet again. The logits are computed through the same
    head layers, so they match ``model(x)`` exactly.
    """
    model.eval()
    y_all, logits_all, feats_all = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            maps = model.features(x)
            pooled = model.head.flatten(model.head.pool(maps))
            logits_all.append(model.head.fc(model.head.drop(model.head.bn(pooled))).cpu().numpy())
            feats_all.append(pooled.cpu().numpy())
            y_all.append(y.numpy())
    return np.concatenate(y_all), np.concatenate(logits_all), np.concatenate(feats_all)


def train_one_model(
    dataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    num_classes: int,
    cfg: dict[str, Any],
    out_dir: Path,
    tag: str,
) -> dict[str, Any]:
    """Train resnet1d_wang on ``train_idx`` and keep the epoch with the best validation AUROC.

    Returns a summary dict (best AUROC, checkpoint path, per-epoch history) and
    also writes it to ``<tag>_train.json`` plus a training-curve figure.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg.get("device", "auto"))
    train_cfg = cfg["train"]
    model = resnet1d_wang(
        num_classes=num_classes,
        input_channels=cfg["signal"]["n_leads"],
        inplanes=cfg["model"]["inplanes"],
        dropout=cfg["model"]["dropout"],
    ).to(device)

    # Shuffle only the training data; validation order does not matter.
    train_loader = make_loader(dataset, train_idx, cfg, shuffle=True)
    val_loader = make_loader(dataset, val_idx, cfg, shuffle=False)

    # pos_weight stabilizes rare diagnostic / SNOMED labels
    y_train = dataset.labels[train_idx]
    pos = y_train.sum(axis=0)
    neg = len(y_train) - pos
    pos_weight = torch.tensor(np.clip(neg / np.clip(pos, 1, None), 1.0, 20.0), dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    # AdamW + cosine decay over the planned number of epochs.
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_cfg["epochs"])
    # Mixed precision (AMP) on GPU only; on CPU the scaler is a no-op.
    scaler = torch.amp.GradScaler("cuda", enabled=train_cfg.get("amp", True) and device.type == "cuda")

    best_auroc = -1.0
    best_path = out_dir / f"{tag}.pt"
    history = []
    patience = 0

    for epoch in range(1, train_cfg["epochs"] + 1):
        model.train()
        running = 0.0
        n_seen = 0
        progress = tqdm(train_loader, desc=f"{tag} epoch {epoch}", leave=False)
        for x, y in progress:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            if train_cfg.get("grad_clip"):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.item()) * len(x)
            n_seen += len(x)
            progress.set_postfix(loss=f"{running / max(n_seen, 1):.4f}")
        scheduler.step()

        # End of epoch: score on the validation split.
        y_val, logits_val = collect_logits(model, val_loader, device)
        metrics = metric_bundle(y_val, logits_val, n_bins=cfg["eval"]["ece_bins"])
        metrics["epoch"] = epoch
        metrics["train_loss"] = running / max(n_seen, 1)
        history.append(metrics)
        print(f"{tag} epoch {epoch}: val AUROC={metrics['macro_auroc']:.4f} brier={metrics['brier']:.4f} ece={metrics['ece']:.4f}")

        # Keep the checkpoint with the best validation AUROC; stop early if it has
        # not improved for `early_stop_patience` epochs.
        if metrics["macro_auroc"] > best_auroc:
            best_auroc = metrics["macro_auroc"]
            patience = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "num_classes": num_classes,
                    "config": cfg,
                    "val_metrics": metrics,
                    "tag": tag,
                },
                best_path,
            )
        else:
            patience += 1
            if patience >= train_cfg.get("early_stop_patience", 8):
                print(f"{tag}: early stop at epoch {epoch}")
                break

    summary = {"best_val_auroc": best_auroc, "checkpoint": str(best_path), "history": history}
    (out_dir / f"{tag}_train.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    try:
        # Plotting is optional: a missing matplotlib backend should not fail training.
        from .viz import plot_training_history

        plot_training_history(
            history,
            Path(cfg["output_dir"]) / "figures" / f"{tag}_train.png",
            f"{tag} validation curves",
        )
    except Exception as exc:
        print(f"training figure skipped: {exc}")
    return summary


def load_trained_model(checkpoint: Path, cfg: dict[str, Any], device: torch.device | None = None) -> nn.Module:
    """Rebuild resnet1d_wang and load weights from a checkpoint written by ``train_one_model``."""
    device = device or resolve_device(cfg.get("device", "auto"))
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model = resnet1d_wang(
        num_classes=payload["num_classes"],
        input_channels=cfg["signal"]["n_leads"],
        inplanes=cfg["model"]["inplanes"],
        dropout=cfg["model"]["dropout"],
    )
    model.load_state_dict(payload["model"])
    return model.to(device)
