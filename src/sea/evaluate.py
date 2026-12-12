"""Run a model on a test split and turn its outputs into metrics with bootstrap CIs.

The result dict holds the metrics (saved as JSON by ``save_eval``) and the raw
labels/logits (saved as .npz by ``save_arrays``, kept local and not committed).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .metrics import bootstrap_metrics, chance_level_test
from .train import collect_logits, make_loader, resolve_device


def evaluate_loader(
    model,
    loader,
    cfg: dict[str, Any],
    seed: int = 0,
    groups: np.ndarray | None = None,
) -> dict[str, Any]:
    """Predict on every batch of ``loader`` and score the predictions."""
    device = resolve_device(cfg.get("device", "auto"))
    y_true, logits = collect_logits(model, loader, device)
    return evaluate_arrays(y_true, logits, cfg, seed=seed, groups=groups)


def evaluate_arrays(
    y_true: np.ndarray,
    logits: np.ndarray,
    cfg: dict[str, Any],
    seed: int = 0,
    groups: np.ndarray | None = None,
) -> dict[str, Any]:
    """Score labels/logits that are already in memory.

    ``groups`` (patient ids, same order as the rows) switches the bootstrap to
    patient level. The returned dict has ``n`` (records), ``n_groups`` (patients),
    ``bootstrap_level``, ``metrics``, ``chance_test`` and the raw arrays.
    """
    boot = bootstrap_metrics(
        y_true,
        logits,
        n_boot=cfg["eval"]["bootstrap_n"],
        seed=seed,
        n_bins=cfg["eval"]["ece_bins"],
        groups=groups,
    )
    # Take the helper values out so only real metrics end up in the JSON.
    draws = boot.pop("_auroc_draws")
    n_groups = boot.pop("_n_groups")
    level = boot.pop("_level")
    chance = chance_level_test(draws)
    return {
        "n": int(len(y_true)),
        "n_groups": int(n_groups),
        "bootstrap_level": level,
        "metrics": boot,
        "chance_test": chance,
        "y_true": y_true,
        "logits": logits,
        "groups": groups,
    }


def evaluate_indices(
    model,
    dataset,
    indices: np.ndarray,
    cfg: dict[str, Any],
    seed: int = 0,
    groups: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate on the subset ``indices`` of ``dataset`` (for example the test split)."""
    loader = make_loader(dataset, indices, cfg, shuffle=False)
    if groups is not None:
        # Keep the patient ids aligned with the rows of this subset.
        groups = np.asarray(groups)[np.asarray(indices)]
    return evaluate_loader(model, loader, cfg, seed=seed, groups=groups)


def save_eval(result: dict[str, Any], path: Path, drop_arrays: bool = True) -> None:
    """Write the metrics to JSON. Raw arrays are dropped by default to keep the file small."""
    drop = {"y_true", "logits", "groups"} if drop_arrays else set()
    payload = {k: v for k, v in result.items() if k not in drop}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")


def save_arrays(result: dict[str, Any], path: Path) -> None:
    """Save labels and logits (and patient ids if present) to a compressed .npz.

    These per-record files let later scripts re-score without re-running the
    model. They are git-ignored and stay on the local machine.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"y_true": result["y_true"], "logits": result["logits"]}
    if result.get("groups") is not None:
        payload["groups"] = np.asarray(result["groups"])
    np.savez_compressed(path, **payload)


def _json_default(obj):
    """Make numpy scalars/arrays JSON-serialisable."""
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    raise TypeError(type(obj))
