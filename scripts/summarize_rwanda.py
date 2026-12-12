#!/usr/bin/env python
"""Print the Rwanda tables: unadapted per-class AUROC and the TS/LP grid (mean +/- SD).

Reads the local ``*_ood_rwanda.npz`` / ``.json`` files and the
``*_to_rwanda.csv`` adaptation results, and writes the aggregate numbers to
``results/eval/rwanda_summary.json`` (no patient-level data).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# Make the local ``sea`` package importable without installing it.
sys.path.insert(0, str(ROOT / "src"))

from sea.metrics import per_class_auroc  # noqa: E402

# Same order as ``snomed_shared`` in configs/default.yaml.
LABELS = ["AF", "IAVB", "LBBB", "RBBB", "NSR", "PAC", "SB", "STach", "TAb", "LAD"]


def per_class(npz: Path) -> dict:
    """``{label: (n_positives, auroc)}`` from a saved .npz; AUROC is None when undefined."""
    data = np.load(npz)
    y = data["y_true"] if "y_true" in data.files else data["y"]
    logits = data["logits"]
    prob = 1.0 / (1.0 + np.exp(-logits))
    out = per_class_auroc(y, prob, LABELS)
    return {k: (int(y[:, i].sum()), None if np.isnan(v) else round(v, 3)) for i, (k, v) in enumerate(out.items())}


def grid(csv: Path) -> pd.DataFrame:
    """Mean and SD over repeats for each method x budget x metric."""
    frame = pd.read_csv(csv)
    table = (
        frame.groupby(["method", "P", "metric"])["value"]
        .agg(["mean", "std"])
        .reset_index()
        .pivot_table(index=["method", "P"], columns="metric", values=["mean", "std"])
    )
    return table.round(3)


def main() -> None:
    """Print and save the Rwanda summary tables."""
    out = {}
    eval_dir = ROOT / "results" / "eval"
    for npz in sorted(eval_dir.glob("*_ood_rwanda.npz")):
        meta = json.loads(npz.with_suffix(".json").read_text(encoding="utf-8"))
        auroc = meta["metrics"]["macro_auroc"]
        out[npz.stem] = {
            "macro_auroc": [round(auroc["point"], 3), round(auroc["ci_low"], 3), round(auroc["ci_high"], 3)],
            "brier": round(meta["metrics"]["brier"]["point"], 3),
            "ece": round(meta["metrics"]["ece"]["point"], 3),
            "per_class": per_class(npz),
        }
        print(npz.stem, out[npz.stem])
    for csv in sorted((ROOT / "results" / "adaptation").glob("*_to_rwanda.csv")):
        print("\n==", csv.stem)
        print(grid(csv).to_string())
    (eval_dir / "rwanda_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
