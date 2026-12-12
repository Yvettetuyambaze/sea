#!/usr/bin/env python
"""Recompute PTB-XL ID CIs at record vs patient level from saved logits.

Uses official fold 10 and ptbxl_database.csv patient_id. Does not retrain.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# Make the local ``sea`` package importable without installing it.
sys.path.insert(0, str(ROOT / "src"))

from sea.config import add_runtime_args, apply_runtime_args, load_config, resolve_config_path
from sea.data.discover import find_ptbxl_root
from sea.evaluate import evaluate_arrays, save_eval
from sea.viz import figure_dir, plot_record_vs_patient_ci, write_html_index


def _fold10_patient_ids(cfg: dict) -> np.ndarray:
    """Patient id of every PTB-XL fold-10 (test) record, in the same order as the saved logits."""
    candidates = [
        Path(cfg["datasets"]["ptbxl"]["root"]),
        Path(cfg["data_root"]) / "ptbxl",
    ]
    csv_path = None
    for root in candidates:
        path = root / "ptbxl_database.csv"
        if path.exists():
            csv_path = path
            break
    if csv_path is None:
        found = find_ptbxl_root(Path(cfg["data_root"]))
        if found is not None:
            csv_path = found / "ptbxl_database.csv"
    if csv_path is None or not csv_path.exists():
        raise FileNotFoundError("Need ptbxl_database.csv to recover fold-10 patient ids")
    db = pd.read_csv(csv_path, index_col="ecg_id")
    folds = db["strat_fold"].astype(int)
    return db.loc[folds == 10, "patient_id"].to_numpy()


def _summarise(tag: str, result: dict) -> dict:
    """Compact row with the metrics of one bootstrap run (for the summary JSON / figure)."""
    auroc = result["metrics"]["macro_auroc"]
    brier = result["metrics"]["brier"]
    ece = result["metrics"]["ece"]
    return {
        "tag": tag,
        "bootstrap_level": result["bootstrap_level"],
        "n": result["n"],
        "n_groups": result["n_groups"],
        "macro_auroc": auroc,
        "brier": brier,
        "ece": ece,
        "chance_test": result["chance_test"],
    }


def main() -> None:
    """For each saved .npz, compute the CI twice (record- and patient-level) and compare.

    The point estimate is the same; only the width of the interval can change,
    because some PTB-XL patients have more than one ECG.
    """
    parser = argparse.ArgumentParser()
    add_runtime_args(parser)
    parser.add_argument(
        "--npz",
        nargs="+",
        default=[
            "results/eval/ptbxl_superclass_id.npz",
            "results/eval/ptbxl_snomed_shared_id.npz",
        ],
    )
    args = parser.parse_args()
    cfg = apply_runtime_args(load_config(resolve_config_path(args, ROOT)).raw, args)
    groups_all = _fold10_patient_ids(cfg)

    rows = []
    for rel in args.npz:
        path = Path(rel)
        if not path.is_absolute():
            path = ROOT / path
        if not path.exists():
            print(f"skip missing {path}")
            continue
        payload = np.load(path, allow_pickle=True)
        y_true = payload["y_true"]
        logits = payload["logits"]
        # Newer .npz files store patient ids; older ones need them rebuilt from the CSV.
        if "groups" in payload.files:
            groups = payload["groups"]
        else:
            if len(groups_all) != len(y_true):
                raise ValueError(
                    f"{path.name}: fold-10 groups n={len(groups_all)} != logits n={len(y_true)}"
                )
            groups = groups_all
        record = evaluate_arrays(y_true, logits, cfg, seed=cfg["seed"], groups=None)
        patient = evaluate_arrays(y_true, logits, cfg, seed=cfg["seed"], groups=groups)
        rec_row = _summarise(f"{path.stem}_record", record)
        pat_row = _summarise(f"{path.stem}_patient", patient)
        rows.extend([rec_row, pat_row])
        out = path.with_name(path.stem + "_patient.json")
        save_eval(patient, out)
        rec_out = path.with_name(path.stem + "_record.json")
        save_eval(record, rec_out)
        a = patient["metrics"]["macro_auroc"]
        b = record["metrics"]["macro_auroc"]
        print(
            f"{path.stem}: point={a['point']:.4f}  "
            f"record CI [{b['ci_low']:.4f}, {b['ci_high']:.4f}]  "
            f"patient CI [{a['ci_low']:.4f}, {a['ci_high']:.4f}]  "
            f"n={patient['n']} patients={patient['n_groups']}"
        )

    summary_path = Path(cfg["output_dir"]) / "eval" / "ptbxl_patient_bootstrap.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"wrote {summary_path}")
    if rows:
        figs = figure_dir(cfg["output_dir"])
        plot_record_vs_patient_ci(rows, figs / "25_ptbxl_record_vs_patient_ci.png")
        write_html_index(cfg["output_dir"])


if __name__ == "__main__":
    main()
