#!/usr/bin/env python
"""Reverse arrows: train on Chapman or Georgia, evaluate/adapt on the other public archives.

PTB-XL as source is already the midterm pipeline. This driver trains a source on a
target archive, then scores unadapted transfer and runs TS / linear probing.

Resumes from existing checkpoints, eval JSON, and adaptation CSVs.
--quick writes *_quick files and must not be quoted as scores.
A full CPU train is long. LoRA is not a Fall method.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
# Public archives that can act as source or target.
PUBLIC = ("ptbxl", "chapman", "georgia")


def utc_now() -> str:
    """Current time in UTC, ISO format (for the status file)."""
    return datetime.now(timezone.utc).isoformat()


def write_status(path: Path, payload: dict) -> None:
    """Write the progress JSON so a long run can be checked while it is going."""
    payload = dict(payload)
    payload["updated_utc"] = utc_now()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"status: {path}", flush=True)


def run(cmd: list[str]) -> None:
    """Run one of the other scripts as a subprocess; stop if it fails."""
    print("\n==>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def main() -> None:
    """Train a Chapman/Georgia source (if needed), then evaluate and adapt on each other archive.

    Each step is skipped when its output already exists, unless ``--force``.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="chapman", choices=list(PUBLIC))
    parser.add_argument("--targets", nargs="+", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--reps", type=int, default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-adapt", action="store_true")
    parser.add_argument("--force", action="store_true", help="Retrain / re-eval even if outputs exist")
    args = parser.parse_args()

    targets = args.targets or [name for name in PUBLIC if name != args.source]
    # Flags passed through unchanged to train_source / eval_ood / run_adaptation.
    extra = []
    if args.config:
        extra += ["--config", args.config]
    if args.data_root:
        extra += ["--data-root", args.data_root]
    if args.output_dir:
        extra += ["--output-dir", args.output_dir]
    if args.epochs:
        extra += ["--epochs", str(args.epochs)]
    if args.batch_size:
        extra += ["--batch-size", str(args.batch_size)]
    if args.quick:
        extra.append("--quick")

    out_root = Path(args.output_dir) if args.output_dir else ROOT / "results"
    stem = f"{args.source}_snomed_shared"
    if args.quick:
        stem += "_quick"
    ckpt = out_root / "checkpoints" / f"{stem}.pt"
    id_json = out_root / "eval" / f"{stem}_id.json"
    status_path = out_root / f"reverse_{args.source}_status.json"
    status = {
        "source": args.source,
        "targets": targets,
        "checkpoint": str(ckpt),
        "quick": args.quick,
        "steps": {},
    }
    write_status(status_path, status)

    # Step 1: source model.
    if args.skip_train:
        status["steps"]["train"] = "skipped"
    elif ckpt.exists() and id_json.exists() and not args.force:
        print(f"checkpoint and ID eval already at {ckpt}; skip train (pass --force to redo)", flush=True)
        status["steps"]["train"] = "cached"
    else:
        status["steps"]["train"] = "running"
        write_status(status_path, status)
        run([PY, "scripts/train_source.py", "--dataset", args.source, "--task", "snomed_shared", *extra])
        status["steps"]["train"] = "done"
    write_status(status_path, status)

    if not ckpt.exists():
        raise FileNotFoundError(f"Missing source checkpoint {ckpt}. Train first or drop --skip-train.")

    # Steps 2-3 for each target: unadapted OOD score, then TS / LP adaptation.
    for target in targets:
        ood_json = out_root / "eval" / f"{stem}_ood_{target}.json"
        pmin = out_root / "adaptation" / f"{args.source}_to_{target}_pmin.csv"
        if args.skip_eval:
            status["steps"][f"eval_{target}"] = "skipped"
        elif ood_json.exists() and not args.force:
            print(f"OOD eval already at {ood_json}; skip (pass --force to redo)", flush=True)
            status["steps"][f"eval_{target}"] = "cached"
        else:
            status["steps"][f"eval_{target}"] = "running"
            write_status(status_path, status)
            run(
                [
                    PY,
                    "scripts/eval_ood.py",
                    "--checkpoint",
                    str(ckpt),
                    "--target",
                    target,
                    "--task",
                    "snomed_shared",
                    *extra,
                ]
            )
            status["steps"][f"eval_{target}"] = "done"
        write_status(status_path, status)

        if args.skip_adapt:
            status["steps"][f"adapt_{target}"] = "skipped"
            write_status(status_path, status)
            continue
        status["steps"][f"adapt_{target}"] = "running"
        write_status(status_path, status)
        adapt = [
            PY,
            "scripts/run_adaptation.py",
            "--checkpoint",
            str(ckpt),
            "--source",
            args.source,
            "--target",
            target,
            "--task",
            "snomed_shared",
            *extra,
        ]
        if args.reps is not None:
            adapt += ["--reps", str(args.reps)]
        run(adapt)
        status["steps"][f"adapt_{target}"] = "done"
        write_status(status_path, status)

    status["finished_utc"] = utc_now()
    status["skip_train"] = args.skip_train
    status["skip_eval"] = args.skip_eval
    status["skip_adapt"] = args.skip_adapt
    status["force"] = args.force
    status["reps"] = args.reps
    write_status(status_path, status)
    print(f"\nReverse-arrow pipeline finished. Status written to {status_path}")


if __name__ == "__main__":
    main()
