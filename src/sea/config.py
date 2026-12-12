"""Load the YAML configuration and apply command-line / environment overrides.

Every script reads ``configs/default.yaml`` (or ``runtime.yaml`` / ``colab.yaml``,
see ``resolve_config_path``) into a plain dict. The same dict is passed around
the whole code base, so a run is fully described by one config file plus the
command-line flags added in ``add_runtime_args``.
"""

from __future__ import annotations

import argparse
import copy
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Config:
    """Thin wrapper around the parsed YAML dict that also remembers its file path."""
    raw: dict[str, Any]
    path: Path

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    @property
    def data_root(self) -> Path:
        """Folder that holds all downloaded datasets."""
        return Path(self.raw["data_root"])

    @property
    def output_dir(self) -> Path:
        """Folder where checkpoints, metrics JSON and figures are written."""
        return Path(self.raw["output_dir"])


def load_config(path: str | Path = "configs/default.yaml") -> Config:
    """Read a YAML config file and apply the SEA_* environment overrides."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    raw = apply_env_overrides(raw)
    return Config(raw=raw, path=path)


def apply_env_overrides(raw: dict[str, Any]) -> dict[str, Any]:
    """Let SEA_DATA_ROOT / SEA_OUTPUT_DIR environment variables replace the YAML paths.

    This is handy on Colab or a cluster, where the data lives somewhere other
    than the repository folder.
    """
    data_root = os.environ.get("SEA_DATA_ROOT", "").strip()
    output_dir = os.environ.get("SEA_OUTPUT_DIR", "").strip()
    if data_root:
        rebase_dataset_roots(raw, Path(data_root))
    if output_dir:
        raw["output_dir"] = output_dir
    return raw


def rebase_dataset_roots(raw: dict[str, Any], data_root: Path) -> dict[str, Any]:
    """Point every dataset with a *relative* root at ``data_root/<dataset>``.

    Absolute paths in the YAML are left alone, so a dataset stored elsewhere
    on disk keeps working.
    """
    data_root = Path(data_root)
    raw["data_root"] = str(data_root)
    defaults = {
        "ptbxl": data_root / "ptbxl",
        "chapman": data_root / "chapman",
        "georgia": data_root / "georgia",
        "cpsc": data_root / "cpsc",
        "mimic": data_root / "mimic-iv-ecg",
        "rwanda": data_root / "rwanda",
    }
    for name, folder in defaults.items():
        if name in raw.get("datasets", {}):
            current = Path(raw["datasets"][name]["root"])
            if not current.is_absolute():
                raw["datasets"][name]["root"] = str(folder)
    return raw


def is_quick(cfg: dict[str, Any]) -> bool:
    """True when the run uses ``--quick`` (tiny splits for a wiring check)."""
    return int((cfg.get("debug") or {}).get("max_split") or 0) > 0


def lead_suffix(cfg: dict[str, Any]) -> str:
    """Return ``"_3lead"`` etc. when only some leads are kept, else ``""``.

    The suffix goes into file names so 3-lead and 12-lead results never overwrite
    each other.
    """
    keep = (cfg.get("signal") or {}).get("keep_leads")
    if not keep or len(keep) >= 12:
        return ""
    return f"_{len(keep)}lead"


def experiment_tag(cfg: dict[str, Any], stem: str) -> str:
    """Build the name used for checkpoints and result files.

    Example: ``ptbxl_snomed_shared`` + 3 leads -> ``ptbxl_snomed_shared_3lead``.
    ``--quick`` runs get a ``_quick`` suffix so they never replace the real results.
    """
    stem = f"{stem}{lead_suffix(cfg)}"
    return f"{stem}_quick" if is_quick(cfg) else stem


def apply_quick(raw: dict[str, Any]) -> dict[str, Any]:
    """Shrink the config for a fast smoke test (128 records per split, 2 epochs, ...)."""
    raw = copy.deepcopy(raw)
    raw.setdefault("debug", {})
    raw["debug"]["max_split"] = 128
    raw["train"]["epochs"] = min(int(raw["train"]["epochs"]), 2)
    raw["adaptation"]["monte_carlo_reps"] = 1
    raw["adaptation"]["linear_probe_epochs"] = 2
    raw["eval"]["bootstrap_n"] = 32
    if "mimic" in raw.get("datasets", {}):
        raw["datasets"]["mimic"]["max_records"] = min(int(raw["datasets"]["mimic"].get("max_records", 8000)), 128)
    return raw


def apply_runtime_args(raw: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Copy the config and apply the command-line flags from ``add_runtime_args``."""
    raw = copy.deepcopy(raw)
    if getattr(args, "data_root", None):
        rebase_dataset_roots(raw, Path(args.data_root))
    if getattr(args, "output_dir", None):
        raw["output_dir"] = args.output_dir
    if getattr(args, "epochs", None):
        raw["train"]["epochs"] = args.epochs
    if getattr(args, "batch_size", None):
        raw["train"]["batch_size"] = args.batch_size
    if getattr(args, "reps", None):
        raw["adaptation"]["monte_carlo_reps"] = args.reps
    if getattr(args, "leads", None):
        # e.g. --leads I II III: other leads are zeroed in ECGDataset
        raw["signal"]["keep_leads"] = list(args.leads)
    if getattr(args, "quick", False):
        raw = apply_quick(raw)
    return raw


def add_runtime_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the shared command-line flags that every script understands."""
    parser.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--reps", type=int, default=None)
    parser.add_argument("--quick", action="store_true", help="Tiny split/epochs for a Colab wiring check")
    parser.add_argument(
        "--leads",
        nargs="+",
        default=None,
        help="Keep only these leads (others zeroed), e.g. --leads I II III for the Rwanda limb-lead setting",
    )
    return parser


def resolve_config_path(args: argparse.Namespace, repo_root: Path) -> Path:
    """Pick which YAML to load.

    Order: ``--config`` if given, then ``configs/runtime.yaml`` (machine-local,
    git-ignored), then ``configs/colab.yaml`` when running on Colab, otherwise
    ``configs/default.yaml``.
    """
    if getattr(args, "config", None):
        return Path(args.config)
    runtime = repo_root / "configs" / "runtime.yaml"
    if runtime.exists():
        return runtime
    colab = repo_root / "configs" / "colab.yaml"
    if colab.exists() and Path("/content").exists():
        return colab
    return repo_root / "configs" / "default.yaml"


def save_config(raw: dict[str, Any], path: Path) -> Path:
    """Write the resolved config next to the results so a run can be reproduced."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path
