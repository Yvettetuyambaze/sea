"""Dataset readers and splits for PTB-XL, Chapman, Georgia, MIMIC-IV-ECG and the Rwanda cohort.

Each ``load_*`` function returns an ``ECGBundle``: record paths, a multi-hot
label matrix, label names, optional PTB-XL folds and metadata (incl. patient
ids for the patient-level bootstrap). ``make_dataset`` then wraps a bundle in a
PyTorch dataset that yields preprocessed (12, 1000) tensors.

Flow used by every script::

    bundle  = load_bundle("ptbxl", cfg, "snomed_shared")
    dataset = make_dataset(bundle, cfg)      # cached arrays + optional lead mask
    splits  = source_splits(bundle, cfg)     # train / val / test indices
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import wfdb

from .discover import find_chapman_root, find_mimic_root, find_ptbxl_root
from .labels import (
    SUPERCLASS_LABELS,
    CHAPMAN_RHYTHM_TO_SNOMED,
    codes_to_multihot,
    rwanda_diagnosis_to_snomed,
    scp_dict_to_snomed,
    scp_dict_to_superclasses,
    shared_snomed_table,
)
from .preprocess import STANDARD_LEADS, prepare_record


@dataclass
class ECGBundle:
    """Everything known about one dataset before any waveform is read.

    Attributes:
        name: dataset key ("ptbxl", "chapman", "georgia", "rwanda", ...).
        task: "snomed_shared" (10 shared labels) or "superclass" (PTB-XL only).
        records: path to each record (a WFDB stem, CSV file or patient folder).
        labels: (n_records, n_labels) 0/1 matrix.
        label_names: column names of ``labels``.
        folds: PTB-XL ``strat_fold`` (1-10), or None for other datasets.
        meta: extra info, e.g. ``patient_ids`` used by the patient bootstrap.
    """
    name: str
    task: str
    records: list[str]
    labels: np.ndarray
    label_names: list[str]
    folds: np.ndarray | None
    meta: dict[str, Any]


class ECGDataset(Dataset):
    """Lazy dataset: reads and preprocesses one record from disk on every access.

    Slow for training, so ``make_dataset`` normally builds an array cache first
    (see ``cache.py``) and only falls back to this class when caching is off.
    """
    def __init__(
        self,
        paths: list[str],
        labels: np.ndarray,
        target_fs: float = 100.0,
        duration: float = 10.0,
        pn_dir: str | None = None,
        rel_paths: list[str] | None = None,
        cache_root: str | Path | None = None,
    ):
        self.paths = paths
        self.rel_paths = rel_paths or [""] * len(paths)
        self.pn_dir = pn_dir
        self.cache_root = Path(cache_root) if cache_root else None
        self.labels = labels.astype(np.float32)
        self.target_fs = target_fs
        self.duration = duration

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(x, y)``: x is a (12, target_fs * duration) float tensor, y the label vector."""
        signal, fields = _read_waveform(
            self.paths[idx],
            self.rel_paths[idx],
            self.pn_dir,
            self.cache_root,
        )
        x = prepare_record(signal, fields["sig_name"], float(fields["fs"]), self.target_fs, self.duration)
        return torch.from_numpy(x), torch.from_numpy(self.labels[idx])


def make_lazy_dataset(bundle: ECGBundle, cfg: dict[str, Any]) -> ECGDataset:
    """Build an ``ECGDataset`` from a bundle using the signal settings in the config."""
    return ECGDataset(
        bundle.records,
        bundle.labels,
        cfg["signal"]["target_fs"],
        cfg["signal"]["duration_sec"],
        pn_dir=bundle.meta.get("pn_dir"),
        rel_paths=bundle.meta.get("rel_paths"),
        cache_root=bundle.meta.get("cache_root"),
    )


class LeadMaskDataset(Dataset):
    """Zero every channel not in ``keep``, so a 12-input model sees only those leads."""

    def __init__(self, base, keep: list[str]):
        self.base = base
        self.labels = base.labels
        # Shape (12, 1): 1 for kept leads, 0 otherwise; broadcasts over time.
        self.mask = torch.tensor([1.0 if lead in keep else 0.0 for lead in STANDARD_LEADS]).view(-1, 1)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        x, y = self.base[idx]
        return x * self.mask, y


def keep_leads(cfg: dict[str, Any]) -> list[str] | None:
    """Leads to keep from ``signal.keep_leads`` (e.g. ["I", "II", "III"]), or None for all 12."""
    keep = (cfg.get("signal") or {}).get("keep_leads")
    if not keep or len(keep) >= len(STANDARD_LEADS):
        return None
    return [str(k) for k in keep]


def make_dataset(bundle: ECGBundle, cfg: dict[str, Any]):
    """Turn a bundle into the dataset used for training/evaluation.

    1. Use the cached signal array if enabled (much faster), else read lazily.
    2. If ``keep_leads`` is set, wrap it so all other leads are zeroed. This is
       how the 3-lead (I, II, III) experiments reuse the same 12-input model.
    """
    if cfg.get("cache", {}).get("signals", True):
        from .cache import materialize_dataset

        dataset = materialize_dataset(bundle, cfg)
    else:
        dataset = make_lazy_dataset(bundle, cfg)
    keep = keep_leads(cfg)
    return LeadMaskDataset(dataset, keep) if keep else dataset


def _local_record_stem(path: str) -> Path | None:
    """Find a record on disk: return the WFDB stem (no extension) or the CSV path, else None."""
    raw = Path(path)
    candidates = [
        Path(str(path) + ".hea"),
        raw.with_suffix(".hea"),
        raw if raw.suffix == ".hea" else None,
        Path(str(path) + ".csv"),
        raw.with_suffix(".csv"),
    ]
    for header in candidates:
        if header is not None and header.exists():
            return header.with_suffix("") if header.suffix == ".hea" else header
    return None


def _read_csv_ecg(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Read a Chapman (Zheng et al.) CSV file. Returns (samples, leads) and its header fields.

    The files are 500 Hz. If the table is stored leads-by-samples it is
    transposed. Lead names come from the header row when it has 12 named
    columns; otherwise standard lead order is assumed.
    """
    frame = pd.read_csv(path, header=None)
    if frame.shape[1] == 1:
        frame = pd.read_csv(path)
    values = frame.to_numpy(dtype=np.float32)
    if values.shape[0] < values.shape[1] and values.shape[0] <= 15:
        values = values.T
    names = list(frame.columns) if frame.shape[1] == 12 and not all(str(c).isdigit() for c in frame.columns) else STANDARD_LEADS
    return values, {"sig_name": [str(n) for n in names[: values.shape[1]]], "fs": 500.0}


# Rwanda CardioSleeve recordings: 500 Hz, limb leads I, II and III only.
RWANDA_FS = 500.0
RWANDA_LEADS = {"1": "I", "2": "II", "3": "III"}


def _read_rwanda_patient(folder: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Read one CMU-RBC patient folder (``*_L1.raw`` .. ``*_L3.raw``).

    Each lead is a comma-separated text file at 500 Hz, recorded one after the
    other on the CardioSleeve, so the three leads are not sample-synchronous.
    I centre-crop each lead on its own and never derive aVR/aVL/aVF from them.
    The nine other channels stay zero. A missing lead stays zero too.
    """
    import re

    leads: dict[str, np.ndarray] = {}
    for raw in folder.glob("*.raw"):
        match = re.search(r"_L([123])\.raw$", raw.name, flags=re.IGNORECASE)
        if not match:
            continue
        text = raw.read_text(encoding="utf-8", errors="ignore").replace("\n", ",")
        values = np.array([float(v) for v in text.split(",") if v.strip()], dtype=np.float32)
        if values.size:
            leads[RWANDA_LEADS[match.group(1)]] = values
    if not leads:
        raise FileNotFoundError(f"No L1/L2/L3 .raw files in {folder}")
    # Leads were recorded one after another and can differ in length; trim all to the shortest.
    length = min(len(v) for v in leads.values())
    out = np.zeros((length, len(STANDARD_LEADS)), dtype=np.float32)
    for name, values in leads.items():
        start = (len(values) - length) // 2
        out[:, STANDARD_LEADS.index(name)] = values[start : start + length]
    return out, {"sig_name": list(STANDARD_LEADS), "fs": RWANDA_FS}


def _read_waveform(path: str, rel: str, pn_dir: str | None, cache_root: Path | None):
    """Read one record from whatever format it is stored in.

    * a folder -> Rwanda patient (three .raw lead files)
    * a local CSV -> Chapman (Zheng) format
    * a local WFDB record -> PTB-XL / Chapman / Georgia (``wfdb.rdsamp``)
    * otherwise -> stream from PhysioNet (MIMIC), caching the files if possible
    """
    if Path(path).is_dir():
        return _read_rwanda_patient(Path(path))
    local = _local_record_stem(path)
    if local is not None:
        if local.suffix == ".csv" or Path(str(local) + ".csv").exists():
            csv_path = local if local.suffix == ".csv" else Path(str(local) + ".csv")
            if csv_path.exists():
                return _read_csv_ecg(csv_path)
        return wfdb.rdsamp(str(local))
    if not pn_dir or not rel:
        raise FileNotFoundError(f"ECG record is not local: {path}")
    rel = rel.replace("\\", "/").lstrip("/")
    rec_name = Path(rel).name
    parent = str(Path(rel).parent).replace("\\", "/")
    if cache_root is not None:
        try:
            wfdb.dl_files(pn_dir, str(cache_root), [f"{rel}.hea", f"{rel}.dat"], keep_subdirs=True)
            cached = cache_root / rel
            if _local_record_stem(str(cached)) is not None:
                return wfdb.rdsamp(str(cached))
        except Exception:
            pass
    return wfdb.rdsamp(rec_name, pn_dir=f"{pn_dir}/{parent}")


def load_bundle(name: str, cfg: dict[str, Any], task: str) -> ECGBundle:
    """Entry point: load dataset ``name`` for ``task`` using the paths in ``cfg``."""
    name = name.lower()
    if name == "ptbxl":
        return load_ptbxl(_resolve_ptbxl(Path(cfg["datasets"]["ptbxl"]["root"])), cfg, task)
    if name == "mimic":
        return load_mimic(_resolve_mimic(Path(cfg["datasets"]["mimic"]["root"])), cfg, task)
    if name == "rwanda":
        return load_rwanda(Path(cfg["datasets"]["rwanda"]["root"]), cfg, task)
    if name not in cfg["datasets"]:
        raise ValueError(f"Unknown dataset {name}")
    # Chapman, Georgia and other PhysioNet/CinC folders share one loader.
    return load_challenge_dir(name, _resolve_challenge_root(Path(cfg["datasets"][name]["root"])), cfg, task)


def _resolve_ptbxl(root: Path) -> Path:
    """Find the folder that contains ``ptbxl_database.csv`` (also checks one level up)."""
    found = find_ptbxl_root(root) if root.exists() else None
    if found is None and root.exists():
        found = find_ptbxl_root(root.parent)
    if found is None:
        raise FileNotFoundError(
            f"PTB-XL tables not found under {root}. Upload/extract the zip so "
            "ptbxl_database.csv is visible, then re-run scripts/prepare_uploads.py"
        )
    return found


def _resolve_mimic(root: Path) -> Path:
    """Find the folder that contains the MIMIC-IV-ECG tables (also checks one level up)."""
    found = find_mimic_root(root) if root.exists() else None
    if found is None and root.exists():
        found = find_mimic_root(root.parent)
    if found is None:
        raise FileNotFoundError(
            f"MIMIC tables not found under {root}. Upload record_list.csv and "
            "machine_measurements.csv (not the 34 GB zip) or extract them first."
        )
    return found


def _resolve_chapman(root: Path) -> Path:
    """Alias of ``_resolve_challenge_root`` (Chapman uses the same folder rules)."""
    return _resolve_challenge_root(root)


def _resolve_challenge_root(root: Path) -> Path:
    """Use the requested folder if it already has WFDB headers.

    Do not walk the parent ``data/`` tree: that used to resolve Georgia to
    Chapman because ``find_chapman_root(data)`` finds ``JS*.hea``.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset folder missing: {root}")
    if next(root.glob("*.hea"), None) is not None:
        return root
    if next(root.glob("g*/*.hea"), None) is not None:
        return root
    found = find_chapman_root(root)
    return found or root


def _record_has_waveform(path: str) -> bool:
    """True if any supported waveform file exists for this record path."""
    stem = Path(path)
    return any(
        candidate.exists()
        for candidate in (
            Path(str(path) + ".hea"),
            stem.with_suffix(".hea"),
            Path(str(path) + ".dat"),
            Path(str(path) + ".mat"),
            stem.with_suffix(".mat"),
            Path(str(path) + ".csv"),
            stem.with_suffix(".csv"),
        )
    )


def load_ptbxl(root: Path, cfg: dict[str, Any], task: str) -> ECGBundle:
    """Load PTB-XL (21,799 ECGs) with either the 5 superclasses or the 10 shared SNOMED labels.

    Only records whose waveform file is present locally are kept. ``folds``
    holds ``strat_fold`` so the official 1-8 / 9 / 10 split can be used, and
    ``meta["patient_ids"]`` lets the bootstrap resample whole patients.
    """
    root = Path(root)
    db = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    # scp_codes is stored as a string like "{'NORM': 100.0}"; parse it into a dict.
    db.scp_codes = db.scp_codes.apply(ast.literal_eval)
    sampling_rate = int(cfg["datasets"]["ptbxl"].get("sampling_rate", 100))
    # filename_lr = 100 Hz records, filename_hr = 500 Hz records.
    file_col = "filename_lr" if sampling_rate == 100 else "filename_hr"
    paths = [str(root / p) for p in db[file_col].tolist()]
    present = np.array([_record_has_waveform(p) for p in paths], dtype=bool)
    if not present.any():
        raise FileNotFoundError(f"No PTB-XL waveforms under {root}/records100. Extract the 100 Hz records.")
    if not present.all():
        print(f"PTB-XL: keeping {int(present.sum())}/{len(paths)} records with local waveforms")
        db = db.loc[present].copy()
        paths = [p for p, keep in zip(paths, present) if keep]
    folds = db["strat_fold"].to_numpy()
    patient_ids = db["patient_id"].to_numpy() if "patient_id" in db.columns else np.arange(len(db))
    meta = {"n": len(paths), "root": str(root), "patient_ids": patient_ids}

    # Map each SCP statement to its diagnostic superclass (NORM, MI, STTC, CD, HYP).
    if task == "superclass":
        agg = pd.read_csv(root / "scp_statements.csv", index_col=0)
        agg = agg[agg.diagnostic == 1]
        agg_map = agg["diagnostic_class"].to_dict()
        y = np.zeros((len(db), len(SUPERCLASS_LABELS)), dtype=np.float32)
        for i, codes in enumerate(db.scp_codes):
            classes = scp_dict_to_superclasses(codes, agg_map)
            for cls in classes:
                if cls in SUPERCLASS_LABELS:
                    y[i, SUPERCLASS_LABELS.index(cls)] = 1.0
        return ECGBundle("ptbxl", task, paths, y, SUPERCLASS_LABELS, folds, meta)

    # Map SCP statements to SNOMED codes, then to the shared label columns.
    if task == "snomed_shared":
        rows = shared_snomed_table(cfg)
        y = np.zeros((len(db), len(rows)), dtype=np.float32)
        for i, codes in enumerate(db.scp_codes):
            y[i] = codes_to_multihot(scp_dict_to_snomed(codes), rows)
        return ECGBundle("ptbxl", task, paths, y, [r["name"] for r in rows], folds, meta)

    raise ValueError(f"Unsupported PTB-XL task: {task}")


def load_challenge_dir(name: str, root: Path, cfg: dict[str, Any], task: str) -> ECGBundle:
    """Load a PhysioNet/CinC 2020-2021 style folder (Chapman, Georgia, ...).

    Labels come from the ``Dx:`` line of each WFDB header. If the folder is the
    original Zheng et al. Chapman release (CSV files + Diagnostics table) it is
    handed to ``load_chapman_zheng`` instead. Each record is treated as its own
    patient because these datasets have one ECG per patient.
    """
    if task != "snomed_shared":
        raise ValueError(f"{name} currently supports task=snomed_shared only")
    root = Path(root)
    zheng = _diagnostics_table(root)
    if zheng is not None and not any(root.rglob("JS*.hea")):
        return load_chapman_zheng(name, root, cfg, zheng, task)

    rows = shared_snomed_table(cfg)
    heas = sorted(root.rglob("*.hea"))
    if not heas:
        raise FileNotFoundError(f"No WFDB headers in {root}. Upload Chapman (CinC 2021 or Zheng files).")
    paths, labels = [], []
    skipped = 0
    for hea in heas:
        record = str(hea.with_suffix(""))
        if not (Path(record + ".mat").exists() or Path(record + ".dat").exists() or hea.with_suffix(".mat").exists()):
            continue
        # Some headers in the public archives are truncated; skip those instead of crashing.
        header = _safe_rdheader(record)
        if header is None:
            skipped += 1
            continue
        codes = _header_snomed(header)
        paths.append(record)
        labels.append(codes_to_multihot(codes, rows))
    if skipped:
        print(f"{name}: skipped {skipped} unreadable WFDB headers", flush=True)
    if not paths:
        raise FileNotFoundError(f"Found headers in {root} but no matching .mat/.dat waveforms")
    y = np.asarray(labels, dtype=np.float32)
    print(f"{name}: {len(paths)} WFDB records, label counts={y.sum(axis=0).astype(int).tolist()}")
    patient_ids = np.array([Path(p).name for p in paths])
    return ECGBundle(
        name,
        task,
        paths,
        y,
        [r["name"] for r in rows],
        None,
        {"n": len(paths), "root": str(root), "patient_ids": patient_ids},
    )


def _diagnostics_table(root: Path) -> pd.DataFrame | None:
    """Return the Chapman Diagnostics table (xlsx or csv) if the folder has one, else None."""
    for name in ("Diagnostics.xlsx", "Diagnostics.csv", "diagnostics.csv", "Diagnostics.xls"):
        path = root / name
        if path.exists():
            if path.suffix.lower() == ".csv":
                return pd.read_csv(path)
            return pd.read_excel(path)
    return None


def load_chapman_zheng(name: str, root: Path, cfg: dict[str, Any], diag: pd.DataFrame, task: str) -> ECGBundle:
    """Load the original Chapman-Shaoxing release (one CSV per ECG + Diagnostics table).

    Only the rhythm column is mapped, via ``CHAPMAN_RHYTHM_TO_SNOMED``.
    """
    rows = shared_snomed_table(cfg)
    file_col = next((c for c in diag.columns if str(c).lower() in {"filename", "file_name", "file"}), None)
    rhythm_col = next((c for c in diag.columns if str(c).lower() in {"rhythm", "rhythms"}), None)
    if file_col is None:
        raise ValueError(f"Chapman Diagnostics table at {root} has no FileName column")
    search_dirs = [root, root / "ECGData", root / "ECGDataDenoised", root / "ecg_data"]
    paths, labels = [], []
    for _, row in diag.iterrows():
        filename = str(row[file_col]).strip()
        stem = Path(filename).stem
        csv_path = None
        for folder in search_dirs:
            for candidate in (folder / filename, folder / f"{filename}.csv", folder / f"{stem}.csv"):
                if candidate.exists() and candidate.is_file():
                    csv_path = candidate
                    break
            if csv_path is not None:
                break
        if csv_path is None:
            continue
        codes = []
        if rhythm_col is not None:
            rhythm = str(row[rhythm_col]).strip().upper()
            if rhythm in CHAPMAN_RHYTHM_TO_SNOMED:
                codes.append(CHAPMAN_RHYTHM_TO_SNOMED[rhythm])
        paths.append(str(csv_path.with_suffix("")))
        labels.append(codes_to_multihot(codes, rows))
    if not paths:
        raise FileNotFoundError(f"Chapman Diagnostics found at {root} but no ECG CSV files")
    y = np.asarray(labels, dtype=np.float32)
    print(f"{name}: {len(paths)} Zheng CSV records, label counts={y.sum(axis=0).astype(int).tolist()}")
    patient_ids = np.array([Path(p).name for p in paths])
    return ECGBundle(
        name,
        task,
        paths,
        y,
        [r["name"] for r in rows],
        None,
        {"n": len(paths), "root": str(root), "format": "zheng_csv", "patient_ids": patient_ids},
    )


def load_rwanda(root: Path, cfg: dict[str, Any], task: str) -> ECGBundle:
    """CMU-RBC Rwanda ECG cohort (Batch_1, the 633 patients with a Final Diagnosis).

    Batch_2 has no diagnosis sheet in this release, so it is not scored.
    One recording per patient, so the patient bootstrap equals the record bootstrap.
    """
    if task != "snomed_shared":
        raise ValueError("rwanda supports task=snomed_shared only")
    root = Path(root)
    # Accept either the dataset root or its ECG sub-folder.
    ecg = root / "ECG" if (root / "ECG").exists() else root
    sheet = ecg / "Metadata_ECG_Data.xlsx"
    if not sheet.exists():
        raise FileNotFoundError(f"Rwanda metadata missing: {sheet}")
    batch = ecg / str((cfg["datasets"]["rwanda"]).get("batch", "Batch_1"))
    # One folder per patient, matched to the metadata sheet by lower-case patient id.
    folders = {p.name.lower(): p for p in batch.iterdir() if p.is_dir()}
    meta_df = pd.read_excel(sheet)
    meta_df = meta_df[meta_df["Patient_ID"].notna()]
    diag_col = next(c for c in meta_df.columns if str(c).strip().lower() == "final diagnosis")
    rows = shared_snomed_table(cfg)
    paths, labels, ids, ages, sexes, missing = [], [], [], [], [], 0
    for _, row in meta_df.iterrows():
        pid = str(row["Patient_ID"]).strip().lower()
        folder = folders.get(pid)
        if folder is None:
            missing += 1
            continue
        paths.append(str(folder))
        # Free-text diagnosis -> SNOMED codes -> 0/1 vector over the shared labels (see labels.py).
        labels.append(codes_to_multihot(rwanda_diagnosis_to_snomed(row[diag_col]), rows))
        ids.append(pid)
        ages.append(row.get("Age"))
        sexes.append(row.get("Gender"))
    if missing:
        print(f"rwanda: {missing} metadata rows had no waveform folder", flush=True)
    y = np.asarray(labels, dtype=np.float32)
    print(f"rwanda: {len(paths)} patients, label counts={y.sum(axis=0).astype(int).tolist()}")
    return ECGBundle(
        "rwanda",
        task,
        paths,
        y,
        [r["name"] for r in rows],
        None,
        {
            "n": len(paths),
            "root": str(root),
            "format": "cmu_rbc_raw",
            "patient_ids": np.array(ids),
            "age": np.array(ages, dtype=object),
            "sex": np.array(sexes, dtype=object),
        },
    )


def load_mimic(root: Path, cfg: dict[str, Any], task: str) -> ECGBundle:
    """Load a MIMIC-IV-ECG subset. Waveforms may be local or streamed from PhysioNet."""
    if task != "snomed_shared":
        raise ValueError("MIMIC currently supports task=snomed_shared only")
    root = Path(root)
    index_path = root / "index.npz"
    mimic_cfg = cfg.get("datasets", {}).get("mimic", {})
    # PhysioNet project path used when waveforms are streamed instead of stored locally.
    pn_dir = mimic_cfg.get("pn_dir", "mimic-iv-ecg/1.0")
    if not index_path.exists():
        from .mimic_io import build_mimic_index

        print("MIMIC index missing; building it locally from CSV tables (report text is not logged).")
        build_mimic_index(root, cfg)
    payload = np.load(index_path, allow_pickle=True)
    rel_paths = [str(p).replace("\\", "/").lstrip("/") for p in payload["paths"].tolist()]
    labels = np.asarray(payload["labels"], dtype=np.float32)
    names = [str(n) for n in payload["label_names"].tolist()]
    abs_paths = [str(root / p) for p in rel_paths]
    local_hits = sum(1 for p in abs_paths if _record_has_waveform(p))
    # Stream only if streaming is allowed and fewer than half of the waveforms are on disk.
    stream = bool(mimic_cfg.get("stream", True)) and local_hits < max(8, int(0.5 * len(abs_paths)))
    patient_ids = payload["subject_id"] if "subject_id" in payload.files else np.array(rel_paths)
    meta = {
        "n": len(abs_paths),
        "n_labelled_pool": int(payload["n_labelled_pool"][0]) if "n_labelled_pool" in payload.files else len(abs_paths),
        "subsample_seed": int(payload["seed"][0]) if "seed" in payload.files else None,
        "rel_paths": rel_paths,
        "cache_root": str(root),
        "pn_dir": pn_dir if stream else None,
        "stream": stream,
        "local_waveforms": local_hits,
        "patient_ids": np.asarray(patient_ids),
    }
    print(f"MIMIC n={len(abs_paths)} local_waveforms={local_hits} stream={stream}")
    return ECGBundle("mimic", task, abs_paths, labels, names, None, meta)


# Counter so only the first few unreadable headers are printed.
_SKIPPED_HEADER_PRINTS = 0


def _safe_rdheader(record: str):
    """Return a WFDB header, or None when the file is truncated or not WFDB."""
    global _SKIPPED_HEADER_PRINTS
    try:
        return wfdb.rdheader(record)
    except Exception as exc:
        if _SKIPPED_HEADER_PRINTS < 8:
            print(f"skipping unreadable header {Path(record).name}: {exc}", flush=True)
            _SKIPPED_HEADER_PRINTS += 1
        return None


def _header_snomed(header) -> list[str]:
    """Pull SNOMED codes from a WFDB header comment like ``#Dx: 426783006,164889003``."""
    codes = []
    comments = list(getattr(header, "comments", []) or [])
    for line in comments:
        text = line.strip()
        if text.startswith("Dx:") or text.startswith("Dx "):
            payload = text.split(":", 1)[-1]
            for token in payload.replace(" ", "").split(","):
                if token.isdigit():
                    codes.append(token)
    return codes


def patient_groups(bundle: ECGBundle) -> np.ndarray:
    """Patient id for every record (falls back to the record file name)."""
    ids = (bundle.meta or {}).get("patient_ids")
    if ids is not None:
        return np.asarray(ids)
    return np.array([Path(p).name for p in bundle.records])


def resolve_eval_groups(bundle: ECGBundle, cfg: dict[str, Any]) -> np.ndarray | None:
    """Patient/cluster ids for bootstrap, or None for a record-level draw."""
    if (cfg.get("eval") or {}).get("bootstrap_level", "patient") != "patient":
        return None
    return patient_groups(bundle)


def source_splits(bundle: ECGBundle, cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """Official PTB-XL folds when present; otherwise a seeded random split."""
    if bundle.folds is not None:
        return official_ptbxl_splits(bundle)
    return random_splits(len(bundle.records), cfg["seed"])


def official_ptbxl_splits(bundle: ECGBundle) -> dict[str, np.ndarray]:
    """Strodthoff folds: 1-8 train, 9 val, 10 test (returns row indices)."""
    if bundle.folds is None:
        raise ValueError("Official PTB-XL splits require strat_fold")
    folds = bundle.folds
    return {
        "train": np.where(folds <= 8)[0],
        "val": np.where(folds == 9)[0],
        "test": np.where(folds == 10)[0],
    }


def random_splits(n: int, seed: int, val_frac: float = 0.1, test_frac: float = 0.2) -> dict[str, np.ndarray]:
    """Seeded random split into train / val / test indices (default 70 / 10 / 20)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    return {
        "test": idx[:n_test],
        "val": idx[n_test : n_test + n_val],
        "train": idx[n_test + n_val :],
    }


def target_adapt_eval_split(
    n: int, seed: int, eval_fraction: float
) -> tuple[np.ndarray, np.ndarray]:
    """Split a target dataset into an adaptation pool and a fixed test set.

    Returns ``(adapt_pool, eval_idx)``. ``eval_fraction`` is the share kept for
    testing (0.3 in the config). The same seed gives the same split every run,
    so all label budgets are scored on the same test patients.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_eval = max(1, int(n * eval_fraction))
    return idx[n_eval:], idx[:n_eval]


def maybe_quick_splits(splits: dict[str, np.ndarray], cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """In ``--quick`` mode, keep only the first ``max_split`` indices of each split."""
    n = int((cfg.get("debug") or {}).get("max_split", 0) or 0)
    if n <= 0:
        return splits
    return {key: value[: min(len(value), n)] for key, value in splits.items()}
