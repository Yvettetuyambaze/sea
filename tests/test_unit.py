"""Fast unit tests (no real datasets needed). Run with ``python -m pytest tests``."""

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

# Make the local ``sea`` package importable without installing it.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sea.audit import delta_m, pmin_delta
from sea.config import apply_quick, experiment_tag, load_config
from sea.train import make_loader
from sea.data.cache import ArrayECGDataset
from sea.data.datasets import (
    ECGBundle,
    _resolve_challenge_root,
    _safe_rdheader,
    load_challenge_dir,
    patient_groups,
    source_splits,
)
from sea.data.discover import discover_roots, find_ptbxl_root
from sea.data.labels import codes_to_multihot, report_text_to_snomed, scp_dict_to_snomed
from sea.metrics import brier_score, chance_level_test, macro_auroc, resample_indices


def test_scp_mapping_and_multihot():
    """PTB-XL SCP codes map to SNOMED, unknown codes are dropped, and multi-hot uses equivalents."""
    codes = scp_dict_to_snomed({"AFIB": 100, "SR": 80, "UNKNOWN": 10})
    assert "164889003" in codes
    assert "426783006" in codes
    rows = [
        {"name": "AF", "equivalents": ["164889003"]},
        {"name": "NSR", "equivalents": ["426783006"]},
        {"name": "SB", "equivalents": ["426177001"]},
    ]
    vec = codes_to_multihot(codes, rows)
    assert vec == [1, 1, 0]


def test_machine_report_phrases_are_local_and_specific():
    """Report phrases map to the specific rhythm (e.g. sinus tachycardia is not plain NSR)."""
    assert "427084000" in report_text_to_snomed("Sinus tachycardia")
    assert "426177001" in report_text_to_snomed("Sinus bradycardia")
    assert "426783006" in report_text_to_snomed("Normal sinus rhythm")
    assert "164889003" in report_text_to_snomed("Atrial fibrillation")
    tach = report_text_to_snomed("Sinus tachycardia")
    assert "426783006" not in tach
    assert report_text_to_snomed("unrelated statement") == []


def test_metrics_and_audit():
    """Basic checks for AUROC, Brier, the chance test, delta M and P_min."""
    y = np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=float)
    scores = np.array([[0.9, 0.1], [0.2, 0.8], [0.8, 0.3], [0.1, 0.7]])
    assert macro_auroc(y, scores) > 0.9
    assert brier_score(y, scores) < 0.1
    chance = chance_level_test(np.array([0.8, 0.82, 0.79, 0.81]))
    assert chance["ci_excludes_chance"]
    assert abs(delta_m(0.84, 0.78, "macro_auroc") - 0.06) < 1e-9
    assert pmin_delta([5, 10, 20, 30, 50], [0.80, 0.805, 0.82, 0.821, 0.822], 0.01) == 5


def test_discover_nested_ptbxl(tmp_path: Path | None = None):
    """PTB-XL is found even when nested inside an uploaded folder."""
    root = tmp_path or Path("_tmp_discover")
    nested = root / "upload" / "ptb-xl-1.0.3"
    nested.mkdir(parents=True, exist_ok=True)
    (nested / "ptbxl_database.csv").write_text("ecg_id\n1\n", encoding="utf-8")
    (nested / "scp_statements.csv").write_text("x\n", encoding="utf-8")
    assert find_ptbxl_root(root / "upload") == nested
    found = discover_roots(root / "upload")
    assert found["ptbxl"] == nested


def test_challenge_loader_skips_bad_headers(tmp_path: Path):
    """A truncated WFDB header is skipped instead of crashing the loader."""
    good = tmp_path / "JS00001.hea"
    good.write_text(
        "JS00001 1 500 500\n"
        "JS00001.mat 16 1000.0(0)/mV 16 0 0 0 0 I\n"
        "# Dx: 164889003\n",
        encoding="ascii",
    )
    (tmp_path / "JS00001.mat").write_bytes(b"x")
    bad = tmp_path / "JS00002.hea"
    bad.write_text("<html>not a wfdb header</html>\n", encoding="ascii")
    (tmp_path / "JS00002.mat").write_bytes(b"x")
    assert _safe_rdheader(str(good.with_suffix(""))) is not None
    assert _safe_rdheader(str(bad.with_suffix(""))) is None
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/default.yaml").raw
    bundle = load_challenge_dir("chapman", tmp_path, cfg, "snomed_shared")
    assert len(bundle.records) == 1
    assert Path(bundle.records[0]).name == "JS00001"
    assert list(patient_groups(bundle)) == ["JS00001"]


def test_georgia_root_is_not_resolved_to_chapman(tmp_path: Path):
    """Regression test: the Georgia folder must not be mistaken for Chapman."""
    data = tmp_path / "data"
    chapman = data / "chapman"
    georgia = data / "georgia"
    chapman.mkdir(parents=True)
    georgia.mkdir(parents=True)
    (chapman / "JS00001.hea").write_text("JS00001 1 500 500\n", encoding="ascii")
    (georgia / "E00001.hea").write_text("E00001 1 500 500\n", encoding="ascii")
    assert _resolve_challenge_root(georgia) == georgia
    assert _resolve_challenge_root(chapman) == chapman


def test_make_loader_drops_incomplete_batch():
    """``drop_last`` removes the final short batch."""
    x = np.zeros((9, 12, 16), dtype=np.float32)
    y = np.zeros((9, 2), dtype=np.float32)
    ds = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    cfg = {"train": {"batch_size": 8, "num_workers": 0}, "device": "cpu"}
    kept = sum(batch[0].shape[0] for batch in make_loader(ds, np.arange(9), cfg, drop_last=True))
    assert kept == 8


def test_array_dataset_and_quick_config():
    """Cached dataset returns the right shapes; --quick shrinks the config and adds a ``_quick`` suffix."""
    x = np.zeros((4, 12, 1000), dtype=np.float32)
    y = np.zeros((4, 5), dtype=np.float32)
    ds = ArrayECGDataset(x, y)
    signal, label = ds[0]
    assert tuple(signal.shape) == (12, 1000)
    assert tuple(label.shape) == (5,)
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/default.yaml").raw
    assert "ptbxl" in cfg["datasets"]
    quick = apply_quick(cfg)
    assert quick["train"]["epochs"] <= 2
    assert quick["adaptation"]["monte_carlo_reps"] == 1
    assert quick["datasets"]["mimic"]["max_records"] <= 128
    assert experiment_tag(cfg, "chapman_snomed_shared") == "chapman_snomed_shared"
    assert experiment_tag(quick, "chapman_snomed_shared") == "chapman_snomed_shared_quick"


def test_patient_bootstrap_keeps_records_together():
    """Patient bootstrap draws all records of a patient together."""
    rng = np.random.default_rng(0)
    groups = np.array([10, 10, 20, 20, 30, 30])
    idx = resample_indices(6, rng, groups)
    counts = np.bincount(idx, minlength=6)
    assert counts[0] == counts[1]
    assert counts[2] == counts[3]
    assert counts[4] == counts[5]
    assert counts.sum() == 6


def test_source_splits_use_official_folds():
    """PTB-XL folds 1-8 / 9 / 10 become train / val / test."""
    folds = np.array([1, 9, 10, 8])
    bundle = ECGBundle(
        "ptbxl",
        "superclass",
        ["a", "b", "c", "d"],
        np.zeros((4, 1), dtype=np.float32),
        ["n"],
        folds,
        {"patient_ids": np.array([1, 1, 2, 3])},
    )
    splits = source_splits(bundle, {"seed": 0})
    assert list(splits["train"]) == [0, 3]
    assert list(splits["val"]) == [1]
    assert list(splits["test"]) == [2]


def test_record_bootstrap_length():
    """Record bootstrap returns n indices."""
    rng = np.random.default_rng(1)
    idx = resample_indices(5, rng, groups=None)
    assert len(idx) == 5
    assert idx.min() >= 0 and idx.max() < 5


def test_rwanda_diagnosis_map_and_reader(tmp_path: Path):
    """Rwanda: diagnosis strings map to the right labels, the reader fills only recorded limb leads
    (a missing lead stays zero, aVR/aVL/aVF are never derived), the lead mask keeps I-III,
    and 3-lead runs get a ``_3lead`` tag.
    """
    from sea.data.datasets import LeadMaskDataset, _read_rwanda_patient
    from sea.data.labels import rwanda_diagnosis_to_snomed

    assert rwanda_diagnosis_to_snomed("1degr.AVBlock+SinBRADY") == ["270492004", "426177001"]
    assert rwanda_diagnosis_to_snomed("NSR+IVCD") == ["426783006"]
    assert rwanda_diagnosis_to_snomed("SVC") == ["284470004"]
    assert rwanda_diagnosis_to_snomed("AFib normal") == []  # one patient, deliberately unscored
    assert rwanda_diagnosis_to_snomed("Undetermined") == []

    folder = tmp_path / "Patient_001"
    folder.mkdir()
    (folder / "Patient_001_L1.raw").write_text(",".join(["1"] * 12) + ",")
    (folder / "Patient_001_L2.raw").write_text(",".join(["2"] * 10))
    signal, fields = _read_rwanda_patient(folder)
    assert fields["fs"] == 500.0 and signal.shape == (10, 12)
    assert signal[:, 0].max() == 1 and signal[:, 1].max() == 2
    assert np.abs(signal[:, 2:]).sum() == 0  # III missing; aVR/aVL/aVF never derived

    base = TensorDataset(torch.ones(2, 12, 4), torch.zeros(2, 1))
    base.labels = np.zeros((2, 1), dtype=np.float32)
    x, _ = LeadMaskDataset(base, ["I", "II", "III"])[0]
    assert x[:3].sum() == 12 and x[3:].sum() == 0
    cfg = {"signal": {"keep_leads": ["I", "II", "III"]}, "debug": {"max_split": 0}}
    assert experiment_tag(cfg, "ptbxl_snomed_shared") == "ptbxl_snomed_shared_3lead"


if __name__ == "__main__":
    with __import__("tempfile").TemporaryDirectory() as tmp:
        test_rwanda_diagnosis_map_and_reader(Path(tmp))
    test_scp_mapping_and_multihot()
    test_machine_report_phrases_are_local_and_specific()
    test_metrics_and_audit()
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmp:
        test_discover_nested_ptbxl(Path(tmp))
    with TemporaryDirectory() as tmp:
        test_challenge_loader_skips_bad_headers(Path(tmp))
    test_array_dataset_and_quick_config()
    test_make_loader_drops_incomplete_batch()
    with TemporaryDirectory() as tmp:
        test_georgia_root_is_not_resolved_to_chapman(Path(tmp))
    test_patient_bootstrap_keeps_records_together()
    test_source_splits_use_official_folds()
    test_record_bootstrap_length()
    print("unit tests ok")
