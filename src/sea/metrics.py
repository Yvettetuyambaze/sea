"""Evaluation metrics: macro-AUROC (discrimination), Brier score and ECE (calibration).

All functions work on multi-label arrays of shape (n_records, n_classes):
``y_true`` is 0/1 and ``y_prob`` / ``y_score`` are sigmoid probabilities.
Confidence intervals come from a bootstrap, optionally clustered by patient.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def _safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """AUROC for one label, or NaN when the label has only one class in ``y_true``.

    AUROC is undefined if every record is positive (or every record negative),
    which happens for rare labels in small test sets. Non-finite scores are
    replaced so sklearn does not crash.
    """
    if y_true.max() == y_true.min():
        return float("nan")
    if not np.isfinite(y_score).all():
        y_score = np.nan_to_num(y_score, nan=0.5, posinf=1.0, neginf=0.0)
    return float(roc_auc_score(y_true, y_score))


def per_class_auroc(y_true: np.ndarray, y_score: np.ndarray, names: list[str] | None = None) -> dict[str, float]:
    """AUROC for every label, returned as ``{label_name: auroc}``."""
    out = {}
    labels = names or [str(i) for i in range(y_true.shape[1])]
    for k, name in enumerate(labels):
        out[name] = _safe_auroc(y_true[:, k], y_score[:, k])
    return out


def macro_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Unweighted mean of the per-label AUROCs, skipping labels that are undefined (NaN)."""
    aucs = []
    for k in range(y_true.shape[1]):
        value = _safe_auroc(y_true[:, k], y_score[:, k])
        if not np.isnan(value):
            aucs.append(value)
    return float(np.mean(aucs)) if aucs else float("nan")


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mean squared error between predicted probability and the 0/1 label (lower is better)."""
    return float(np.mean((y_prob - y_true) ** 2))


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """Multi-label ECE: flatten labels and average |acc - conf| over confidence bins."""
    y = y_true.reshape(-1)
    p = np.clip(y_prob.reshape(-1), 1e-7, 1 - 1e-7)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        # Bins are [low, high); the last bin also includes 1.0.
        mask = (p >= bins[i]) & (p < bins[i + 1] if i < n_bins - 1 else p <= bins[i + 1])
        if not np.any(mask):
            continue
        acc = float(y[mask].mean())
        conf = float(p[mask].mean())
        # Weight each bin's |accuracy - confidence| gap by its share of predictions.
        ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def metric_bundle(y_true: np.ndarray, logits: np.ndarray, n_bins: int = 15) -> dict[str, float]:
    # Sigmoid: each label is an independent yes/no (multi-label task).
    """Convert logits to probabilities and return AUROC, Brier and ECE together."""
    prob = 1.0 / (1.0 + np.exp(-logits))
    return {
        "macro_auroc": macro_auroc(y_true, prob),
        "brier": brier_score(y_true, prob),
        "ece": expected_calibration_error(y_true, prob, n_bins=n_bins),
    }


def resample_indices(
    n: int,
    rng: np.random.Generator,
    groups: np.ndarray | None = None,
) -> np.ndarray:
    """Draw one bootstrap sample of row indices.

    Without ``groups`` this is the usual record bootstrap (sample n rows with
    replacement). With ``groups`` (e.g. patient ids) whole patients are sampled,
    and all ECGs of a chosen patient come along. This keeps recordings of the
    same person together, which gives honest confidence intervals when one
    patient has several ECGs.
    """
    if groups is None:
        return rng.integers(0, n, size=n)
    groups = np.asarray(groups)
    if len(groups) != n:
        raise ValueError(f"groups length {len(groups)} != n {n}")
    # buckets[i] = row indices that belong to the i-th unique patient.
    uniq, inverse = np.unique(groups, return_inverse=True)
    buckets = [np.flatnonzero(inverse == i) for i in range(len(uniq))]
    chosen = rng.integers(0, len(uniq), size=len(uniq))
    return np.concatenate([buckets[i] for i in chosen])


def bootstrap_metrics(
    y_true: np.ndarray,
    logits: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    n_bins: int = 15,
    groups: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    """Point estimate, bootstrap mean and 95% percentile CI for AUROC, Brier and ECE.

    Returns ``{metric: {"point", "mean", "ci_low", "ci_high"}}`` plus three
    private keys (``_auroc_draws``, ``_n_groups``, ``_level``) that
    ``evaluate_arrays`` pops off and uses for the chance-level test.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    samples = {key: [] for key in ("macro_auroc", "brier", "ece")}
    auroc_draws = []
    for _ in range(n_boot):
        idx = resample_indices(n, rng, groups)
        bundle = metric_bundle(y_true[idx], logits[idx], n_bins=n_bins)
        for key, value in bundle.items():
            if not np.isnan(value):
                samples[key].append(value)
        if not np.isnan(bundle["macro_auroc"]):
            auroc_draws.append(bundle["macro_auroc"])
    # Point estimate on the full test set; the CI comes from the 2.5% and 97.5% quantiles.
    out = {}
    point = metric_bundle(y_true, logits, n_bins=n_bins)
    for key, values in samples.items():
        arr = np.asarray(values)
        out[key] = {
            "point": point[key],
            "mean": float(arr.mean()) if len(arr) else float("nan"),
            "ci_low": float(np.quantile(arr, 0.025)) if len(arr) else float("nan"),
            "ci_high": float(np.quantile(arr, 0.975)) if len(arr) else float("nan"),
        }
    out["_auroc_draws"] = np.asarray(auroc_draws, dtype=float)
    out["_n_groups"] = int(len(np.unique(groups))) if groups is not None else n
    out["_level"] = "patient" if groups is not None else "record"
    return out


def chance_level_test(auroc_samples: np.ndarray, chance: float = 0.5) -> dict[str, float]:
    """One-sided bootstrap test that AUROC is above chance (0.5).

    ``p_boot`` is the share of bootstrap AUROCs at or below chance. Used to
    confirm that a source model still carries signal on a shifted target.
    """
    arr = np.asarray(auroc_samples, dtype=float)
    arr = arr[~np.isnan(arr)]
    p_value = float(np.mean(arr <= chance)) if len(arr) else float("nan")
    return {
        "chance": chance,
        "p_boot": p_value,
        "significant": bool(p_value < 0.05) if not np.isnan(p_value) else False,
        "ci_excludes_chance": bool(np.quantile(arr, 0.025) > chance) if len(arr) else False,
    }
