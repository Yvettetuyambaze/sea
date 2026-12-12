"""Percentage-based stabilization / diminishing-return audit (proposal Eqs. 2-3).

Given metric values at increasing label budgets P (5%, 10%, 20%, ...), this
module reports the improvement over the unadapted model (delta M) and
P_min: the first budget after which adding more labels changes the metric
by less than a threshold tau.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


# +1 means higher is better (AUROC); -1 means lower is better (Brier, ECE).
SIGN = {"macro_auroc": 1.0, "brier": -1.0, "ece": -1.0}


def delta_m(value: float, baseline: float, metric: str) -> float:
    """Improvement over the baseline, signed so that a positive number always means "better"."""
    return SIGN[metric] * (value - baseline)


def pmin_delta(percentages: Iterable[float], values: Iterable[float], tau: float) -> float | None:
    """First budget P_i where the step to the next budget changes the metric by less than ``tau``.

    Returns None if every step is still larger than tau (no plateau yet).
    """
    ps = list(percentages)
    vs = list(values)
    for i in range(len(ps) - 1):
        if abs(vs[i + 1] - vs[i]) < tau:
            return float(ps[i])
    return None


def summarize_adaptation(rows: list[dict], taus: dict[str, float]) -> pd.DataFrame:
    """Turn per-repeat result rows into one summary row per (source, target, method, metric).

    The baseline M0 is the P = 0 value if present, otherwise the "unadapted"
    method's mean. M_Pmax is the mean at the largest budget.
    """
    df = pd.DataFrame(rows)
    unadapted = (
        df[df["method"] == "unadapted"]
        .groupby(["source", "target", "metric"])["value"]
        .mean()
        if (df["method"] == "unadapted").any()
        else None
    )
    summaries = []
    group_cols = ["source", "target", "method", "metric"]
    for keys, part in df.groupby(group_cols, dropna=False):
        source, target, method, metric = keys
        if (part["P"] == 0).any():
            baseline = part.loc[part["P"] == 0, "value"].mean()
        elif unadapted is not None and (source, target, metric) in unadapted.index:
            baseline = float(unadapted.loc[(source, target, metric)])
        else:
            baseline = np.nan
        # Average over Monte Carlo repeats at each budget, in increasing P order.
        ordered = part[part["P"] > 0].groupby("P")["value"].mean().sort_index()
        pmin = pmin_delta(ordered.index.tolist(), ordered.tolist(), taus[metric]) if len(ordered) >= 2 else None
        last = ordered.iloc[-1] if len(ordered) else np.nan
        summaries.append(
            {
                "source": source,
                "target": target,
                "method": method,
                "metric": metric,
                "M0": baseline,
                "M_Pmax": last,
                "delta_M_Pmax": delta_m(last, baseline, metric) if not np.isnan(baseline) else np.nan,
                "Pmin_delta": pmin,
            }
        )
    return pd.DataFrame(summaries)
