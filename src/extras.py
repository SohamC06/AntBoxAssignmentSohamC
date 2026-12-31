"""Stretch: bootstrap intervals, break-even heatmap, drift, slice audit."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .features import FEATURES
from .model import metrics
from .policy import NAMES, compare, profit_per_customer, select


def bootstrap_ci(test, budget, n_boot=500, seed=42):
    """Resample customers, rerun each policy, take the 2.5 and 97.5 percentiles."""
    rng = np.random.default_rng(seed)
    out = {k: [] for k in NAMES}
    for _ in range(n_boot):
        s = test.iloc[rng.integers(0, len(test), len(test))]
        for k in NAMES:
            out[k].append(profit_per_customer(select(s, k, budget)).sum())
    return pd.DataFrame([{"policy": NAMES[k], "profit_low_95": np.percentile(v, 2.5),
                          "profit_high_95": np.percentile(v, 97.5)} for k, v in out.items()])


def heatmap(test, budget, path):
    saves, margins = [0.05, 0.10, 0.15, 0.25, 0.35, 0.50], [0.10, 0.20, 0.30, 0.40, 0.50]
    grid = np.array([[compare(test, budget, 15, m, s)["net_profit"].iloc[2] for m in margins]
                     for s in saves])
    lim = max(np.abs(grid).max(), 1)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.imshow(grid, cmap="RdYlGn", vmin=-lim, vmax=lim)
    ax.set_xticks(range(len(margins)), [f"{m:.0%}" for m in margins])
    ax.set_yticks(range(len(saves)), [f"{s:.0%}" for s in saves])
    for i in range(len(saves)):
        for j in range(len(margins)):
            ax.text(j, i, f"{grid[i, j]:,.0f}", ha="center", va="center", fontsize=8)
    ax.set(xlabel="gross margin", ylabel="save rate", title="Policy C net profit (test window)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def drift(reference, current):
    rows = []
    for col in FEATURES:
        a, b = reference[col].to_numpy(float), current[col].to_numpy(float)
        edges = np.unique(np.quantile(a, np.linspace(0, 1, 11)))
        inner = edges[1:-1] if len(edges) > 2 else np.array([a.mean()])
        pa = np.bincount(np.searchsorted(inner, a, side="right"), minlength=len(inner) + 1) / len(a)
        pb = np.bincount(np.searchsorted(inner, b, side="right"), minlength=len(inner) + 1) / len(b)
        pa, pb = np.clip(pa, 1e-4, None), np.clip(pb, 1e-4, None)
        rows.append({"feature": col, "PSI": float(np.sum((pb - pa) * np.log(pb / pa))),
                     "KS": float(ks_2samp(a, b).statistic)})
    return pd.DataFrame(rows).sort_values("PSI", ascending=False)


def slice_audit(test, wholesale_ids):
    whole = test["customer_id"].isin(wholesale_ids)
    slices = {"wholesale": whole, "retail": ~whole,
              "single order": test["is_repeat"] == 0, "repeat": test["is_repeat"] == 1,
              "UK": test["is_uk"] == 1, "international": test["is_uk"] == 0}
    rows = []
    for name, mask in slices.items():
        s = test[mask]
        row = {"slice": name, "customers": len(s), "churn_rate": s["churn"].mean() if len(s) else np.nan}
        if s["churn"].nunique() == 2:
            row.update(metrics(s["churn"], s["p_churn"]))
        rows.append(row)
    return pd.DataFrame(rows)
