"""Three targeting policies under one budget. Shared by the pipeline and the app."""
import numpy as np
import pandas as pd

NAMES = {"A": "A. Heuristic (recency)", "B": "B. Churn-only", "C": "C. Expected value"}


def expected_value(df, cost=15.0, margin=0.30, save=0.25):
    return df["p_churn"] * save * margin * df["spend_90"] - cost


def select(df: pd.DataFrame, policy: str, budget: float, cost=15.0, margin=0.30, save=0.25):
    n = int(budget // cost) if cost > 0 else len(df)
    if policy == "A":
        ranked = df.sort_values(["recency", "customer_id"], ascending=[False, True])
    elif policy == "B":
        ranked = df.sort_values(["p_churn", "customer_id"], ascending=[False, True])
    else:
        ev = expected_value(df, cost, margin, save)
        ranked = df.assign(ev=ev)[ev > 0].sort_values(["ev", "customer_id"], ascending=[False, True])
    return ranked.head(n)


def profit_per_customer(sel, cost=15.0, margin=0.30, save=0.25):
    """Value counts only for targeted customers who really did leave in the window."""
    return (sel["churn"] * save * margin * sel["spend_90"] - cost).to_numpy()


def compare(df, budget, cost=15.0, margin=0.30, save=0.25) -> pd.DataFrame:
    rows = []
    for key, name in NAMES.items():
        sel = select(df, key, budget, cost, margin, save)
        profit = float(profit_per_customer(sel, cost, margin, save).sum())
        spent = len(sel) * cost
        rows.append({"policy": name, "targeted": len(sel), "true_churners": int(sel["churn"].sum()),
                     "spent": spent, "net_profit": profit,
                     "ROI": profit / spent if spent else np.nan})
    return pd.DataFrame(rows)


def default_budget(n_customers: int, cost=15.0) -> float:
    return int(0.10 * n_customers) * cost
