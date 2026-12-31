"""Point-in-time features and labels. Features see only rows dated before the cutoff."""
import numpy as np
import pandas as pd

HORIZON = pd.Timedelta(days=90)
ACTIVE_DAYS = 365
FEATURES = ["recency", "frequency", "monetary", "spend_90", "orders_90", "avg_order",
            "tenure", "cancel_rate", "n_products", "n_countries", "is_uk", "is_repeat"]
LOG_COLS = ["recency", "frequency", "monetary", "spend_90", "orders_90", "avg_order", "n_products"]


def build_features(tx: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    past = tx[tx["InvoiceDate"] < cutoff]  # the only rows features may use
    sales = past[~past["is_cancel"]]
    recent = past[past["InvoiceDate"] >= cutoff - HORIZON]
    s = sales.groupby("CustomerID")
    f = pd.DataFrame({
        "last": s["InvoiceDate"].max(),
        "first": s["InvoiceDate"].min(),
        "frequency": s["Invoice"].nunique(),
        "gross": s["revenue"].sum(),
        "n_products": s["StockCode"].nunique(),
    })
    f["recency"] = (cutoff - f["last"]).dt.days
    f["tenure"] = (cutoff - f["first"]).dt.days
    # Active rule: at least one purchase in the last 365 days.
    f = f[f["recency"] < ACTIVE_DAYS].copy()
    f["monetary"] = past.groupby("CustomerID")["revenue"].sum().reindex(f.index).clip(lower=0)
    f["spend_90"] = recent.groupby("CustomerID")["revenue"].sum().reindex(f.index).fillna(0).clip(lower=0)
    f["orders_90"] = (recent[~recent["is_cancel"]].groupby("CustomerID")["Invoice"].nunique()
                      .reindex(f.index).fillna(0))
    f["avg_order"] = f["gross"] / f["frequency"]
    cancelled = -past[past["is_cancel"]].groupby("CustomerID")["revenue"].sum()
    f["cancel_rate"] = (cancelled.reindex(f.index).fillna(0) / f["gross"]).clip(0, 1)
    p = past.groupby("CustomerID")
    f["n_countries"] = p["Country"].nunique().reindex(f.index)
    f["is_uk"] = (p["Country"].last().reindex(f.index) == "United Kingdom").astype(int)
    f["is_repeat"] = (f["frequency"] > 1).astype(int)
    return f[FEATURES].sort_index()


def build_labels(tx: pd.DataFrame, cutoff: pd.Timestamp, customers: pd.Index) -> pd.Series:
    """churn = 1 if the customer places no purchase in [cutoff, cutoff + 90 days)."""
    window = tx[(tx["InvoiceDate"] >= cutoff) & (tx["InvoiceDate"] < cutoff + HORIZON)
                & ~tx["is_cancel"]]
    return pd.Series((~customers.isin(window["CustomerID"])).astype(int), index=customers, name="churn")


def make_snapshot(tx: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    f = build_features(tx, cutoff)
    return f.assign(churn=build_labels(tx, cutoff, f.index), cutoff=cutoff)


def drop_late_cancelled(tx: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Sensitivity check only: remove pre-cutoff sale lines that are cancelled on or after the cutoff.

    A line is matched on customer, stock code, quantity and price. This looks past the cutoff,
    so it is not used by the main results.
    """
    key = ["CustomerID", "StockCode", "qty", "Price"]
    k = tx.assign(qty=tx["Quantity"].abs())
    late = k[k["is_cancel"] & (k["InvoiceDate"] >= cutoff)].groupby(key).size().rename("n_late")
    sales = k[~k["is_cancel"] & (k["InvoiceDate"] < cutoff)].sort_values("InvoiceDate", ascending=False)
    sales = sales.join(late, on=key)
    matched = sales.index[sales.groupby(key).cumcount() < sales["n_late"].fillna(0)]
    return tx.drop(matched)


def get_cutoffs(tx: pd.DataFrame, n: int = 5):
    """Non-overlapping 90-day windows; the last one ends on the final day of data."""
    end = tx["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    return [end - HORIZON * k for k in range(n, 0, -1)]


def check_no_leakage(tx: pd.DataFrame, cutoff: pd.Timestamp) -> None:
    """Features from the full data must equal features from data physically cut at the cutoff."""
    full = build_features(tx, cutoff)
    truncated = build_features(tx[tx["InvoiceDate"] < cutoff].copy(), cutoff)
    pd.testing.assert_frame_equal(full, truncated)
    assert np.isfinite(full.to_numpy(dtype=float)).all(), "non-finite feature"
