"""Download, clean and reconcile UCI Online Retail II."""
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
XLSX = Path("data") / "online_retail_II.xlsx"


def load_raw() -> pd.DataFrame:
    if not XLSX.exists():
        XLSX.parent.mkdir(exist_ok=True)
        print("Downloading dataset...")
        with urllib.request.urlopen(URL, timeout=300) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(XLSX.parent)
    print("Reading Excel (takes a few minutes)...")
    sheets = pd.read_excel(XLSX, sheet_name=None)
    frames = [df.assign(sheet=i) for i, df in enumerate(sheets.values())]
    df = pd.concat(frames, ignore_index=True).rename(columns={"Customer ID": "CustomerID"})
    df["Invoice"] = df["Invoice"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["revenue"] = df["Quantity"] * df["Price"]
    return df


def clean(raw: pd.DataFrame):
    """Return (clean transactions, data-quality report). Each removed row has one reason."""
    steps = [{"step": "raw rows in", "rows": len(raw), "revenue": raw["revenue"].sum()}]
    df = raw

    def drop(mask, reason):
        nonlocal df
        steps.append({"step": f"removed: {reason}", "rows": int(mask.sum()),
                      "revenue": df.loc[mask, "revenue"].sum()})
        df = df.loc[~mask]

    # The two Excel sheets both contain early December 2010.
    later_start = df.loc[df["sheet"] == df["sheet"].max(), "InvoiceDate"].min()
    drop((df["sheet"] < df["sheet"].max()) & (df["InvoiceDate"] >= later_start), "overlap between sheets")
    drop(df.drop(columns="sheet").duplicated(), "exact duplicate line")
    drop(df["CustomerID"].isna(), "missing Customer ID")
    drop(~df["StockCode"].str.match(r"^\d{5}"), "non-product code (postage, fees, manual)")
    drop(df["Price"] <= 0, "zero or negative price")

    steps.append({"step": "clean rows out", "rows": len(df), "revenue": df["revenue"].sum()})
    report = pd.DataFrame(steps)
    removed = report[report["step"].str.startswith("removed")]
    assert len(raw) - removed["rows"].sum() == len(df), "row counts do not reconcile"
    assert np.isclose(raw["revenue"].sum() - removed["revenue"].sum(), df["revenue"].sum()), \
        "revenue does not reconcile"

    df = df.drop(columns="sheet").copy()
    df["CustomerID"] = df["CustomerID"].astype(int)
    df["is_cancel"] = df["Invoice"].str.startswith("C") | (df["Quantity"] < 0)
    return df.reset_index(drop=True), report


def customer_table(tx: pd.DataFrame) -> pd.DataFrame:
    """One row per customer over the full period. Descriptive only, never a model input."""
    sales = tx[~tx["is_cancel"]]
    g = tx.groupby("CustomerID")
    out = pd.DataFrame({
        "net_revenue": g["revenue"].sum(),
        "cancelled_revenue": tx[tx["is_cancel"]].groupby("CustomerID")["revenue"].sum(),
        "orders": sales.groupby("CustomerID")["Invoice"].nunique(),
        "first_purchase": sales.groupby("CustomerID")["InvoiceDate"].min(),
        "last_purchase": sales.groupby("CustomerID")["InvoiceDate"].max(),
        "n_countries": g["Country"].nunique(),
        "main_country": g["Country"].agg(lambda s: s.mode().iat[0]),
    })
    out[["cancelled_revenue", "orders"]] = out[["cancelled_revenue", "orders"]].fillna(0)
    out["is_wholesale"] = out["net_revenue"] > out["net_revenue"].quantile(0.99)
    out["is_multi_country"] = out["n_countries"] > 1
    return out.reset_index()
