import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.policy import NAMES, compare, default_budget, expected_value, select  # noqa: E402

st.set_page_config(page_title="Retention targeting", layout="wide")
st.title("Who is worth saving?")


def money(x, d=0):
    return f"-${-x:,.{d}f}" if x < 0 else f"${x:,.{d}f}"


@st.cache_data
def load():
    return pd.read_csv(ROOT / "results" / "test_scores.csv")


df = load()
st.caption(f"Out-of-time test window, {len(df):,} active customers. Profit is simulated from an assumed save rate.")

s = st.sidebar
budget = s.slider("Budget ($ per quarter)", 0, max(20000, int(default_budget(len(df)) * 3)),
                  int(default_budget(len(df))), 15)
cost = s.slider("Offer cost ($)", 1, 50, 15)
margin = s.slider("Gross margin", 0.05, 0.80, 0.30, 0.05)
save = s.slider("Save rate", 0.05, 0.80, 0.25, 0.05)

res = compare(df, budget, cost, margin, save)
for col, row in zip(st.columns(3), res.itertuples()):
    roi = "n/a" if pd.isna(row.ROI) else f"{row.ROI:.0%}"
    col.metric(row.policy, money(row.net_profit))
    col.caption(f"ROI {roi} | {row.targeted:,} targeted | spent ${row.spent:,.0f}")
st.bar_chart(res.set_index("policy")["net_profit"])

st.subheader("Look up a test customer")
cid = st.selectbox("Customer ID", df["customer_id"].tolist())
policy = st.radio("Decision under policy", list(NAMES), index=2, format_func=NAMES.get, horizontal=True)
row = df[df["customer_id"] == cid]
chosen = cid in set(select(df, policy, budget, cost, margin, save)["customer_id"])
a, b, c, d = st.columns(4)
a.metric("Chance of leaving", f"{row['p_churn'].iat[0]:.0%}")
b.metric("Last-90-day spend", f"{row['spend_90'].iat[0]:,.0f}")
c.metric("Expected net value", money(expected_value(row, cost, margin, save).iat[0], 2))
d.metric("Decision", "Target" if chosen else "Skip")
