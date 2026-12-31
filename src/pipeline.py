"""End to end: clean, backtest, model, target, report."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import calibration_curve

from . import extras
from .data import clean, customer_table, load_raw
from .features import (HORIZON, build_features, check_no_leakage, drop_late_cancelled,
                       get_cutoffs, make_snapshot)
from .model import fit_model, metrics, predict_baseline, predict_model
from .policy import compare, default_budget

OUT = Path("results")


def md(df):
    return df.to_markdown(index=False, floatfmt=",.3f")


def run(raw=None):
    OUT.mkdir(exist_ok=True)
    tx, quality = clean(load_raw() if raw is None else raw)
    customers = customer_table(tx)
    quality.to_csv(OUT / "data_quality.csv", index=False)
    customers.to_csv(OUT / "customers.csv", index=False)

    cutoffs = get_cutoffs(tx)
    for c in cutoffs:
        check_no_leakage(tx, c)
    snaps = [make_snapshot(tx, c) for c in cutoffs]

    model_rows, policy_rows = [], []
    for i in range(1, len(cutoffs)):
        # Train only on windows that closed on or before the evaluation cutoff.
        assert all(c + HORIZON <= cutoffs[i] for c in cutoffs[:i]), "label window overlap"
        train, ev = pd.concat(snaps[:i]), snaps[i].copy()
        model = fit_model(train)
        p_model, p_base = predict_model(model, ev), predict_baseline(train, ev)
        window = f"{cutoffs[i]:%Y-%m-%d} to {cutoffs[i] + HORIZON - pd.Timedelta(days=1):%Y-%m-%d}"
        for name, p in [("recency rule", p_base), ("logistic regression", p_model)]:
            model_rows.append({"window": window, "model": name, "customers": len(ev),
                               "churn_rate": ev["churn"].mean(), **metrics(ev["churn"], p)})
        ev["p_churn"] = p_model
        ev = ev.rename_axis("customer_id").reset_index()
        comp = compare(ev, default_budget(len(ev)))
        comp.insert(0, "window", window)
        policy_rows.append(comp)

    # The last window is the out-of-time test.
    test, test_window = ev, window
    results = pd.DataFrame(model_rows)
    policies = pd.concat(policy_rows, ignore_index=True)
    results.to_csv(OUT / "model_metrics.csv", index=False)
    policies.to_csv(OUT / "policy_by_window.csv", index=False)
    test.drop(columns="cutoff").to_csv(OUT / "test_scores.csv", index=False)

    fig, ax = plt.subplots(figsize=(5, 5))
    for name, p in [("logistic regression", p_model), ("recency rule", p_base)]:
        true, pred = calibration_curve(test["churn"], p, n_bins=10, strategy="quantile")
        ax.plot(pred, true, "o-", label=name)
    ax.plot([0, 1], [0, 1], "k--", label="perfect")
    ax.set(xlabel="predicted churn probability", ylabel="observed churn rate",
           title="Reliability, out-of-time test")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "reliability.png", dpi=130)
    plt.close(fig)

    budget = default_budget(len(test))
    final = compare(test, budget)
    ci = extras.bootstrap_ci(test, budget)
    extras.heatmap(test, budget, OUT / "breakeven_heatmap.png")
    drift = extras.drift(pd.concat(snaps[:-1]), snaps[-1])
    audit = extras.slice_audit(test, set(customers.loc[customers["is_wholesale"], "CustomerID"]))
    ci.to_csv(OUT / "bootstrap_ci.csv", index=False)
    drift.to_csv(OUT / "drift.csv", index=False)
    audit.to_csv(OUT / "slice_audit.csv", index=False)

    # Literal variant: also exclude orders that are cancelled after each cutoff.
    alt = []
    for c, s in zip(cutoffs, snaps):
        f = build_features(drop_late_cancelled(tx, c), c)
        alt.append(f.assign(churn=s["churn"].reindex(f.index), cutoff=c))
    alt_ev = alt[-1].rename_axis("customer_id").reset_index()
    alt_ev["p_churn"] = predict_model(fit_model(pd.concat(alt[:-1])), alt_ev)
    late = pd.DataFrame([
        {"features": name, "customers": len(d), **metrics(d["churn"], d["p_churn"]),
         "policy_C_net_profit": compare(d, default_budget(len(d)))["net_profit"].iloc[2]}
        for name, d in [("point-in-time (main)", test), ("late-cancelled orders excluded", alt_ev)]])
    late.to_csv(OUT / "late_cancel_sensitivity.csv", index=False)
    totals = pd.DataFrame({"clean data": ["sales", "cancellations", "net revenue"],
                           "revenue": [tx.loc[~tx["is_cancel"], "revenue"].sum(),
                                       tx.loc[tx["is_cancel"], "revenue"].sum(), tx["revenue"].sum()]})

    write_report(totals, late, quality, customers, results, policies, final, ci, drift, audit,
                 budget, test, test_window)
    print("Done. See REPORT.md and results/.")


def recommendation(final, ci, test, budget):
    best = final.loc[final["net_profit"].idxmax()]
    i = final["net_profit"].idxmax()
    low, high = ci.loc[i, "profit_low_95"], ci.loc[i, "profit_high_95"]
    if best["net_profit"] <= 0:
        return (f"Do not run this campaign at these assumptions, because no policy made money on the test window. "
                f"The least bad option, {best['policy']}, returned ${best['net_profit']:,.0f} on ${best['spent']:,.0f} spent. "
                "The biggest risk is spending on customers whose recent spend is too low to repay a $15 offer, "
                "so first measure the real save rate in a small randomised trial.")
    gross = best["net_profit"] + best["spent"]
    breakeven = 0.25 * best["spent"] / gross
    return (f"Use the {best['policy'][3:].lower()} policy ({best['policy'][0]}), contacting {best['targeted']:,} customers for ${best['spent']:,.0f}. "
            f"On the test quarter it is worth an estimated ${best['net_profit']:,.0f} net "
            f"(95% bootstrap interval ${low:,.0f} to ${high:,.0f}). "
            f"The biggest risk is that the 25% save rate is assumed and not measured; for this target list, "
            f"a save rate below about {breakeven:.0%} loses money, so test it against a holdout group first.")


def write_report(totals, late, quality, customers, results, policies, final, ci, drift, audit,
                 budget, test, window):
    last = results[results["window"] == window].set_index("model")
    base, logit = last.loc["recency rule"], last.loc["logistic regression"]
    wins = [m for m, better in [("PR-AUC", logit.PR_AUC > base.PR_AUC),
                                ("ROC-AUC", logit.ROC_AUC > base.ROC_AUC),
                                ("Brier", logit.Brier < base.Brier)] if better]
    verdict = (f"On the test window the logistic regression beats the recency rule on: {', '.join(wins)}."
               if wins else "On the test window the simple recency rule beats the logistic regression on all three metrics.")
    if wins and len(wins) < 3:
        verdict += " The recency rule is as good or better on the other metrics."
    a, c = final["net_profit"].iloc[0], final["net_profit"].iloc[2]
    text = f"""# Retention targeting report

## Recommendation
{recommendation(final, ci, test, budget)}

## A. Data quality and reconciliation
{md(quality)}

Revenue is quantity x price in the dataset currency (GBP). The brief states costs in dollars; no FX conversion is applied.
Raw minus removed equals clean, for both rows and revenue (asserted in `src/data.py`).

{md(totals)}

| Trap | Handling |
|---|---|
| Missing Customer ID | Removed, since no customer can be scored |
| Cancellations (C-prefix or negative quantity) | Kept as negative revenue on the date they happened |
| Wholesale buyers | Kept; model inputs are log-scaled; {int(customers['is_wholesale'].sum())} customers (top 1% by net revenue) flagged |
| Several countries | One row per customer; {int(customers['is_multi_country'].sum())} flagged; main country = most frequent |
| Q4 seasonality | 90-day windows across a full year are all reported; drift table below |

Customer table: `results/customers.csv` ({len(customers):,} rows). It covers the full period and is never a model input, except that the wholesale flag is used to group the slice audit.

## B. Backtest and leakage
* Five cutoffs, 90 days apart, with non-overlapping 90-day label windows. The first is used only for training; the other four are each evaluated on a model trained on earlier windows only.
* **Active customer:** at least one purchase in the 365 days before the cutoff. This covers one full seasonal cycle, so Christmas-only buyers stay in. One-order and repeat customers are both included, separated by `is_repeat`.
* **Churn:** no purchase in the 90 days from the cutoff.
* **Late cancellations:** features use only rows dated before the cutoff. A cancellation dated after the cutoff was unknown at decision time, so it cannot change any feature; the order appears as it was known then. Removing the order instead would itself use future information.
* **Proof:** `check_no_leakage` rebuilds the features after physically deleting every row on or after the cutoff and requires an identical table. It runs for every cutoff, and `tests/test_leakage.py` covers it.


**Stricter reading of the rule.** The table below also removes, at every cutoff, each pre-cutoff order line that is cancelled later (matched on customer, product, quantity and price). Test window results:

{md(late)}

## C. Churn model against the baseline (every window)
{md(results)}

{verdict}

![reliability](results/reliability.png)

On the test window the model's mean predicted churn is {test['p_churn'].mean():.0%} against an observed {test['churn'].mean():.0%}. Training windows had higher churn than this pre-Christmas quarter, so expected values are optimistic. Reported profit uses actual outcomes, not predicted probabilities.

## D. Targeting on a budget
Budget = top 10% of active customers x $15 (${budget:,.0f} on the test window). Cost $15, margin 30%, save rate 25%, expected spend = last-90-day spend.
Net profit = sum over targeted customers who really left of (save x margin x spend), minus $15 per targeted customer.

### Test window: {window}
{md(final)}

Policy C minus policy A: ${c - a:,.0f}. A $15 offer breaks even only when churn probability x last-90-day spend exceeds 200.

### Why policies A and B lose the whole budget
Policy A picks the customers who have been inactive longest, and policy B picks those most likely to leave. Such customers mostly bought nothing in the last 90 days. Their expected spend under the brief's definition is therefore 0, so saving them is worth nothing and each offer is a $15 loss. This follows from the definition of expected spend; it does not mean these customers never had value. For the same reason their bootstrap intervals have little or no width.

### Every window
{md(policies)}

## Stretch
### Bootstrap 95% intervals on test profit
{md(ci)}

![heatmap](results/breakeven_heatmap.png)

### Drift: earlier windows against the test cutoff (PSI above 0.2 is a large shift)
{md(drift)}

`tenure` shifts mainly because the data starts in December 2009, so longer histories are possible at later cutoffs.

### Slice audit
Small slices such as wholesale give unstable metrics.

{md(audit)}

## Limitations
* Profit is simulated. There is no campaign data, so the save rate is an assumption and no causal uplift is measured.
* A customer with no purchase in the last 90 days has expected spend 0, so policy C never targets them, even if they were valuable earlier.
* The test window is the pre-Christmas quarter, and results may not carry over to other quarters.
* Removing exact duplicate lines may delete some genuine repeated lines.
* Rows without a Customer ID are excluded, so the results describe identified customers only.
* A purchase that is later cancelled still counts as activity in the churn label.
* The bootstrap resamples customers with the model held fixed, so it understates total uncertainty.
"""
    Path("REPORT.md").write_text(text.replace("$", "\\$"), encoding="utf-8")
