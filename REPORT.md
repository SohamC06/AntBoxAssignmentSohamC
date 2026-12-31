# Retention targeting report

## Recommendation
Use the expected value policy (C), contacting 430 customers for \$6,450. On the test quarter it is worth an estimated \$4,388 net (95% bootstrap interval \$2,395 to \$6,479). The biggest risk is that the 25% save rate is assumed and not measured; for this target list, a save rate below about 15% loses money, so test it against a holdout group first.

## A. Data quality and reconciliation
| step                                              |    rows |        revenue |
|:--------------------------------------------------|--------:|---------------:|
| raw rows in                                       | 1067371 | 19,287,250.568 |
| removed: overlap between sheets                   |   22523 |    377,488.450 |
| removed: exact duplicate line                     |   11812 |     54,228.420 |
| removed: missing Customer ID                      |  235151 |  2,565,542.410 |
| removed: non-product code (postage, fees, manual) |    3662 |    -68,623.252 |
| removed: zero or negative price                   |      60 |          0.000 |
| clean rows out                                    |  794163 | 16,358,614.540 |

Revenue is quantity x price in the dataset currency (GBP). The brief states costs in dollars; no FX conversion is applied.
Raw minus removed equals clean, for both rows and revenue (asserted in `src/data.py`).

| clean data    |        revenue |
|:--------------|---------------:|
| sales         | 17,068,567.970 |
| cancellations |   -709,953.430 |
| net revenue   | 16,358,614.540 |

| Trap | Handling |
|---|---|
| Missing Customer ID | Removed, since no customer can be scored |
| Cancellations (C-prefix or negative quantity) | Kept as negative revenue on the date they happened |
| Wholesale buyers | Kept; model inputs are log-scaled; 59 customers (top 1% by net revenue) flagged |
| Several countries | One row per customer; 12 flagged; main country = most frequent |
| Q4 seasonality | 90-day windows across a full year are all reported; drift table below |

Customer table: `results/customers.csv` (5,875 rows). It covers the full period and is never a model input, except that the wholesale flag is used to group the slice audit.

## B. Backtest and leakage
* Five cutoffs, 90 days apart, with non-overlapping 90-day label windows. The first is used only for training; the other four are each evaluated on a model trained on earlier windows only.
* **Active customer:** at least one purchase in the 365 days before the cutoff. This covers one full seasonal cycle, so Christmas-only buyers stay in. One-order and repeat customers are both included, separated by `is_repeat`.
* **Churn:** no purchase in the 90 days from the cutoff.
* **Late cancellations:** features use only rows dated before the cutoff. A cancellation dated after the cutoff was unknown at decision time, so it cannot change any feature; the order appears as it was known then. Removing the order instead would itself use future information.
* **Proof:** `check_no_leakage` rebuilds the features after physically deleting every row on or after the cutoff and requires an identical table. It runs for every cutoff, and `tests/test_leakage.py` covers it.


**Stricter reading of the rule.** The table below also removes, at every cutoff, each pre-cutoff order line that is cancelled later (matched on customer, product, quantity and price). Test window results:

| features                       |   customers |   PR_AUC |   ROC_AUC |   Brier |   policy_C_net_profit |
|:-------------------------------|------------:|---------:|----------:|--------:|----------------------:|
| point-in-time (main)           |        4302 |    0.719 |     0.759 |   0.215 |             4,387.706 |
| late-cancelled orders excluded |        4302 |    0.718 |     0.759 |   0.215 |             4,412.351 |

## C. Churn model against the baseline (every window)
| window                   | model               |   customers |   churn_rate |   PR_AUC |   ROC_AUC |   Brier |
|:-------------------------|:--------------------|------------:|-------------:|---------:|----------:|--------:|
| 2010-12-15 to 2011-03-14 | recency rule        |        4207 |        0.696 |    0.791 |     0.632 |   0.280 |
| 2010-12-15 to 2011-03-14 | logistic regression |        4207 |        0.696 |    0.873 |     0.785 |   0.269 |
| 2011-03-15 to 2011-06-12 | recency rule        |        4288 |        0.625 |    0.758 |     0.707 |   0.208 |
| 2011-03-15 to 2011-06-12 | logistic regression |        4288 |        0.625 |    0.815 |     0.767 |   0.185 |
| 2011-06-13 to 2011-09-10 | recency rule        |        4320 |        0.641 |    0.804 |     0.743 |   0.192 |
| 2011-06-13 to 2011-09-10 | logistic regression |        4320 |        0.641 |    0.860 |     0.799 |   0.171 |
| 2011-09-11 to 2011-12-09 | recency rule        |        4302 |        0.492 |    0.644 |     0.701 |   0.241 |
| 2011-09-11 to 2011-12-09 | logistic regression |        4302 |        0.492 |    0.719 |     0.759 |   0.215 |

On the test window the logistic regression beats the recency rule on: PR-AUC, ROC-AUC, Brier.

![reliability](results/reliability.png)

On the test window the model's mean predicted churn is 62% against an observed 49%. Training windows had higher churn than this pre-Christmas quarter, so expected values are optimistic. Reported profit uses actual outcomes, not predicted probabilities.

## D. Targeting on a budget
Budget = top 10% of active customers x \$15 (\$6,450 on the test window). Cost \$15, margin 30%, save rate 25%, expected spend = last-90-day spend.
Net profit = sum over targeted customers who really left of (save x margin x spend), minus \$15 per targeted customer.

### Test window: 2011-09-11 to 2011-12-09
| policy                 |   targeted |   true_churners |     spent |   net_profit |    ROI |
|:-----------------------|-----------:|----------------:|----------:|-------------:|-------:|
| A. Heuristic (recency) |        430 |             311 | 6,450.000 |   -6,450.000 | -1.000 |
| B. Churn-only          |        430 |             335 | 6,450.000 |   -6,450.000 | -1.000 |
| C. Expected value      |        430 |             143 | 6,450.000 |    4,387.706 |  0.680 |

Policy C minus policy A: \$10,838. A \$15 offer breaks even only when churn probability x last-90-day spend exceeds 200.

### Why policies A and B lose the whole budget
Policy A picks the customers who have been inactive longest, and policy B picks those most likely to leave. Such customers mostly bought nothing in the last 90 days. Their expected spend under the brief's definition is therefore 0, so saving them is worth nothing and each offer is a \$15 loss. This follows from the definition of expected spend; it does not mean these customers never had value. For the same reason their bootstrap intervals have little or no width.

### Every window
| window                   | policy                 |   targeted |   true_churners |     spent |   net_profit |    ROI |
|:-------------------------|:-----------------------|-----------:|----------------:|----------:|-------------:|-------:|
| 2010-12-15 to 2011-03-14 | A. Heuristic (recency) |        420 |             376 | 6,300.000 |   -6,300.000 | -1.000 |
| 2010-12-15 to 2011-03-14 | B. Churn-only          |        420 |             388 | 6,300.000 |   -5,554.118 | -0.882 |
| 2010-12-15 to 2011-03-14 | C. Expected value      |        420 |             254 | 6,300.000 |   21,529.006 |  3.417 |
| 2011-03-15 to 2011-06-12 | A. Heuristic (recency) |        428 |             359 | 6,420.000 |   -6,420.000 | -1.000 |
| 2011-03-15 to 2011-06-12 | B. Churn-only          |        428 |             375 | 6,420.000 |   -6,405.245 | -0.998 |
| 2011-03-15 to 2011-06-12 | C. Expected value      |        428 |             164 | 6,420.000 |    4,113.335 |  0.641 |
| 2011-06-13 to 2011-09-10 | A. Heuristic (recency) |        432 |             381 | 6,480.000 |   -6,480.000 | -1.000 |
| 2011-06-13 to 2011-09-10 | B. Churn-only          |        432 |             401 | 6,480.000 |   -6,468.811 | -0.998 |
| 2011-06-13 to 2011-09-10 | C. Expected value      |        432 |             174 | 6,480.000 |   10,335.480 |  1.595 |
| 2011-09-11 to 2011-12-09 | A. Heuristic (recency) |        430 |             311 | 6,450.000 |   -6,450.000 | -1.000 |
| 2011-09-11 to 2011-12-09 | B. Churn-only          |        430 |             335 | 6,450.000 |   -6,450.000 | -1.000 |
| 2011-09-11 to 2011-12-09 | C. Expected value      |        430 |             143 | 6,450.000 |    4,387.706 |  0.680 |

## Stretch
### Bootstrap 95% intervals on test profit
| policy                 |   profit_low_95 |   profit_high_95 |
|:-----------------------|----------------:|-----------------:|
| A. Heuristic (recency) |      -6,450.000 |       -6,450.000 |
| B. Churn-only          |      -6,450.000 |       -6,450.000 |
| C. Expected value      |       2,394.612 |        6,479.393 |

![heatmap](results/breakeven_heatmap.png)

### Drift: earlier windows against the test cutoff (PSI above 0.2 is a large shift)
| feature     |   PSI |    KS |
|:------------|------:|------:|
| tenure      | 0.957 | 0.377 |
| recency     | 0.203 | 0.174 |
| frequency   | 0.067 | 0.109 |
| monetary    | 0.046 | 0.087 |
| n_products  | 0.041 | 0.086 |
| is_repeat   | 0.035 | 0.082 |
| spend_90    | 0.023 | 0.076 |
| orders_90   | 0.022 | 0.073 |
| cancel_rate | 0.013 | 0.044 |
| avg_order   | 0.004 | 0.020 |
| is_uk       | 0.001 | 0.009 |
| n_countries | 0.000 | 0.001 |

`tenure` shifts mainly because the data starts in December 2009, so longer histories are possible at later cutoffs.

### Slice audit
Small slices such as wholesale give unstable metrics.

| slice         |   customers |   churn_rate |   PR_AUC |   ROC_AUC |   Brier |
|:--------------|------------:|-------------:|---------:|----------:|--------:|
| wholesale     |          58 |        0.069 |    0.257 |     0.741 |   0.058 |
| retail        |        4244 |        0.498 |    0.719 |     0.754 |   0.217 |
| single order  |         965 |        0.722 |    0.814 |     0.650 |   0.197 |
| repeat        |        3337 |        0.426 |    0.635 |     0.744 |   0.221 |
| UK            |        3917 |        0.495 |    0.718 |     0.757 |   0.217 |
| international |         385 |        0.468 |    0.737 |     0.788 |   0.200 |

## Limitations
* Profit is simulated. There is no campaign data, so the save rate is an assumption and no causal uplift is measured.
* A customer with no purchase in the last 90 days has expected spend 0, so policy C never targets them, even if they were valuable earlier.
* The test window is the pre-Christmas quarter, and results may not carry over to other quarters.
* Removing exact duplicate lines may delete some genuine repeated lines.
* Rows without a Customer ID are excluded, so the results describe identified customers only.
* A purchase that is later cancelled still counts as activity in the churn label.
* The bootstrap resamples customers with the model held fixed, so it understates total uncertainty.
