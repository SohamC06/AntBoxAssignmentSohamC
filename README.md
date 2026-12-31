# Customer retention targeting (UCI Online Retail II)

Predicts which customers will not buy in the next 90 days and decides who to target on a fixed budget.

**Live app:** https://antboxassignmentsohamc.onrender.com/

## Headline result (test window 2011-09-11 to 2011-12-09)
* Logistic regression: PR-AUC 0.719, ROC-AUC 0.759, Brier 0.215. Recency rule: 0.644, 0.701, 0.241.
* Budget \$6,450: expected value targeting returns an estimated \$4,388 net. The heuristic and churn-only policies lose \$6,450 each (explained in the report).
* The save rate is assumed, so profit is simulated.

**Full results and recommendation:** [REPORT.md](REPORT.md)

## Run
```bash
pip install -r requirements.txt
python run_all.py        # downloads data, cleans, backtests, writes results/ and REPORT.md
pytest -q                # leakage tests
streamlit run app/streamlit_app.py
```

## Layout
* `src/` pipeline: cleaning, point-in-time features, models, policies, stretch analyses
* `app/` Streamlit app, reads pre-computed `results/`
* `tests/` leakage tests

Stretch items: bootstrap intervals with break-even heatmap, PSI/KS drift, slice audit.

AI assistance was used to write this code.
