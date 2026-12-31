"""Recency-rule baseline and L2-regularised logistic regression."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .features import FEATURES, LOG_COLS

BINS = [-1, 30, 60, 90, 180, 270, 10_000]


def _log(X: pd.DataFrame) -> pd.DataFrame:
    X = X[FEATURES].astype(float).copy()
    X[LOG_COLS] = np.log1p(X[LOG_COLS].clip(lower=0))
    return X


def fit_model(train: pd.DataFrame):
    model = make_pipeline(FunctionTransformer(_log), StandardScaler(),
                          LogisticRegression(C=1.0, max_iter=2000))
    return model.fit(train[FEATURES], train["churn"])


def predict_model(model, df: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(df[FEATURES])[:, 1]


def predict_baseline(train: pd.DataFrame, df: pd.DataFrame) -> np.ndarray:
    """Recency rule: churn probability = past churn rate of the customer's recency band."""
    rates = train.groupby(pd.cut(train["recency"], BINS), observed=False)["churn"].mean()
    rates = rates.fillna(train["churn"].mean())
    codes = pd.cut(df["recency"], BINS).cat.codes
    return rates.to_numpy()[codes]


def metrics(y, p) -> dict:
    return {"PR_AUC": average_precision_score(y, p), "ROC_AUC": roc_auc_score(y, p),
            "Brier": brier_score_loss(y, p)}
