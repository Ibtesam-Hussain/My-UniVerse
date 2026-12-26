"""ml/common.py: shared paths, features, baselines and metrics.
Everything here reads only the parquet table"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "ml" / "data"
TABLE = DATA / "training_table.parquet"
MODEL_PATH = DATA / "models" / "bundle.joblib"

NUM = ["c1", "c2", "c4", "c8", "ly", "weeks_since_last", "age_weeks", "total_to_date",
       "active_weeks_to_date", "others_last_week", "other_stars_active_last_week",
       "semester_week", "is_fall"]
LOG = ["c1", "c2", "c4", "c8", "ly", "weeks_since_last", "age_weeks", "total_to_date",
       "active_weeks_to_date", "others_last_week", "other_stars_active_last_week"]
LGB_FEATS = NUM + ["ly_missing", "active_rate", "type"]


def load_table(cats=None):
    d = pd.read_parquet(TABLE)
    d["ly_missing"] = d["ly"].isna().astype(int)
    d["ly"] = d["ly"].fillna(0)
    d["active_rate"] = d["active_weeks_to_date"] / d["age_weeks"].clip(lower=1)
    cats = cats or sorted(d["type"].unique())
    d["type"] = pd.Categorical(d["type"], categories=cats)
    return d, cats


def linear_X(d, cats):
    X = d[NUM + ["ly_missing", "active_rate"]].copy()
    X[LOG] = np.log1p(X[LOG])
    T = pd.get_dummies(d["type"]).reindex(columns=cats, fill_value=0).astype(int)
    return pd.concat([X, T], axis=1)


def predict(bundle, ev):
    lin = bundle["scaler"].transform(linear_X(ev, bundle["cats"]))
    return {
        "logistic": bundle["lr"].predict_proba(lin)[:, 1],
        "lightgbm": bundle["lgb"].predict_proba(ev[LGB_FEATS])[:, 1],
    }


def baselines(tr, ev):
    """Baselines learn only from the train split."""
    rate = tr["y"].mean()
    m1 = tr.groupby(tr["c1"] > 0)["y"].mean()
    p_prev = (ev["c1"] > 0).map(m1).fillna(rate).to_numpy()
    trl = tr[tr["ly_missing"] == 0]
    m2 = trl.groupby(trl["ly"] > 0)["y"].mean()
    p_ly = (ev["ly"] > 0).map(m2).fillna(rate).to_numpy()
    p_ly = np.where(ev["ly_missing"] == 1, rate, p_ly)
    return {"constant": np.full(len(ev), rate),
            "active_last_week": p_prev,
            "same_week_last_year": p_ly}


def metrics(y, p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return {"brier": brier_score_loss(y, p), "logloss": log_loss(y, p),
            "auc": roc_auc_score(y, p) if len(set(y)) > 1 else np.nan}


def score_table(ev, preds):
    y = ev["y"].to_numpy()
    subsets = [("all rows", np.ones(len(ev), bool)),
               ("recurring (>=3 emails)", (ev["total_to_date"] >= 3).to_numpy())]
    rows = []
    for sname, m in subsets:
        for name, p in preds.items():
            rows.append({"subset": sname, "model": name, "n": int(m.sum()), **metrics(y[m], p[m])})
    return pd.DataFrame(rows).round(4)