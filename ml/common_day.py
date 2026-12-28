"""ml/common_day.py: shared paths, features, baselines and metrics for the day-level model.
Reads only ml/data/day_table.parquet, never emails.db."""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

warnings.filterwarnings("ignore", category=Warning, module="lightgbm")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "ml" / "data"
TABLE = DATA / "day_table.parquet"
MODEL_PATH = DATA / "models" / "day_bundle.joblib"

NUM = ["dow", "is_weekend", "days_since_last", "last_same_dow", "yday", "h1", "h2", "h3", "h4", "hsum",
       "dow_share", "c7", "c14", "c28", "active_days_28", "total_to_date", "active_days_to_date",
       "semester_week", "is_fall"]
LOG = ["days_since_last", "c7", "c14", "c28", "active_days_28", "total_to_date", "active_days_to_date"]
LGB_FEATS = NUM + ["type"]


def load_day_table(cats=None):
    d = pd.read_parquet(TABLE)
    d["is_weekend"] = (d["dow"] >= 5).astype(int)
    d["last_same_dow"] = (d["days_since_last"] % 7 == 0).astype(int)   # last email was on today's weekday
    cats = cats or sorted(d["type"].unique())
    d["type"] = pd.Categorical(d["type"], categories=cats)
    return d, cats


def linear_X(d, cats):
    X = d[NUM].copy()
    X[LOG] = np.log1p(X[LOG])
    X = X.drop(columns=["dow"])
    dows = pd.get_dummies(d["dow"]).reindex(columns=range(7), fill_value=0).astype(int)
    dows.columns = [f"dow_{i}" for i in range(7)]
    T = pd.get_dummies(d["type"]).reindex(columns=cats, fill_value=0).astype(int)
    return pd.concat([X, dows, T], axis=1)


def predict(bundle, ev):
    lin = bundle["scaler"].transform(linear_X(ev, bundle["cats"]))
    p_lgb = np.mean([m.predict_proba(ev[LGB_FEATS])[:, 1] for m in bundle["lgbs"]], axis=0)
    return {"logistic": bundle["lr"].predict_proba(lin)[:, 1], "lightgbm": p_lgb}


def baselines(tr, ev):
    """Each baseline is a lookup table learned on the train split only."""
    rate = tr["y"].mean()

    def lookup(col):
        return ev[col].map(tr.groupby(col)["y"].mean()).fillna(rate).to_numpy()

    return {"constant": np.full(len(ev), rate),
            "emailed_yesterday": lookup("yday"),
            "same_weekday_last_week": lookup("h1"),
            "same_weekday_last_4_weeks": lookup("hsum")}


def metrics(y, p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return {"brier": brier_score_loss(y, p), "logloss": log_loss(y, p),
            "auc": roc_auc_score(y, p) if len(set(y)) > 1 else np.nan}


def score_table(ev, preds):
    y = ev["y"].to_numpy()
    subsets = [("all days", np.ones(len(ev), bool)), ("weekdays only", (ev["dow"] < 5).to_numpy())]
    rows = []
    for sname, m in subsets:
        for name, p in preds.items():
            rows.append({"subset": sname, "model": name, "n": int(m.sum()), **metrics(y[m], p[m])})
    return pd.DataFrame(rows).round(4)


def boot_diff(ev, p_base, p_model, n=1000, seed=7):
    """Brier improvement over a baseline, resampling whole stars. Positive = model better."""
    rng = np.random.default_rng(seed)
    y = ev["y"].to_numpy()
    se_b, se_m = (p_base - y) ** 2, (p_model - y) ** 2
    s = ev["star"].to_numpy()
    stars = np.unique(s)
    idx = {k: np.flatnonzero(s == k) for k in stars}
    d = []
    for _ in range(n):
        ii = np.concatenate([idx[k] for k in rng.choice(stars, len(stars))])
        d.append(se_b[ii].mean() - se_m[ii].mean())
    return np.percentile(d, [2.5, 50, 97.5])