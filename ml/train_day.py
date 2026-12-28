"""ml/train_day.py: fit day-level models on split=='train' only and save them.
Run: python ml/train_day.py"""
import joblib
import lightgbm as lgb
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common_day import LGB_FEATS, MODEL_PATH, linear_X, load_day_table

SEEDS = [7, 11, 13]


def main():
    d, cats = load_day_table()
    tr = d[d["split"] == "train"]
    print(f"train rows: {len(tr):,} | stars: {tr['star'].nunique()} | "
          f"days: {tr['day'].min().date()} to {tr['day'].max().date()}")

    sc = StandardScaler().fit(linear_X(tr, cats))
    lr = LogisticRegression(max_iter=3000).fit(sc.transform(linear_X(tr, cats)), tr["y"])

    params = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
                  n_estimators=2000, verbose=-1)
    cut = tr["day"].max() - pd.Timedelta(days=364)        # inner validation = last year of train
    a, b = tr[tr["day"] <= cut], tr[tr["day"] > cut]
    probe = lgb.LGBMClassifier(**params, random_state=SEEDS[0])
    probe.fit(a[LGB_FEATS], a["y"], eval_set=[(b[LGB_FEATS], b["y"])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
    trees = max(probe.best_iteration_ or 50, 50)
    params["n_estimators"] = trees
    lgbs = [lgb.LGBMClassifier(**params, random_state=s).fit(tr[LGB_FEATS], tr["y"]) for s in SEEDS]
    print(f"lightgbm trees (early-stopped on the last train year): {trees} | seeds averaged: {len(SEEDS)}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"scaler": sc, "lr": lr, "lgbs": lgbs, "cats": cats, "trees": trees}, MODEL_PATH)
    print(f"saved {MODEL_PATH}")


if __name__ == "__main__":
    main()