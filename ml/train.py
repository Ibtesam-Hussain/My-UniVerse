"""ml/train.py: fit models on split=='train' only and save them.
Run: python ml/train.py"""
import joblib
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common import LGB_FEATS, MODEL_PATH, linear_X, load_table


def main():
    d, cats = load_table()
    tr = d[d["split"] == "train"]
    print(f"train rows: {len(tr):,} | stars: {tr['star'].nunique()} | "
          f"weeks: {tr['week'].min().date()} to {tr['week'].max().date()}")

    sc = StandardScaler().fit(linear_X(tr, cats))
    lr = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(linear_X(tr, cats)), tr["y"])

    params = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
                  n_estimators=2000, random_state=7, verbose=-1)
    cut = tr["week"].max() - 52 * __import__("pandas").Timedelta(days=7)  # inner validation = last year of train
    a, b = tr[tr["week"] <= cut], tr[tr["week"] > cut]
    probe = lgb.LGBMClassifier(**params)
    probe.fit(a[LGB_FEATS], a["y"], eval_set=[(b[LGB_FEATS], b["y"])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
    trees = max(probe.best_iteration_ or 50, 50)
    params["n_estimators"] = trees
    model = lgb.LGBMClassifier(**params).fit(tr[LGB_FEATS], tr["y"])
    print(f"lightgbm trees (early-stopped on the last train year): {trees}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"scaler": sc, "lr": lr, "lgb": model, "cats": cats, "trees": trees}, MODEL_PATH)
    print(f"saved {MODEL_PATH}")


if __name__ == "__main__":
    main()