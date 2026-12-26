"""ml/predict_next_week.py: probability that each star emails in the coming week.
Refits LightGBM on every labeled week (train+test+live) using the tree count chosen in train.py.
Run after refreshing emails.db and rebuilding the table: python ml/predict_next_week.py"""
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from common import DATA, LGB_FEATS, MODEL_PATH, load_table


def main():
    bundle = joblib.load(MODEL_PATH)
    d, _ = load_table(bundle["cats"])
    fit_df = d[d["split"].isin(["train", "test", "live"])]
    fc = d[d["split"] == "forecast"].copy()
    if fc.empty:
        raise SystemExit("no forecast rows: apply the build_training_table.py patch and re-run it")

    week = fc["week"].iloc[0]
    if pd.Timestamp.today().normalize() > week + pd.Timedelta(days=6):
        print(f"WARNING: the forecast week ({week.date()} to {(week + pd.Timedelta(days=6)).date()}) "
              f"is already over. Refresh emails.db with newer mail first.\n")

    params = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
                  n_estimators=bundle["trees"], verbose=-1)
    fc["p_email"] = np.mean(
        [lgb.LGBMClassifier(**params, random_state=s).fit(fit_df[LGB_FEATS], fit_df["y"])
            .predict_proba(fc[LGB_FEATS])[:, 1] for s in (7, 11, 13)], axis=0)

    cols = ["star", "type", "p_email", "c1", "c4", "weeks_since_last", "total_to_date"]
    out = fc.sort_values("p_email", ascending=False)[cols]
    out.to_csv(DATA / "forecast_next_week.csv", index=False)

    print(f"forecast week: {week.date()} to {(week + pd.Timedelta(days=6)).date()}")
    print(f"stars scored: {len(out)} | expected active stars: {out['p_email'].sum():.1f} "
          f"| likely (p>=0.5): {(out['p_email'] >= 0.5).sum()}\n")
    print(out.head(15).round(3).to_string(index=False))
    print(f"\nfull list saved to {DATA / 'forecast_next_week.csv'}")


if __name__ == "__main__":
    main()