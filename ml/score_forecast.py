"""ml/score_forecast.py: score the saved forecast against what actually happened.
Fill the `actual` column (1/0) in ml/data/forecast_next_week.csv for every row, then run."""
import numpy as np
import pandas as pd

from common import DATA, baselines, load_table, metrics


def main():
    f = pd.read_csv(DATA / "forecast_next_week.csv")
    if "actual" not in f or f["actual"].isna().any():
        raise SystemExit("fill the `actual` column (1/0) for every row first")

    d, _ = load_table()
    tr = d[d["split"] == "train"]
    fc = d[d["split"] == "forecast"].drop(columns="y").merge(f[["star", "p_email", "actual"]], on="star")
    y = fc["actual"].astype(int).to_numpy()

    preds = {"lightgbm (forecast)": fc["p_email"].to_numpy(), **baselines(tr, fc)}
    rows = []
    for name, p in preds.items():
        m = metrics(y, p)
        rows.append({"model": name, "n": len(y), "brier": m["brier"], "auc": m["auc"],
                     "accuracy": float(((p >= 0.5) == y.astype(bool)).mean())})
    print(f"stars scored: {len(y)} | emailed that week: {y.sum()} ({y.mean():.2f})\n")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    fc["miss"] = np.abs(fc["p_email"] - fc["actual"])
    print("\nbiggest misses:")
    print(fc.sort_values("miss", ascending=False)[["star", "type", "p_email", "actual"]].head(8).round(2).to_string(index=False))


if __name__ == "__main__":
    main()