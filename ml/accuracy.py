import pandas as pd
d = pd.read_parquet("ml/data/predictions_test.parquet")
for m in ["constant", "active_last_week", "same_week_last_year", "logistic", "lightgbm"]:
    acc = ((d[m] >= 0.5) == d["y"].astype(bool)).mean()
    print(f"{m:20s} accuracy: {acc:.3f}")