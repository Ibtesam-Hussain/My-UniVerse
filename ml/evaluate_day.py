"""ml/evaluate_day.py: score the saved day-level models on split=='test' (Aug 2025 - Jul 2026).
Run: python ml/evaluate_day.py"""
import joblib
import numpy as np
import pandas as pd

from common_day import (DATA, LGB_FEATS, MODEL_PATH, baselines, boot_diff, load_day_table,
                        predict, score_table)

DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
BAR = "same_weekday_last_4_weeks"


def main():
    bundle = joblib.load(MODEL_PATH)
    d, _ = load_day_table(bundle["cats"])
    tr = d[d["split"] == "train"]
    te = d[d["split"] == "test"].reset_index(drop=True)

    preds = {**baselines(tr, te), **predict(bundle, te)}
    print(f"test rows: {len(te):,} | stars: {te['star'].nunique()} | positive rate: {te['y'].mean():.3f}\n")
    print(score_table(te, preds).to_string(index=False))

    print(f"\nBrier improvement over '{BAR}' (95% CI, stars resampled; positive = model better):")
    for name in ["logistic", "lightgbm"]:
        lo, med, hi = boot_diff(te, preds[BAR], preds[name])
        print(f"  {name:9s}: {med:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
    wk = (te["dow"] < 5).to_numpy()
    lo, med, hi = boot_diff(te[wk].reset_index(drop=True), preds[BAR][wk], preds["lightgbm"][wk])
    print(f"  lightgbm, weekdays only: {med:+.4f}  [{lo:+.4f}, {hi:+.4f}]")

    y = te["y"].to_numpy()
    t = te.assign(base=(preds[BAR] - y) ** 2, lgbm=(preds["lightgbm"] - y) ** 2)
    print("\nBrier by type:")
    print(t.groupby("type", observed=True).agg(n=("y", "size"), base=("base", "mean"),
                                               lgbm=("lgbm", "mean")).round(4))
    by_dow = t.groupby("dow").agg(n=("y", "size"), positive=("y", "mean"),
                                  base=("base", "mean"), lgbm=("lgbm", "mean")).round(4)
    by_dow.index = [DOW[i] for i in by_dow.index]
    print("\nBrier by weekday:")
    print(by_dow)

    imp = pd.Series(np.mean([m.booster_.feature_importance("gain") for m in bundle["lgbs"]], axis=0),
                    index=LGB_FEATS).sort_values(ascending=False)
    print("\nLightGBM feature importance (share of gain):")
    print((imp / imp.sum()).round(3).head(10).to_string())

    p = preds["lightgbm"]
    c = (pd.DataFrame({"p": p, "y": y}).groupby(pd.qcut(p, 10, duplicates="drop"), observed=True)
           .agg(n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean")))
    print("\nCalibration (LightGBM, deciles of predicted probability):")
    print(c.round(3).to_string(index=False))

    te[["day", "star", "type", "y"]].assign(**preds).to_parquet(DATA / "predictions_day_test.parquet", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.plot(c["predicted"], c["observed"], "o-")
        ax.set_xlabel("predicted probability")
        ax.set_ylabel("observed frequency")
        ax.set_title("Day-level calibration (test year)")
        fig.tight_layout()
        fig.savefig(DATA / "calibration_day.png", dpi=140)
        print(f"\nsaved {DATA / 'calibration_day.png'}")
    except Exception as e:
        print(f"(skipped plot: {e})")


if __name__ == "__main__":
    main()