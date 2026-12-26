"""ml/evaluate.py: score the saved models on split=='test' (Aug 2025 - Jul 2026).
Run: python ml/evaluate.py"""
import joblib
import numpy as np
import pandas as pd

from common import DATA, LGB_FEATS, MODEL_PATH, baselines, load_table, predict, score_table


def boot_diff(te, p_base, p_model, n=1000, seed=7):
    """Brier improvement over a baseline, resampling whole stars. Positive = model better."""
    rng = np.random.default_rng(seed)
    y = te["y"].to_numpy()
    se_b, se_m = (p_base - y) ** 2, (p_model - y) ** 2
    s = te["star"].to_numpy()
    stars = np.unique(s)
    idx = {k: np.flatnonzero(s == k) for k in stars}
    d = []
    for _ in range(n):
        ii = np.concatenate([idx[k] for k in rng.choice(stars, len(stars))])
        d.append(se_b[ii].mean() - se_m[ii].mean())
    return np.percentile(d, [2.5, 50, 97.5])


def main():
    bundle = joblib.load(MODEL_PATH)
    d, _ = load_table(bundle["cats"])
    tr = d[d["split"] == "train"]
    te = d[d["split"] == "test"].reset_index(drop=True)

    preds = {**baselines(tr, te), **predict(bundle, te)}
    print(f"test rows: {len(te):,} | stars: {te['star'].nunique()} | positive rate: {te['y'].mean():.3f}\n")
    print(score_table(te, preds).to_string(index=False))

    print("\nBrier improvement over 'active_last_week' (95% CI, stars resampled; positive = model better):")
    for name in ["logistic", "lightgbm"]:
        lo, med, hi = boot_diff(te, preds["active_last_week"], preds[name])
        print(f"  {name:9s}: {med:+.4f}  [{lo:+.4f}, {hi:+.4f}]")

    y = te["y"].to_numpy()
    t = te.assign(base=(preds["active_last_week"] - y) ** 2, lgbm=(preds["lightgbm"] - y) ** 2)
    print("\nBrier by type:")
    print(t.groupby("type", observed=True).agg(n=("y", "size"), base=("base", "mean"),
                                               lgbm=("lgbm", "mean")).round(4))

    imp = pd.Series(bundle["lgb"].booster_.feature_importance("gain"), index=LGB_FEATS).sort_values(ascending=False)
    print("\nLightGBM feature importance (share of gain):")
    print((imp / imp.sum()).round(3).head(10).to_string())

    p = preds["lightgbm"]
    c = (pd.DataFrame({"p": p, "y": y}).groupby(pd.qcut(p, 10, duplicates="drop"), observed=True)
           .agg(n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean")))
    print("\nCalibration (LightGBM, deciles of predicted probability):")
    print(c.round(3).to_string(index=False))

    te[["week", "star", "type", "y"]].assign(**preds).to_parquet(DATA / "predictions_test.parquet", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.plot(c["predicted"], c["observed"], "o-")
        ax.set_xlabel("predicted probability")
        ax.set_ylabel("observed frequency")
        ax.set_title("Calibration (test year)")
        fig.tight_layout()
        fig.savefig(DATA / "calibration.png", dpi=140)
        print(f"\nsaved {DATA / 'calibration.png'}")
    except Exception as e:
        print(f"(skipped plot: {e})")


if __name__ == "__main__":
    main()