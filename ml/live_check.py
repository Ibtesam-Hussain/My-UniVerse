"""ml/live_check.py: score on split=='live', data the models never saw in training or tuning.
Run once at the end; with this few rows treat it as a sanity check, not a headline number.
Run: python ml/live_check.py"""
import joblib

from common import MODEL_PATH, baselines, load_table, predict, score_table


def main():
    bundle = joblib.load(MODEL_PATH)
    d, _ = load_table(bundle["cats"])
    tr = d[d["split"] == "train"]
    lv = d[d["split"] == "live"].reset_index(drop=True)

    preds = {**baselines(tr, lv), **predict(bundle, lv)}
    print(f"live rows: {len(lv):,} | stars: {lv['star'].nunique()} | positive rate: {lv['y'].mean():.3f}"
          f" | weeks: {lv['week'].min().date()} to {lv['week'].max().date()}\n")
    print(score_table(lv, preds).to_string(index=False))


if __name__ == "__main__":
    main()