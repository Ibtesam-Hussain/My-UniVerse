"""ml/ablate_triggers.py (v2): do bursty institutional senders help predict next-week email?
Triggers: office / accounts office / society stars, ranked by burstiness on the TRAIN split only.
Verdict needs the test-year CI and the last-train-year validation check to agree.
Run: python ml/ablate_triggers.py"""
import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import DATA, LGB_FEATS, load_table
from evaluate import boot_diff

SEEDS = [7, 11, 13, 17, 19]


def fit(tr, feats, seed, trees=None):
    params = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
                  n_estimators=trees or 2000, random_state=seed, verbose=-1)
    if trees is None:  # early-stop on the last year of this training set
        cut = tr["week"].max() - pd.Timedelta(days=7 * 52)
        a, b = tr[tr["week"] <= cut], tr[tr["week"] > cut]
        probe = lgb.LGBMClassifier(**params)
        probe.fit(a[feats], a["y"], eval_set=[(b[feats], b["y"])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
        params["n_estimators"] = max(probe.best_iteration_ or 50, 50)
    return lgb.LGBMClassifier(**params).fit(tr[feats], tr["y"])


def avg_pred(tr, ev, feats, trees=None):
    return np.mean([fit(tr, feats, s, trees).predict_proba(ev[feats])[:, 1] for s in SEEDS], axis=0)


def burstiness(x):
    """Goh-Barabasi B on gaps (weeks) between active weeks: -1 regular, 0 random, +1 bursty."""
    idx = np.flatnonzero(x > 0)
    if len(idx) < 8:
        return np.nan
    g = np.diff(idx)
    m, s = g.mean(), g.std()
    return (s - m) / (s + m)


def compare(ev, p0, p1, label):
    y = ev["y"].to_numpy()
    print(f"{label}: Brier base {np.mean((p0 - y) ** 2):.4f} | with triggers {np.mean((p1 - y) ** 2):.4f}")
    lo, med, hi = boot_diff(ev, p0, p1)
    print(f"  all rows     : {med:+.4f}  [{lo:+.4f}, {hi:+.4f}]  (positive = triggers help)")
    m = (ev["type"] == "course").to_numpy()
    clo, cmed, chi = boot_diff(ev[m].reset_index(drop=True), p0[m], p1[m])
    print(f"  courses only : {cmed:+.4f}  [{clo:+.4f}, {chi:+.4f}]")
    return lo, med


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--types", default="office,accounts office,society")
    a = ap.parse_args()

    d, _ = load_table()
    panel = pd.read_parquet(DATA / "weekly_panel.parquet")
    tr0 = d[d["split"] == "train"]
    ptr = panel.loc[panel.index <= tr0["week"].max()]          # train weeks only
    types = d.groupby("star")["type"].agg(lambda s: str(s.iloc[0]))
    want = {t.strip() for t in a.types.split(",")}
    cand = [s for s in ptr.columns if types.get(s) in want]
    score = pd.Series({s: burstiness(ptr[s].to_numpy()) for s in cand}).dropna().sort_values(ascending=False)
    trig = list(score.index[: a.k])
    if not trig:
        raise SystemExit("no candidate passed the filter (type + at least 8 active train weeks)")

    print(f"candidates passing filter: {len(score)} | using top {len(trig)}")
    for i, s in enumerate(trig):
        print(f"  t{i}: {s:35s} type={types[s]:16s} active train weeks={int((ptr[s] > 0).sum()):3d}  burstiness={score[s]:+.2f}")

    feat = {}
    for i, s in enumerate(trig):
        x = (panel[s] > 0).astype(int)
        feat[f"t{i}_l1"] = x.shift(1)
        feat[f"t{i}_l2"] = x.shift(2)
    F = pd.DataFrame(feat).fillna(0)
    d = d.join(F, on="week")
    tcols = list(F.columns)
    feats = LGB_FEATS + tcols

    tr = d[d["split"] == "train"]
    te = d[d["split"] == "test"].reset_index(drop=True)

    # validation check: train on earlier train years, score the last train year
    cut = tr["week"].max() - pd.Timedelta(days=7 * 52)
    ta, vb = tr[tr["week"] <= cut], tr[tr["week"] > cut].reset_index(drop=True)
    print("\n[1] validation check (last train year, model trained on the years before it)")
    _, vmed = compare(vb, avg_pred(ta, vb, LGB_FEATS, trees=300), avg_pred(ta, vb, feats, trees=300), "validation")

    print("\n[2] test year (train on all train years)")
    lo, med = compare(te, avg_pred(tr, te, LGB_FEATS), avg_pred(tr, te, feats), "test")

    m = fit(tr, feats, SEEDS[0])
    imp = pd.Series(m.booster_.feature_importance("gain"), index=feats)
    print(f"\nshare of gain on trigger features: {imp[tcols].sum() / imp.sum():.3f}")
    print(imp[tcols].sort_values(ascending=False).head(5).round(0).to_string())

    helps = lo > 0 and vmed > 0
    print("\nverdict:", "triggers help (test CI excludes zero and validation agrees)" if helps
          else "no reliable gain (rule: test CI lower bound > 0 AND validation median > 0)")


if __name__ == "__main__":
    main()