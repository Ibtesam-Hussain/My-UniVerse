"""ml/build_training_table.py

Task: at the start of week w, will star s send >= 1 email during week w?
Every feature uses weeks < w only. Output is private; 
Also adds one extra row per star for the week AFTER the last complete week
(split == "forecast", y == -1 because it is unknown) so predict_next_week.py can score it.
Run from anywhere: python ml/build_training_table.py
"""
import argparse
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def load(db):
    con = sqlite3.connect(db)
    labels = defaultdict(list)
    for em, split, grp, typ in con.execute(
        "SELECT sender_email, COALESCE(split_name,''), grp, type FROM labels"
    ):
        labels[em.strip().lower()].append((split.strip(), grp.strip(), typ.strip().lower()))

    def match(email, name):
        rows = labels.get((email or "").strip().lower())
        if not rows:
            return None
        name = (name or "").strip()
        for sp, g, t in rows:
            if sp and sp == name:
                return g, t
        for sp, g, t in rows:
            if not sp:
                return g, t
        return None

    out = []
    for date, name, email in con.execute(
        "SELECT date, sender_name, sender_email FROM messages WHERE date IS NOT NULL"
    ):
        m = match(email, name)
        if m:
            out.append((date, m[0], m[1]))
    df = pd.DataFrame(out, columns=["date", "grp", "type"])
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "data" / "local" / "emails.db"))
    ap.add_argument("--out", default=str(ROOT / "ml" / "data" / "training_table.parquet"))
    ap.add_argument("--max-silence", type=int, default=16)
    ap.add_argument("--train-end", default="2025-08-01")
    ap.add_argument("--test-end", default="2026-08-01")
    a = ap.parse_args()

    if not Path(a.db).exists():
        raise SystemExit(f"emails.db not found at {a.db}. Pass --db with the real path.")

    df = load(a.db)
    df["week"] = df["date"].dt.normalize() - pd.to_timedelta(df["date"].dt.day_of_week, unit="D")

    # keep only complete weeks (Monday-based, same as export_universe.py)
    first_week = df["week"].min()
    horizon = df["date"].max().normalize() + pd.Timedelta(days=1)
    n_weeks = (horizon - first_week).days // 7
    last_week = first_week + (n_weeks - 1) * pd.Timedelta(days=7)
    weeks_obs = pd.date_range(first_week, last_week, freq="7D")   # weeks with complete data
    weeks = weeks_obs.append(pd.DatetimeIndex([last_week + pd.Timedelta(days=7)]))  # + forecast week
    df = df[df["week"] <= last_week]

    stars = sorted(df["grp"].unique())
    types = (df.groupby("grp")["type"].agg(lambda s: s.value_counts().idxmax())
               .reindex(stars).to_numpy())
    M = (df.groupby(["week", "grp"]).size().unstack(fill_value=0)
           .reindex(index=weeks, columns=stars, fill_value=0).to_numpy(float))
    W, S = M.shape
    w = np.arange(W)

    # cs[i] = emails in weeks < i, so features at week i never see week i or later
    cs = np.vstack([np.zeros((1, S)), np.cumsum(M, axis=0)])

    def roll(k):
        return cs[w] - cs[np.maximum(w - k, 0)]

    c1, c2, c4, c8 = roll(1), roll(2), roll(4), roll(8)
    total = cs[:W]

    ly = np.full((W, S), np.nan)  # emails in weeks w-53..w-51 (same week last year, +-1)
    for i in range(53, W):
        ly[i] = cs[i - 50] - cs[i - 53]

    act = M > 0
    acs = np.vstack([np.zeros((1, S)), np.cumsum(act, axis=0)])
    active_weeks = acs[:W]

    last = np.full((W, S), -1.0)
    run = np.full(S, -1.0)
    for i in range(W):
        last[i] = run
        run = np.where(act[i], i, run)
    since = np.where(last >= 0, w[:, None] - last, np.nan)

    first = np.where(act.any(axis=0), act.argmax(axis=0), -1)
    age = np.where(total > 0, w[:, None] - first[None, :], np.nan)

    others_1 = c1.sum(axis=1, keepdims=True) - c1              # emails from other stars last week
    n_act_1 = (c1 > 0).sum(axis=1, keepdims=True) - (c1 > 0)   # other stars active last week

    wk = pd.DatetimeIndex(weeks)
    sem_start = pd.to_datetime(
        [f"{y}-{'08' if m >= 8 else '01'}-01" for y, m in zip(wk.year, wk.month)]
    )
    sem_week = np.asarray((wk - sem_start).days // 7)
    is_fall = (wk.month >= 8).astype(int)

    mask = (total > 0) & (since <= a.max_silence)
    wi, si = np.nonzero(mask)
    is_fc = wi == W - 1                                         # the forecast week: outcome unknown
    tab = pd.DataFrame({
        "week": weeks[wi],
        "star": np.array(stars)[si],
        "type": types[si],
        "y": np.where(is_fc, -1, (M[wi, si] > 0).astype(int)),
        "n_emails": np.where(is_fc, np.nan, M[wi, si]),
        "c1": c1[wi, si], "c2": c2[wi, si], "c4": c4[wi, si], "c8": c8[wi, si],
        "ly": ly[wi, si],
        "weeks_since_last": since[wi, si],
        "age_weeks": age[wi, si],
        "total_to_date": total[wi, si],
        "active_weeks_to_date": active_weeks[wi, si],
        "others_last_week": others_1[wi, si],
        "other_stars_active_last_week": n_act_1[wi, si],
        "semester_week": sem_week[wi],
        "is_fall": is_fall[wi],
    })
    tr_end, te_end = pd.Timestamp(a.train_end), pd.Timestamp(a.test_end)
    split = np.where(tab["week"] < tr_end, "train",
                     np.where(tab["week"] < te_end, "test", "live"))
    tab["split"] = np.where(is_fc, "forecast", split)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tab.to_parquet(out, index=False)
    # full week-by-star counts for observed weeks only (no fake zero forecast week)
    pd.DataFrame(M[:-1], index=weeks_obs, columns=stars).rename_axis("week").to_parquet(
        out.parent / "weekly_panel.parquet")

    labeled = tab[tab["split"] != "forecast"]
    fc = tab[tab["split"] == "forecast"]
    print(f"weeks: {W} ({weeks[0].date()} to {weeks[-1].date()}) | stars: {S}")
    print(f"rows: {len(labeled):,} labeled + {len(fc)} forecast | wrote {out}")
    print(f"forecast week: {weeks[-1].date()} to {(weeks[-1] + pd.Timedelta(days=6)).date()}\n")
    print(labeled.groupby("split").agg(rows=("y", "size"), positive_rate=("y", "mean"),
                                       stars=("star", "nunique")).round(3))
    print("\npositive rate by type (train):")
    print(labeled[labeled.split == "train"].groupby("type")["y"].agg(["size", "mean"]).round(3))

    # quick baselines on the test year (lower Brier is better)
    tr, te = labeled[labeled.split == "train"], labeled[labeled.split == "test"]
    y = te["y"].to_numpy()
    rate = tr["y"].mean()
    p_prev = (te["c1"] > 0).map(tr.groupby(tr["c1"] > 0)["y"].mean()).fillna(rate).to_numpy()
    trl = tr[tr["ly"].notna()]
    p_ly = (te["ly"] > 0).map(trl.groupby(trl["ly"] > 0)["y"].mean()).fillna(rate).to_numpy()
    print("\ntest-year Brier score:")
    print(f"  constant train rate     : {np.mean((rate - y) ** 2):.4f}")
    print(f"  active last week        : {np.mean((p_prev - y) ** 2):.4f}")
    print(f"  same week last year     : {np.mean((p_ly - y) ** 2):.4f}")


if __name__ == "__main__":
    main()