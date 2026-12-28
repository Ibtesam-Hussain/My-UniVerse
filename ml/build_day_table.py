"""ml/build_day_table.py
Task: on day d (Asia/Karachi), will star s send >= 1 email? Every feature uses days < d only.
Risk set: the star has >= --min-emails emails so far and its last email was <= --max-silence days ago.
Run: python ml/build_day_table.py   [--weekdays-only]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from build_training_table import ROOT, load

DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "data" / "local" / "emails.db"))
    ap.add_argument("--out", default=str(ROOT / "ml" / "data" / "day_table.parquet"))
    ap.add_argument("--max-silence", type=int, default=28)
    ap.add_argument("--min-emails", type=int, default=3)
    ap.add_argument("--weekdays-only", action="store_true")
    ap.add_argument("--train-end", default="2025-08-01")
    ap.add_argument("--test-end", default="2026-08-01")
    a = ap.parse_args()

    df = load(a.db)
    df["local"] = df["date"] + pd.Timedelta(hours=5)   # UTC -> Asia/Karachi (UTC+5 all year in this range)
    df["day"] = df["local"].dt.normalize()
    last_day = df["local"].max().normalize() - pd.Timedelta(days=1)   # drop the incomplete last day
    df = df[df["day"] <= last_day]

    print("share of emails by weekday (Karachi time):")
    share = df["local"].dt.day_of_week.value_counts(normalize=True).sort_index()
    print("  " + "  ".join(f"{DOW[i]} {share.get(i, 0):.1%}" for i in range(7)) + "\n")

    days = pd.date_range(df["day"].min(), last_day, freq="D")
    stars = sorted(df["grp"].unique())
    types = (df.groupby("grp")["type"].agg(lambda s: s.value_counts().idxmax())
               .reindex(stars).to_numpy())
    C = (df.groupby(["day", "grp"]).size().unstack(fill_value=0)
           .reindex(index=days, columns=stars, fill_value=0).to_numpy(float))
    D, S = C.shape
    di_ = np.arange(D)
    dow = np.asarray(days.day_of_week)

    cs = np.vstack([np.zeros((1, S)), np.cumsum(C, axis=0)])   # cs[i] = emails on days < i

    def roll(k):
        return cs[di_] - cs[np.maximum(di_ - k, 0)]

    c7, c14, c28 = roll(7), roll(14), roll(28)
    total = cs[:D]

    act = C > 0
    ads = np.vstack([np.zeros((1, S)), np.cumsum(act, axis=0)])
    ad28 = ads[di_] - ads[np.maximum(di_ - 28, 0)]              # active days in the last 28
    active_days = ads[:D]

    last = np.full((D, S), -1.0)
    run = np.full(S, -1.0)
    for i in range(D):
        last[i] = run
        run = np.where(act[i], i, run)
    since = np.where(last >= 0, di_[:, None] - last, np.nan)
    last_dow = np.where(last >= 0, dow[np.maximum(last, 0).astype(int)], np.nan)

    def hit(k):   # did the star email on this same weekday k weeks ago?
        out = np.zeros((D, S))
        if D > 7 * k:
            out[7 * k:] = act[:-7 * k]
        return out

    h1, h2, h3, h4 = hit(1), hit(2), hit(3), hit(4)
    hsum = h1 + h2 + h3 + h4

    cd = np.zeros((D + 1, S, 7))                                # emails per weekday, days < i
    for k in range(7):
        cd[1:, :, k] = np.cumsum(C * (dow == k)[:, None], axis=0)
    dow_cnt = cd[:D][np.arange(D), :, dow]
    dow_share = dow_cnt / np.maximum(total, 1)

    dd = pd.DatetimeIndex(days)
    sem_start = pd.to_datetime([f"{y}-{'08' if m >= 8 else '01'}-01" for y, m in zip(dd.year, dd.month)])
    sem_week = np.asarray((dd - sem_start).days // 7)
    is_fall = (dd.month >= 8).astype(int)

    mask = (total >= a.min_emails) & (since <= a.max_silence)
    if a.weekdays_only:
        mask &= (dow < 5)[:, None]
    di, si = np.nonzero(mask)

    tab = pd.DataFrame({
        "day": days[di],
        "star": np.array(stars)[si],
        "type": types[si],
        "y": act[di, si].astype(int),
        "dow": dow[di],
        "days_since_last": since[di, si],
        "last_dow": last_dow[di, si],
        "yday": (since[di, si] == 1).astype(int),
        "h1": h1[di, si], "h2": h2[di, si], "h3": h3[di, si], "h4": h4[di, si],
        "hsum": hsum[di, si],
        "dow_share": dow_share[di, si],
        "c7": c7[di, si], "c14": c14[di, si], "c28": c28[di, si],
        "active_days_28": ad28[di, si],
        "total_to_date": total[di, si],
        "active_days_to_date": active_days[di, si],
        "semester_week": sem_week[di],
        "is_fall": is_fall[di],
    })
    tr_end, te_end = pd.Timestamp(a.train_end), pd.Timestamp(a.test_end)
    tab["split"] = np.where(tab["day"] < tr_end, "train", np.where(tab["day"] < te_end, "test", "live"))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tab.to_parquet(out, index=False)

    print(f"days: {D} ({days[0].date()} to {days[-1].date()}) | stars: {S}")
    print(f"rows: {len(tab):,} | wrote {out}\n")
    print(tab.groupby("split").agg(rows=("y", "size"), positive_rate=("y", "mean"),
                                   stars=("star", "nunique")).round(3))
    tr, te = tab[tab.split == "train"], tab[tab.split == "test"]
    print("\npositive rate by weekday (train):")
    print(tr.groupby("dow")["y"].mean().rename(lambda i: DOW[i]).round(3).to_string())

    # baselines learned on train, scored on the test year (lower Brier is better)
    y = te["y"].to_numpy()
    rate = tr["y"].mean()

    def lookup(col):
        return te[col].map(tr.groupby(col)["y"].mean()).fillna(rate).to_numpy()

    print("\ntest-year Brier:")
    print(f"  constant train rate               : {np.mean((rate - y) ** 2):.4f}")
    print(f"  emailed yesterday                 : {np.mean((lookup('yday') - y) ** 2):.4f}")
    print(f"  same weekday last week            : {np.mean((lookup('h1') - y) ** 2):.4f}")
    print(f"  same weekday in last 4 weeks (0-4): {np.mean((lookup('hsum') - y) ** 2):.4f}")


if __name__ == "__main__":
    main()