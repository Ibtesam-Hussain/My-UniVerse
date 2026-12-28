"""ml/next_contact_window.py
When will each star next email? Distribution over: first email lands on day 1..7, or none within 7 days.
  python ml/next_contact_window.py                       # forecast from the last observed day
  python ml/next_contact_window.py --origin 2026-10-05   # earlier origin; also shows what actually happened
  python ml/next_contact_window.py --backtest            # score the window over test-year origins vs a baseline
"""
import argparse

import joblib
import numpy as np
import pandas as pd

from build_training_table import ROOT
from common_day import DATA, MODEL_PATH, load_day_table
from predict_next_days import H, MAX_SILENCE, MIN_EMAILS, load_daily, parity_check, simulate


def risk_set(origin, C):
    """Same rule as build_day_table.py / simulate(): >= MIN_EMAILS so far, last email <= MAX_SILENCE days ago."""
    D0 = origin + 1
    obs = C[:D0]
    act = obs > 0
    last_idx = np.where(act.any(0), D0 - 1 - np.argmax(act[::-1], axis=0), -1)
    return np.flatnonzero((obs.sum(0) >= MIN_EMAILS) & (last_idx >= 0) & (D0 - last_idx <= MAX_SILENCE))


def actual_first(origin, keep, C):
    """Day (1..H) of each star's first email after the origin, 0 if none within H days."""
    fut = C[origin + 1: origin + 1 + H][:, keep] > 0
    return np.where(fut.any(0), fut.argmax(0) + 1, 0)


def cls(first):
    return np.where(first > 0, first - 1, H)       # classes 0..H-1 = day 1..H, class H = none


def window(origin, days, C, types, stars, bundle, sims, rng):
    fo = []
    keep, _, _ = simulate(origin, days, C, types, stars, bundle, sims, rng, first_out=fo)
    if len(keep) == 0:
        return keep, np.zeros((0, H + 1))
    fd = fo[0]
    dist = np.stack([(fd == k).mean(0) for k in range(1, H + 1)] + [(fd == 0).mean(0)], axis=1)
    return keep, dist


def by_day(dist, level):
    cum = dist[:, :H].cumsum(1)
    hit = cum >= level
    return np.where(hit.any(1), hit.argmax(1) + 1, 0)      # 0 = not reached within H days


def run_forecast(a, days, C, types, stars, bundle):
    origin = len(days) - 1 if a.origin is None else days.get_loc(pd.Timestamp(a.origin))
    keep, dist = window(origin, days, C, types, stars, bundle, a.sims or 1000, np.random.default_rng(7))
    dates = [days[0] + pd.Timedelta(days=origin + 1 + h) for h in range(H)]
    labels = [d.strftime("%a %m-%d") for d in dates] + ["none in 7d"]

    out = pd.DataFrame(dist, columns=labels)
    out.insert(0, "star", stars[keep])
    out.insert(1, "type", types[keep])
    day_name = lambda k: labels[k - 1] if k > 0 else "after 7d"
    out["likely_by_50%"] = [day_name(k) for k in by_day(dist, 0.5)]
    out["likely_by_80%"] = [day_name(k) for k in by_day(dist, 0.8)]
    out["most_likely"] = [labels[i] for i in dist.argmax(1)]
    if origin + H <= len(days) - 1:
        out["actual"] = [labels[i] for i in cls(actual_first(origin, keep, C))]
    out = out.sort_values("none in 7d")
    out.round(3).to_csv(DATA / "next_contact_window.csv", index=False)

    print(f"origin (last known day): {days[origin].date()} | window: {dates[0].date()} to {dates[-1].date()}")
    print(f"stars scored: {len(out)} | simulations: {a.sims or 1000}\n")
    show = ["star", "most_likely", "likely_by_50%", "likely_by_80%", "none in 7d"] + (["actual"] if "actual" in out else [])
    print(out[show].round(2).head(20).to_string(index=False))
    print(f"\nfull distributions saved to {DATA / 'next_contact_window.csv'}")


def boot(star, e_b, e_m, n=500, seed=7):
    rng = np.random.default_rng(seed)
    st = np.unique(star)
    idx = {k: np.flatnonzero(star == k) for k in st}
    d = []
    for _ in range(n):
        ii = np.concatenate([idx[k] for k in rng.choice(st, len(st))])
        d.append(e_b[ii].mean() - e_m[ii].mean())
    return np.percentile(d, [2.5, 50, 97.5])


def run_backtest(a, days, C, types, stars, bundle):
    # baseline: pooled distribution of the first-email day over train-period origins (no per-star information)
    tr_last = days.get_loc(pd.Timestamp("2025-08-01")) - 1
    cnt = np.ones(H + 1)
    for o in range(60, tr_last - H + 1, a.stride):
        k = risk_set(o, C)
        if len(k):
            np.add.at(cnt, cls(actual_first(o, k, C)), 1)
    base = cnt / cnt.sum()

    first = tr_last
    last_ok = days.get_loc(pd.Timestamp("2026-07-31")) - H
    sims, rng, rows = a.sims or 200, np.random.default_rng(7), []
    origins = list(range(first, last_ok + 1, a.stride))
    print(f"backtest origins: {len(origins)} (every {a.stride} days, test year) | simulations each: {sims}")
    for o in origins:
        keep, dist = window(o, days, C, types, stars, bundle, sims, rng)
        if len(keep) == 0:
            continue
        y = cls(actual_first(o, keep, C))
        onehot = np.eye(H + 1)[y]
        end = by_day(dist, 0.8)
        fa = actual_first(o, keep, C)
        rows.append(pd.DataFrame({
            "star": stars[keep], "e_model": ((dist - onehot) ** 2).sum(1),
            "e_base": ((base[None, :] - onehot) ** 2).sum(1),
            "w_end": end, "hit": (fa > 0) & (fa <= end)}))
    r = pd.concat(rows, ignore_index=True)
    lo, med, hi = boot(r["star"].to_numpy(), r["e_base"].to_numpy(), r["e_model"].to_numpy())
    print(f"\nrows: {len(r):,} | stars: {r['star'].nunique()}")
    print(f"multiclass Brier (lower is better): baseline {r['e_base'].mean():.4f} | model {r['e_model'].mean():.4f}")
    print(f"gain: {med:+.4f}  [{lo:+.4f}, {hi:+.4f}]  (stars resampled)")
    w = r[r["w_end"] > 0]
    print(f"\n80% window coverage: the window exists in {len(w) / len(r):.0%} of rows;"
          f" in those, the first email fell inside it {w['hit'].mean():.1%} of the time (target about 80%)")
    print("baseline distribution (day1..day7, none):", np.round(base, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "data" / "local" / "emails.db"))
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--origin", default=None, help="last known day, YYYY-MM-DD")
    ap.add_argument("--sims", type=int, default=None)
    ap.add_argument("--stride", type=int, default=4)
    a = ap.parse_args()

    bundle = joblib.load(MODEL_PATH)
    tbl, _ = load_day_table(bundle["cats"])
    days, stars, types, C = load_daily(a.db)
    parity_check(days, C, types, stars, bundle, tbl)
    (run_backtest if a.backtest else run_forecast)(a, days, C, types, stars, bundle)


if __name__ == "__main__":
    main()