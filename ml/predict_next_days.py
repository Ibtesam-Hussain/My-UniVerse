"""ml/predict_next_days.py
7-day-ahead forecast from the day-level model, by Monte Carlo over simulated futures.
  python ml/predict_next_days.py --backtest   # score the 7-day procedure on test-year origins, by horizon
  python ml/predict_next_days.py              # forecast the 7 days after the last observed day
"""
import argparse

import joblib
import numpy as np
import pandas as pd

from build_training_table import ROOT, load
from common_day import DATA, LGB_FEATS, MODEL_PATH, boot_diff, load_day_table

WIN, H = 28, 7
MIN_EMAILS, MAX_SILENCE = 3, 28   # same risk-set rule as build_day_table.py


def load_daily(db):
    df = load(db)
    df["local"] = df["date"] + pd.Timedelta(hours=5)   # UTC -> Asia/Karachi, same as build_day_table.py
    df["day"] = df["local"].dt.normalize()
    last_day = df["local"].max().normalize() - pd.Timedelta(days=1)
    df = df[df["day"] <= last_day]
    days = pd.date_range(df["day"].min(), last_day, freq="D")
    stars = sorted(df["grp"].unique())
    types = (df.groupby("grp")["type"].agg(lambda s: s.value_counts().idxmax())
               .reindex(stars).to_numpy())
    C = (df.groupby(["day", "grp"]).size().unstack(fill_value=0)
           .reindex(index=days, columns=stars, fill_value=0).to_numpy(float))
    return days, np.array(stars), types, C


def simulate(origin, days, C, types, stars, bundle, sims, rng, capture=None, first_out=None):
    """origin = index of the last known day. Returns (keep, P, p_any):
    keep = risk-set star indices, P[h-1, j] = P(star keep[j] emails on day origin+h),
    p_any[j] = P(at least one email in the next H days)."""
    D0 = origin + 1
    obs = C[:D0]
    total = obs.sum(0)
    act_obs = obs > 0
    last_idx = np.where(act_obs.any(0), D0 - 1 - np.argmax(act_obs[::-1], axis=0), -1)
    keep = np.flatnonzero((total >= MIN_EMAILS) & (last_idx >= 0) & (D0 - last_idx <= MAX_SILENCE))
    S = len(keep)
    if S == 0:
        return keep, np.zeros((H, 0)), np.zeros(0)

    total_k = total[keep]
    nact_k = act_obs.sum(0)[keep]
    mean_cnt = total_k / np.maximum(nact_k, 1)            # emails on a typical active day
    last_k = last_idx[keep] - (D0 - WIN)                  # last observed active day, window coordinates
    dows = np.asarray(days[:D0].day_of_week)
    dow_cnt = np.stack([obs[dows == k][:, keep].sum(0) for k in range(7)], axis=1)   # (S, 7)
    tcat = pd.Categorical(np.tile(types[keep], sims), categories=bundle["cats"])
    names = np.tile(stars[keep], sims)

    cnt = np.zeros((sims, WIN + H, S))
    cnt[:, :WIN] = obs[D0 - WIN:D0][:, keep][None]
    actw = cnt > 0

    P = np.zeros((H, S))
    any_act = np.zeros((sims, S), bool)
    first_day = np.zeros((sims, S), int)      # 0 = no email yet in this simulated future
    for k in range(1, H + 1):
        p = WIN - 1 + k                                   # position of the target day in the window
        date = days[0] + pd.Timedelta(days=D0 + k - 1)
        seg = actw[:, :p]
        lastpos = np.where(seg.any(1), p - 1 - np.argmax(seg[:, ::-1], axis=1), -10 ** 6)
        since = p - np.maximum(lastpos, last_k[None, :])
        tot = total_k + cnt[:, WIN:p].sum(1)
        dow = date.day_of_week
        h1, h2, h3, h4 = (actw[:, p - 7 * w].astype(int) for w in (1, 2, 3, 4))
        sem_start = pd.Timestamp(date.year, 8 if date.month >= 8 else 1, 1)
        f = {
            "dow": np.full((sims, S), dow), "is_weekend": np.full((sims, S), int(dow >= 5)),
            "days_since_last": since, "last_same_dow": (since % 7 == 0).astype(int),
            "yday": (since == 1).astype(int),
            "h1": h1, "h2": h2, "h3": h3, "h4": h4, "hsum": h1 + h2 + h3 + h4,
            "dow_share": dow_cnt[:, dow][None, :] / np.maximum(tot, 1),
            "c7": cnt[:, p - 7:p].sum(1), "c14": cnt[:, p - 14:p].sum(1), "c28": cnt[:, p - 28:p].sum(1),
            "active_days_28": actw[:, p - 28:p].sum(1),
            "total_to_date": tot, "active_days_to_date": nact_k + actw[:, WIN:p].sum(1),
            "semester_week": np.full((sims, S), (date - sem_start).days // 7),
            "is_fall": np.full((sims, S), int(date.month >= 8)),
        }
        X = pd.DataFrame({c: np.asarray(v, float).ravel() for c, v in f.items()})
        X["type"] = tcat
        if capture is not None and k == 1:
            capture.append(X.assign(star=names))
        ph = np.mean([m.predict_proba(X[LGB_FEATS])[:, 1] for m in bundle["lgbs"]], axis=0).reshape(sims, S)
        P[k - 1] = ph.mean(0)                             # marginal probability for this day
        a = rng.random((sims, S)) < ph                    # sample today's activity, feed it to tomorrow
        actw[:, p] = a
        cnt[:, p] = a * mean_cnt[None, :]
        any_act |= a
        first_day = np.where((first_day == 0) & a, k, first_day)

        if first_out is not None:
            first_out.append(first_day)
            
    return keep, P, any_act.mean(0)


def parity_check(days, C, types, stars, bundle, tbl):
    """Rebuild features for the last observed day and compare with day_table.parquet (train/serve skew guard)."""
    cap = []
    simulate(len(days) - 2, days, C, types, stars, bundle, 1, np.random.default_rng(0), capture=cap)
    mine = cap[0].set_index("star")
    ref = tbl[tbl["day"] == days[-1]].set_index("star")
    cols = [c for c in LGB_FEATS if c != "type"]
    common = mine.index.intersection(ref.index)
    diff = (mine.loc[common, cols].astype(float) - ref.loc[common, cols].astype(float)).abs().max().max()
    same_set = set(mine.index) == set(ref.index)
    print(f"parity check on {days[-1].date()}: {len(common)} stars compared | same risk set: {same_set} "
          f"| max feature difference: {diff:.2e}")
    if not same_set or not diff < 1e-6:
        worst = (mine.loc[common, cols].astype(float) - ref.loc[common, cols].astype(float)).abs().max().sort_values().tail(3)
        raise SystemExit(f"feature rebuild does not match day_table.parquet; worst columns:\n{worst}")


def run_forecast(a, days, C, types, stars, bundle):
    origin = len(days) - 1 if a.origin is None else days.get_loc(pd.Timestamp(a.origin))
    keep, P, p_any = simulate(origin, days, C, types, stars, bundle, a.sims or 300, np.random.default_rng(7))
    dates = [days[0] + pd.Timedelta(days=origin + 1 + h) for h in range(H)]
    labels = [d.strftime("%a %m-%d") for d in dates]
    out = pd.DataFrame(P.T, columns=labels)
    out.insert(0, "star", stars[keep])
    out.insert(1, "type", types[keep])
    out["p_any_7d"] = p_any
    out = out.sort_values("p_any_7d", ascending=False)
    out.round(4).to_csv(DATA / "forecast_next_days.csv", index=False)

    print(f"forecast origin (last known day): {days[origin].date()} | days: {dates[0].date()} to {dates[-1].date()}")
    print(f"stars scored: {len(out)} | simulations: {a.sims or 300}\n")
    print("expected number of active stars per day:")
    print("  " + "  ".join(f"{l}: {v:.1f}" for l, v in zip(labels, P.sum(1))) + "\n")
    print(out.head(15).round(2).to_string(index=False))
    print(f"\nfull list saved to {DATA / 'forecast_next_days.csv'}")


def run_backtest(a, days, C, types, stars, bundle, tbl):
    tr = tbl[tbl["split"] == "train"]
    rate, hmap = tr["y"].mean(), tr.groupby("hsum")["y"].mean()     # baseline learned on train only
    first = days.get_loc(pd.Timestamp("2025-08-01")) - 1            # first target day = first test day
    last_ok = days.get_loc(pd.Timestamp("2026-07-31")) - H          # last target day = last test day
    sims, rng, act_all, rows = a.sims or 100, np.random.default_rng(7), C > 0, []
    origins = list(range(first, last_ok + 1, a.stride))
    print(f"backtest origins: {len(origins)} (every {a.stride} days, test year) | simulations each: {sims}")
    for origin in origins:
        keep, P, _ = simulate(origin, days, C, types, stars, bundle, sims, rng)
        for h in range(1, H + 1):
            i = origin + h
            hs = sum(act_all[i - 7 * w, keep].astype(float) for w in (1, 2, 3, 4))   # all known at the origin
            rows.append(pd.DataFrame({
                "origin": days[origin], "h": h, "star": stars[keep], "type": types[keep],
                "y": act_all[i, keep].astype(int), "p_model": P[h - 1],
                "p_base": pd.Series(hs).map(hmap).fillna(rate).to_numpy(), "dow": days[i].day_of_week}))
    r = pd.concat(rows, ignore_index=True)
    r.to_parquet(DATA / "backtest_days.parquet", index=False)

    out = []
    for h in range(1, H + 1):
        s = r[r["h"] == h].reset_index(drop=True)
        lo, _, hi = boot_diff(s, s["p_base"].to_numpy(), s["p_model"].to_numpy(), n=500)
        b, m = ((s.p_base - s.y) ** 2).mean(), ((s.p_model - s.y) ** 2).mean()
        out.append({"horizon": h, "n": len(s), "baseline": b, "model": m, "gain": b - m, "ci_lo": lo, "ci_hi": hi})
    print("\nBrier by horizon (baseline = same weekday in the last 4 weeks; gain > 0 means the model is better):")
    print(pd.DataFrame(out).round(4).to_string(index=False))
    lo, med, hi = boot_diff(r, r["p_base"].to_numpy(), r["p_model"].to_numpy(), n=500)
    print(f"\nall horizons pooled: {med:+.4f}  [{lo:+.4f}, {hi:+.4f}]  (stars resampled)")
    print("note: forecasts from nearby origins overlap, so the same (star, day) appears at several horizons.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "data" / "local" / "emails.db"))
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--origin", default=None, help="last known day, YYYY-MM-DD (default: last observed day)")
    ap.add_argument("--sims", type=int, default=None)
    ap.add_argument("--stride", type=int, default=4)
    a = ap.parse_args()

    bundle = joblib.load(MODEL_PATH)
    tbl, _ = load_day_table(bundle["cats"])
    days, stars, types, C = load_daily(a.db)
    parity_check(days, C, types, stars, bundle, tbl)
    (run_backtest if a.backtest else run_forecast)(a, days, C, types, stars, bundle, *([tbl] if a.backtest else []))


if __name__ == "__main__":
    main()