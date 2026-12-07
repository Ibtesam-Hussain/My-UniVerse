"""Export data/local/emails.db -> frontend/web/public/data/universe.json.
Private/local use only. Keep the output folder in .gitignore.
Run: python backend/pipeline/export-universe.py
"""
import argparse, json, math, random, re, sqlite3, statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from paths import DATA_DIR, UNIVERSE_JSON


def parse_dt(s):
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def norm_subject(s):
    s = re.sub(r"^\s*((re|fwd?|fw)\s*:\s*)+", "", s or "", flags=re.I).strip()
    return s[:120]


def week_start(dt):  # Monday-based week
    return (dt - timedelta(days=dt.weekday())).date().isoformat()


def cosine(a, b):
    if len(a) > len(b):
        a, b = b, a
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def layout(n, edges, iters=400, seed=7):
    """Small 3D force layout (Fruchterman-Reingold style), deterministic."""
    rnd = random.Random(seed)
    P = [[rnd.uniform(-1, 1) for _ in range(3)] for _ in range(n)]
    for it in range(iters):
        D = [[0.0, 0.0, 0.0] for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                d_ = [P[i][k] - P[j][k] for k in range(3)]
                d = math.sqrt(sum(x * x for x in d_)) + 1e-6
                f = 1.0 / d
                for k in range(3):
                    D[i][k] += d_[k] / d * f
                    D[j][k] -= d_[k] / d * f
        for a, b, w in edges:
            d_ = [P[a][k] - P[b][k] for k in range(3)]
            d = math.sqrt(sum(x * x for x in d_)) + 1e-6
            f = d * d * w
            for k in range(3):
                D[a][k] -= d_[k] / d * f
                D[b][k] += d_[k] / d * f
        temp = 1.0 * (1 - it / iters) + 0.02
        for i in range(n):
            for k in range(3):
                D[i][k] -= P[i][k] * 0.1  # gravity
            mag = math.sqrt(sum(x * x for x in D[i]))
            if mag > 0:
                step = min(mag, temp)
                for k in range(3):
                    P[i][k] += D[i][k] / mag * step
    cx = [sum(p[k] for p in P) / n for k in range(3)]
    for p in P:
        for k in range(3):
            p[k] -= cx[k]
    r = max(math.sqrt(sum(x * x for x in p)) for p in P) or 1
    return [[round(x / r * 100, 2) for x in p] for p in P]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(DATA_DIR / "emails.db"))
    ap.add_argument("--out", default=str(UNIVERSE_JSON))
    ap.add_argument("--min-thread-links", type=int, default=2)
    ap.add_argument("--top-sim", type=int, default=3)
    ap.add_argument("--min-sim", type=float, default=0.25)
    a = ap.parse_args()

    con = sqlite3.connect(a.db)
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

    recs, unmatched, undated = [], 0, 0
    for thread, date, name, email, subject in con.execute(
        "SELECT thread, date, sender_name, sender_email, subject FROM messages"
    ):
        m = match(email, name)
        if not m:
            unmatched += 1
            continue
        dt = parse_dt(date)
        if not dt:
            undated += 1
        recs.append((m[0], m[1], thread, dt, (email or "").lower(), (name or "").strip(), subject))

    dts = [r[3] for r in recs if r[3]]
    first, last = min(dts), max(dts)
    start_year = first.year if first.month >= 8 else first.year - 1

    def sem_idx(dt):
        base = (dt.year - start_year) * 2
        return base if dt.month >= 8 else base - 1

    n_sem = sem_idx(last) + 1
    semesters = []
    for i in range(n_sem):
        fall = i % 2 == 0
        y = start_year + (i + 1) // 2
        semesters.append({
            "id": ("F" if fall else "S") + str(y)[2:],
            "label": f"{'Fall' if fall else 'Spring'} {y}",
            "start": f"{y}-08-01" if fall else f"{y}-01-01",
            "end": f"{y}-12-31" if fall else f"{y}-07-31",
            "partial": last.date().isoformat() < (f"{y}-12-31" if fall else f"{y}-07-31")
            and i == n_sem - 1,
        })

    agg = defaultdict(lambda: {
        "types": Counter(), "per": [0] * n_sem, "weeks": Counter(), "names": Counter(),
        "subjects": Counter(), "emails": set(), "first": None, "last": None, "total": 0,
    })
    threads = defaultdict(list)
    for grp, typ, thread, dt, email, name, subject in recs:
        s = agg[grp]
        s["types"][typ] += 1
        s["total"] += 1
        s["emails"].add(email)
        if name:
            s["names"][name] += 1
        ns = norm_subject(subject)
        if ns:
            s["subjects"][ns] += 1
        if dt:
            s["per"][sem_idx(dt)] += 1
            s["weeks"][week_start(dt)] += 1
            s["first"] = min(s["first"], dt) if s["first"] else dt
            s["last"] = max(s["last"], dt) if s["last"] else dt
            if thread:
                threads[thread].append((dt, email, grp))

    # mixed-type groups: majority type wins, so there is one star per group
    for g, s in agg.items():
        if len(s["types"]) > 1:
            print(f"mixed types for '{g}': {dict(s['types'])} -> using majority")

    # thread-based links and reply gaps
    pair_threads, gaps = Counter(), defaultdict(list)
    for msgs in threads.values():
        msgs.sort()
        groups = {g for _, _, g in msgs}
        if 2 <= len(groups) <= 8:
            gl = sorted(groups)
            for i in range(len(gl)):
                for j in range(i + 1, len(gl)):
                    pair_threads[(gl[i], gl[j])] += 1
        for (d1, e1, g1), (d2, e2, _) in zip(msgs, msgs[1:]):
            if e1 != e2:
                gaps[g1].append((d2 - d1).total_seconds() / 3600)

    # ids, sorted by size
    order = sorted(agg, key=lambda g: -agg[g]["total"])
    used, ids = set(), {}
    for g in order:
        base = re.sub(r"[^a-z0-9]+", "-", g.lower()).strip("-") or "star"
        sid, i = base, 2
        while sid in used:
            sid, i = f"{base}-{i}", i + 1
        used.add(sid)
        ids[g] = sid

    # co-activity similarity -> links
    sim = {}
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            sim[(order[i], order[j])] = cosine(agg[order[i]]["weeks"], agg[order[j]]["weeks"])

    def key(x, y):
        return (x, y) if (x, y) in sim else (y, x)

    keep = {p for p, c in pair_threads.items() if c >= a.min_thread_links}
    for g in order:
        cand = sorted(
            ((sim[key(g, h)], h) for h in order if h != g), reverse=True
        )[: a.top_sim]
        for sv, h in cand:
            if sv >= a.min_sim:
                keep.add(tuple(sorted((g, h))))

    links = []
    for x, y in sorted(keep):
        t = pair_threads.get((x, y), 0)
        sv = sim[key(x, y)]
        links.append({
            "source": ids[x], "target": ids[y], "threads": t,
            "similarity": round(sv, 3), "strength": round(min(1, t / 5) + sv, 3),
        })

    idx = {ids[g]: i for i, g in enumerate(order)}
    pos = layout(len(order), [(idx[l["source"]], idx[l["target"]], l["strength"]) for l in links])

    stars, all_weeks = [], set()
    for i, g in enumerate(order):
        s = agg[g]
        all_weeks |= set(s["weeks"])
        per = s["per"]
        stars.append({
            "id": ids[g], "name": g, "type": s["types"].most_common(1)[0][0],
            "total": s["total"], "per_semester": per,
            "busiest_semester": per.index(max(per)),
            "weekly": dict(sorted(s["weeks"].items())),
            "active_weeks": len(s["weeks"]), "sender_count": len(s["emails"]),
            "names_used": [n for n, _ in s["names"].most_common(10)],
            "top_subjects": [{"subject": k, "count": v} for k, v in s["subjects"].most_common(5)],
            "first_seen": s["first"].date().isoformat() if s["first"] else None,
            "last_seen": s["last"].date().isoformat() if s["last"] else None,
            "reply_gap_hours_median": round(statistics.median(gaps[g]), 1) if gaps[g] else None,
            "pos": pos[i],
        })

    out = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "semesters": semesters,
        "types": dict(Counter(s["type"] for s in stars)),
        "week_range": [min(all_weeks), max(all_weeks)],
        "stars": stars,
        "links": links,
    }
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")

    print(f"\nstars: {len(stars)} | links: {len(links)} | semesters: {n_sem}")
    print(f"messages used: {len(recs)} | unmatched: {unmatched} | undated: {undated}")
    print(f"wrote {p} ({p.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()