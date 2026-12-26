"""ml/fill_actuals.py: set actual=1 for stars that own any sender address that emailed in the forecast week.
Edit ACTUAL, then run: python ml/fill_actuals.py   (then python ml/score_forecast.py)"""
import sqlite3

import pandas as pd

from common import DATA, ROOT

ACTUAL = """
coursera@m.learn.coursera.org
studentaffairs.khi@nu.edu.pk
academic.khi@nu.edu.pk
joshua@undermind.ai
team@datacamp.com
studentsuccess@techjapan.work
position-tracking@semrush.com
theoutput@datacamp.com
asim.khalil@nu.edu.pk
""".split()


def main():
    con = sqlite3.connect(ROOT / "data" / "local" / "emails.db")
    f = pd.read_csv(DATA / "forecast_next_week.csv")
    hit, unmapped, ambiguous = set(), [], []
    for e in sorted({a.strip().lower() for a in ACTUAL}):
        groups = {g for (g,) in con.execute(
            "SELECT grp FROM labels WHERE lower(sender_email)=?", (e,))}
        if not groups:
            unmapped.append(e)
        elif len(groups) > 1:
            ambiguous.append((e, sorted(groups)))
        else:
            hit |= groups
    f["actual"] = f["star"].isin(hit).astype(int)
    f.to_csv(DATA / "forecast_next_week.csv", index=False)

    print("stars marked active:", sorted(hit))
    outside = sorted(hit - set(f["star"]))
    if outside:
        print("active but not scored (outside the risk set, cannot be forecast):", outside)
    if unmapped:
        print("addresses with no label (not a star):", unmapped)
    if ambiguous:
        print("ambiguous (shared address; decide by hand):", ambiguous)
    print(f"\nactual=1 for {int(f['actual'].sum())} of {len(f)} scored stars")


if __name__ == "__main__":
    main()