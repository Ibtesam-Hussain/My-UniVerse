import csv
from paths import DATA_DIR

MY_EMAIL = "you@gmail.com"          # your own address

# (keyword, group, type), checked in order, keyword is case-insensitive
RULES = [
    (MY_EMAIL,        "Notes to Self",    "personal"),
    ("exam",          "Exam Office",      "office"),
    ("accounts",      "Accounts Office",  "office"),
    ("fee",           "Accounts Office",  "office"),
    ("library",       "Library",          "office"),
    ("career",        "Career Services",  "office"),
    ("acm",           "ACM Society",      "society"),
    ("society",       "Society (check)",  "society"),
    ("github",        "",                 "skip"),
    ("linkedin",      "",                 "skip"),
    ("noreply",       "",                 "skip"),
]

import csv

with open(DATA_DIR / "labels.csv", encoding="utf-8-sig", newline="") as f:
    sample = f.read(2048)
    f.seek(0)
    dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
    rows = [
        {k.strip().lower(): (v or "").strip() for k, v in r.items() if k}
        for r in csv.DictReader(f, dialect=dialect)
    ]

print("Columns found:", list(rows[0].keys()))

filled = 0
for r in rows:
    if r["group"] or r["type"]:
        continue                      # never overwrite your own work
    text = (r["sender_email"] + " " + r["example_name"]).lower()
    for key, group, kind in RULES:
        if key.lower() in text:
            r["group"], r["type"] = group, kind
            filled += 1
            break

with open(DATA_DIR / "labels_prefilled.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

print(f"Pre-filled {filled} of {len(rows)} rows. {len(rows) - filled} left for you.")