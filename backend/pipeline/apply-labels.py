import csv, sqlite3

from paths import DATA_DIR

# Read the CSV, tolerating Excel's delimiter and header quirks
with open(DATA_DIR / "labels.csv", encoding="utf-8-sig", newline="") as f:
    sample = f.read(2048)
    f.seek(0)
    dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
    rows = [
        {k.strip().lower(): (v or "").strip() for k, v in r.items() if k}
        for r in csv.DictReader(f, dialect=dialect)
    ]

db = sqlite3.connect(DATA_DIR / "emails.db")
db.executescript("""
    DROP TABLE IF EXISTS labels;
    CREATE TABLE labels(sender_email TEXT, split_name TEXT, grp TEXT, type TEXT);
""")

stored = 0
for r in rows:
    group = " ".join(r.get("group", "").split())      # trim and collapse spaces
    kind = " ".join(r.get("type", "").split()).lower()  # "Course" and "course" match
    if bool(group) != bool(kind):
        print("Half-filled row, skipped:", r["sender_email"], repr(group), repr(kind))
    if group and kind:
        db.execute("INSERT INTO labels VALUES(?,?,?,?)",
                   (r["sender_email"].lower(), r.get("split_name", ""), group, kind))
        stored += 1
db.commit()
print(f"\nStored {stored} label rows")

print("\nTypes in use:")
for kind, n in db.execute("SELECT type, COUNT(DISTINCT grp) FROM labels GROUP BY type ORDER BY 2 DESC"):
    print(f"  {kind:15} {n} groups")

# Same group with more than one type would make duplicate stars
for grp, types in db.execute("""
    SELECT grp, GROUP_CONCAT(DISTINCT type) FROM labels
    GROUP BY grp HAVING COUNT(DISTINCT type) > 1
"""):
    print("Mixed types:", grp, "->", types)

JOIN = """
    FROM messages m JOIN labels l
      ON m.sender_email = l.sender_email
     AND (l.split_name = '' OR m.sender_name = l.split_name)
"""

print("\nStars:")
for grp, kind, n, weeks in db.execute(f"""
    SELECT l.grp, l.type, COUNT(*), COUNT(DISTINCT strftime('%Y-%W', m.date))
    {JOIN} GROUP BY l.grp, l.type ORDER BY COUNT(*) DESC
"""):
    print(f"{grp:35} {kind:12} {n:6} msgs {weeks:4} active weeks")

total = db.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
matched = db.execute(f"SELECT COUNT(*) {JOIN}").fetchone()[0]
unique = db.execute(f"SELECT COUNT(DISTINCT m.id) {JOIN}").fetchone()[0]
print(f"\nCovered: {unique} of {total} messages ({unique / total:.0%})")
if matched != unique:
    print(f"Warning: {matched - unique} messages match more than one label row.")
    print("Usually an address has one row with an empty split_name and others with names.")