import csv, os, sqlite3

from paths import DATA_DIR

if os.path.exists(DATA_DIR / "labels.csv"):
    raise SystemExit("labels.csv already exists, not overwriting your work")

db = sqlite3.connect(DATA_DIR / "emails.db")
rows = db.execute("""
    WITH multi AS (
        SELECT sender_email FROM messages
        GROUP BY sender_email HAVING COUNT(DISTINCT sender_name) > 5
    )
    SELECT sender_email,
           CASE WHEN sender_email IN (SELECT sender_email FROM multi)
                THEN sender_name ELSE '' END AS split_name,
           MAX(sender_name), COUNT(*)
    FROM messages
    GROUP BY sender_email, split_name
    ORDER BY COUNT(*) DESC
""").fetchall()

with open(DATA_DIR / "labels.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["sender_email", "split_name", "example_name", "messages", "group", "type"])
    w.writerows([*r, "", ""] for r in rows)
print(len(rows), "rows to label")