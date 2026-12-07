
import sqlite3

from paths import DATA_DIR

db = sqlite3.connect(DATA_DIR / "emails.db")
rows = db.execute("""
    SELECT sender_email,
           COUNT(*) AS n,
           COUNT(DISTINCT sender_name) AS names,
           COUNT(DISTINCT substr(date, 1, 7)) AS months
    FROM messages
    GROUP BY sender_email
    ORDER BY n DESC
    LIMIT 30
""").fetchall()

total = db.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
print(f"Top 25 cover {sum(r[1] for r in rows) / total:.0%} of all mail\n")
print(f"{'sender':45} {'msgs':>6} {'names':>6} {'months':>7}")
for email, n, names, months in rows:
    print(f"{email:45} {n:6} {names:6} {months:7}")