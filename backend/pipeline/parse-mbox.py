"""Parse an .mbox into SQLite and print counts. Standard library only, runs fully offline.
Usage: python backend/pipeline/parse-mbox.py path/to/file.mbox"""
import csv, hashlib, mailbox, sqlite3, sys
from collections import Counter
from datetime import timezone
from email.header import decode_header, make_header
from email.utils import getaddresses, parsedate_to_datetime
from pathlib import Path

from paths import DATA_DIR

def text(value):
    if value is None:
        return ""
    try:
        return str(make_header(decode_header(str(value))))
    except Exception:
        return str(value)

def when(msg):
    try:
        d = parsedate_to_datetime(str(msg["Date"]))
        return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)
    except Exception:
        return None

parent = {}
def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

def main(path):
    if not Path(path).is_file():
        sys.exit(f"File not found: {path}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DATA_DIR / "emails.db")
    db.executescript("""
    DROP TABLE IF EXISTS messages; DROP TABLE IF EXISTS attachments;
    CREATE TABLE messages(id TEXT PRIMARY KEY, thread TEXT, date TEXT, sender_name TEXT,
        sender_email TEXT, recipients TEXT, subject TEXT, body TEXT);
    CREATE TABLE attachments(message_id TEXT, filename TEXT, sha256 TEXT, bytes INTEGER);
    """)
    seen, total, dupes, no_date = set(), 0, 0, 0
    for msg in mailbox.mbox(path, create=False):
        total += 1
        mid = str(msg["Message-ID"] or "").strip() or "no-id-" + hashlib.sha256(msg.as_bytes()).hexdigest()
        if mid in seen:
            dupes += 1
            continue
        seen.add(mid)
        for ref in (str(msg["References"] or "") + " " + str(msg["In-Reply-To"] or "")).split():
            if ref.startswith("<"):
                parent[find(mid)] = find(ref)
        find(mid)
        body, files = [], []
        for part in msg.walk():
            if part.is_multipart():
                continue
            data = part.get_payload(decode=True) or b""
            name = text(part.get_filename())
            if name or part.get_content_disposition() == "attachment":
                files.append((mid, name, hashlib.sha256(data).hexdigest(), len(data)))
            elif part.get_content_type() == "text/plain":
                try:
                    body.append(data.decode(part.get_content_charset() or "utf-8", "replace"))
                except LookupError:
                    body.append(data.decode("utf-8", "replace"))
        sender = (getaddresses([str(msg["From"] or "")]) or [("", "")])[0]
        to = getaddresses([str(v) for h in ("To", "Cc") for v in msg.get_all(h, [])])
        date = when(msg)
        no_date += date is None
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?,?)",
                   (mid, None, date.isoformat() if date else None, text(sender[0]), sender[1].lower(),
                    ";".join(a.lower() for _, a in to if a), text(msg["Subject"]), "\n".join(body)))
        db.executemany("INSERT INTO attachments VALUES(?,?,?,?)", files)
    db.executemany("UPDATE messages SET thread=? WHERE id=?", [(find(m), m) for m in seen])
    db.commit()

    one = lambda q: db.execute(q).fetchone()[0]
    print(f"Messages read: {total}  duplicates skipped: {dupes}  without a usable date: {no_date}")
    print("Threads:", one("SELECT COUNT(DISTINCT thread) FROM messages"))
    print("Senders:", one("SELECT COUNT(DISTINCT sender_email) FROM messages"))
    print("Date range:", db.execute("SELECT MIN(date), MAX(date) FROM messages").fetchone())
    print("Body text (million characters):", round((one("SELECT SUM(LENGTH(body)) FROM messages") or 0) / 1e6, 1))
    print("Messages with no plain-text body:", one("SELECT COUNT(*) FROM messages WHERE TRIM(body)=''"))
    print("Attachments:", one("SELECT COUNT(*) FROM attachments"),
          " unique:", one("SELECT COUNT(DISTINCT sha256) FROM attachments"))

    with open(DATA_DIR / "senders.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sender_email", "example_name", "messages", "first", "last"])
        w.writerows(db.execute("""SELECT sender_email, MAX(sender_name), COUNT(*), MIN(date), MAX(date)
                                  FROM messages GROUP BY sender_email ORDER BY COUNT(*) DESC"""))
    weekly = Counter()
    for email, date in db.execute("SELECT sender_email, date FROM messages WHERE date IS NOT NULL"):
        week = db.execute("SELECT date(?, 'weekday 0', '-6 days')", (date,)).fetchone()[0]
        weekly[email, week] += 1
    with open(DATA_DIR / "weekly_counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sender_email", "week_start", "messages"])
        w.writerows((e, d, n) for (e, d), n in sorted(weekly.items()))
    print("Wrote emails.db, senders.csv, weekly_counts.csv (keep these private)")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])