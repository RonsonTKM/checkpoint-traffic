#!/usr/bin/env python3
"""Parse a 'Log a crossing' issue form (env BODY, NUM) and append it to data/crossings.csv."""
import csv, datetime as dt, os, re
from pathlib import Path

FIELDS = ["checkpoint", "direction", "mode", "date", "joined", "first_customs", "second_customs", "notes"]
LABELS = {"Checkpoint": "checkpoint", "Direction": "direction", "Mode": "mode", "Date": "date",
          "Joined the queue": "joined", "Cleared first customs": "first_customs",
          "Cleared second customs": "second_customs", "Notes": "notes"}

body = os.environ.get("BODY", "")
vals = {}
for label, text in re.findall(r"^### (.+?)\s*\n+(.*?)(?=\n### |\Z)", body, flags=re.S | re.M):
    v = text.strip()
    vals[LABELS.get(label.strip(), label.strip())] = "" if v == "_No response_" else v.replace("\n", " ")

def minutes(a: str, b: str):
    try:
        t1 = dt.datetime.strptime(a.strip(), "%H:%M"); t2 = dt.datetime.strptime(b.strip(), "%H:%M")
        m = (t2 - t1).total_seconds() / 60
        return int(m + 1440) if m < 0 else int(m)  # crossed midnight
    except ValueError:
        return ""

row = {k: vals.get(k, "") for k in FIELDS}
row["total_min"] = minutes(row["joined"], row["second_customs"])
row["issue"] = os.environ.get("NUM", "")
path = Path(__file__).resolve().parent.parent / "data" / "crossings.csv"
new = not path.exists()
with path.open("a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS + ["total_min", "issue"])
    if new:
        w.writeheader()
    w.writerow(row)
Path("/tmp/crossing_summary.txt").write_text(
    f"{row['checkpoint']} {row['direction']} on {row['date']}, {row['joined']} to {row['second_customs']} = {row['total_min']} min")
print(row)
