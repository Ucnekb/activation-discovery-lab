"""Append-only SQLite experiment records, including failures."""
import json
import sqlite3
from datetime import datetime, timezone


class ExperimentStore:
    def __init__(self, path):
        self.path = str(path)
        with sqlite3.connect(self.path) as db:
            db.execute("CREATE TABLE IF NOT EXISTS experiments (id INTEGER PRIMARY KEY, created_utc TEXT NOT NULL, record_json TEXT NOT NULL)")

    def append(self, record):
        payload = json.dumps(record, allow_nan=False, sort_keys=True)
        with sqlite3.connect(self.path) as db:
            cursor = db.execute("INSERT INTO experiments(created_utc, record_json) VALUES (?, ?)",
                                (datetime.now(timezone.utc).isoformat(), payload))
            return cursor.lastrowid

    def records(self):
        with sqlite3.connect(self.path) as db:
            return [{"id": row[0], "created_utc": row[1], **json.loads(row[2])}
                    for row in db.execute("SELECT id, created_utc, record_json FROM experiments ORDER BY id")]
