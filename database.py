"""SQLite storage: users table (templates) and auth_log table (every attempt)."""
import sqlite3
from datetime import datetime
import numpy as np
import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT UNIQUE NOT NULL,
    embedding  BLOB NOT NULL,
    created_at TEXT NOT NULL,
    status     INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS auth_log (
    log_id             INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id            INTEGER,
    timestamp          TEXT NOT NULL,
    liveness_result    TEXT NOT NULL,
    recognition_result TEXT NOT NULL,
    access_status      TEXT NOT NULL
);
"""

class Database:
    def __init__(self, path=None):
        path = path or config.DB_PATH
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.executescript(SCHEMA)

    def add_user(self, name, embedding):
        emb = np.asarray(embedding, dtype=np.float32)
        self.conn.execute(
            "INSERT OR REPLACE INTO users (name, embedding, created_at, status) VALUES (?,?,?,1)",
            (name, emb.tobytes(), datetime.now().isoformat(timespec="seconds")))
        self.conn.commit()

    def users(self):
        rows = self.conn.execute(
            "SELECT user_id, name, embedding, created_at FROM users WHERE status=1").fetchall()
        return [dict(user_id=r[0], name=r[1], embedding=np.frombuffer(r[2], dtype=np.float32),
                     created_at=r[3]) for r in rows]

    def get_user(self, name):
        return next((u for u in self.users() if u["name"] == name), None)

    def delete_user(self, name):
        cur = self.conn.execute("DELETE FROM users WHERE name=?", (name,))
        self.conn.commit()
        return cur.rowcount > 0

    def nearest(self, embedding):
        """Return (user_dict, distance) of the closest enrolled template, or (None, inf)."""
        best, best_d = None, float("inf")
        for u in self.users():
            d = float(np.linalg.norm(u["embedding"] - embedding))
            if d < best_d:
                best, best_d = u, d
        return best, best_d

    def log_attempt(self, user_id, liveness_result, recognition_result, access_status):
        self.conn.execute(
            "INSERT INTO auth_log (user_id, timestamp, liveness_result, recognition_result, access_status) "
            "VALUES (?,?,?,?,?)",
            (user_id, datetime.now().isoformat(timespec="seconds"),
             liveness_result, recognition_result, access_status))
        self.conn.commit()

    def recent_log(self, n=10):
        return self.conn.execute(
            "SELECT l.timestamp, COALESCE(u.name,'-'), l.liveness_result, l.recognition_result, l.access_status "
            "FROM auth_log l LEFT JOIN users u ON u.user_id=l.user_id ORDER BY l.log_id DESC LIMIT ?",
            (n,)).fetchall()
