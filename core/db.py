"""SQLite database (plain sqlite3, no extra libraries). The file smartstudy.db is created
automatically, so your data stays after restarting the app."""
import os
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SCHEMA = """
CREATE TABLE IF NOT EXISTS subjects(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    difficulty INTEGER NOT NULL,
    importance INTEGER NOT NULL DEFAULT 3,
    exam_date TEXT NOT NULL,
    quiz_score REAL NOT NULL DEFAULT 50,
    total_minutes INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_id INTEGER NOT NULL REFERENCES subjects(id) ON DELETE CASCADE,
    date TEXT NOT NULL,
    minutes INTEGER NOT NULL,
    kind TEXT NOT NULL DEFAULT 'study',      -- study | revision
    status TEXT NOT NULL DEFAULT 'pending'   -- pending | done | missed | rescheduled
);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
"""

_initialised = set()


def db_path():
    return os.getenv("SMARTSTUDY_DB", str(ROOT / "smartstudy.db"))


def conn():
    path = db_path()
    c = sqlite3.connect(path)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    if path not in _initialised:
        c.executescript(SCHEMA)
        _initialised.add(path)
    return c


def query(sql, params=()):
    c = conn()
    try:
        return [dict(r) for r in c.execute(sql, params).fetchall()]
    finally:
        c.close()


def execute(sql, params=()):
    c = conn()
    try:
        cur = c.execute(sql, params)
        c.commit()
        return cur.lastrowid
    finally:
        c.close()


def execute_many(sql, rows):
    c = conn()
    try:
        c.executemany(sql, rows)
        c.commit()
    finally:
        c.close()


def get_setting(key, default=None):
    r = query("SELECT value FROM settings WHERE key=?", (key,))
    return r[0]["value"] if r else default


def set_setting(key, value):
    execute("INSERT INTO settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, str(value)))
