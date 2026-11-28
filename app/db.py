"""SQLite schema, connections, and the immutable database threshold."""

from __future__ import annotations

import math
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .vector import DIGEST_ALGORITHM

SCHEMA_VERSION = "1"
DEFAULT_THRESHOLD = 1000.0

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS images (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    image_no   TEXT    NOT NULL UNIQUE,
    vector     BLOB    NOT NULL,          -- 128 bytes, 64 x int16 little endian
    digest     BLOB    NOT NULL,          -- exactly 16 bytes
    created_at TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS review_sessions (
    token             TEXT    PRIMARY KEY,
    image_no          TEXT    NOT NULL,
    vector            BLOB    NOT NULL,
    digest            BLOB    NOT NULL,
    status            TEXT    NOT NULL DEFAULT 'pending'
                              CHECK (status IN
                                     ('pending', 'stored', 'duplicate', 'already_exists')),
    duplicate_image_no TEXT,
    result_image_id   INTEGER,
    round_count       INTEGER NOT NULL DEFAULT 0,
    total_readbacks   INTEGER NOT NULL DEFAULT 0,
    created_at        TEXT    NOT NULL,
    updated_at        TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS review_exclusions (
    token      TEXT    NOT NULL,
    image_id   INTEGER NOT NULL,
    round_no   INTEGER NOT NULL,
    kind       TEXT    NOT NULL CHECK (kind IN ('digest', 'readback')),
    distance   REAL,
    created_at TEXT    NOT NULL,
    PRIMARY KEY (token, image_id)
);

CREATE TABLE IF NOT EXISTS review_rounds (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    token               TEXT    NOT NULL,
    round_no            INTEGER NOT NULL,
    requested_budget    INTEGER NOT NULL,
    readbacks           INTEGER NOT NULL,
    digest_excluded     INTEGER NOT NULL,
    previously_excluded INTEGER NOT NULL,
    candidates_checked  INTEGER NOT NULL,
    suspects_found      INTEGER NOT NULL,
    suspects_remaining  INTEGER NOT NULL,
    library_size        INTEGER NOT NULL,
    verdict             TEXT    NOT NULL,
    duplicate_image_no  TEXT,
    created_at          TEXT    NOT NULL,
    UNIQUE (token, round_no)
);

CREATE INDEX IF NOT EXISTS idx_exclusions_token ON review_exclusions(token);
CREATE INDEX IF NOT EXISTS idx_rounds_token ON review_rounds(token);
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def connect(database_path: str | Path) -> sqlite3.Connection:
    # check_same_thread=False: uvicorn runs sync endpoints in a thread pool, and
    # a request's connection is only ever touched by its own endpoint call.
    conn = sqlite3.connect(
        str(database_path),
        timeout=30.0,
        isolation_level=None,
        check_same_thread=False,
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def connection(database_path: str | Path):
    conn = connect(database_path)
    try:
        yield conn
    finally:
        conn.close()


def validate_threshold(value: float) -> float:
    threshold = float(value)
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("distance threshold must be a finite positive number")
    return threshold


def init_database(
    database_path: str | Path, threshold: float = DEFAULT_THRESHOLD
) -> float:
    """Create the schema on first use and return the stored threshold.

    The threshold is written exactly once, when the database is created.  Any
    later ``threshold`` argument is ignored, so the value used for every
    distance decision cannot drift after the library exists.
    """
    requested = validate_threshold(threshold)
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = connect(path)
    try:
        conn.executescript(SCHEMA_SQL)
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES (?, ?)",
                ("schema_version", SCHEMA_VERSION),
            )
            conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES (?, ?)",
                ("digest_algorithm", DIGEST_ALGORITHM),
            )
            conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES (?, ?)",
                ("distance_threshold", repr(requested)),
            )
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        return get_threshold(conn)
    finally:
        conn.close()


def get_threshold(conn: sqlite3.Connection) -> float:
    row = conn.execute(
        "SELECT value FROM meta WHERE key = 'distance_threshold'"
    ).fetchone()
    if row is None:  # pragma: no cover - only for uninitialised databases
        raise RuntimeError("database has not been initialised")
    return validate_threshold(float(row["value"]))


def get_meta(conn: sqlite3.Connection) -> dict[str, str]:
    return {row["key"]: row["value"] for row in conn.execute("SELECT key, value FROM meta")}


def count_images(conn: sqlite3.Connection) -> int:
    return int(conn.execute("SELECT COUNT(*) FROM images").fetchone()[0])
