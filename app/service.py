"""Dedup rounds: digest screening, budgeted readbacks, review sessions."""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass
from typing import Any, Sequence

from . import vector
from .db import utcnow

OUTCOME_STORED = "stored"
OUTCOME_DUPLICATE = "duplicate"
OUTCOME_PENDING = "pending"
OUTCOME_ALREADY_EXISTS = "already_exists"

STATUSES = (OUTCOME_STORED, OUTCOME_DUPLICATE, OUTCOME_PENDING, OUTCOME_ALREADY_EXISTS)


class ReviewNotFound(Exception):
    """Raised when a review token does not exist."""


class ImageNumberExists(Exception):
    """Raised when a submission reuses an image number already in the library.

    ``review_token`` is set when the clash is with a still-pending review, so the
    caller can resume that review instead of starting a second one.
    """

    def __init__(self, image_no: str, review_token: str | None = None):
        super().__init__(image_no)
        self.image_no = image_no
        self.review_token = review_token


@dataclass
class RoundResult:
    outcome: str
    image_no: str
    status: str
    review_token: str | None
    duplicate_image_no: str | None
    duplicate_distance: float | None
    round_no: int
    readback_budget: int
    readbacks_this_round: int
    total_readbacks: int
    digest_excluded_this_round: int
    previously_excluded: int
    candidates_checked: int
    suspects_found: int
    suspects_remaining: int
    library_size: int
    threshold: float
    already_completed: bool = False


def _insert_exclusion(
    conn: sqlite3.Connection,
    token: str,
    image_id: int,
    round_no: int,
    kind: str,
    distance: float | None,
) -> None:
    conn.execute(
        """
        INSERT OR IGNORE INTO review_exclusions
            (token, image_id, round_no, kind, distance, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (token, image_id, round_no, kind, distance, utcnow()),
    )


def _run_round(
    conn: sqlite3.Connection,
    session: sqlite3.Row,
    values: Sequence[int],
    digest: bytes,
    budget: int,
    threshold: float,
) -> RoundResult:
    """Execute one screening round.  Caller must hold a write transaction."""
    token = session["token"]
    image_no = session["image_no"]
    round_no = int(session["round_count"]) + 1
    now = utcnow()

    library_size = int(conn.execute("SELECT COUNT(*) FROM images").fetchone()[0])
    excluded_ids = {
        int(row[0])
        for row in conn.execute(
            "SELECT image_id FROM review_exclusions WHERE token = ?", (token,)
        )
    }

    # Screening reads only the 16-byte digest column, never the stored vectors.
    rows = conn.execute("SELECT id, digest FROM images ORDER BY id").fetchall()
    previously_excluded = sum(1 for row in rows if int(row["id"]) in excluded_ids)
    candidates = [row for row in rows if int(row["id"]) not in excluded_ids]

    suspects: list[int] = []
    digest_excluded = 0
    for row in candidates:
        image_id = int(row["id"])
        lower_bound = vector.digest_lower_bound(digest, bytes(row["digest"]))
        if lower_bound > threshold:
            _insert_exclusion(conn, token, image_id, round_no, "digest", lower_bound)
            digest_excluded += 1
        else:
            suspects.append(image_id)

    readbacks = 0
    duplicate_image_no: str | None = None
    duplicate_distance: float | None = None
    for image_id in suspects:
        if readbacks >= budget:
            break
        stored = conn.execute(
            "SELECT image_no, vector FROM images WHERE id = ?", (image_id,)
        ).fetchone()
        readbacks += 1
        stored_values = vector.unpack_vector(bytes(stored["vector"]))
        distance = vector.exact_distance(values, stored_values)
        _insert_exclusion(conn, token, image_id, round_no, "readback", distance)
        if vector.is_duplicate(values, stored_values, threshold):
            duplicate_image_no = str(stored["image_no"])
            duplicate_distance = distance
            break

    suspects_remaining = len(suspects) - readbacks
    total_readbacks = int(session["total_readbacks"]) + readbacks
    status = OUTCOME_PENDING
    result_image_id: int | None = None

    if duplicate_image_no is not None:
        status = OUTCOME_DUPLICATE
        suspects_remaining = 0  # no further work needed once a duplicate is proven
    elif suspects_remaining == 0:
        # Every library image has been ruled out; the insert is safe.
        clash = conn.execute(
            "SELECT id FROM images WHERE image_no = ?", (image_no,)
        ).fetchone()
        if clash is not None:
            status = OUTCOME_ALREADY_EXISTS
        else:
            cursor = conn.execute(
                "INSERT INTO images (image_no, vector, digest, created_at) "
                "VALUES (?, ?, ?, ?)",
                (image_no, vector.pack_vector(values), digest, now),
            )
            result_image_id = int(cursor.lastrowid)
            status = OUTCOME_STORED

    conn.execute(
        """
        UPDATE review_sessions
           SET status = ?, duplicate_image_no = ?, result_image_id = ?,
               round_count = ?, total_readbacks = ?, updated_at = ?
         WHERE token = ?
        """,
        (
            status,
            duplicate_image_no,
            result_image_id,
            round_no,
            total_readbacks,
            now,
            token,
        ),
    )
    conn.execute(
        """
        INSERT INTO review_rounds
            (token, round_no, requested_budget, readbacks, digest_excluded,
             previously_excluded, candidates_checked, suspects_found,
             suspects_remaining, library_size, verdict, duplicate_image_no,
             created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            token,
            round_no,
            budget,
            readbacks,
            digest_excluded,
            previously_excluded,
            len(candidates),
            len(suspects),
            suspects_remaining,
            library_size,
            status,
            duplicate_image_no,
            now,
        ),
    )

    return RoundResult(
        outcome=status,
        image_no=image_no,
        status=status,
        review_token=token if status == OUTCOME_PENDING else None,
        duplicate_image_no=duplicate_image_no,
        duplicate_distance=duplicate_distance,
        round_no=round_no,
        readback_budget=budget,
        readbacks_this_round=readbacks,
        total_readbacks=total_readbacks,
        digest_excluded_this_round=digest_excluded,
        previously_excluded=previously_excluded,
        candidates_checked=len(candidates),
        suspects_found=len(suspects),
        suspects_remaining=suspects_remaining,
        library_size=library_size,
        threshold=threshold,
    )


def submit(
    conn: sqlite3.Connection,
    image_no: str,
    values: Sequence[int],
    budget: int,
    threshold: float,
) -> RoundResult:
    """Screen a new image and ingest it only once every library image is ruled out.

    The whole round runs under ``BEGIN IMMEDIATE``.  Two concurrent submissions
    of near-duplicate images therefore cannot both ingest: the loser sees the
    winner's committed row and must read it back (or defer to review).
    """
    packed = vector.pack_vector(values)  # validates shape and int16 range
    digest = vector.make_digest(values)
    now = utcnow()

    conn.execute("BEGIN IMMEDIATE")
    try:
        exists = conn.execute(
            "SELECT 1 FROM images WHERE image_no = ?", (image_no,)
        ).fetchone()
        if exists is not None:
            raise ImageNumberExists(image_no)
        pending = conn.execute(
            "SELECT token FROM review_sessions "
            "WHERE image_no = ? AND status = 'pending' ORDER BY created_at LIMIT 1",
            (image_no,),
        ).fetchone()
        if pending is not None:
            raise ImageNumberExists(image_no, str(pending["token"]))
        token = uuid.uuid4().hex
        conn.execute(
            """
            INSERT INTO review_sessions
                (token, image_no, vector, digest, status, round_count,
                 total_readbacks, created_at, updated_at)
            VALUES (?, ?, ?, ?, 'pending', 0, 0, ?, ?)
            """,
            (token, image_no, packed, digest, now, now),
        )
        session = conn.execute(
            "SELECT * FROM review_sessions WHERE token = ?", (token,)
        ).fetchone()
        result = _run_round(conn, session, values, digest, budget, threshold)
        conn.execute("COMMIT")
        return result
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def continue_review(
    conn: sqlite3.Connection,
    token: str,
    budget: int,
    threshold: float,
) -> RoundResult:
    """Continue a pending review with a fresh readback budget."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        session = conn.execute(
            "SELECT * FROM review_sessions WHERE token = ?", (token,)
        ).fetchone()
        if session is None:
            raise ReviewNotFound(token)

        status = str(session["status"])
        if status != OUTCOME_PENDING:
            conn.execute("ROLLBACK")
            return RoundResult(
                outcome=status,
                image_no=str(session["image_no"]),
                status=status,
                review_token=None,
                duplicate_image_no=session["duplicate_image_no"],
                duplicate_distance=None,
                round_no=int(session["round_count"]),
                readback_budget=budget,
                readbacks_this_round=0,
                total_readbacks=int(session["total_readbacks"]),
                digest_excluded_this_round=0,
                previously_excluded=0,
                candidates_checked=0,
                suspects_found=0,
                suspects_remaining=0,
                library_size=int(
                    conn.execute("SELECT COUNT(*) FROM images").fetchone()[0]
                ),
                threshold=threshold,
                already_completed=True,
            )

        values = vector.unpack_vector(bytes(session["vector"]))
        digest = bytes(session["digest"])
        result = _run_round(conn, session, values, digest, budget, threshold)
        conn.execute("COMMIT")
        return result
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def get_review(conn: sqlite3.Connection, token: str) -> dict[str, Any] | None:
    session = conn.execute(
        "SELECT * FROM review_sessions WHERE token = ?", (token,)
    ).fetchone()
    if session is None:
        return None

    exclusion_counts = {"digest": 0, "readback": 0}
    for row in conn.execute(
        "SELECT kind, COUNT(*) AS n FROM review_exclusions "
        "WHERE token = ? GROUP BY kind",
        (token,),
    ):
        exclusion_counts[str(row["kind"])] = int(row["n"])

    rounds = [
        dict(row)
        for row in conn.execute(
            "SELECT * FROM review_rounds WHERE token = ? ORDER BY round_no", (token,)
        )
    ]
    pending_suspects = 0
    if str(session["status"]) == OUTCOME_PENDING:
        excluded = int(
            conn.execute(
                "SELECT COUNT(*) FROM review_exclusions WHERE token = ?", (token,)
            ).fetchone()[0]
        )
        library = int(conn.execute("SELECT COUNT(*) FROM images").fetchone()[0])
        pending_suspects = max(0, library - excluded)

    return {
        "review_token": str(session["token"]),
        "image_no": str(session["image_no"]),
        "status": str(session["status"]),
        "duplicate_image_no": session["duplicate_image_no"],
        "result_image_id": session["result_image_id"],
        "round_count": int(session["round_count"]),
        "total_readbacks": int(session["total_readbacks"]),
        "created_at": str(session["created_at"]),
        "updated_at": str(session["updated_at"]),
        "exclusions": exclusion_counts,
        "suspects_remaining": pending_suspects,
        "rounds": rounds,
    }


def library_summary(conn: sqlite3.Connection) -> dict[str, Any]:
    threshold = float(
        conn.execute(
            "SELECT value FROM meta WHERE key = 'distance_threshold'"
        ).fetchone()[0]
    )
    meta = {
        str(row["key"]): str(row["value"])
        for row in conn.execute("SELECT key, value FROM meta")
    }
    return {
        "distance_threshold": threshold,
        "digest_algorithm": meta.get("digest_algorithm"),
        "digest_bytes": vector.DIGEST_BYTES,
        "vector_dimensions": vector.DIM,
        "image_count": int(conn.execute("SELECT COUNT(*) FROM images").fetchone()[0]),
        "pending_reviews": int(
            conn.execute(
                "SELECT COUNT(*) FROM review_sessions WHERE status = 'pending'"
            ).fetchone()[0]
        ),
    }
