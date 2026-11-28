#!/usr/bin/env python3
"""Walk through the two required scenarios against a running API.

Usage:
    python examples/demo.py                 # uses http://127.0.0.1:8000
    python examples/demo.py http://host:port

The demo reads the database's fixed threshold and scales its test geometry to
it, so it works with any threshold.  Image numbers carry a unique prefix, so
the demo can be re-run against a non-empty database.

Scenario 1: non-empty library, far image -> stored with zero readbacks.
Scenario 2: pause mid-review with an exhausted budget, ingest a new duplicate
            while the review is paused, resume the original review token and
            find that newly ingested duplicate.
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
import uuid

DIM = 64
GROUP_STARTS = [0, 10, 19, 28, 37, 46, 55]


def vec(**coords: int) -> list[int]:
    values = [0] * DIM
    for name, value in coords.items():
        values[int(name[1:])] = max(-32768, min(32767, value))
    return values


def build_geometry(threshold: float) -> dict[str, list[int]]:
    """Scale the fixtures so every intended relationship holds for ``threshold``."""
    base = max(1, min(int(threshold / 4), 5000))  # Q's per-coordinate value
    move = max(4, int(threshold * 2))             # filler perturbation magnitude
    small = max(2, int(threshold * 0.5))          # LATE's offset from Q

    q = [base * 4] * DIM
    query = list(q)
    query[63] = min(32767, query[63] + move)      # the paused submission

    def filler(group: int) -> list[int]:
        # Move one coordinate up and another down by ``move`` inside the same
        # group, so every group sum (and hence the digest's group bound) is
        # unchanged: this stays a readback suspect.  Its true distance from the
        # query is move*sqrt(2) > threshold, so it is not a duplicate.
        values = list(query)
        start = GROUP_STARTS[group]
        values[start] = max(-32768, min(32767, values[start] + move))
        values[start + 1] = max(-32768, min(32767, values[start + 1] - move))
        return values

    late = list(query)
    late[60] = max(-32768, min(32767, late[60] + small))  # within threshold of query

    return {
        "A": [0] * DIM,
        "FAR": vec(c0=-32768, c1=-32768, c2=32767),
        "query": query,
        "late": late,
        "fillers": [filler(i) for i in range(3)],
    }


def call(base: str, method: str, path: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        f"{base}{path}", data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"{method} {path} -> {exc.code}: {exc.read().decode()}") from None


def submit(base: str, image_no: str, values: list[int], budget: int) -> dict:
    return call(
        base,
        "POST",
        "/submissions",
        {"image_no": image_no, "vector": values, "max_readbacks": budget},
    )


def show(title: str, body: dict, keys: list[str]) -> None:
    print(f"\n{title}")
    for key in keys:
        print(f"  {key:22} {body[key]}")


def main() -> None:
    base = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8000"
    run = uuid.uuid4().hex[:6]
    library = call(base, "GET", "/library")
    threshold = library["distance_threshold"]
    geometry = build_geometry(threshold)
    print(f"API: {base}")
    print(f"threshold={threshold} images={library['image_count']} run={run}")

    keys = [
        "outcome",
        "image_no",
        "duplicate_image_no",
        "readbacks_this_round",
        "digest_excluded_this_round",
        "previously_excluded",
        "suspects_remaining",
        "review_token",
    ]

    # Seed a few library entries.  Fillers are near Q but are not duplicates.
    submit(base, f"demo-{run}-A", geometry["A"], 10)
    for i, values in enumerate(geometry["fillers"]):
        submit(base, f"demo-{run}-S{i}", values, 10)

    # ---- Scenario 1: far image, zero readbacks ------------------------------
    body = submit(base, f"demo-{run}-FAR", geometry["FAR"], 0)
    show("Scenario 1: far image into a non-empty library (budget 0)", body, keys)
    assert body["outcome"] == "stored", body
    assert body["readbacks_this_round"] == 0, body

    # ---- Scenario 2: pause, ingest a new duplicate, resume ------------------
    first = submit(base, f"demo-{run}-Q", geometry["query"], 1)
    show("Scenario 2a: budget exhausted -> deferred", first, keys)
    assert first["outcome"] == "pending", first
    token = first["review_token"]

    late = submit(base, f"demo-{run}-LATE", geometry["late"], 10)
    show("Scenario 2b: new duplicate ingested while paused", late, keys)
    assert late["outcome"] == "stored", late

    resumed = call(base, "POST", f"/reviews/{token}/continue", {"max_readbacks": 20})
    show("Scenario 2c: resume original review token", resumed, keys)
    assert resumed["outcome"] == "duplicate", resumed
    assert resumed["duplicate_image_no"] == f"demo-{run}-LATE", resumed
    assert resumed["previously_excluded"] > 0, resumed

    detail = call(base, "GET", f"/reviews/{token}")
    print("\nPer-round readback log:")
    for row in detail["rounds"]:
        print(
            f"  round {row['round_no']}: budget={row['requested_budget']} "
            f"readbacks={row['readbacks']} digest_excluded={row['digest_excluded']} "
            f"previously_excluded={row['previously_excluded']} "
            f"suspects_remaining={row['suspects_remaining']} verdict={row['verdict']}"
        )
    print(f"  exclusions: {detail['exclusions']}")

    print("\nOK: both scenarios behaved as specified.")


if __name__ == "__main__":
    main()
