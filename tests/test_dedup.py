from __future__ import annotations

import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import vector as V  # noqa: E402
from app.main import create_app  # noqa: E402


THRESHOLD = 100.0


def vec(**coords: int) -> list[int]:
    """A 64-d vector, zero except at the given positions."""
    values = [0] * V.DIM
    for name, value in coords.items():
        values[int(name[1:])] = value
    return values


def spread(value: int) -> list[int]:
    return [value] * V.DIM


# A sits at the origin.  Q sits far from A in every coordinate.  A query near Q
# is therefore never accidentally near A.
A_VEC = spread(0)
Q_VEC = spread(2000)


def ray(axis: int, distance: int) -> list[int]:
    """Exactly ``distance`` from A_VEC along one axis."""
    return vec(**{f"c{axis}": distance})


def near_q(axis: int, delta: int) -> list[int]:
    """Exactly ``abs(delta)`` from Q_VEC along one axis."""
    values = list(Q_VEC)
    values[axis] += delta
    return values


def filler(group: int) -> list[int]:
    """Keep every group sum equal to Q's, but move well away in true distance.

    The digest cannot rule these out (group sums match, norms nearly match), so
    they are genuine readback suspects that turn out not to be duplicates.
    Different groups and scales keep the fillers mutually far apart.
    """
    group_ranges = [(0, 10), (10, 19), (19, 28), (28, 37), (37, 46), (46, 55), (55, 64)]
    start, _ = group_ranges[group]
    scale = group + 1
    values = list(Q_VEC)
    values[start] += 150 * scale
    values[start + 1] -= 150 * scale
    return values


@pytest.fixture()
def client(tmp_path):
    app = create_app(database_path=str(tmp_path / "dedup.db"), threshold=THRESHOLD)
    with TestClient(app) as c:
        yield c


def submit(client, image_no, values, budget):
    return client.post(
        "/submissions",
        json={"image_no": image_no, "vector": values, "max_readbacks": budget},
    )


def seed_library(client, n_fillers: int = 3):
    """A_VEC plus ``n_fillers`` near-Q suspects, stored with enough budget."""
    assert submit(client, "A", A_VEC, 0).json()["outcome"] == "stored"
    for i in range(n_fillers):
        body = submit(client, f"S{i}", filler(i), 10).json()
        assert body["outcome"] == "stored", body
    return [f"S{i}" for i in range(n_fillers)]


# --------------------------------------------------------------------------- #
# Digest soundness (the filter must never hide a true duplicate)
# --------------------------------------------------------------------------- #


def test_digest_never_undercuts_true_distance():
    rng = random.Random(1234)
    for _ in range(5000):
        a = [rng.randint(V.INT16_MIN, V.INT16_MAX) for _ in range(V.DIM)]
        if rng.random() < 0.5:
            b = [max(V.INT16_MIN, min(V.INT16_MAX, x + rng.randint(-300, 300))) for x in a]
        else:
            b = [rng.randint(V.INT16_MIN, V.INT16_MAX) for _ in range(V.DIM)]
        true = V.exact_distance(a, b)
        lower = V.digest_lower_bound(V.make_digest(a), V.make_digest(b))
        assert lower <= true + 1e-9, (lower, true)


def test_digest_is_exactly_16_bytes():
    assert len(V.make_digest(vec(**{"c0": -32768, "c63": 32767}))) == 16


def test_exact_distance_boundary_is_inclusive():
    assert V.is_duplicate(vec(**{"c0": 100}), vec(), THRESHOLD) is True
    assert V.is_duplicate(vec(**{"c0": 101}), vec(), THRESHOLD) is False


def test_filler_geometry_matches_intent():
    """Guard the fixtures: fillers are suspects but not duplicates of Q."""
    query_digest = V.make_digest(near_q(63, 40))
    for i in range(3):
        f = filler(i)
        assert V.exact_distance(f, near_q(63, 40)) > THRESHOLD
        assert V.digest_may_be_near(query_digest, V.make_digest(f), THRESHOLD)
    assert V.digest_lower_bound(query_digest, V.make_digest(A_VEC)) > THRESHOLD


# --------------------------------------------------------------------------- #
# Threshold is fixed at database creation
# --------------------------------------------------------------------------- #


def test_threshold_fixed_at_creation(tmp_path):
    path = str(tmp_path / "fixed.db")
    with TestClient(create_app(database_path=path, threshold=50.0)) as c:
        assert c.get("/library").json()["distance_threshold"] == 50.0
    with TestClient(create_app(database_path=path, threshold=9999.0)) as c:
        assert c.get("/library").json()["distance_threshold"] == 50.0


# --------------------------------------------------------------------------- #
# Empty library stores with zero readbacks
# --------------------------------------------------------------------------- #


def test_empty_library_stores_with_zero_readbacks(client):
    body = submit(client, "A", A_VEC, 0).json()
    assert body["outcome"] == "stored"
    assert body["readbacks_this_round"] == 0
    assert body["review_token"] is None


def test_validation_rejects_bad_input(client):
    cases = [
        {"image_no": "X", "vector": [1] * 63, "max_readbacks": 1},
        {"image_no": "X", "vector": [40000] * 64, "max_readbacks": 1},
        {"image_no": "  ", "vector": [0] * 64, "max_readbacks": 1},
        {"image_no": "X", "vector": [0] * 64, "max_readbacks": -1},
    ]
    for payload in cases:
        assert client.post("/submissions", json=payload).status_code == 422


def test_duplicate_image_no_rejected(client):
    assert submit(client, "A", A_VEC, 0).status_code == 201
    assert submit(client, "A", Q_VEC, 0).status_code == 409


# --------------------------------------------------------------------------- #
# Non-empty library: far images cost zero readbacks; near ones are confirmed
# --------------------------------------------------------------------------- #


def test_far_image_needs_zero_readbacks(client):
    submit(client, "A", A_VEC, 0)
    body = submit(client, "B", Q_VEC, 0).json()
    assert body["outcome"] == "stored"
    assert body["readbacks_this_round"] == 0
    assert body["digest_excluded_this_round"] == 1


def test_near_duplicate_detected_after_readback(client):
    submit(client, "A", A_VEC, 0)
    body = submit(client, "D", ray(0, 40), 1).json()
    assert body["outcome"] == "duplicate"
    assert body["duplicate_image_no"] == "A"
    assert body["readbacks_this_round"] == 1
    assert body["duplicate_distance"] == pytest.approx(40.0)
    assert client.get("/library").json()["image_count"] == 1


def test_digest_cannot_screen_out_a_true_duplicate(client):
    submit(client, "A", A_VEC, 0)
    # Budget zero: the digest flags a suspect, so it defers instead of inserting.
    body = submit(client, "D", ray(0, 40), 0).json()
    assert body["outcome"] == "pending"
    assert body["review_token"]
    assert body["readbacks_this_round"] == 0
    assert body["suspects_remaining"] == 1
    assert client.get("/library").json()["image_count"] == 1


# --------------------------------------------------------------------------- #
# Budget exhaustion, review token, resumption
# --------------------------------------------------------------------------- #


def test_budget_exhaustion_returns_review_token(client):
    seed_library(client, 3)
    body = submit(client, "Q", near_q(63, 40), 1).json()
    assert body["outcome"] == "pending"
    assert body["review_token"]
    assert body["readbacks_this_round"] == 1
    assert body["suspects_remaining"] == 2
    # Nothing was excluded before round 1; A is digest-excluded during it.
    assert body["previously_excluded"] == 0
    assert body["digest_excluded_this_round"] == 1
    assert body["candidates_checked"] == 4


def test_resume_finds_duplicate_and_never_rereads_excluded(client):
    seed_library(client, 3)
    # The real duplicate D is stored last, so it is the final suspect by id.
    assert submit(client, "D", near_q(62, 30), 5).json()["outcome"] == "stored"

    first = submit(client, "Q", near_q(63, 40), 1).json()
    assert first["outcome"] == "pending"
    token = first["review_token"]
    assert first["readbacks_this_round"] == 1

    second = client.post(
        f"/reviews/{token}/continue", json={"max_readbacks": 10}
    ).json()
    assert second["outcome"] == "duplicate"
    assert second["duplicate_image_no"] == "D"
    assert second["previously_excluded"] == 2  # A (digest) + S0 (readback)
    assert second["readbacks_this_round"] == 3
    assert second["total_readbacks"] == 4


def test_excluded_vectors_not_reread_across_many_rounds(client):
    seed_library(client, 3)
    submit(client, "D", near_q(62, 30), 5)

    first = submit(client, "Q", near_q(63, 40), 1).json()
    token = first["review_token"]
    seen_total = first["readbacks_this_round"]
    rounds = 1
    while True:
        body = client.post(
            f"/reviews/{token}/continue", json={"max_readbacks": 1}
        ).json()
        rounds += 1
        seen_total += body["readbacks_this_round"]
        if body["outcome"] != "pending":
            break
        assert rounds < 20
    assert body["outcome"] == "duplicate"
    # A is digest-excluded; the other four originals are read once each.
    assert seen_total == 4
    detail = client.get(f"/reviews/{token}").json()
    assert detail["exclusions"] == {"digest": 1, "readback": 4}
    assert len(detail["rounds"]) == rounds
    assert [r["readbacks"] for r in detail["rounds"]].count(0) == 0


def test_resume_after_completion_is_idempotent(client):
    seed_library(client, 3)
    submit(client, "D", near_q(62, 30), 5)
    first = submit(client, "Q", near_q(63, 40), 1).json()
    token = first["review_token"]
    final = client.post(f"/reviews/{token}/continue", json={"max_readbacks": 10}).json()
    assert final["outcome"] == "duplicate"
    again = client.post(f"/reviews/{token}/continue", json={"max_readbacks": 10}).json()
    assert again["already_completed"] is True
    assert again["readbacks_this_round"] == 0
    assert again["outcome"] == "duplicate"
    assert client.get("/library").json()["image_count"] == 5


def test_unknown_review_token_404(client):
    r = client.post("/reviews/nope/continue", json={"max_readbacks": 1})
    assert r.status_code == 404
    assert client.get("/reviews/nope").status_code == 404


def test_new_images_during_review_are_checked(client):
    """A pending review must also screen images ingested while it was paused."""
    seed_library(client, 3)
    first = submit(client, "Q", near_q(63, 40), 1).json()
    assert first["outcome"] == "pending"
    token = first["review_token"]

    # A true duplicate of Q arrives after the review was created.
    assert submit(client, "LATE", near_q(60, 30), 5).json()["outcome"] == "stored"

    body = client.post(f"/reviews/{token}/continue", json={"max_readbacks": 20}).json()
    assert body["outcome"] == "duplicate"
    assert body["duplicate_image_no"] == "LATE"
    assert body["library_size"] == 5  # A + 3 fillers + LATE


# --------------------------------------------------------------------------- #
# Restart persistence
# --------------------------------------------------------------------------- #


def test_review_survives_restart(tmp_path):
    path = str(tmp_path / "restart.db")
    with TestClient(create_app(database_path=path, threshold=THRESHOLD)) as c:
        seed_library(c, 3)
        submit(c, "D", near_q(62, 30), 5)
        first = submit(c, "Q", near_q(63, 40), 1).json()
        assert first["outcome"] == "pending"
        token = first["review_token"]

    with TestClient(create_app(database_path=path, threshold=THRESHOLD)) as c:
        resumed = c.post(
            f"/reviews/{token}/continue", json={"max_readbacks": 10}
        ).json()
        assert resumed["outcome"] == "duplicate"
        assert resumed["duplicate_image_no"] == "D"
        # Vectors read before the restart are not read again.
        assert resumed["previously_excluded"] == 2
        assert resumed["readbacks_this_round"] == 3
        detail = c.get(f"/reviews/{token}").json()
        assert detail["status"] == "duplicate"


def test_stored_library_survives_restart(tmp_path):
    path = str(tmp_path / "lib.db")
    with TestClient(create_app(database_path=path, threshold=THRESHOLD)) as c:
        submit(c, "A", A_VEC, 0)
        submit(c, "B", Q_VEC, 0)
        assert c.get("/library").json()["image_count"] == 2
        threshold = c.get("/library").json()["distance_threshold"]

    with TestClient(create_app(database_path=path, threshold=999.0)) as c:
        library = c.get("/library").json()
        assert library["image_count"] == 2
        assert library["distance_threshold"] == threshold
        # Duplicate detection still works against the restored library.
        assert submit(c, "D", ray(0, 20), 1).json()["outcome"] == "duplicate"


# --------------------------------------------------------------------------- #
# Concurrency: only one of two near-duplicates may be ingested
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("trial", range(5))
def test_concurrent_near_duplicates_store_at_most_one(client, trial):
    def do(i):
        return submit(client, f"CO{i}", ray(20 + i, 30), 5)

    with ThreadPoolExecutor(max_workers=2) as ex:
        results = list(ex.map(do, range(2)))

    assert sorted(r.status_code for r in results) == [200, 201]
    outcomes = sorted(r.json()["outcome"] for r in results)
    assert outcomes == ["duplicate", "stored"]
    winner = next(r for r in results if r.json()["outcome"] == "stored")
    assert winner.status_code == 201
    assert client.get("/library").json()["image_count"] == 1


# --------------------------------------------------------------------------- #
# Image-number clash while its own review is still pending
# --------------------------------------------------------------------------- #


def test_resubmitting_pending_image_no_returns_existing_token(client):
    submit(client, "A", A_VEC, 0)
    first = submit(client, "P", ray(0, 40), 0)
    assert first.status_code == 200
    token = first.json()["review_token"]

    again = submit(client, "P", ray(0, 40), 5)
    assert again.status_code == 409
    detail = again.json()["detail"]
    assert detail["image_no"] == "P"
    assert detail["review_token"] == token
    # Library unchanged, and the original review is still resumable.
    assert client.get("/library").json()["image_count"] == 1
    resumed = client.post(f"/reviews/{token}/continue", json={"max_readbacks": 5})
    assert resumed.status_code == 200
    assert resumed.json()["outcome"] == "duplicate"


def test_status_codes_reflect_ingestion(client):
    assert submit(client, "A", A_VEC, 0).status_code == 201        # stored
    assert submit(client, "B", Q_VEC, 0).status_code == 201        # stored, zero readbacks
    assert submit(client, "C", ray(0, 40), 1).status_code == 200   # duplicate
    assert submit(client, "D", ray(1, 40), 0).status_code == 200   # pending


def test_stored_review_inserts_exactly_once(client):
    seed_library(client, 3)
    first = submit(client, "Z", near_q(63, 40), 1).json()
    token = first["review_token"]
    final = client.post(f"/reviews/{token}/continue", json={"max_readbacks": 10}).json()
    assert final["outcome"] == "stored"
    before = client.get("/library").json()["image_count"]
    client.post(f"/reviews/{token}/continue", json={"max_readbacks": 10})
    assert client.get("/library").json()["image_count"] == before
