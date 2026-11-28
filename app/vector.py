"""Vector encoding, the 16-byte digest, and exact Euclidean distance.

The digest is a *safe* pre-filter: it may only reject an image when the true
Euclidean distance is provably greater than the threshold fixed in the
database.  A rejected image therefore can never hide a real duplicate.

Digest layout (exactly 16 bytes, little endian uint16 values):

    bytes  0..13   seven quantised group sums
    bytes 14..15   one quantised L2 norm

The 64 dimensions are split into seven contiguous groups of sizes
``(10, 9, 9, 9, 9, 9, 9)``.  For a group of ``n`` coordinates with sum ``S``,
Cauchy-Schwarz gives ``||u - v||_g >= |S(u) - S(v)| / sqrt(n)``, and the
reverse triangle inequality gives ``||u - v|| >= | ||u|| - ||v|| |``.

Each stored quantity is quantised into a known interval, so two digests yield
a rigorous *lower* bound on the distance between the two original vectors.
If that bound is greater than the threshold, reading the stored vector back is
unnecessary.
"""

from __future__ import annotations

import math
import struct
from typing import Sequence

DIM = 64
INT16_MIN = -32768
INT16_MAX = 32767
VECTOR_BYTES = DIM * 2
DIGEST_BYTES = 16
DIGEST_ALGORITHM = "groupsum-norm-v1"

# Contiguous partition of the 64 coordinates: 10 + 9 * 6 = 64.
GROUP_SIZES: tuple[int, ...] = (10, 9, 9, 9, 9, 9, 9)


def _group_ranges() -> tuple[tuple[int, int], ...]:
    ranges = []
    start = 0
    for size in GROUP_SIZES:
        ranges.append((start, start + size))
        start += size
    assert start == DIM
    return tuple(ranges)


GROUP_RANGES: tuple[tuple[int, int], ...] = _group_ranges()

# Every quantised value is a uint16.  Group sums are offset by the largest
# possible magnitude so that the whole signed range is representable.
GROUP_STEPS: tuple[float, ...] = tuple(
    float(math.ceil((2 * size * 32768) / 65535)) for size in GROUP_SIZES
)

# Maximum possible Euclidean norm of a 64-d int16 vector is 8 * 32768.
MAX_NORM = math.sqrt(DIM) * 32768.0
NORM_STEP = 8.0
NORM_HALF_STEP = NORM_STEP / 2.0


def pack_vector(values: Sequence[int]) -> bytes:
    """Pack exactly 64 signed 16-bit integers as 128 little-endian bytes."""
    if len(values) != DIM:
        raise ValueError(f"feature vector must contain exactly {DIM} values")
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("feature vector values must be integers")
        if value < INT16_MIN or value > INT16_MAX:
            raise ValueError("feature vector values must fit in signed int16")
    return struct.pack("<64h", *values)


def unpack_vector(blob: bytes) -> tuple[int, ...]:
    if len(blob) != VECTOR_BYTES:
        raise ValueError("stored vector has an invalid length")
    return struct.unpack("<64h", blob)


def _quantise(value: float, step: float, offset: float) -> int:
    """Round ``value`` to the nearest uint16 bucket, clamped to [0, 65535]."""
    q = int(round((value + offset) / step))
    return max(0, min(65535, q))


def make_digest(values: Sequence[int]) -> bytes:
    """Return the fixed 16-byte digest of a 64-d int16 feature vector."""
    if len(values) != DIM:
        raise ValueError(f"feature vector must contain exactly {DIM} values")
    quantities: list[int] = []
    for (start, end), step in zip(GROUP_RANGES, GROUP_STEPS):
        group_sum = sum(values[start:end])
        extent = (end - start) * 32768.0
        quantities.append(_quantise(group_sum, step, extent))
    norm = math.sqrt(sum(value * value for value in values))
    quantities.append(_quantise(norm, NORM_STEP, 0.0))
    blob = struct.pack("<8H", *quantities)
    assert len(blob) == DIGEST_BYTES
    return blob


def _interval(
    center: float, half: float, low: float, high: float
) -> tuple[float, float]:
    """Interval of possible true values, clipped to the legal range."""
    return max(low, center - half), min(high, center + half)


def _gap(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Distance between two intervals (zero when they overlap)."""
    return max(0.0, a[0] - b[1], b[0] - a[1])


def digest_lower_bound(query: bytes, stored: bytes) -> float:
    """Rigorous lower bound on the true distance between two digested vectors.

    Only the two 16-byte digests are inspected.  The returned value ``lb``
    guarantees ``distance(query, stored) >= lb``.
    """
    if len(query) != DIGEST_BYTES or len(stored) != DIGEST_BYTES:
        raise ValueError("digest must be exactly 16 bytes")
    q_values = struct.unpack("<8H", query)
    s_values = struct.unpack("<8H", stored)

    lower_sq = 0.0
    for index, ((start, end), step) in enumerate(zip(GROUP_RANGES, GROUP_STEPS)):
        size = end - start
        extent = size * 32768.0
        q_interval = _interval(
            q_values[index] * step - extent, step / 2.0, -extent, extent
        )
        s_interval = _interval(
            s_values[index] * step - extent, step / 2.0, -extent, extent
        )
        gap = _gap(q_interval, s_interval)
        lower_sq += (gap * gap) / size
    group_bound = math.sqrt(lower_sq)

    norm_gap = _gap(
        _interval(q_values[-1] * NORM_STEP, NORM_HALF_STEP, 0.0, MAX_NORM),
        _interval(s_values[-1] * NORM_STEP, NORM_HALF_STEP, 0.0, MAX_NORM),
    )
    return max(group_bound, norm_gap)


def digest_may_be_near(query_digest: bytes, stored_digest: bytes, threshold: float) -> bool:
    """Whether the stored original vector must be read back for an exact check."""
    return digest_lower_bound(query_digest, stored_digest) <= threshold


def exact_distance_sq(values: Sequence[int], other: Sequence[int]) -> int:
    return sum((a - b) * (a - b) for a, b in zip(values, other))


def exact_distance(values: Sequence[int], other: Sequence[int]) -> float:
    return math.sqrt(exact_distance_sq(values, other))


def is_duplicate(
    values: Sequence[int], other: Sequence[int], threshold: float
) -> bool:
    """Exact confirmation using squared integer arithmetic.

    ``distance <= threshold`` is the duplicate rule.  The tiny epsilon only
    absorbs binary floating-point representation error of the threshold.
    """
    limit = threshold * threshold
    sq = exact_distance_sq(values, other)
    return sq <= limit + 1e-9 * max(1.0, limit)
