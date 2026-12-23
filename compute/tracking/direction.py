"""Did a visit go in, out, or neither? Guessed from where the cat was first and last seen.

The camera sits above the flap, so the flap is one edge of the frame (the bottom): a cat first
seen away from it and last seen at it ``entered``, the reverse ``left``. Pure functions over a
visit's counted frames; they know nothing of the store. The replay tool that scores the guess,
the admin Direction page and the user app all call these, so what was scored is what is shown
(docs/specs/2026-12-22-whos-home.md).
"""
from __future__ import annotations

EDGE = "bottom"
BAND = 0.15        # this close to the edge, as a share of the frame, counts as at the flap
NEST_FRAC = 0.8

ENTERED, LEFT, NONE = "entered", "left", "none"
UNSURE_TWO = "unsure (two cats)"
UNSURE_ONE = "unsure (one frame)"
UNSURE_IMG = "unsure (no image)"
UNSURE = (UNSURE_TWO, UNSURE_ONE, UNSURE_IMG)


def edge_distance(box, w: float, h: float, edge: str) -> float:
    """Distance of the box side nearest ``edge`` from that edge, as a fraction of the frame."""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    if edge == "bottom":
        d = 1.0 - y2 / h
    elif edge == "top":
        d = y1 / h
    elif edge == "left":
        d = x1 / w
    elif edge == "right":
        d = 1.0 - x2 / w
    else:
        raise ValueError(f"unknown edge {edge!r}")
    return min(1.0, max(0.0, d))


def _area(b) -> float:
    return max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))


def same_cat(a, b) -> bool:
    """One box nested in the other: the intersection covers >= 80% of the smaller box."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0.0, iw) * max(0.0, ih)
    smaller = min(_area(a), _area(b))
    if smaller <= 0:
        return True   # a degenerate box cannot be a second cat
    return inter >= NEST_FRAC * smaller


def two_cats(boxes) -> bool:
    return any(
        not same_cat(boxes[i], boxes[j])
        for i in range(len(boxes)) for j in range(i + 1, len(boxes))
    )


def _best(boxes):
    return max(boxes, key=lambda b: b[4])


def guess(frames, w: float, h: float, edge: str, band: float):
    """``(guess, first_distance, last_distance)`` over ``frames`` — ``(id, ts, path, boxes)``
    oldest first. Distances are ``None`` when the guess is unsure before they are read."""
    if any(two_cats(f[3]) for f in frames):
        return UNSURE_TWO, None, None
    if len(frames) < 2:
        return UNSURE_ONE, None, None
    first = edge_distance(_best(frames[0][3]), w, h, edge)
    last = edge_distance(_best(frames[-1][3]), w, h, edge)
    in_first, in_last = first <= band, last <= band
    if not in_first and in_last:
        return ENTERED, first, last
    if in_first and not in_last:
        return LEFT, first, last
    return NONE, first, last


def guess_visit(frames, wh: "tuple[int, int] | None", edge: str = EDGE, band: float = BAND):
    """``guess`` for one visit; ``wh`` is its first frame's size, ``None`` when unreadable."""
    if wh is None:
        return UNSURE_IMG, None, None
    return guess(frames, wh[0], wh[1], edge, band)


def jpeg_size(path: str) -> "tuple[int, int] | None":
    """``(W, H)`` from a JPEG's header, without decoding it. ``None`` if missing or not a JPEG."""
    try:
        with open(path, "rb") as fh:
            if fh.read(2) != b"\xff\xd8":
                return None
            while True:
                b = fh.read(1)
                while b and b != b"\xff":
                    b = fh.read(1)
                while b == b"\xff":
                    b = fh.read(1)
                if not b:
                    return None
                marker = b[0]
                if marker == 0x01 or 0xD0 <= marker <= 0xD8:
                    continue                      # markers with no payload
                if marker in (0xD9, 0xDA):
                    return None                   # image data reached with no size seen
                seg = fh.read(2)
                if len(seg) < 2:
                    return None
                n = int.from_bytes(seg, "big")
                if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                    head = fh.read(5)
                    if len(head) < 5:
                        return None
                    h, w = int.from_bytes(head[1:3], "big"), int.from_bytes(head[3:5], "big")
                    return (w, h) if w and h else None
                fh.seek(n - 2, 1)
    except OSError:
        return None
