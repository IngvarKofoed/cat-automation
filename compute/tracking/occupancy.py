"""Is a cat home or out? A fold over its visits and a person's corrections, oldest first.

Always the best answer, with a ``doubt`` when the record does not add up
(docs/specs/2026-12-22-whos-home.md).
"""
from __future__ import annotations

from compute.tracking.direction import BAND, ENTERED, LEFT, NONE

HOME, OUT = "home", "out"
STATES = (HOME, OUT)
CORRECTION = "correction"
MISSED, UNCLEAR, OUTSIDE = "missed_crossing", "unclear_visit", "seen_outside"
UNKNOWN = {"state": None, "since_ts": None, "doubt": None, "doubt_ts": None, "by_hand": False}


def fold(steps) -> "tuple[dict, int]":
    """``(status, n_settling)`` for one cat.

    ``steps`` are ``(ts, what, first, last)``, oldest first, ``ts`` being the time to show: ``what`` is a direction guess with
    its first/last distance from the flap, or ``CORRECTION`` with the state in ``first``.
    ``n_settling`` counts crossings and corrections. With two or more, no older step could
    change the result: the newest sets the state, and only the one before it can raise a doubt.
    """
    st, n = dict(UNKNOWN), 0
    for ts, what, first, last in steps:
        if what == CORRECTION:
            st = {"state": first, "since_ts": ts, "doubt": None, "doubt_ts": None, "by_hand": True}
            n += 1
        elif what in (ENTERED, LEFT):
            state = HOME if what == ENTERED else OUT
            # A crossing already under way when a person said the same thing is that same trip.
            same_trip = st["by_hand"] and ts <= st["since_ts"]
            missed = st["state"] == state and not same_trip
            st = {"state": state, "since_ts": ts, "doubt": MISSED if missed else None,
                  "doubt_ts": ts if missed else None, "by_hand": False}
            n += 1
        elif st["state"] is None:
            continue
        elif what == NONE:
            # The camera sees only outside, so a cat first and last seen out there is out.
            # One seen only at the flap could be on either side.
            if st["state"] == HOME and first > BAND and last > BAND:
                st = {"state": OUT, "since_ts": ts, "doubt": OUTSIDE, "doubt_ts": ts, "by_hand": False}
        else:
            st.update(doubt=UNCLEAR, doubt_ts=ts)
    return st, n
