"""Releasing the drop mechanism while the foreign-cat alarm sounds, and locking it again after.

One ``AlarmDrop`` per alarm episode, told of each clip the Pi actually played. The first one
unlocks the mechanism. If it was locked before the alarm (or a delayed lock was already
counting down), each clip also asks the Pi for a delayed lock ``RELOCK_S`` after that clip
ends, replacing the last one, so it locks ``RELOCK_S`` after the final clip.

The PI counts that delay, so a compute that dies mid-alarm still leaves the mechanism locked
again. The end of the alarm sends a lock only when no delayed one was confirmed since the last
unlock (``finish``). The alarm puts back what it found: one that was unlocked, or whose state is
unknown, is not locked.

A person's command during the alarm, a delayed lock included, wins: this then leaves the mechanism alone until the next
alarm. The Pi's own "PC may control the lock" switch is the only on/off (it answers 423);
a second one here could disagree with it.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# How long after the last clip ends the mechanism locks again.
RELOCK_S = 10.0


class _Refused(Exception):
    """The Pi answered a lock command with something other than 200."""


class AlarmDrop:
    def __init__(self, client) -> None:
        self._client = client
        self._relock: "bool | None" = None  # None until it has been unlocked
        # An unlock was sent that a delayed lock must follow, and none is confirmed yet. Set
        # before the send: an unlock whose answer was lost still happened.
        self._owed = False
        self._done = False
        self._released = False  # an unlock was confirmed
        self._error: "str | None" = None

    def clip_played(self, duration_s: float) -> None:
        """Called after each clip the Pi played. Never raises: the alarm must go on."""
        if self._done or not hasattr(self._client, "get_lock"):
            return
        self._guarded(lambda: self._step(duration_s))

    def finish(self) -> None:
        """Called when the alarm ends: ask once more for a lock no clip got confirmed. Never raises."""
        if self._owed and not self._done:
            self._guarded(self._settle)

    def outcome(self) -> dict:
        """What came of it, for the test button: ``{released, relocks, error}``. Neither released
        nor an error means it was found unlocked, so there was nothing to release."""
        return {
            "released": self._released,
            "relocks": bool(self._relock) and not self._owed,
            "error": self._error,
        }

    def _guarded(self, step) -> None:
        try:
            step()
            self._error = None
        except Exception as exc:  # noqa: BLE001 - a refusal or anything transport-shaped
            error = str(exc) or exc.__class__.__name__
            if error != self._error:  # retried every clip; say it once
                logger.warning("alarm could not work the drop mechanism: %s", error)
            self._error = error

    def _step(self, duration_s: float) -> None:
        state = self._client.get_lock()
        if not state.get("available"):
            raise _Refused(f"no lock on the Pi: {state.get('error') or 'unavailable'}")
        locked, counting = state.get("locked"), state.get("lock_in_s") is not None
        if self._relock is None:
            # Found unlocked by our own hand: the unlock whose answer was lost.
            lost_answer = self._owed and state.get("by") == "pc"
            relock = locked is True or counting or lost_answer
            if relock or locked is not False:
                self._owed = self._owed or relock
                self._send(False)
                self._released = True
                logger.info("drop mechanism UNLOCKED for the alarm%s", "; it will lock again" if relock else "")
            self._relock = relock
        elif self._by_person(state):
            self._done = True
            logger.info("drop mechanism moved by hand during the alarm; leaving it alone")
            return
        elif locked is True:
            self._owed = True
            self._send(False)  # it locked again between two clips far apart
        if self._relock:
            self._send(True, delay_s=duration_s + RELOCK_S)
            self._owed = False
        else:
            self._done = True  # unlocked, and to be left so

    def _settle(self) -> None:
        state = self._client.get_lock()
        if state.get("locked") is not True and state.get("lock_in_s") is None and not self._by_person(state):
            self._send(True, delay_s=RELOCK_S)
        self._owed = False

    @staticmethod
    def _by_person(state: dict) -> bool:
        """Whether a person gave the newest command: a move, or a delayed lock still counting
        (which leaves ``by`` as it was). A Pi without ``lock_in_by`` tells only of the moves."""
        return "person" in (state.get("by"), state.get("lock_in_by"))

    def _send(self, locked: bool, delay_s: float = 0) -> None:
        status, body = self._client.set_lock(locked, delay_s)
        if status != 200:
            raise _Refused(body.get("error") or f"Pi answered {status}")
