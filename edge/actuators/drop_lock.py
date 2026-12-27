"""The drop mechanism's lock: two named positions of the servo, and a delayed lock.

The Pi decides nothing. The config page or the compute asks for a state, and the newest
request always wins: a lock, an unlock or a hand move of the servo cancels a delayed lock
that has not happened yet. The delay is counted here, so it does not need the page to stay
open or the compute to stay up.

``locked`` is what was last COMMANDED (the servo reports nothing back). It is ``None`` when
unknown: before the first command after a start, and when the arm was moved by hand to
some other angle. Starting the edge does not move the lock.

Commands come from a ``PERSON`` (the config page) or the ``PC`` (any other API caller). The PC
is held to two extra rules, so that a fault there cannot take the mechanism over:

- it is refused altogether while the page's "PC may control the lock" switch is off;
- it may not LOCK within ``PC_LOCK_GAP_S`` of the arm's last movement, which bounds a
  lock/unlock loop. It may always unlock at once: the drop is what the alarm is waiting for.
"""
from __future__ import annotations

import logging
import threading
import time

from edge.actuators.servo import Servo, ServoUnavailable

log = logging.getLogger(__name__)

LOCKED_ANGLE = 90
UNLOCKED_ANGLE = 160

MAX_DELAY_S = 300

PERSON = "person"
PC = "pc"
PC_LOCK_GAP_S = 5.0


class LockRefused(Exception):
    """A PC command the rules above turn down. ``status`` is the HTTP code."""

    def __init__(self, message: str, status: int) -> None:
        super().__init__(message)
        self.status = status


class DropLock:
    def __init__(self, servo: Servo) -> None:
        self._servo = servo
        self._lock = threading.Lock()
        self._pending: "threading.Timer | None" = None
        self._pending_by = PERSON
        self._due = 0.0  # time.monotonic() of the pending lock
        self._moved_at = float("-inf")  # time.monotonic() of the last change of angle
        self._by: "str | None" = None  # who gave the last command that was carried out
        self._pc_allowed = False
        self._failed: "str | None" = None  # why the last delayed lock did not happen

    def status(self) -> dict:
        """``{available, locked, by, lock_in_s, lock_in_by, pc_allowed, error}``.

        ``by`` is who set the current state; ``lock_in_s`` and ``lock_in_by`` (who asked for
        it) are null with no lock pending.
        ``error`` is why there is no servo, or why the last delayed lock failed.
        """
        with self._lock:
            servo = self._servo.status()
            left = max(0.0, self._due - time.monotonic()) if self._pending else None
            pending_by = self._pending_by if self._pending else None
            by, pc_allowed, failed = self._by, self._pc_allowed, self._failed
        return {
            "available": servo["available"],
            "locked": {LOCKED_ANGLE: True, UNLOCKED_ANGLE: False}.get(servo["angle"]),
            "by": by,
            "lock_in_s": None if left is None else round(left, 1),
            "lock_in_by": pending_by,
            "pc_allowed": pc_allowed,
            "error": servo["error"] or failed,
        }

    def allow_pc(self, allowed: bool) -> None:
        """The page's switch. Turning it off also drops a delayed lock the PC asked for."""
        with self._lock:
            self._pc_allowed = allowed
            if not allowed and self._pending_by == PC:
                self._cancel()

    def lock(self, delay_s: float = 0, by: str = PERSON) -> None:
        """Lock now, or after ``delay_s``; until then the mechanism stays as it is.

        Raises ``ValueError`` for a delay out of range, ``ServoUnavailable`` with no servo,
        and ``LockRefused`` for a PC command against the rules.
        """
        if not 0 <= delay_s <= MAX_DELAY_S:
            raise ValueError(f"'delay_s' must be from 0 to {MAX_DELAY_S}")
        with self._lock:
            self._check_pc(by)
            servo = self._servo.status()
            wait = self._moved_at + PC_LOCK_GAP_S - (time.monotonic() + delay_s)
            if by == PC and wait > 0 and servo["angle"] != LOCKED_ANGLE:
                raise LockRefused(
                    f"the lock moved less than {PC_LOCK_GAP_S:g} s ago; lock again in {wait:.1f} s",
                    429,
                )
            if delay_s == 0:
                self._cancel()
                self._move(LOCKED_ANGLE, by)
                return
            if not servo["available"]:  # say so now, not when nobody is looking
                raise ServoUnavailable(servo["error"] or "no servo on this host")
            self._cancel()
            timer = threading.Timer(delay_s, lambda: self._lock_due(timer))
            timer.daemon = True
            self._pending = timer
            self._pending_by = by
            self._failed = None
            self._due = time.monotonic() + delay_s
            timer.start()

    def unlock(self, by: str = PERSON) -> None:
        with self._lock:
            self._check_pc(by)
            self._cancel()
            self._move(UNLOCKED_ANGLE, by)

    def move(self, angle: float) -> None:
        """A person's hand move. Raises as ``Servo.move`` does.

        It cancels a delayed lock only once carried out: a refused angle changes nothing.
        """
        with self._lock:
            self._move(angle, PERSON)
            self._cancel()

    def _check_pc(self, by: str) -> None:
        if by == PC and not self._pc_allowed:
            raise LockRefused("PC control of the lock is switched off on the Pi", 423)

    def _move(self, angle: float, by: str) -> None:
        before = self._servo.status()["angle"]
        self._servo.move(angle)
        self._failed = None
        self._by = by
        if angle != before:
            self._moved_at = time.monotonic()

    def _cancel(self) -> None:
        if self._pending is not None:
            self._pending.cancel()
            self._pending = None

    def _lock_due(self, timer: threading.Timer) -> None:
        with self._lock:
            # Cancelled or replaced while this waited for the lock: an unlock must win.
            if self._pending is not timer:
                return
            self._pending = None
            try:
                self._move(LOCKED_ANGLE, self._pending_by)
            except Exception as e:  # noqa: BLE001 - nobody is waiting: log it, and report it in status
                log.exception("delayed lock failed")
                self._failed = f"the delayed lock failed: {e or e.__class__.__name__}"

    def close(self) -> None:
        """Drop a delayed lock. The servo is its owner's to close."""
        with self._lock:
            self._cancel()
