"""Manual control of one hobby servo (an SG90) for the config UI.

A hardware bring-up tool like ``gpio.py``: it turns the arm to an angle on request and
decides nothing. The servo is OPEN LOOP — it reports nothing back — so ``angle`` is the
last COMMANDED angle, and ``None`` until the first command after a start. Starting the
edge never moves the arm.

The signal is released ``HOLD_S`` after each move. The PWM is software-timed, so holding it
makes an idle SG90 twitch, and an arm pushing against a stop would draw stall current from
a Pi whose supply is already marginal. Released, only gear friction holds the arm.

The pin is GPIO 18 unless ``CAT_EDGE_SERVO_PIN`` names another. GPIO 18-21 are the I2S bus
a WM8960 audio HAT plays through (18 is its bit clock); driving any of them mutes the
speaker, and with it the foreign-cat alarm. So on a host with that sound card those pins
are refused, and the reason is reported, rather than claimed.

This is independent of ``CAT_EDGE_GPIO=0``, which switches off only the relay channels.
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Callable, Protocol

log = logging.getLogger(__name__)

SERVO_PIN_ENV = "CAT_EDGE_SERVO_PIN"
DEFAULT_PIN = 18

# Short of 0 and 180: near the ends an SG90 can jam against its stop and stay there.
MIN_ANGLE = 20
MAX_ANGLE = 160

# Nominal SG90 pulse widths for 0 and 180 degrees. Units vary; if the arm buzzes against
# its stop at an end, narrow the range above.
_PULSE_0_US = 500
_PULSE_180_US = 2400

# How long a move keeps the signal on. An SG90 needs about 0.3-0.5 s for a full sweep.
HOLD_S = 0.8

_I2S_PINS = frozenset({18, 19, 20, 21})
_ASOUND_CARDS = Path("/proc/asound/cards")


class ServoUnavailable(RuntimeError):
    """Raised by ``move()`` when there is no servo signal to drive."""


class ServoBackend(Protocol):
    def write(self, angle: "float | None") -> None:
        """Signal ``angle`` in degrees, or stop signalling on ``None``."""

    def close(self) -> None:
        """Release the pin."""


def pulse_us(angle: float) -> int:
    """The pulse width, in whole microseconds, that signals ``angle``."""
    return round(_PULSE_0_US + (_PULSE_180_US - _PULSE_0_US) * angle / 180)


class LgpioServo:
    """Real backend. ``lgpio`` is imported lazily: it is absent off a Pi.

    Not gpiozero's servo: its lgpio pin cuts the duty cycle to a whole percent, which at
    50 Hz is steps of 200 us (about 19 degrees), always rounded down. ``lgpio`` raises on
    failure, a pin already in use included.
    """

    def __init__(self, pin: int) -> None:
        import lgpio

        self._lgpio = lgpio
        self._pin = pin
        self._handle = lgpio.gpiochip_open(0)
        try:
            lgpio.gpio_claim_output(self._handle, pin, 0)
        except Exception:
            lgpio.gpiochip_close(self._handle)
            raise

    def write(self, angle: "float | None") -> None:
        width = 0 if angle is None else pulse_us(angle)  # 0 stops the pulses
        self._lgpio.tx_servo(self._handle, self._pin, width)

    def close(self) -> None:
        self._lgpio.gpiochip_close(self._handle)


def _wm8960_present() -> bool:
    try:
        return "wm8960" in _ASOUND_CARDS.read_text().lower()
    except OSError:
        return False  # no ALSA here (not Linux)


class Servo:
    """One servo with a pluggable backend; unavailable (with a reason) without one."""

    def __init__(
        self,
        backend_factory: "Callable[[int], ServoBackend]" = LgpioServo,
        audio_hat_present: "Callable[[], bool]" = _wm8960_present,
        hold_s: float = HOLD_S,
    ) -> None:
        self._hold_s = hold_s
        self._lock = threading.Lock()
        self._backend: "ServoBackend | None" = None
        self._timer: "threading.Timer | None" = None
        self._angle: "float | None" = None
        self._error: "str | None" = None
        self._pin: "int | None" = None

        raw = os.environ.get(SERVO_PIN_ENV, "").strip()
        try:
            self._pin = int(raw) if raw else DEFAULT_PIN
        except ValueError:
            self._error = f"{SERVO_PIN_ENV} must be a BCM pin number, not {raw!r}"
            log.warning("servo unavailable: %s", self._error)
            return
        if self._pin in _I2S_PINS and audio_hat_present():
            self._error = (
                f"GPIO {self._pin} is used by the WM8960 sound card, and driving it would "
                f"silence the alarm. Move the servo's signal wire to a free pin, such as "
                f"GPIO 12, and set {SERVO_PIN_ENV} to it."
            )
            log.warning("servo unavailable: %s", self._error)
            return
        try:
            self._backend = backend_factory(self._pin)
        except Exception as e:  # noqa: BLE001 - any import/init failure → unavailable
            self._error = str(e) or e.__class__.__name__
            log.warning("servo unavailable (%s): %s", e.__class__.__name__, e)

    def status(self) -> dict:
        with self._lock:
            return {
                "available": self._backend is not None,
                "pin": self._pin,
                "angle": self._angle,
                "min_angle": MIN_ANGLE,
                "max_angle": MAX_ANGLE,
                "error": self._error,
            }

    def move(self, angle: float) -> None:
        """Turn to ``angle`` degrees, then release the signal after the hold time.

        Raises ``ValueError`` outside the range and ``ServoUnavailable`` with no backend.
        """
        if not MIN_ANGLE <= angle <= MAX_ANGLE:
            raise ValueError(f"'angle' must be from {MIN_ANGLE} to {MAX_ANGLE}")
        with self._lock:
            if self._backend is None:
                raise ServoUnavailable(self._error or "no servo on this host")
            self._backend.write(angle)
            self._angle = angle
            if self._timer is not None:
                self._timer.cancel()
            timer = threading.Timer(self._hold_s, lambda: self._release(timer))
            timer.daemon = True
            self._timer = timer
            timer.start()

    def _release(self, timer: threading.Timer) -> None:
        with self._lock:
            # A newer move may have replaced this timer while it waited for the lock;
            # releasing then would cut that move short.
            if self._timer is not timer or self._backend is None:
                return
            self._timer = None
            self._backend.write(None)

    def close(self) -> None:
        """Release the pin. Safe to call more than once."""
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            if self._backend is not None:
                self._backend.close()
                self._backend = None
                self._error = "servo closed"
