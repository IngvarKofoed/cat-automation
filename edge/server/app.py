"""Flask app for the edge tier: serve stills/stream, pick a camera, persist config.

The integration hub that ties the capture backends, the background grabber, and
settings together behind one HTTP server. ``/frame`` and ``/stream`` both serve
from the grabber's latest-frame slot (never a direct source read). See
Motion runs in the grabber and is published as a PULL signal (GET /status +
X-Motion stream headers); it does NOT gate frame delivery — /frame and /stream
serve every frame exactly as before. See docs/ARCHITECTURE.md (Camera source,
Config UI), docs/specs/2026-07-07-edge-stream-live-fps.md, and
docs/specs/2026-07-08-edge-motion-detection.md.
"""
from __future__ import annotations

import atexit
import glob
import logging
import os
import platform
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import cv2
from flask import Flask, Response, jsonify, request, send_from_directory

from edge.actuators.drop_lock import PC, PERSON, DropLock, LockRefused
from edge.actuators.gpio import GpioOutputs, GpioUnavailable
from edge.actuators.servo import Servo, ServoUnavailable
from edge.actuators.mic import MicCapture
from edge.actuators.sound import SoundError, SoundPlayer
from edge.capture.base import CaptureError, CaptureSource
from edge.capture.factory import create_source
from edge.clip.transform import crop, rotate
from edge.config.settings import DEFAULTS, load_settings, save_settings
from edge.server.grabber import GrabConfig, Grabber, MotionConfig
from edge.server.metrics import SystemMetrics
from edge.server.night_light import NightLight
from edge.server.watchdog import Watchdog, env_positive_float
from shared import wire
from shared.wire import StreamFrameMeta

SourceFactory = Callable[["int | str"], CaptureSource]

_UI_DIR = Path(__file__).resolve().parent / "ui"

# App version, baked in by edge.sh (which resolves `git describe` once at launch)
# and read here — the server never shells out to git. "unknown" when the bake
# step didn't run (e.g. launched directly, or outside a git checkout).
_VERSION = os.environ.get("CAT_EDGE_VERSION", "unknown")

# How long /frame blocks for the very first frame on a cold boot (out-waiting
# camera warmup) and how long a /stream generator waits between frame checks.
_FIRST_FRAME_WAIT_S = 5.0
_STREAM_WAIT_S = 5.0

# How long a /stream generator keeps looping with nothing sent before it returns
# and sheds its handler. During a camera freeze the generator never writes, so it
# would otherwise never detect the client disconnected — leaking a Werkzeug handler
# thread + FD per compute reconnect until the process dies. Env-overridable.
_STREAM_STALL_EXIT_S = env_positive_float("CAT_EDGE_STREAM_STALL_S", 15.0)


def _coerce_device(device: "int | str") -> "int | str":
    """Validate a device id and coerce an all-digits string to an int.

    Raises ValueError if it is not an int or a non-empty string.
    """
    if isinstance(device, bool):  # bool is an int subclass; reject it explicitly
        raise ValueError("device must be an int or a non-empty string")
    if isinstance(device, int):
        return device
    if isinstance(device, str) and device:
        return int(device) if device.isdigit() else device
    raise ValueError("device must be an int or a non-empty string")


def _valid_rotation(rotation) -> bool:
    """True if `rotation` is one of the accepted clockwise angles."""
    return rotation in (0, 90, 180, 270)


def _valid_clip(clip) -> bool:
    """True if `clip` is None (no crop) or a well-formed normalized rect.

    A rect is {x, y, w, h} with numeric values, 0<=x, 0<=y, w>0, h>0, and the
    box fully inside the frame (x+w<=1, y+h<=1).
    """
    if clip is None:
        return True
    if not isinstance(clip, dict):
        return False
    try:
        x, y, w, h = clip["x"], clip["y"], clip["w"], clip["h"]
    except (KeyError, TypeError):
        return False
    for v in (x, y, w, h):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return False
    return x >= 0 and y >= 0 and w > 0 and h > 0 and x + w <= 1 and y + h <= 1


def _is_number(v) -> bool:
    """True if `v` is a real int/float — bool (an int subclass) is rejected."""
    return not isinstance(v, bool) and isinstance(v, (int, float))


def _is_int(v) -> bool:
    """True if `v` is a real int — bool (an int subclass) is rejected."""
    return isinstance(v, int) and not isinstance(v, bool)


def _valid_fps(fps) -> bool:
    """True if `fps` is a real number (not a bool) in the inclusive range 1..30."""
    return _is_number(fps) and 1 <= fps <= 30


def _valid_focus(focus) -> bool:
    """True if `focus` is None (autofocus) or a real number in [0, 100] dioptres.

    None means continuous autofocus; a number is a manual lens position. The
    camera clamps to its own lens range, so we don't hardcode the exact max —
    the generous 100-dioptre cap only rejects the plainly-wrong (negative, NaN,
    inf, bool, non-number) before it reaches libcamera.
    """
    if focus is None:
        return True
    return _is_number(focus) and 0 <= focus <= 100


# Generous cap on a colour gain, the same posture _valid_focus takes: the camera
# clamps to its own reported range, so this only rejects the plainly-wrong (zero,
# negative, NaN, inf, bool, non-number) before it reaches libcamera. Real red/blue
# gains sit around 1-4; 32 is far above any sensor's usable range.
_AWB_GAIN_MAX = 32.0


def _valid_awb_gains(gains) -> bool:
    """True if `gains` is None (auto WB) or a [red, blue] pair of positive numbers.

    None means continuous auto white balance; a pair locks AWB off at those gains.
    A gain of zero would black out a channel, so the range is exclusive at the
    bottom — unlike focus, where 0 dioptres is the meaningful "infinity".
    """
    if gains is None:
        return True
    if not isinstance(gains, (list, tuple)) or len(gains) != 2:
        return False
    return all(_is_number(g) and 0 < g <= _AWB_GAIN_MAX for g in gains)


def _valid_tuning_file(name) -> bool:
    """True if `name` is None (default tuning) or a plain, path-free filename.

    The value reaches ``Picamera2.load_tuning_file``, which resolves it against
    libcamera's tuning directories. Rejecting separators and ``..`` keeps it a
    NAME rather than a path — not a hard security boundary on a trusted LAN, but
    it stops a stray absolute path from being silently accepted and then failing
    at open time, far from the field that caused it.
    """
    if name is None:
        return True
    if not isinstance(name, str) or not name.strip():
        return False
    return "/" not in name and "\\" not in name and ".." not in name


# Bounds shared by the night-light offset fields (load-time defaulting AND the POST
# validator): integer minutes, generously capped so a fat-finger can't push a
# transition wildly off. NEGATIVE is allowed and shifts the transition the OTHER
# way (lamp on after sunset / off before sunrise — a narrower on-window), so the
# range is symmetric around 0.
_NL_OFFSET_MIN = -240
_NL_OFFSET_MAX = 240


def _valid_night_light(nl) -> bool:
    """True if `nl` is a well-formed ``night_light`` config block.

    Structural check for load-time defaulting (same fail-safe posture as
    fps/focus): a hand-edited or partial block falls back to the default block
    wholesale rather than crash boot or feed the scheduler junk. ``channel`` is
    only checked to be a non-empty string here — the POST path additionally
    validates it against the live GPIO output names (unknown here at load time).
    """
    if not isinstance(nl, dict):
        return False
    try:
        enabled = nl["enabled"]
        channel = nl["channel"]
        before = nl["on_before_sunset_min"]
        after = nl["off_after_sunrise_min"]
        lat = nl["latitude"]
        lon = nl["longitude"]
    except (KeyError, TypeError):
        return False
    return (
        isinstance(enabled, bool)
        and isinstance(channel, str)
        and bool(channel)
        and _is_int(before)
        and _NL_OFFSET_MIN <= before <= _NL_OFFSET_MAX
        and _is_int(after)
        and _NL_OFFSET_MIN <= after <= _NL_OFFSET_MAX
        and _is_number(lat)
        and -90 <= lat <= 90
        and _is_number(lon)
        and -180 <= lon <= 180
    )


# Motion-config keys: (validator, 400 message). One table drives load-time
# defaulting, the POST presence check, per-key validation, and the state
# snapshot, so the six motion keys are handled uniformly with fps/rotation/clip.
# Ranges per docs/specs/2026-07-08-edge-motion-detection.md; bool is rejected
# wherever a number/int is expected (mirrors _valid_fps).
_MOTION_VALIDATORS = {
    "var_threshold": (
        lambda v: _is_number(v) and v > 0,
        "var_threshold must be a number greater than 0",
    ),
    "learning_rate": (
        lambda v: _is_number(v) and 0 <= v <= 1,
        "learning_rate must be a number between 0 and 1",
    ),
    "min_area": (
        lambda v: _is_number(v) and 0 <= v < 1,
        "min_area must be a number in [0, 1)",
    ),
    "max_area_fraction": (
        lambda v: _is_number(v) and 0 < v <= 1,
        "max_area_fraction must be a number in (0, 1]",
    ),
    "persistence": (
        lambda v: _is_int(v) and v >= 1,
        "persistence must be an integer >= 1",
    ),
    "motion_downscale": (
        lambda v: _is_int(v) and 32 <= v <= 640,
        "motion_downscale must be an integer between 32 and 640",
    ),
}

# Every settable config key (for the POST presence check + its error message).
_CONFIG_KEYS = (
    "device", "rotation", "clip", "fps", "focus", "awb_gains", "tuning_file",
    *_MOTION_VALIDATORS,
)


def _encode_jpeg(img) -> "tuple[bool, bytes]":
    """Encode a BGR frame as JPEG q90; return (ok, bytes) — bytes empty on failure."""
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return ok, (buf.tobytes() if ok else b"")


def _frame_is_stale(snap, fps) -> bool:
    """True if the slot's frame is older than the freshness budget for ``fps``.

    Catches a silently-frozen frame from a wedged camera. The delta is monotonic
    (the Pi has no RTC, so an NTP step after boot must not make a fresh frame read
    as stale), and the 2 s floor keeps fast tests from flaking. Shared by /frame
    and /status so both derive liveness from one rule.
    """
    stale_ms = max(2000, round(8000 / fps))
    return (time.monotonic() - snap.mono) * 1000 > stale_ms


def _list_v4l2_cameras() -> "list[dict]":
    """USB/UVC and other V4L2 capture nodes on Linux."""
    return [{"device": path, "label": path} for path in sorted(glob.glob("/dev/video*"))]


def _list_csi_cameras() -> "list[dict]":
    """Pi CSI cameras detected via Picamera2, or [] if unavailable (not a Pi)."""
    try:
        from picamera2 import Picamera2

        infos = Picamera2.global_camera_info()
    except Exception:  # noqa: BLE001 - picamera2 absent / not a Pi / libcamera error
        return []
    entries = []
    for i, info in enumerate(infos):
        model = info.get("Model", "camera") if isinstance(info, dict) else "camera"
        entries.append({"device": f"csi:{i}", "label": f"Pi Camera CSI {i} ({model})"})
    return entries


def _enumerate_cameras() -> "list[dict]":
    """Selectable cameras for this host — OS-specific (see the MVP spec)."""
    system = platform.system()
    if system == "Darwin":
        return [{"device": 0, "label": "Built-in webcam (0)"}]
    if system == "Linux":
        # CSI first — it's the intended door camera when present.
        return _list_csi_cameras() + _list_v4l2_cameras()
    return []


def create_app(
    source_factory: "SourceFactory | None" = None,
    start_grabber: bool = True,
    start_watchdog: bool = True,
    start_scheduler: bool = True,
    gpio: "GpioOutputs | None" = None,
    sound: "SoundPlayer | None" = None,
    servo: "Servo | None" = None,
    mic: "MicCapture | None" = None,
) -> Flask:
    """Build the Flask app.

    ``source_factory`` maps a device id to a CaptureSource; it defaults to
    ``OpenCVCaptureSource``. It is the injection seam: tests pass
    ``FakeCaptureSource`` so ``/frame`` and ``POST /api/config`` work with no
    camera. No camera is opened here — the OpenCV source opens lazily on first
    read.

    ``start_grabber`` controls the background grab loop: it starts by default,
    but tests pass ``False`` and drive ``app.grabber.grab_once()`` to populate
    the slot deterministically without a free-spinning thread.

    ``start_watchdog`` (default True) starts the grab-stall watchdog alongside the
    grabber; its default action is ``os._exit`` on a frozen slot, so an integration
    test that runs the real app with a *live* grabber passes ``False`` to avoid
    arming a process-killer inside the test runner. No-op when ``start_grabber`` is
    False (the watchdog is meaningless without a running loop).

    ``start_scheduler`` (default True) starts the autonomous night-light scheduler
    (``edge/server/night_light.py``) alongside the app — a daemon thread that drives
    a GPIO channel on an astronomical clock. Tests pass ``False`` to avoid a
    free-spinning thread; the scheduler self-gates per tick (disabled config, or no
    GPIO backend → no-op), so it is safe to run everywhere. Always app-owned.

    ``gpio`` is the manual GPIO-output driver for the config UI's HIGH/LOW
    switches; it defaults to a real ``GpioOutputs`` (which reports unavailable
    off a Pi). Tests inject one wired to a fake backend. An app-owned default is
    closed at exit; an injected one is the caller's to manage. The night-light
    scheduler drives the same ``gpio`` instance.

    ``sound`` is the speaker's clip player (``edge/actuators/sound.py``); it defaults
    to a real ``SoundPlayer`` over the shipped clips (which reports unavailable where
    there is no ``aplay``). Tests inject one built on a fake runner. Either way the
    persisted ``sound_enabled`` switch is pushed into it here, and an app-owned default
    is closed at exit (stopping a clip mid-play) like ``gpio``.

    ``mic`` is the microphone capture (``edge/actuators/mic.py``) behind ``GET /audio`` and
    ``GET /api/mic``. Defaults to a real ``MicCapture``, app-owned: started only with the live
    grabber (``start_grabber=True``, so tests never spawn ``arecord``) and stopped at exit.
    An injected one is the caller's to start and stop.

    ``servo`` is the config UI's manual servo (``edge/actuators/servo.py``), owned and
    closed by the same rule.
    """
    factory: SourceFactory = source_factory or create_source

    app = Flask(__name__)

    # The current-source slot: source + its device id + transform/fps config,
    # guarded by one lock. The grabber snapshots (source, fps) under it each
    # iteration; POST /api/config swaps under it; the serving routes snapshot
    # rotation/clip/fps under it.
    lock = threading.Lock()
    settings = load_settings()
    try:
        device = _coerce_device(settings["device"])
    except (ValueError, TypeError):
        # A hand-edited settings.json may hold a parseable-but-invalid device
        # (null, "", a float). Fall back to the default rather than crash boot.
        device = _coerce_device(DEFAULTS["device"])
    # fps has no fail-safe transform like rotation/clip, and /frame's staleness
    # check divides by it, so an invalid stored fps falls back to the default
    # rather than crashing a request or the grab loop.
    fps = settings["fps"] if _valid_fps(settings["fps"]) else DEFAULTS["fps"]
    # focus flows straight to libcamera (no fail-safe transform), so an invalid
    # stored value falls back to the default (None = continuous autofocus).
    focus = settings["focus"] if _valid_focus(settings["focus"]) else DEFAULTS["focus"]
    # Same fail-safe posture for the two colour settings: both flow straight to
    # libcamera, so an invalid stored value degrades to the default (auto WB /
    # default tuning) rather than reaching the driver.
    awb_gains = (
        settings["awb_gains"] if _valid_awb_gains(settings["awb_gains"]) else DEFAULTS["awb_gains"]
    )
    # Normalized to a tuple so the live state, the source, and the persisted config
    # agree on shape — JSON round-trips it as a list, the source wants a pair.
    awb_gains = None if awb_gains is None else (float(awb_gains[0]), float(awb_gains[1]))
    tuning_file = (
        settings["tuning_file"] if _valid_tuning_file(settings["tuning_file"])
        else DEFAULTS["tuning_file"]
    )
    # rotation/clip need no validation at load: the transform functions are
    # fail-safe, so a bad stored value degrades to 0°/full-frame at render time.
    state = {
        "source": factory(device),
        "device": device,
        "rotation": settings["rotation"],
        "clip": settings["clip"],
        "fps": fps,
        "focus": focus,
        "awb_gains": awb_gains,
        "tuning_file": tuning_file,
    }
    # Motion params: like fps they flow into compute (MOG2/decision rule) with no
    # fail-safe transform, so an invalid stored value falls back to the default.
    for key, (validator, _msg) in _MOTION_VALIDATORS.items():
        state[key] = settings[key] if validator(settings[key]) else DEFAULTS[key]
    # night_light feeds the scheduler thread (which drives GPIO), so a malformed
    # stored block falls back to the default block wholesale — same fail-safe
    # posture as fps/focus/motion. Copied so the persisted default can't be
    # mutated through the live state.
    state["night_light"] = (
        dict(settings["night_light"])
        if _valid_night_light(settings["night_light"])
        else dict(DEFAULTS["night_light"])
    )
    # The speaker's local switch. A hand-edited non-bool falls back to the default
    # (enabled) — the compute's own switch, off by default, is the real opt-in.
    state["sound_enabled"] = (
        settings["sound_enabled"]
        if isinstance(settings["sound_enabled"], bool)
        else DEFAULTS["sound_enabled"]
    )
    # Only a real `true` lets the PC move the lock; anything else reads as off.
    state["lock_pc_allowed"] = settings["lock_pc_allowed"] is True
    # Push the persisted focus onto the source. A no-op on non-focus backends;
    # on the CSI backend it's applied when the camera opens (see set_focus).
    state["source"].set_focus(focus)
    # Tuning file BEFORE white balance: it is a construction-time choice, so
    # setting it tears the camera down, and gains pushed first would be discarded
    # with it. Both are no-ops on backends without the capability.
    state["source"].set_tuning_file(tuning_file)
    state["source"].set_awb(awb_gains)

    def _config_snapshot_locked() -> dict:
        """The COMPLETE persisted-config dict built from live state.

        Caller must hold ``lock``. One assembly point for every path that emits or
        persists the whole config (``GET /api/config``, the autofocus persist
        path): ``save_settings`` overwrites the file wholesale, so a partial dict
        would wipe keys — routing through one helper stops a future key from being
        dropped by a stale hand-rolled copy.
        """
        cfg = {
            "device": state["device"],
            "rotation": state["rotation"],
            "clip": state["clip"],
            "fps": state["fps"],
            "focus": state["focus"],
            # Emitted as a list: it round-trips through JSON either way, and a list
            # keeps the persisted file and the API response the same shape.
            "awb_gains": None if state["awb_gains"] is None else list(state["awb_gains"]),
            "tuning_file": state["tuning_file"],
        }
        for key in _MOTION_VALIDATORS:
            cfg[key] = state[key]
        # Nested block; copied so the returned/persisted dict can't alias (and be
        # mutated through) the live state. Carried here so every whole-config write
        # (save_settings overwrites wholesale) preserves it — a camera-only POST can
        # never wipe the schedule. Edited only via POST /api/night-light.
        cfg["night_light"] = dict(state["night_light"])
        # Same carry for the speaker switch: edited only via POST /api/sound, preserved
        # through every wholesale rewrite.
        cfg["sound_enabled"] = state["sound_enabled"]
        cfg["lock_pc_allowed"] = state["lock_pc_allowed"]  # likewise, POST /api/lock/pc
        return cfg

    def read_config() -> GrabConfig:
        # Hand the grabber the current source + pacing + transform + motion params
        # under the lock; it releases the lock before calling source.read(), so
        # grabs never block config reads or a device swap.
        with lock:
            return GrabConfig(
                source=state["source"],
                fps=state["fps"],
                rotation=state["rotation"],
                clip=state["clip"],
                motion=MotionConfig(
                    var_threshold=state["var_threshold"],
                    learning_rate=state["learning_rate"],
                    min_area=state["min_area"],
                    max_area_fraction=state["max_area_fraction"],
                    persistence=state["persistence"],
                    downscale=state["motion_downscale"],
                ),
            )

    grabber = Grabber(read_config)
    app.grabber = grabber
    # The watchdog runs only alongside a live grab loop (never under the
    # start_grabber=False test drivers). It reads grabber.is_running(), so stopping
    # the grabber disarms it — no caller is surprised by a stray os._exit. atexit
    # stops both cleanly on a normal exit (Ctrl-C); a watchdog-forced os._exit
    # intentionally skips atexit (immediate teardown of a wedged process).
    watchdog: "Watchdog | None" = None
    if start_grabber:
        grabber.start()
    if start_grabber and start_watchdog:
        watchdog = Watchdog(grabber)
        watchdog.start()
        atexit.register(grabber.stop)
        atexit.register(watchdog.stop)
    app.watchdog = watchdog

    # Manual GPIO outputs (light + spare relay). An app-owned default is closed
    # on exit; an injected one (tests) is left to the caller. atexit runs before
    # interpreter teardown so the pins release cleanly on Ctrl-C / systemd stop.
    gpio_owned = gpio is None
    gpio = gpio if gpio is not None else GpioOutputs()
    app.gpio = gpio
    if gpio_owned:
        atexit.register(gpio.close)

    # The speaker's clip player. Same ownership rule as gpio: an app-owned default is
    # closed at exit (which also stops a clip mid-play); an injected one is the caller's.
    sound_owned = sound is None
    sound = sound if sound is not None else SoundPlayer()
    sound.set_enabled(state["sound_enabled"])
    app.sound = sound
    if sound_owned:
        atexit.register(sound.close)

    # The microphone. Same ownership rule; an owned default only runs with the live grabber.
    mic_owned = mic is None
    mic = mic if mic is not None else MicCapture()
    app.mic = mic
    if mic_owned and start_grabber:
        mic.start()
        atexit.register(mic.stop)

    # The manual servo. Same ownership rule again.
    servo_owned = servo is None
    servo = servo if servo is not None else Servo()
    app.servo = servo
    if servo_owned:
        atexit.register(servo.close)

    # The drop mechanism's lock is two positions of that servo, plus a delayed lock. Every servo move
    # goes through it, so the newest command always cancels a pending one.
    drop_lock = DropLock(servo)
    drop_lock.allow_pc(state["lock_pc_allowed"])
    app.drop_lock = drop_lock
    atexit.register(drop_lock.close)

    def read_night_light() -> dict:
        # The live night_light config, snapshotted under the lock, handed to the
        # scheduler each tick (like Grabber(read_config)) so a UI enable/offset
        # change takes effect on the next poll with no thread restart.
        with lock:
            return dict(state["night_light"])

    # The autonomous night-light scheduler drives the SAME gpio instance as the
    # manual switches. The thread starts regardless of `enabled` — it self-gates per
    # tick — so a UI toggle needs no restart. Always app-owned; stopped at exit.
    night_light = NightLight(gpio, read_night_light)
    app.night_light = night_light
    if start_scheduler:
        night_light.start()
        atexit.register(night_light.stop)

    def _night_light_payload() -> dict:
        # Shared GET/POST response shape: the live config block + hardware
        # availability + a schedule snapshot (or null status when disabled /
        # uncomputable). One builder so the two endpoints can't diverge.
        with lock:
            cfg = dict(state["night_light"])
        cfg["available"] = gpio.available
        cfg["status"] = night_light.status(datetime.now(timezone.utc))
        return cfg

    # One instance closed over by /status: it owns the CPU window/delta state, so
    # a per-request instance would reset that state and never yield a CPU reading.
    metrics = SystemMetrics()

    def _render(snap, raw: bool = False, overlay: bool = False) -> "tuple[bool, bytes]":
        # The single transform+encode boundary shared by /frame and /stream:
        # rotate, then crop unless raw, then JPEG-encode the raw slot frame with
        # the current config. One place so the still and the stream can't silently
        # diverge on quality/color/crop rules.
        with lock:
            rotation, clip = state["rotation"], state["clip"]
        img = rotate(snap.frame, rotation)
        if not raw:
            img = crop(img, clip)
        if overlay and not raw and snap.bbox is not None:
            # Draw the motion bbox onto the served frame for the config UI (an
            # <img> can't read multipart headers). Copy first: img may alias the
            # shared slot frame (rotation 0 + no clip return the raw frame/a view
            # of it), and cv2.rectangle mutates in place. bbox is normalized to
            # the ROI, i.e. to exactly this rotated+cropped img.
            img = img.copy()
            h, w = img.shape[:2]
            bx, by, bw, bh = snap.bbox
            x0, y0 = int(round(bx * w)), int(round(by * h))
            x1, y1 = int(round((bx + bw) * w)), int(round((by + bh) * h))
            cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 2)
        return _encode_jpeg(img)

    def _build_part(snap, overlay: bool = False) -> "bytes | None":
        # Encode the (cropped) slot frame and frame it as one multipart part.
        # None if encoding fails. The wire format — boundary, Content-*, and the
        # X-* pull-signal headers — is serialized through shared.wire so the edge
        # and the compute-side parser bind to one definition and cannot desync
        # (X-Motion always; X-Bbox only while motion is active; X-Area always).
        ok, data = _render(snap, overlay=overlay)
        if not ok:
            return None
        meta = StreamFrameMeta(
            frame_id=snap.frame_id,
            ts=snap.ts,
            motion=snap.motion,
            bbox=snap.bbox,
            area=snap.area,
        )
        return wire.format_part_headers(meta, len(data)) + data + b"\r\n"

    @app.get("/")
    def index():
        return send_from_directory(_UI_DIR, "index.html")

    @app.get("/frame")
    def frame():
        # raw is on when the param is present and truthy: raw preview skips the
        # crop (oriented but uncropped) so the UI can drag the ROI on it.
        raw = request.args.get("raw") not in (None, "", "0", "false")
        # overlay draws the motion bbox onto the frame (ignored when raw). /frame
        # carries NO motion headers — poll /status for the pull signal.
        overlay = request.args.get("overlay") not in (None, "", "0", "false")
        # Serve the grabber's latest frame, not a fresh read. Wait only on a true
        # cold boot (no frame yet AND no error reported) to out-wait camera warmup
        # without hanging on a hard failure.
        snap = grabber.snapshot()
        if snap.frame is None and snap.last_error is None:
            snap = grabber.wait_first(timeout=_FIRST_FRAME_WAIT_S)
        with lock:
            cur_fps = state["fps"]
        # A single dropped grab must NOT 503 while a fresh frame still sits in the
        # slot — USB cameras drop reads routinely and the grabber self-heals on the
        # next tick. last_error alone isn't fatal; only the absence of a usable,
        # non-stale frame is.
        if snap.frame is None:
            return jsonify(error=snap.last_error or "no frame available"), 503
        # Reject a silently-frozen frame: a wedged camera stops advancing (shared
        # freshness rule with /status; monotonic, not wall-clock — see helper).
        if _frame_is_stale(snap, cur_fps):
            return jsonify(error=snap.last_error or "frame stale"), 503
        ok, data = _render(snap, raw=raw, overlay=overlay)
        if not ok:
            return jsonify(error="failed to encode frame"), 500
        resp = app.response_class(data, mimetype="image/jpeg")
        # Same frame-identity headers as /stream's parts, so a client polling
        # /frame can order and dedupe stills (per CHANGELOG #9).
        resp.headers["X-Frame-Id"] = str(snap.frame_id)
        resp.headers["X-Timestamp"] = str(snap.ts)
        return resp

    @app.get("/stream")
    def stream():
        # Continuous MJPEG over HTTP. Pacing comes from the grabber: the
        # generator blocks until frame_id advances, so idle clients don't
        # busy-loop and the cadence is the configured fps. overlay is read here
        # (in the request context) since the generator runs outside it.
        overlay = request.args.get("overlay") not in (None, "", "0", "false")

        def gen():
            last_sent_id = 0
            last_sent_mono = time.monotonic()
            try:
                snap = grabber.snapshot()
                if snap.frame_id > 0:
                    part = _build_part(snap, overlay=overlay)
                    if part is not None:
                        last_sent_id = snap.frame_id
                        last_sent_mono = time.monotonic()
                        yield part
                while True:
                    snap = grabber.wait_next(last_sent_id, timeout=_STREAM_WAIT_S)
                    if snap.frame_id > last_sent_id and snap.frame is not None:
                        part = _build_part(snap, overlay=overlay)
                        # Advance last_sent_id even when encoding fails, so a frame
                        # that repeatedly fails to encode makes us wait for the NEXT
                        # frame rather than busy-spin re-processing this one. Only a
                        # real send moves last_sent_mono (the stall clock).
                        last_sent_id = snap.frame_id
                        if part is not None:
                            last_sent_mono = time.monotonic()
                            yield part
                    # Unconditional (not elif): shed this handler after
                    # _STREAM_STALL_EXIT_S with nothing sent — a frozen grabber, or
                    # a frame that keeps failing to encode. Nothing is written
                    # during a freeze, so without this the generator loops forever
                    # and never notices the client left (a thread + FD leak).
                    if time.monotonic() - last_sent_mono > _STREAM_STALL_EXIT_S:
                        return
            except (GeneratorExit, OSError):
                # Client disconnected (Live toggled off, or the PC dropped the
                # stream): end quietly rather than surfacing a broken-pipe
                # traceback in the server log. BrokenPipe/ConnectionReset are
                # OSError subclasses; GeneratorExit fires when the response closes.
                return

        # Boundary token sourced from shared.wire so this mimetype declaration and
        # the per-part "--<boundary>" separator can never desync.
        return Response(
            gen(),
            mimetype=f"multipart/x-mixed-replace; boundary={wire.BOUNDARY}",
        )

    @app.get("/status")
    def status():
        # The pullable motion + camera-health snapshot (see the motion spec). A
        # plain snapshot, no waiting; a client correlates it to stream frames by
        # frame_id. camera_ok = no error AND a fresh (non-stale) frame, using the
        # same monotonic staleness rule as /frame (the Pi has no RTC).
        snap = grabber.snapshot()
        with lock:
            cur_fps = state["fps"]
        camera_ok = (
            snap.last_error is None
            and snap.frame is not None
            and not _frame_is_stale(snap, cur_fps)
        )
        # Key names come from shared.wire so /status and the compute-side parser
        # bind to one field-name definition and cannot desync.
        return jsonify({
            wire.FIELD_FRAME_ID: snap.frame_id,
            wire.FIELD_TS: snap.ts,
            wire.FIELD_MOTION: snap.motion,
            wire.FIELD_BBOX: list(snap.bbox) if snap.bbox is not None else None,
            wire.FIELD_AREA: snap.area,
            wire.FIELD_CAMERA_OK: camera_ok,
            wire.FIELD_LAST_ERROR: snap.last_error,
            wire.FIELD_VERSION: _VERSION,
            # Host CPU/mem load, or None if psutil is unavailable/read fails; owns
            # its own state so it needs no app lock (don't move inside `with lock`).
            wire.FIELD_SYSTEM: metrics.sample(),
        })

    @app.post("/api/motion/reset")
    def motion_reset():
        # Manual "Relearn background" from the config UI: drop the MOG2 model so
        # the next grab relearns the scene from scratch.
        grabber.reset_motion()
        return jsonify(ok=True)

    @app.get("/api/capabilities")
    def capabilities():
        # What the ACTIVE source can do, so the config UI shows only the controls
        # that apply (per ARCHITECTURE.md's capability-driven UI). Today: focus —
        # {"min","max"} dioptres on a Module 3, or null on a fixed-focus/USB cam.
        with lock:
            source = state["source"]
        # `awb`: {"min","max"} colour-gain range where the white balance is
        # settable, or null — so the AWB panel appears on the same
        # capability-driven basis the focus slider does.
        return jsonify(
            focus=source.focus_capabilities(),
            awb=source.awb_capabilities(),
        )

    @app.post("/api/focus/autofocus")
    def autofocus():
        # "Autofocus once" from the config UI: run one AF cycle, lock manual focus
        # at the result, and persist it as the new focus so it survives a restart
        # (a fixed door scene wants a stable locked lens, not perpetual hunting).
        with lock:
            source = state["source"]
        try:
            lens = source.autofocus_once()
        except CaptureError as e:
            return jsonify(error=str(e)), 503
        if lens is None:
            return jsonify(error="active camera has no controllable focus"), 422
        # Persist the full config with the found focus (save_settings overwrites
        # the whole file, so it must get every key — one assembly point).
        with lock:
            next_config = _config_snapshot_locked()
            next_config["focus"] = lens
        try:
            save_settings(next_config)
        except OSError as e:
            return jsonify(error=f"failed to persist focus: {e}"), 500
        with lock:
            state["focus"] = lens
        return jsonify(focus=lens)

    @app.post("/api/awb/lock")
    def awb_lock():
        # "Lock white balance" from the config UI, the exact shape of the autofocus
        # route above: let AWB converge, lock the gains it found, and persist them
        # so the lock survives a restart. A fixed door scene wants a stable colour
        # transform — a drifting one moves the day/night colourfulness statistic and
        # smears the day colour cue (docs/NOIR_SWAP.md item 1).
        with lock:
            source = state["source"]
        try:
            gains = source.awb_lock_once()
        except CaptureError as e:
            return jsonify(error=str(e)), 503
        if gains is None:
            return jsonify(error="active camera has no controllable white balance"), 422
        pair = [float(gains[0]), float(gains[1])]
        with lock:
            next_config = _config_snapshot_locked()
            next_config["awb_gains"] = pair
        try:
            save_settings(next_config)
        except OSError as e:
            return jsonify(error=f"failed to persist white balance: {e}"), 500
        with lock:
            state["awb_gains"] = (pair[0], pair[1])
        return jsonify(awb_gains=pair)

    @app.get("/api/config")
    def get_config():
        with lock:
            return jsonify(_config_snapshot_locked())

    @app.post("/api/config")
    def set_config():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            # Missing, non-JSON, or valid-but-non-object body (5, "x", [] …):
            # treat as empty so it becomes a clean 400, not a 500.
            body = {}
        if not any(k in body for k in _CONFIG_KEYS):
            return jsonify(
                error="config must set at least one of " + ", ".join(_CONFIG_KEYS)
            ), 400

        # Validate every present field BEFORE any camera work; 400 on the first bad
        # one. device is now optional (the UI sends rotation-only / clip-only POSTs).
        device = None
        if "device" in body:
            try:
                device = _coerce_device(body["device"])
            except (ValueError, TypeError):
                return jsonify(error="device must be an int or a non-empty string"), 400
        if "rotation" in body and not _valid_rotation(body["rotation"]):
            return jsonify(error="rotation must be one of 0, 90, 180, 270"), 400
        if "clip" in body and not _valid_clip(body["clip"]):
            return jsonify(error="clip must be null or a normalized rect within the frame"), 400
        if "fps" in body and not _valid_fps(body["fps"]):
            return jsonify(error="fps must be a number between 1 and 30"), 400
        if "focus" in body and not _valid_focus(body["focus"]):
            return jsonify(error="focus must be null or a number in [0, 100] dioptres"), 400
        if "awb_gains" in body and not _valid_awb_gains(body["awb_gains"]):
            return jsonify(
                error="awb_gains must be null or a [red, blue] pair of numbers in (0, 32]"
            ), 400
        if "tuning_file" in body and not _valid_tuning_file(body["tuning_file"]):
            return jsonify(
                error="tuning_file must be null or a filename without path separators"
            ), 400
        for key, (validator, msg) in _MOTION_VALIDATORS.items():
            if key in body and not validator(body[key]):
                return jsonify(error=msg), 400

        # Cross-field: min_area must stay below max_area_fraction, or the locality
        # gate (min <= area <= max) can never be satisfied and motion is silently
        # impossible. Check the EFFECTIVE values (a partial POST merges with the
        # live state) here — before any camera work — so a bad pair can't leak an
        # opened candidate source.
        eff_min = body["min_area"] if "min_area" in body else state["min_area"]
        eff_max = (
            body["max_area_fraction"]
            if "max_area_fraction" in body
            else state["max_area_fraction"]
        )
        if eff_min >= eff_max:
            return jsonify(error="min_area must be less than max_area_fraction"), 400

        # Snapshot the current config to overlay the present fields onto and to
        # detect whether the device actually changes.
        cur_device = state["device"]
        cur_rotation = state["rotation"]
        cur_clip = state["clip"]
        cur_fps = state["fps"]
        cur_focus = state["focus"]
        cur_awb = state["awb_gains"]
        cur_tuning = state["tuning_file"]

        # Build+validate a new source only when the device changes (a real open is
        # slow, so do it OUTSIDE the lock).
        device_changed = "device" in body and device != cur_device
        candidate = None
        if device_changed:
            candidate = factory(device)
            try:
                candidate.read()
            except CaptureError as e:
                candidate.close()
                # 4xx (not /frame's 503): the client picked a device that doesn't
                # work, distinct from a previously-working camera failing at read
                # time. Per docs/specs/2026-07-07-edge-stills-mvp.md.
                return jsonify(error=str(e)), 422

        # Assemble the COMPLETE next config from the current state overlaid with the
        # present fields, and persist it BEFORE swapping. save_settings overwrites
        # the whole file, so it must get the full dict — a single key would wipe the
        # others (e.g. changing the camera would erase a saved ROI/rotation). If the
        # write fails, the live source and the saved config still agree (unchanged).
        next_config = {
            "device": device if "device" in body else cur_device,
            "rotation": body["rotation"] if "rotation" in body else cur_rotation,
            "clip": body["clip"] if "clip" in body else cur_clip,
            "fps": body["fps"] if "fps" in body else cur_fps,
            "focus": body["focus"] if "focus" in body else cur_focus,
            # Persisted as a list (JSON has no tuple); the live state below keeps the
            # tuple the source contract wants, so the two never drift in shape.
            "awb_gains": (
                list(body["awb_gains"]) if body.get("awb_gains") is not None
                else None if "awb_gains" in body
                else (list(cur_awb) if cur_awb is not None else None)
            ),
            "tuning_file": body["tuning_file"] if "tuning_file" in body else cur_tuning,
            # Carried from live state (this endpoint never edits it) so a camera POST
            # preserves the schedule through the wholesale file rewrite. Edited only
            # via POST /api/night-light. Copied to avoid aliasing the live state.
            "night_light": dict(state["night_light"]),
            # Carried likewise (edited only via POST /api/sound).
            "sound_enabled": state["sound_enabled"],
            # And this one, via POST /api/lock/pc.
            "lock_pc_allowed": state["lock_pc_allowed"],
        }
        for key in _MOTION_VALIDATORS:
            next_config[key] = body[key] if key in body else state[key]
        try:
            save_settings(next_config)
        except OSError as e:
            if candidate is not None:
                candidate.close()
            return jsonify(error=f"failed to persist config: {e}"), 500

        # A device/rotation/clip change re-draws the ROI the MOG2 model is tied to,
        # so relearn from scratch; else new pixels compare against a stale model and
        # burst false motion. Computed before the swap; the reset itself runs after.
        roi_changed = (
            device_changed
            or ("rotation" in body and body["rotation"] != cur_rotation)
            or ("clip" in body and body["clip"] != cur_clip)
        )

        # New-before-close: a fast pointer swap under the lock (only if the device
        # changed), plus the transform/fps/motion params; then close the old source
        # outside it. fps, rotation/clip, and the motion params are picked up live by
        # the grabber and the serving routes on their next lock-guarded read.
        with lock:
            old = None
            if device_changed:
                old = state["source"]
                state["source"] = candidate
                state["device"] = device
            state["rotation"] = next_config["rotation"]
            state["clip"] = next_config["clip"]
            state["fps"] = next_config["fps"]
            state["focus"] = next_config["focus"]
            nxt_awb = next_config["awb_gains"]
            state["awb_gains"] = None if nxt_awb is None else (float(nxt_awb[0]), float(nxt_awb[1]))
            state["tuning_file"] = next_config["tuning_file"]
            for key in _MOTION_VALIDATORS:
                state[key] = next_config[key]
            new_source = state["source"]
        if old is not None:
            old.close()
        # Apply focus outside the lock (set_focus does live libcamera I/O). Needed
        # when focus changed, and when the device changed (the new source hasn't
        # had the persisted focus pushed to it yet). A no-op on non-focus backends.
        focus_changed = "focus" in body and next_config["focus"] != cur_focus
        if device_changed or focus_changed:
            new_source.set_focus(next_config["focus"])
        # Tuning file BEFORE white balance, same ordering as boot: changing it tears
        # the camera down, which would discard gains pushed first.
        tuning_changed = "tuning_file" in body and next_config["tuning_file"] != cur_tuning
        if device_changed or tuning_changed:
            new_source.set_tuning_file(next_config["tuning_file"])
        awb_changed = "awb_gains" in body and state["awb_gains"] != cur_awb
        if device_changed or tuning_changed or awb_changed:
            # Re-pushed after a tuning change too: the teardown dropped the camera,
            # and a reopen must not silently revert a locked white balance to auto.
            new_source.set_awb(state["awb_gains"])
        if roi_changed:
            # Relearn the background against the new ROI (safe before grab_once,
            # which recomputes motion from the fresh model).
            grabber.reset_motion()
        if device_changed:
            # Publish a frame from the NEW device now, so /frame (which serves the
            # slot) doesn't hand back the previous camera's cached frame until the
            # background grabber next advances.
            grabber.grab_once()
        return jsonify(next_config)

    @app.get("/api/cameras")
    def cameras():
        return jsonify(cameras=_enumerate_cameras())

    @app.get("/api/gpio")
    def gpio_state():
        # The manual GPIO switches for the config UI. `available` is false off a
        # Pi (no gpiozero) — the UI disables the switches rather than lie.
        return jsonify(available=gpio.available, outputs=gpio.outputs())

    @app.post("/api/gpio/<name>")
    def gpio_set(name):
        # Drive one named output HIGH/LOW. Body: {"high": bool}. Raw pin level —
        # the caller maps level→relay behavior at the wiring (see actuators/gpio).
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or "high" not in body:
            return jsonify(error="body must be an object with a boolean 'high'"), 400
        high = body["high"]
        if not isinstance(high, bool):
            return jsonify(error="'high' must be a boolean"), 400
        try:
            gpio.set(name, high)
        except KeyError:
            return jsonify(error=f"unknown gpio output: {name}"), 404
        except GpioUnavailable as e:
            # No backend to drive the pin (not a Pi, or gpiozero missing/blocked).
            return jsonify(error=str(e)), 503
        return jsonify(available=gpio.available, outputs=gpio.outputs())

    @app.get("/api/night-light")
    def night_light_get():
        # The night-light schedule config + hardware availability + a live schedule
        # snapshot (status is null when disabled / uncomputable).
        return jsonify(_night_light_payload())

    @app.post("/api/night-light")
    def night_light_set():
        # Edit the schedule. Accepts a subset of the config keys, merged over the
        # current block; 400 on the first bad field (matching set_config's style).
        # Persisted through the whole-config assembly point so it lands in the same
        # file the camera config lives in. The scheduler picks the change up next
        # tick (it reads read_night_light() live) — no restart.
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error="body must be a JSON object"), 400
        if "enabled" in body and not isinstance(body["enabled"], bool):
            return jsonify(error="enabled must be a boolean"), 400
        if "channel" in body and body["channel"] not in gpio.names():
            return jsonify(
                error="channel must be one of " + ", ".join(gpio.names())
            ), 400
        for key in ("on_before_sunset_min", "off_after_sunrise_min"):
            if key in body and not (
                _is_int(body[key]) and _NL_OFFSET_MIN <= body[key] <= _NL_OFFSET_MAX
            ):
                return jsonify(
                    error=f"{key} must be an integer between "
                    f"{_NL_OFFSET_MIN} and {_NL_OFFSET_MAX} minutes"
                ), 400
        if "latitude" in body and not (
            _is_number(body["latitude"]) and -90 <= body["latitude"] <= 90
        ):
            return jsonify(error="latitude must be a number between -90 and 90"), 400
        if "longitude" in body and not (
            _is_number(body["longitude"]) and -180 <= body["longitude"] <= 180
        ):
            return jsonify(error="longitude must be a number between -180 and 180"), 400

        # Merge the present fields over the live block and persist the COMPLETE
        # config (save_settings overwrites wholesale) via the one assembly point.
        with lock:
            merged = dict(state["night_light"])
            for key in (
                "enabled",
                "channel",
                "on_before_sunset_min",
                "off_after_sunrise_min",
                "latitude",
                "longitude",
            ):
                if key in body:
                    merged[key] = body[key]
            next_config = _config_snapshot_locked()
            next_config["night_light"] = merged
        try:
            save_settings(next_config)
        except OSError as e:
            return jsonify(error=f"failed to persist night-light config: {e}"), 500
        with lock:
            state["night_light"] = merged
        return jsonify(_night_light_payload())

    # --- Sound: the speaker (docs/specs/2026-11-01-foreign-cat-alarm.md) --------------
    #
    # One clip per call; the compute sequences the alarm loop by asking for the next clip
    # once the previous one has ended. The Pi refuses overlap (409) and refuses every play
    # while its own switch is off (423), and holds no other policy.

    @app.get("/audio")
    def audio():
        # Continuous multipart PCM, one part per ~200 ms block (see shared/wire.py). Optional
        # ?epoch=E&from=N resumes from sample N of capture E (see MicCapture.open_reader);
        # a non-integer `from` is a 400, an unknown epoch or negative `from` just means
        # "live edge". The response ends when the epoch changes or the mic stops, and the
        # client reconnects.
        from_arg = request.args.get("from")
        from_seq = None
        if from_arg not in (None, ""):
            try:
                from_seq = int(from_arg)
            except ValueError:
                return jsonify(error="'from' must be an integer"), 400
            if from_seq < 0:
                from_seq = None
        live_epoch, backlog, next_seq = mic.open_reader(request.args.get("epoch") or None, from_seq)
        if live_epoch is None:
            reason = mic.status()["last_error"] or "mic not capturing"
            return jsonify(error=reason), 503

        def part(block):
            age_ms = round((time.monotonic() - block.mono_ts) * 1000)
            head = wire.format_audio_part_headers(
                wire.AudioPartMeta(live_epoch, block.seq, age_ms), len(block.pcm)
            )
            return head + block.pcm + b"\r\n"

        def gen():
            nonlocal next_seq
            try:
                for b in backlog:
                    next_seq = b.seq + b.samples
                    yield part(b)
                while True:
                    blocks = mic.wait_blocks(live_epoch, next_seq, timeout=1.0)
                    if blocks is None:
                        return
                    for b in blocks:
                        next_seq = b.seq + b.samples
                        yield part(b)
            except (GeneratorExit, OSError):
                return

        return Response(
            gen(),
            mimetype=f"multipart/x-mixed-replace; boundary={wire.BOUNDARY}",
        )

    @app.get("/api/mic")
    def mic_state():
        # {available, capturing, device, epoch, level_dbfs, last_error}.
        return jsonify(mic.status())

    @app.get("/api/sound")
    def sound_state():
        # {available, enabled, sounds: [{name, duration_s}], playing, last_error}.
        return jsonify(sound.status())

    @app.post("/api/sound")
    def sound_set():
        # The local enable switch. Body: {"enabled": bool}. Persisted through the
        # whole-config assembly point (the file is rewritten wholesale) BEFORE the player
        # is told, so the live switch and the saved one never disagree after a failed
        # write. Disabling stops a clip that is sounding right now.
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get("enabled"), bool):
            return jsonify(error="body must be an object with a boolean 'enabled'"), 400
        enabled = body["enabled"]
        with lock:
            next_config = _config_snapshot_locked()
            next_config["sound_enabled"] = enabled
        try:
            save_settings(next_config)
        except OSError as e:
            return jsonify(error=f"failed to persist sound setting: {e}"), 500
        with lock:
            state["sound_enabled"] = enabled
        sound.set_enabled(enabled)
        return jsonify(sound.status())

    @app.post("/api/sound/play")
    def sound_play():
        # Play one listed clip. Body: {"sound": "<name>"}. 200 {sound, duration_s} once
        # aplay has survived the settle window; 404 unknown, 423 disabled here, 409 still
        # playing, 503 no aplay, 502 aplay failed (its stderr tail as the error).
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get("sound"), str):
            return jsonify(error="body must be an object with a string 'sound'"), 400
        try:
            result = sound.play(body["sound"])
        except SoundError as e:
            return jsonify(error=str(e)), e.status
        return jsonify(result)

    @app.get("/api/servo")
    def servo_state():
        # {available, pin, timing, angle, min_angle, max_angle, error}. `angle` is the last one
        # commanded since start (the servo reports nothing back), null before the first.
        return jsonify(servo.status())

    @app.post("/api/servo")
    def servo_move():
        # Turn the arm. Body: {"angle": degrees}. Answers once commanded, not once there.
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not _is_number(body.get("angle")):
            return jsonify(error="body must be an object with a numeric 'angle'"), 400
        try:
            drop_lock.move(body["angle"])
        except ValueError as e:
            return jsonify(error=str(e)), 400
        except ServoUnavailable as e:
            return jsonify(error=str(e)), 503
        return jsonify(servo.status())

    @app.get("/api/lock")
    def lock_state():
        # {available, locked, by, lock_in_s, lock_in_by, pc_allowed, error}. `locked` is null when unknown.
        return jsonify(drop_lock.status())

    @app.post("/api/lock")
    def lock_set():
        # Lock or unlock the drop mechanism. Body: {"locked": bool, "delay_s": seconds, "by": who}.
        # The delay is optional and only for locking; the Pi counts it, and any newer command
        # cancels it. A caller that does not say it is a "person" counts as the PC, so the
        # PC's rules can't be skipped by forgetting the field: 423 while the PC is switched
        # off here, 429 for a lock too soon after the last movement.
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get("locked"), bool):
            return jsonify(error="body must be an object with a boolean 'locked'"), 400
        delay_s = body.get("delay_s", 0)
        if not _is_number(delay_s):
            return jsonify(error="'delay_s' must be a number"), 400
        if delay_s and not body["locked"]:
            return jsonify(error="'delay_s' is only for locking"), 400
        by = body.get("by", PC)
        if by not in (PC, PERSON):
            return jsonify(error="'by' must be 'pc' or 'person'"), 400
        try:
            if body["locked"]:
                drop_lock.lock(delay_s, by)
            else:
                drop_lock.unlock(by)
        except LockRefused as e:
            return jsonify(error=str(e)), e.status
        except ValueError as e:
            return jsonify(error=str(e)), 400
        except ServoUnavailable as e:
            return jsonify(error=str(e)), 503
        return jsonify(drop_lock.status())

    # One switch change at a time: two at once (a double click) could garble the settings
    # file, or leave it disagreeing with the live switch.
    lock_pc_change = threading.Lock()

    @app.post("/api/lock/pc")
    def lock_pc_set():
        # Whether the PC may move the lock. Body: {"allowed": bool}. "On" is persisted
        # before it takes effect, as POST /api/sound does. "Off" takes effect first: a full
        # SD card must not keep the PC in charge.
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get("allowed"), bool):
            return jsonify(error="body must be an object with a boolean 'allowed'"), 400
        allowed = body["allowed"]
        with lock_pc_change:
            if not allowed:
                with lock:
                    state["lock_pc_allowed"] = False
                drop_lock.allow_pc(False)
            with lock:
                next_config = _config_snapshot_locked()
                next_config["lock_pc_allowed"] = allowed
            try:
                save_settings(next_config)
            except OSError as e:
                return jsonify(error=f"failed to persist the lock setting: {e}"), 500
            with lock:
                state["lock_pc_allowed"] = allowed
            drop_lock.allow_pc(allowed)
        return jsonify(drop_lock.status())

    return app


# Matches a werkzeug access line for a /stream request that returned a 2xx: the
# quoted request line (any method, path /stream, optional query), then the status
# token in its own position (`" 2xx `). Anchoring on the closing quote + status
# position avoids the bare-`" 200 "`-substring pitfalls: a `" 200 "` inside a query
# string, a size field, or a non-status spot can't match, and a real error line
# (`" 500 `) is always kept.
_STREAM_2XX_ACCESS_RE = re.compile(r'"[A-Z]+ /stream\b[^"]*" 2\d\d ')


class _StreamAccessLogFilter(logging.Filter):
    """Drop routine successful ``GET /stream`` access-log lines.

    During a camera wedge the compute client reconnects every few seconds; without
    this, that storm of ``"GET /stream" 2xx`` lines would bury the grabber/watchdog
    logs. Attached to the ``werkzeug`` logger — a logger-level filter also blocks
    propagation, so the line never reaches the root handler. Non-2xx /stream (a
    genuinely failing stream) and every other route still log.
    """

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003 - Filter API
        return _STREAM_2XX_ACCESS_RE.search(record.getMessage()) is None


if __name__ == "__main__":
    # INFO to stdout so the grabber/watchdog logs reach journald under systemd; the
    # filter silences the routine /stream access-log storm during a reconnect loop.
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    logging.getLogger("werkzeug").addFilter(_StreamAccessLogFilter())
    port = int(os.environ.get("CAT_EDGE_PORT", "8000"))
    create_app().run(host="0.0.0.0", port=port, threaded=True)
