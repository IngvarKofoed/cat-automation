"""Tests for the edge Flask app (edge/server/app.py), against FakeCaptureSource.

No real camera or settings.json is touched: CAT_EDGE_CONFIG is pointed at a
tmp file for every test. See docs/specs/2026-07-07-edge-stills-mvp.md and
docs/specs/2026-07-07-edge-clip-rotation.md.
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from edge.capture.base import CaptureError, CaptureSource
from edge.capture.fake_source import FakeCaptureSource
from edge.capture.opencv_source import OpenCVCaptureSource
from edge.clip.transform import crop, rotate
from edge.config import settings
from edge.server.app import create_app


class FailingCaptureSource(CaptureSource):
    """A capture source whose read() always fails, simulating a bad device."""

    def __init__(self, device: "int | str" = 0) -> None:
        del device

    def read(self):
        raise CaptureError("cannot open device")

    def close(self) -> None:
        pass


class FlakyCaptureSource(CaptureSource):
    """Succeeds on the first read, then fails — models a transient dropped grab."""

    def __init__(self, device: "int | str" = 0) -> None:
        del device
        self._reads = 0

    def read(self):
        self._reads += 1
        if self._reads == 1:
            return FakeCaptureSource().read()
        raise CaptureError("transient read failure")

    def close(self) -> None:
        pass


class ControllableCaptureSource(CaptureSource):
    """A synthetic source for motion tests, switchable between three scenes.

    FakeCaptureSource's static gradient is unusable for motion tests: MOG2
    absorbs it as background on frame one and never flags anything. This
    source instead returns a uniform "background" frame by default, and can
    be switched to a "blob" (a small filled rectangle in a sub-region — a
    stand-in for a cat) or "bright" (the whole frame lightened — a stand-in
    for a cloud/illumination change) so tests can drive MOG2 deterministically
    via repeated ``grab_once()`` calls.
    """

    WIDTH = 160
    HEIGHT = 120
    BACKGROUND_LEVEL = 60
    BRIGHT_LEVEL = 200
    BLOB_LEVEL = 220
    # Pixel rect (x, y, w, h) for "blob" mode: well inside the frame and small
    # relative to it (~4.7% of the ROI), comfortably inside DEFAULTS'
    # [min_area, max_area_fraction] band.
    BLOB_RECT = (60, 40, 30, 30)

    def __init__(self, device: "int | str" = 0) -> None:
        del device  # unused: kept only for interface compatibility
        self._closed = False
        self.mode = "background"  # "background" | "blob" | "bright"

    def read(self) -> np.ndarray:
        if self._closed:
            raise CaptureError("controllable capture source is closed")
        frame = np.full((self.HEIGHT, self.WIDTH, 3), self.BACKGROUND_LEVEL, dtype=np.uint8)
        if self.mode == "blob":
            x, y, w, h = self.BLOB_RECT
            frame[y : y + h, x : x + w] = self.BLOB_LEVEL
        elif self.mode == "bright":
            frame[:] = self.BRIGHT_LEVEL
        return frame

    def close(self) -> None:
        self._closed = True


class FocusableCaptureSource(FakeCaptureSource):
    """A fake source that also reports and accepts focus, for the focus endpoints.

    Stands in for a Pi Camera Module 3 without hardware: it advertises a lens
    range, records every set_focus() call so a test can assert the app pushed
    focus to the active source, and returns a fixed lens position from
    autofocus_once() so the autofocus endpoint is deterministic.
    """

    AF_RESULT = 3.5  # dioptres autofocus_once() "finds" and locks

    def __init__(self, device: "int | str" = 0) -> None:
        super().__init__(device)
        self.focus_value = None
        self.set_focus_calls: "list[float | None]" = []

    def focus_capabilities(self) -> "dict":
        return {"min": 0.0, "max": 10.0}

    def set_focus(self, focus) -> None:
        self.focus_value = focus
        self.set_focus_calls.append(focus)

    def autofocus_once(self):
        self.focus_value = self.AF_RESULT
        return self.AF_RESULT


def _factory_with_bad_device(bad_device: "int | str"):
    """A source_factory where `bad_device` yields a source that fails to read.

    Any other device yields a working FakeCaptureSource.
    """

    def factory(device: "int | str") -> CaptureSource:
        if device == bad_device:
            return FailingCaptureSource(device)
        return FakeCaptureSource(device)

    return factory


@pytest.fixture
def config_path(tmp_path, monkeypatch):
    """Point CAT_EDGE_CONFIG at a tmp file so no real settings.json is touched."""
    path = tmp_path / "settings.json"
    monkeypatch.setenv("CAT_EDGE_CONFIG", str(path))
    return path


@pytest.fixture
def client(config_path):
    """A test client for an app wired to the fake capture source.

    The grabber never auto-starts in tests: start_grabber=False plus one
    grab_once() populates the latest-frame slot deterministically, so /frame
    tests get a frame without a free-spinning background thread.
    """
    app = create_app(source_factory=FakeCaptureSource, start_grabber=False)
    app.grabber.grab_once()
    return app.test_client()


# The full default /api/config body, including the 6 motion keys. Every exact
# config-dict assertion should build off this (with overrides) rather than
# spell out the dict by hand, so a future key addition can't silently leave a
# stale assertion behind (bit us with `fps` last increment).
_DEFAULT_CONFIG = dict(settings.DEFAULTS)


def _expected_config(**overrides) -> dict:
    """The full /api/config dict, with defaults overridden by any kwargs."""
    return {**_DEFAULT_CONFIG, **overrides}


@pytest.fixture
def motion_app(config_path):
    """An app wired to a ControllableCaptureSource, for driving MOG2 motion
    detection deterministically via grab_once(), using the production default
    motion params (settings.DEFAULTS) unchanged. Returns (app, source) so a
    test can flip the source's mode.
    """
    created = {}

    def factory(device):
        created["source"] = ControllableCaptureSource(device)
        return created["source"]

    app = create_app(source_factory=factory, start_grabber=False)
    return app, created["source"]


@pytest.fixture
def focus_app(config_path):
    """An app wired to a FocusableCaptureSource. Returns (app, source) so a test
    can inspect the focus calls the app made against the active source."""
    created = {}

    def factory(device):
        created["source"] = FocusableCaptureSource(device)
        return created["source"]

    app = create_app(source_factory=factory, start_grabber=False)
    return app, created["source"]


def _warm_up(grabber, n: int = 10) -> None:
    """Feed the grabber `n` identical background frames to converge MOG2.

    10 is comfortably enough here: the scene is a flat, noise-free synthetic
    frame, so the default var_threshold/learning_rate settle within a couple
    of frames (verified empirically) — nowhere near the minutes a real, noisy
    camera scene needs (see the spec's "paused-cat absorption" section).
    """
    for _ in range(n):
        grabber.grab_once()


# --- /frame ---


def test_frame_returns_jpeg(client):
    # Grab immediately before the request so the slot frame is fresh regardless
    # of how slow the host is between fixture setup and here (the /frame staleness
    # window is wall-clock-independent but time-based).
    client.application.grabber.grab_once()
    resp = client.get("/frame")
    assert resp.status_code == 200
    assert resp.content_type == "image/jpeg"
    assert resp.data[:2] == b"\xff\xd8"


# --- grabber determinism ---


def test_grab_once_populates_slot_then_frame_returns_jpeg(config_path):
    app = create_app(source_factory=FakeCaptureSource, start_grabber=False)
    assert app.grabber.snapshot().frame_id == 0

    app.grabber.grab_once()
    snap = app.grabber.snapshot()
    assert snap.frame_id == 1
    assert snap.frame is not None
    assert snap.last_error is None

    resp = app.test_client().get("/frame")
    assert resp.status_code == 200
    assert resp.content_type == "image/jpeg"
    assert resp.data[:2] == b"\xff\xd8"


def test_frame_503_when_grab_fails(config_path):
    app = create_app(source_factory=FailingCaptureSource, start_grabber=False)
    app.grabber.grab_once()
    snap = app.grabber.snapshot()
    assert snap.frame_id == 0
    assert snap.last_error is not None

    resp = app.test_client().get("/frame")
    assert resp.status_code == 503
    assert "error" in resp.get_json()


def test_frame_serves_fresh_frame_despite_later_grab_error(config_path):
    # A single dropped grab sets last_error but leaves a fresh frame in the slot;
    # /frame must serve it, not 503 (USB cameras drop reads routinely).
    app = create_app(source_factory=FlakyCaptureSource, start_grabber=False)
    app.grabber.grab_once()  # success: frame in slot, frame_id 1
    app.grabber.grab_once()  # failure: last_error set, frame retained
    snap = app.grabber.snapshot()
    assert snap.frame is not None and snap.last_error is not None

    resp = app.test_client().get("/frame")
    assert resp.status_code == 200
    assert resp.content_type == "image/jpeg"


def test_frame_carries_frame_identity_headers(client):
    client.application.grabber.grab_once()
    resp = client.get("/frame")
    assert resp.status_code == 200
    # Same identity headers as /stream parts, so a polling client can order/dedupe.
    assert resp.headers.get("X-Frame-Id")
    assert resp.headers.get("X-Timestamp")


# --- GET /stream ---


def test_stream_returns_multipart_with_first_frame(config_path):
    app = create_app(source_factory=FakeCaptureSource, start_grabber=False)
    app.grabber.grab_once()
    client = app.test_client()

    resp = client.get("/stream", buffered=False)
    assert resp.status_code == 200
    assert resp.content_type.startswith("multipart/x-mixed-replace")

    # Pull exactly one part off the endless stream; never touch resp.data.
    part = next(resp.response)
    assert b"\xff\xd8" in part
    assert b"X-Frame-Id" in part
    assert b"X-Timestamp" in part
    # A single grab can't meet the default persistence (2 consecutive frames),
    # so the first part's motion is deterministically off with no bbox.
    assert b"X-Motion: 0" in part
    assert b"X-Bbox" not in part
    # X-Area is emitted on EVERY part now (the shared serializer always writes it,
    # matching /status and the grabber's always-reported area), even when idle.
    assert b"X-Area" in part
    resp.close()


def _pull_one_part(app) -> "tuple[bytes, bytes]":
    """Open /stream, pull exactly one multipart part, split header block/body.

    Returns (header_block, jpeg_body): the header block through its terminating
    blank line (ending CRLF CRLF), and the JPEG body with its trailing CRLF
    stripped. Closes the endless stream so the test doesn't leak the connection.
    """
    resp = app.test_client().get("/stream", buffered=False)
    try:
        part = next(resp.response)
    finally:
        resp.close()
    sep = part.index(b"\r\n\r\n") + 4
    return part[:sep], part[sep:-2]  # -2 drops the part's trailing CRLF


def test_stream_part_bytes_exact_when_motion_inactive(config_path):
    # Byte-exact lock on the motion-INACTIVE part: it must spell out X-Motion: 0,
    # carry NO X-Bbox, and — the intended contract change — DO carry X-Area even
    # when idle. The expected block is hand-written (independent of shared.wire's
    # construction) so a regression in the serializer is actually caught.
    app = create_app(source_factory=FakeCaptureSource, start_grabber=False)
    app.grabber.grab_once()
    snap = app.grabber.snapshot()
    assert snap.motion is False and snap.bbox is None

    header_block, body = _pull_one_part(app)
    expected = (
        b"--frame\r\n"
        b"Content-Type: image/jpeg\r\n"
        b"Content-Length: " + str(len(body)).encode() + b"\r\n"
        b"X-Frame-Id: " + str(snap.frame_id).encode() + b"\r\n"
        b"X-Timestamp: " + str(snap.ts).encode() + b"\r\n"
        b"X-Motion: 0\r\n"
        b"X-Area: " + str(snap.area).encode() + b"\r\n"
        b"\r\n"
    )
    assert header_block == expected


def test_stream_part_bytes_exact_when_motion_active(motion_app):
    # Byte-exact lock on the motion-ACTIVE part: X-Bbox MUST appear (its four
    # comma-joined floats) and MUST precede X-Area — the historical byte order the
    # compute parser and this serializer both depend on.
    app, source = motion_app
    grabber = app.grabber
    _warm_up(grabber)
    source.mode = "blob"
    for _ in range(settings.DEFAULTS["persistence"]):
        grabber.grab_once()
    snap = grabber.snapshot()
    assert snap.motion is True and snap.bbox is not None

    header_block, body = _pull_one_part(app)
    bx, by, bw, bh = snap.bbox
    expected = (
        b"--frame\r\n"
        b"Content-Type: image/jpeg\r\n"
        b"Content-Length: " + str(len(body)).encode() + b"\r\n"
        b"X-Frame-Id: " + str(snap.frame_id).encode() + b"\r\n"
        b"X-Timestamp: " + str(snap.ts).encode() + b"\r\n"
        b"X-Motion: 1\r\n"
        b"X-Bbox: " + f"{bx},{by},{bw},{bh}".encode() + b"\r\n"
        b"X-Area: " + str(snap.area).encode() + b"\r\n"
        b"\r\n"
    )
    assert header_block == expected


# --- GET /api/config ---


def test_get_config_returns_default_device(client):
    resp = client.get("/api/config")
    assert resp.status_code == 200
    assert resp.get_json() == _expected_config()


# --- POST /api/config: valid device ---


def test_post_config_valid_device_updates_and_persists(client, config_path):
    resp = client.post("/api/config", json={"device": 1})
    assert resp.status_code == 200
    assert resp.get_json() == _expected_config(device=1)

    resp = client.get("/api/config")
    assert resp.get_json() == _expected_config(device=1)

    assert settings.load_settings()["device"] == 1
    saved = json.loads(config_path.read_text())
    assert saved["device"] == 1


# --- POST /api/config: invalid device ---


def test_post_config_missing_device_is_400(client):
    resp = client.post("/api/config", json={})
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_post_config_none_device_is_400(client):
    resp = client.post("/api/config", json={"device": None})
    assert resp.status_code == 400


def test_post_config_wrong_type_device_is_400(client):
    resp = client.post("/api/config", json={"device": 3.14})
    assert resp.status_code == 400


def test_post_config_non_object_body_is_400(client):
    # A valid-but-non-object JSON body must be a clean 400, not a 500.
    resp = client.post("/api/config", data="5", content_type="application/json")
    assert resp.status_code == 400


# --- POST /api/config: candidate source fails to open ---


def test_post_config_source_open_failure_keeps_previous(config_path):
    app = create_app(
        source_factory=_factory_with_bad_device(bad_device=99), start_grabber=False
    )
    client = app.test_client()

    resp = client.post("/api/config", json={"device": 99})
    assert 400 <= resp.status_code < 500

    # Previous source/device is kept.
    resp = client.get("/api/config")
    assert resp.get_json() == _expected_config()

    # Nothing was ever persisted for the failed switch.
    assert not config_path.exists()


# --- /api/cameras ---


def test_cameras_lists_structural_entries(client):
    resp = client.get("/api/cameras")
    assert resp.status_code == 200
    body = resp.get_json()
    assert "cameras" in body
    assert isinstance(body["cameras"], list)
    for entry in body["cameras"]:
        assert "device" in entry
        assert "label" in entry


def test_cameras_includes_detected_csi(client, monkeypatch):
    # When Picamera2 reports CSI cameras on Linux, they appear in the list.
    from edge.server import app as appmod

    monkeypatch.setattr(appmod.platform, "system", lambda: "Linux")
    monkeypatch.setattr(appmod, "_list_v4l2_cameras", lambda: [])
    monkeypatch.setattr(
        appmod, "_list_csi_cameras",
        lambda: [{"device": "csi:0", "label": "Pi Camera CSI 0 (imx708)"}],
    )
    devices = [c["device"] for c in client.get("/api/cameras").get_json()["cameras"]]
    assert "csi:0" in devices


# --- capture-source factory routing ---


def test_factory_routes_csi_to_picamera():
    from edge.capture.factory import create_source
    from edge.capture.picamera_source import PicameraCaptureSource

    assert isinstance(create_source("csi:0"), PicameraCaptureSource)
    assert isinstance(create_source("csi"), PicameraCaptureSource)


def test_factory_routes_index_and_path_to_opencv():
    from edge.capture.factory import create_source
    from edge.capture.opencv_source import OpenCVCaptureSource

    assert isinstance(create_source(0), OpenCVCaptureSource)
    assert isinstance(create_source("/dev/video0"), OpenCVCaptureSource)


def test_picamera_read_without_picamera2_raises_captureerror():
    # On a non-Pi dev box picamera2 is absent, so read() must surface a clean
    # CaptureError (the ImportError is caught), never crash.
    try:
        import picamera2  # noqa: F401

        pytest.skip("picamera2 is installed; this checks the absent-dependency path")
    except ImportError:
        pass
    from edge.capture.picamera_source import PicameraCaptureSource

    with pytest.raises(CaptureError):
        PicameraCaptureSource(0).read()


# --- capture-source poisoned close ---


def test_fake_source_read_after_close_raises_and_does_not_reopen():
    source = FakeCaptureSource()
    source.read()  # sanity: works before close
    source.close()
    with pytest.raises(CaptureError):
        source.read()
    source.close()  # still idempotent after poisoning


def test_opencv_source_read_after_close_raises_and_does_not_reopen():
    # close() poisons the source before any read() ever touches hardware, so
    # this needs no real camera.
    source = OpenCVCaptureSource(0)
    source.close()
    with pytest.raises(CaptureError):
        source.read()
    source.close()  # still idempotent after poisoning


def test_picamera_source_read_after_close_raises_and_does_not_reopen():
    # The CSI backend must honor the same contract: the _closed guard runs before
    # _ensure_open, so read()-after-close raises without importing picamera2 or
    # touching hardware (this is the swap race the poisoning seals for CSI).
    from edge.capture.picamera_source import PicameraCaptureSource

    source = PicameraCaptureSource(0)
    source.close()
    with pytest.raises(CaptureError):
        source.read()
    source.close()  # still idempotent after poisoning


# --- / (config UI) ---


def test_index_serves_html_with_capture_button(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"Capture" in resp.data


# --- settings.py, tested directly ---


def test_load_settings_missing_file_returns_defaults(config_path):
    assert settings.load_settings() == settings.DEFAULTS


def test_load_settings_corrupt_file_returns_defaults(config_path):
    config_path.write_text("not valid json {{{")
    assert settings.load_settings() == settings.DEFAULTS


def test_load_settings_non_dict_json_returns_defaults(config_path):
    # Valid JSON but not an object must fall back to defaults, not crash callers.
    config_path.write_text("null")
    assert settings.load_settings() == settings.DEFAULTS
    config_path.write_text("[1, 2, 3]")
    assert settings.load_settings() == settings.DEFAULTS


def test_create_app_bad_persisted_device_does_not_crash(config_path):
    # A hand-edited, parseable-but-invalid device must not wedge startup.
    config_path.write_text(json.dumps({"device": None}))
    app = create_app(
        source_factory=FakeCaptureSource, start_grabber=False
    )  # must not raise
    resp = app.test_client().get("/api/config")
    assert resp.status_code == 200
    # fell back to the default device; rotation/clip/fps/motion default too
    assert resp.get_json() == _expected_config()


def test_save_settings_then_load_settings_roundtrips(config_path):
    full = {
        "device": "/dev/video0",
        "rotation": 90,
        "clip": {"x": 0, "y": 0, "w": 0.5, "h": 0.5},
        "fps": 5,
        "focus": 2.5,  # non-default (a manual lens position) for the same reason
        "awb_gains": [1.8, 2.1],  # non-default: a LOCKED white balance
        "tuning_file": "imx708_noir.json",
        # Non-default motion values, so a roundtrip bug (e.g. load_settings
        # silently falling back to DEFAULTS) can't hide behind equal values.
        "var_threshold": 20.0,
        "learning_rate": 0.05,
        "min_area": 0.02,
        "max_area_fraction": 0.5,
        "persistence": 3,
        "motion_downscale": 200,
        # Non-default night_light too, for the same reason — a roundtrip bug can't
        # hide behind the default block.
        "night_light": {
            "enabled": True,
            "channel": "channel2",
            "on_before_sunset_min": 20,
            "off_after_sunrise_min": 45,
            "latitude": 40.0,
            "longitude": -3.0,
        },
        # Non-default (the default is enabled) for the same reason.
        "sound_enabled": False,
        "lock_pc_allowed": True,
    }
    settings.save_settings(full)
    assert settings.load_settings() == full


# --- edge/clip/transform.py: rotate() ---


def test_rotate_90_swaps_width_and_height():
    frame = FakeCaptureSource().read()
    assert frame.shape == (240, 320, 3)
    assert rotate(frame, 90).shape == (320, 240, 3)


def test_rotate_180_keeps_dimensions():
    frame = FakeCaptureSource().read()
    assert rotate(frame, 180).shape == (240, 320, 3)


def test_rotate_0_returns_unchanged():
    frame = FakeCaptureSource().read()
    result = rotate(frame, 0)
    assert result.shape == (240, 320, 3)
    assert np.array_equal(result, frame)


def test_rotate_unknown_degrees_returns_unchanged():
    # Fail-safe: an unrecognized angle is treated like 0.
    frame = FakeCaptureSource().read()
    result = rotate(frame, 45)
    assert result.shape == (240, 320, 3)
    assert np.array_equal(result, frame)


# --- edge/clip/transform.py: crop() ---


def test_crop_half_rect_returns_quarter_area():
    frame = FakeCaptureSource().read()
    result = crop(frame, {"x": 0, "y": 0, "w": 0.5, "h": 0.5})
    assert result.shape == (120, 160, 3)


def test_crop_none_clip_returns_unchanged():
    frame = FakeCaptureSource().read()
    result = crop(frame, None)
    assert result.shape == (240, 320, 3)
    assert np.array_equal(result, frame)


def test_crop_empty_region_returns_unchanged():
    # Fail-safe: a zero-area or malformed/empty clip falls back to the full frame.
    frame = FakeCaptureSource().read()
    assert np.array_equal(crop(frame, {"x": 0, "y": 0, "w": 0, "h": 0}), frame)
    assert np.array_equal(crop(frame, {}), frame)


# --- POST /api/config: rotation-only ---


def test_post_config_rotation_updates_without_device_change(client, config_path):
    resp = client.post("/api/config", json={"rotation": 90})
    assert resp.status_code == 200
    assert resp.get_json() == _expected_config(rotation=90)

    resp = client.get("/api/config")
    assert resp.get_json() == _expected_config(rotation=90)

    saved = json.loads(config_path.read_text())
    assert saved == _expected_config(rotation=90)


# --- POST /api/config: clip-only ---


def test_post_config_clip_updates_and_persists(client, config_path):
    clip = {"x": 0.1, "y": 0.1, "w": 0.5, "h": 0.5}
    resp = client.post("/api/config", json={"clip": clip})
    assert resp.status_code == 200
    assert resp.get_json() == _expected_config(clip=clip)

    resp = client.get("/api/config")
    assert resp.get_json()["clip"] == clip

    saved = json.loads(config_path.read_text())
    assert saved["clip"] == clip


def test_post_config_clip_null_clears(client, config_path):
    clip = {"x": 0.1, "y": 0.1, "w": 0.5, "h": 0.5}
    client.post("/api/config", json={"clip": clip})

    resp = client.post("/api/config", json={"clip": None})
    assert resp.status_code == 200
    assert resp.get_json()["clip"] is None

    resp = client.get("/api/config")
    assert resp.get_json()["clip"] is None


# --- POST /api/config: rotation/clip validation ---


def test_post_config_invalid_rotation_is_400(client):
    resp = client.post("/api/config", json={"rotation": 45})
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_post_config_invalid_clip_is_400(client):
    resp = client.post("/api/config", json={"clip": {"x": 0, "y": 0, "w": 2, "h": 1}})
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_post_config_empty_body_is_400(client):
    # None of device/rotation/clip present.
    resp = client.post("/api/config", json={})
    assert resp.status_code == 400
    assert "error" in resp.get_json()


# --- POST /api/config: fps validation ---


@pytest.mark.parametrize("fps", [5, 10, 30])
def test_post_config_valid_fps_updates_and_round_trips(client, fps):
    resp = client.post("/api/config", json={"fps": fps})
    assert resp.status_code == 200
    assert resp.get_json()["fps"] == fps

    resp = client.get("/api/config")
    assert resp.get_json()["fps"] == fps


@pytest.mark.parametrize("fps", [0, 31, "x", True])
def test_post_config_invalid_fps_is_400(client, fps):
    resp = client.post("/api/config", json={"fps": fps})
    assert resp.status_code == 400
    assert "error" in resp.get_json()


# --- POST /api/config: motion key validation ---


@pytest.mark.parametrize(
    "key, value",
    [
        ("var_threshold", 20.0),
        ("learning_rate", 0.05),
        ("min_area", 0.02),
        ("max_area_fraction", 0.5),
        ("persistence", 3),
        ("motion_downscale", 200),
    ],
)
def test_post_config_valid_motion_key_updates_and_round_trips(client, key, value):
    resp = client.post("/api/config", json={key: value})
    assert resp.status_code == 200
    assert resp.get_json()[key] == value

    resp = client.get("/api/config")
    assert resp.get_json()[key] == value


@pytest.mark.parametrize(
    "key, value",
    [
        ("var_threshold", 0),
        ("var_threshold", -1),
        ("var_threshold", True),
        ("learning_rate", -0.1),
        ("learning_rate", 1.1),
        ("learning_rate", True),
        ("min_area", -0.01),
        ("min_area", 1),
        ("min_area", True),
        ("max_area_fraction", 0),
        ("max_area_fraction", 1.1),
        ("max_area_fraction", True),
        ("persistence", 0),
        ("persistence", 1.5),
        ("persistence", True),
        ("motion_downscale", 16),
        ("motion_downscale", 1000),
        ("motion_downscale", True),
    ],
)
def test_post_config_invalid_motion_key_is_400(client, key, value):
    resp = client.post("/api/config", json={key: value})
    assert resp.status_code == 400
    assert "error" in resp.get_json()


# --- POST /api/config: a device change must not wipe rotation/clip ---


def test_post_config_device_change_preserves_clip(client, config_path):
    clip = {"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4}
    resp = client.post("/api/config", json={"clip": clip})
    assert resp.status_code == 200

    resp = client.post("/api/config", json={"device": 1})
    assert resp.status_code == 200
    assert resp.get_json() == _expected_config(device=1, clip=clip)

    saved = json.loads(config_path.read_text())
    assert saved["device"] == 1
    assert saved["clip"] == clip


# --- /frame: rotation + clip end-to-end ---


def _decode_jpeg(data: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def test_frame_applies_configured_rotation(client):
    resp = client.post("/api/config", json={"rotation": 90})
    assert resp.status_code == 200

    client.application.grabber.grab_once()  # fresh slot frame before the GET
    resp = client.get("/frame")
    assert resp.status_code == 200
    img = _decode_jpeg(resp.data)
    assert img.shape == (320, 240, 3)


def test_frame_applies_configured_clip(client):
    resp = client.post("/api/config", json={"clip": {"x": 0, "y": 0, "w": 0.5, "h": 0.5}})
    assert resp.status_code == 200

    client.application.grabber.grab_once()  # fresh slot frame before the GET
    resp = client.get("/frame")
    assert resp.status_code == 200
    img = _decode_jpeg(resp.data)
    assert img.shape[0] < 240
    assert img.shape[1] < 320


def test_frame_raw_skips_crop_but_keeps_rotation(client):
    resp = client.post("/api/config", json={"rotation": 90})
    assert resp.status_code == 200
    resp = client.post("/api/config", json={"clip": {"x": 0, "y": 0, "w": 0.5, "h": 0.5}})
    assert resp.status_code == 200

    client.application.grabber.grab_once()  # fresh slot frame before the GET
    resp = client.get("/frame?raw=1")
    assert resp.status_code == 200
    img = _decode_jpeg(resp.data)
    assert img.shape == (320, 240, 3)  # rotated, but the crop was skipped


# --- /frame: overlay ---


def test_frame_overlay_returns_jpeg(client):
    # Smoke check: the overlay draw-and-encode path succeeds whether or not
    # the slot happens to have a bbox (a single grab never meets persistence).
    client.application.grabber.grab_once()
    resp = client.get("/frame?overlay=1")
    assert resp.status_code == 200
    assert resp.content_type == "image/jpeg"
    assert resp.data[:2] == b"\xff\xd8"


# --- GET /status ---


def test_status_returns_documented_shape_with_camera_ok_true(client):
    client.application.grabber.grab_once()
    resp = client.get("/status")
    assert resp.status_code == 200
    body = resp.get_json()
    for key in ("frame_id", "ts", "motion", "bbox", "area", "camera_ok", "last_error", "version"):
        assert key in body
    assert isinstance(body["version"], str) and body["version"]  # baked value, or "unknown"
    assert body["camera_ok"] is True
    assert body["last_error"] is None
    # A single grab can't meet the default persistence (2) — deterministic.
    assert body["motion"] is False
    assert body["bbox"] is None


def test_status_reflects_failing_source(config_path):
    app = create_app(source_factory=FailingCaptureSource, start_grabber=False)
    app.grabber.grab_once()
    resp = app.test_client().get("/status")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["camera_ok"] is False
    assert body["last_error"] is not None


def test_status_includes_system_metrics(client, monkeypatch):
    # /status must carry a `system` key (dict or None per SystemMetrics.sample()'s
    # contract) alongside the existing camera/motion fields — see
    # docs/specs/2026-07-08-edge-system-metrics.md. Mock psutil so this asserts a
    # populated dict regardless of whether the real dependency is installed.
    from edge.server import metrics as metrics_mod

    total = 4 * 1024**3  # 4 GB, in bytes, so mem_total_mb rounds to a sane figure
    stub = _StubPsutil(cpu_percent=5.0, vm=_StubVirtualMemory(total=total, available=total // 2, percent=75.0))
    monkeypatch.setattr(metrics_mod, "psutil", stub)

    client.application.grabber.grab_once()
    resp = client.get("/status")
    assert resp.status_code == 200
    body = resp.get_json()
    assert "system" in body
    system = body["system"]
    assert isinstance(system, dict)
    for key in ("cpu_percent", "mem_percent", "mem_used_mb", "mem_total_mb"):
        assert key in system
    assert system["mem_total_mb"] > 0
    assert 0 <= system["mem_percent"] <= 100


# --- edge/server/metrics.py: SystemMetrics ---


class _StubVirtualMemory:
    """Stand-in for psutil.virtual_memory()'s return value."""

    def __init__(self, total: int, available: int, percent: float) -> None:
        self.total = total
        self.available = available
        self.percent = percent


class _StubPsutil:
    """Minimal stand-in for the psutil module, controllable per test."""

    def __init__(self, cpu_percent: float, vm: _StubVirtualMemory) -> None:
        self._cpu_percent = cpu_percent
        self._vm = vm

    def cpu_percent(self, interval=None):
        del interval  # SystemMetrics must call this non-blocking (interval=None)
        return self._cpu_percent

    def virtual_memory(self):
        return self._vm


def test_sample_returns_none_when_psutil_unavailable(monkeypatch):
    from edge.server import metrics as metrics_mod

    monkeypatch.setattr(metrics_mod, "psutil", None)
    assert metrics_mod.SystemMetrics().sample() is None


def test_sample_cpu_percent_none_until_first_window_elapses(monkeypatch):
    # The first sample() must not trust psutil's first cpu_percent() reading
    # (it's meaningless with no prior window), so cpu_percent starts None.
    from edge.server import metrics as metrics_mod

    stub = _StubPsutil(cpu_percent=42.0, vm=_StubVirtualMemory(total=1000, available=400, percent=60.0))
    monkeypatch.setattr(metrics_mod, "psutil", stub)

    sampler = metrics_mod.SystemMetrics()
    first = sampler.sample()
    assert first is not None
    assert first["cpu_percent"] is None

    # Advance the sampler past CPU_WINDOW_S without waiting in real time.
    sampler._last_cpu_mono -= metrics_mod.CPU_WINDOW_S
    second = sampler.sample()
    assert second["cpu_percent"] == 42.0


def test_sample_caches_cpu_percent_within_window(monkeypatch):
    # Within the same CPU_WINDOW_S, a changed underlying reading must not show
    # up yet — sample() reuses the cached value instead of re-reading psutil.
    from edge.server import metrics as metrics_mod

    stub = _StubPsutil(cpu_percent=10.0, vm=_StubVirtualMemory(total=1000, available=400, percent=60.0))
    monkeypatch.setattr(metrics_mod, "psutil", stub)

    sampler = metrics_mod.SystemMetrics()
    sampler.sample()  # primes the window; cpu_percent still None here
    sampler._last_cpu_mono -= metrics_mod.CPU_WINDOW_S
    sampler.sample()  # crosses the window once, caches 10.0

    stub._cpu_percent = 99.0  # would show up only on a fresh psutil read
    still_cached = sampler.sample()
    assert still_cached["cpu_percent"] == 10.0


def test_sample_memory_derived_from_total_minus_available(monkeypatch):
    # mem_used_mb/mem_percent must come from total-available, not psutil's
    # platform-dependent .used, for Linux/macOS consistency.
    from edge.server import metrics as metrics_mod

    total = 8 * 1024**2  # 8 MB, in bytes, for round-number expectations
    available = 3 * 1024**2  # 3 MB available -> 5 MB used
    stub = _StubPsutil(cpu_percent=0.0, vm=_StubVirtualMemory(total=total, available=available, percent=62.5))
    monkeypatch.setattr(metrics_mod, "psutil", stub)

    result = metrics_mod.SystemMetrics().sample()
    assert result is not None
    assert result["mem_total_mb"] == 8
    assert result["mem_used_mb"] == 5
    assert result["mem_percent"] == 62.5


# --- motion detection (grabber, via a controllable synthetic source) ---


def test_motion_true_on_sustained_blob_with_roughly_correct_bbox(motion_app):
    app, source = motion_app
    grabber = app.grabber
    _warm_up(grabber)

    source.mode = "blob"
    for _ in range(settings.DEFAULTS["persistence"]):
        grabber.grab_once()

    snap = grabber.snapshot()
    assert snap.motion is True
    assert snap.bbox is not None
    bx, by, bw, bh = snap.bbox
    x, y, w, h = ControllableCaptureSource.BLOB_RECT
    width, height = ControllableCaptureSource.WIDTH, ControllableCaptureSource.HEIGHT
    assert bx == pytest.approx(x / width, abs=0.05)
    assert by == pytest.approx(y / height, abs=0.05)
    assert bw == pytest.approx(w / width, abs=0.05)
    assert bh == pytest.approx(h / height, abs=0.05)


def test_motion_false_below_persistence(motion_app):
    app, source = motion_app
    grabber = app.grabber
    _warm_up(grabber)

    source.mode = "blob"
    grabber.grab_once()  # a single frame — below the default persistence of 2
    assert grabber.snapshot().motion is False


def test_motion_false_on_global_brightness_change(motion_app):
    # A whole-ROI illumination change (a cloud) must be rejected by
    # max_area_fraction, distinguishing it from a compact, cat-sized blob.
    app, source = motion_app
    grabber = app.grabber
    _warm_up(grabber)

    source.mode = "bright"
    for _ in range(settings.DEFAULTS["persistence"] + 1):
        grabber.grab_once()
    assert grabber.snapshot().motion is False


# --- POST /api/motion/reset ---


def test_motion_reset_allows_relearn_and_retrigger(motion_app):
    app, source = motion_app
    grabber = app.grabber
    _warm_up(grabber)

    source.mode = "blob"
    for _ in range(settings.DEFAULTS["persistence"]):
        grabber.grab_once()
    assert grabber.snapshot().motion is True

    resp = app.test_client().post("/api/motion/reset")
    assert resp.status_code == 200
    assert resp.get_json() == {"ok": True}

    # The reset drops the model entirely, so the (now-blob) scene must be
    # relearned as background from scratch before motion means anything again.
    source.mode = "background"
    _warm_up(grabber)
    assert grabber.snapshot().motion is False

    # A fresh blob re-triggers motion, proving the old model was actually
    # dropped rather than left in place with stale state.
    source.mode = "blob"
    for _ in range(settings.DEFAULTS["persistence"]):
        grabber.grab_once()
    assert grabber.snapshot().motion is True


# --- review regressions: motion never gates delivery; config cross-check; reset clears signal ---


class MonoCaptureSource(CaptureSource):
    """Returns a single-channel (grayscale/IR) frame — models a night camera.

    Regression guard for the delivery/motion split: previously _compute_motion
    called cv2.cvtColor(BGR2GRAY) on this 2D frame, which raised and failed the
    whole grab, so a perfectly working mono camera looked dead.
    """

    def __init__(self, device: "int | str" = 0) -> None:
        del device

    def read(self) -> np.ndarray:
        return np.full((120, 160), 80, dtype=np.uint8)  # 2D, single-channel

    def close(self) -> None:
        pass


def test_mono_camera_delivers_frame_and_motion_never_gates(config_path):
    # A motion-compute quirk (here a 2D mono frame) must NOT suppress delivery.
    app = create_app(source_factory=MonoCaptureSource, start_grabber=False)
    app.grabber.grab_once()
    snap = app.grabber.snapshot()
    assert snap.frame is not None      # frame published despite the mono ROI
    assert snap.frame_id == 1
    assert snap.last_error is None     # a good read is never marked failed by motion
    resp = app.test_client().get("/frame")
    assert resp.status_code == 200
    assert resp.content_type == "image/jpeg"


def test_post_config_min_area_ge_max_area_fraction_is_400(client):
    # Both individually valid, but an inverted pair makes motion impossible.
    resp = client.post("/api/config", json={"min_area": 0.7, "max_area_fraction": 0.6})
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_post_config_partial_min_area_checked_against_live_max(client):
    # A min_area-only POST is cross-checked against the persisted max (default 0.6).
    assert client.post("/api/config", json={"min_area": 0.9}).status_code == 400
    # A value that stays below the live max is accepted.
    assert client.post("/api/config", json={"min_area": 0.05}).status_code == 200


def test_reset_motion_clears_published_signal(motion_app):
    # reset_motion must neutralize the last published motion/bbox so a config
    # change can't serve a stale motion=true / old-ROI bbox until the next grab.
    app, source = motion_app
    grabber = app.grabber
    _warm_up(grabber)
    source.mode = "blob"
    for _ in range(settings.DEFAULTS["persistence"]):
        grabber.grab_once()
    assert grabber.snapshot().motion is True

    grabber.reset_motion()
    snap = grabber.snapshot()          # no new grab yet
    assert snap.motion is False
    assert snap.bbox is None
    assert snap.area == 0.0


# --- focus: default + config ---


def test_focus_defaults_to_null(client):
    # A fresh install has no idea of the flap distance, so focus defaults to null
    # (continuous autofocus). No-op push to a non-focus source must not error.
    assert client.get("/api/config").get_json()["focus"] is None


def test_startup_pushes_persisted_focus_to_source(config_path):
    # A persisted manual focus must be handed to the source at boot, so the lens
    # is locked to the saved position without waiting for a config POST.
    config_path.write_text(json.dumps({**settings.DEFAULTS, "focus": 4.0}))
    created = {}

    def factory(device):
        created["source"] = FocusableCaptureSource(device)
        return created["source"]

    create_app(source_factory=factory, start_grabber=False)
    assert created["source"].set_focus_calls == [4.0]
    assert created["source"].focus_value == 4.0


# --- GET /api/capabilities ---


def test_capabilities_null_focus_for_plain_source(client):
    # FakeCaptureSource has no lens → focus capability is null, so the UI hides
    # the focus control.
    resp = client.get("/api/capabilities")
    assert resp.status_code == 200
    # `awb` rides the same capability probe; the fake has neither lens nor gains.
    assert resp.get_json() == {"focus": None, "awb": None}


def test_capabilities_reports_focus_range_for_focusable_source(focus_app):
    app, _source = focus_app
    resp = app.test_client().get("/api/capabilities")
    assert resp.status_code == 200
    assert resp.get_json() == {"focus": {"min": 0.0, "max": 10.0}, "awb": None}


# --- POST /api/config: focus ---


def test_post_config_focus_updates_persists_and_applies(focus_app, config_path):
    app, source = focus_app
    client = app.test_client()

    resp = client.post("/api/config", json={"focus": 2.5})
    assert resp.status_code == 200
    assert resp.get_json() == _expected_config(focus=2.5)

    assert client.get("/api/config").get_json()["focus"] == 2.5
    assert json.loads(config_path.read_text())["focus"] == 2.5
    # The app pushed the new focus onto the live source (startup None, then 2.5).
    assert source.focus_value == 2.5
    assert source.set_focus_calls == [None, 2.5]


def test_post_config_focus_null_switches_back_to_autofocus(focus_app):
    app, source = focus_app
    client = app.test_client()

    client.post("/api/config", json={"focus": 2.5})
    resp = client.post("/api/config", json={"focus": None})
    assert resp.status_code == 200
    assert resp.get_json()["focus"] is None
    assert source.focus_value is None
    assert source.set_focus_calls == [None, 2.5, None]


def test_post_config_unchanged_focus_does_not_reapply(focus_app):
    # A POST that doesn't move focus (or omits it) must not re-push it to the
    # source — set_focus stays at the single startup call.
    app, source = focus_app
    client = app.test_client()
    client.post("/api/config", json={"rotation": 90})
    client.post("/api/config", json={"focus": None})  # equals the current value
    assert source.set_focus_calls == [None]


@pytest.mark.parametrize("focus", ["x", -1, 101, True])
def test_post_config_invalid_focus_is_400(focus_app, focus):
    app, _source = focus_app
    resp = app.test_client().post("/api/config", json={"focus": focus})
    assert resp.status_code == 400
    assert "error" in resp.get_json()


# --- POST /api/focus/autofocus ---


def test_autofocus_locks_result_and_persists(focus_app, config_path):
    app, source = focus_app
    client = app.test_client()

    resp = client.post("/api/focus/autofocus")
    assert resp.status_code == 200
    assert resp.get_json() == {"focus": FocusableCaptureSource.AF_RESULT}

    # Locked on the source, reflected by GET, and persisted for next boot.
    assert source.focus_value == FocusableCaptureSource.AF_RESULT
    assert client.get("/api/config").get_json()["focus"] == FocusableCaptureSource.AF_RESULT
    assert json.loads(config_path.read_text())["focus"] == FocusableCaptureSource.AF_RESULT


def test_autofocus_on_source_without_focus_is_422(client):
    # FakeCaptureSource's inherited autofocus_once() returns None → 422, not 500.
    resp = client.post("/api/focus/autofocus")
    assert resp.status_code == 422
    assert "error" in resp.get_json()


def test_autofocus_convergence_failure_is_503_not_422(config_path):
    # An AF-capable camera that can't converge raises CaptureError → 503 (a
    # retryable outage), distinct from the None → 422 "no focus hardware" case.
    class AfFailSource(FocusableCaptureSource):
        def autofocus_once(self):
            raise CaptureError("autofocus did not converge")

    app = create_app(source_factory=AfFailSource, start_grabber=False)
    resp = app.test_client().post("/api/focus/autofocus")
    assert resp.status_code == 503
    assert "error" in resp.get_json()


# --- PicameraCaptureSource focus, absent-dependency path ---


def _skip_if_picamera2_installed() -> None:
    try:
        import picamera2  # noqa: F401
    except ImportError:
        return
    pytest.skip("picamera2 is installed; this checks the absent-dependency path")


def test_picamera_focus_capabilities_none_without_picamera2():
    # Off a Pi, opening the camera fails, so focus capability must degrade to
    # None (config UI hides focus) rather than raise.
    _skip_if_picamera2_installed()
    from edge.capture.picamera_source import PicameraCaptureSource

    assert PicameraCaptureSource(0).focus_capabilities() is None


def test_picamera_autofocus_raises_without_picamera2():
    _skip_if_picamera2_installed()
    from edge.capture.picamera_source import PicameraCaptureSource

    with pytest.raises(CaptureError):
        PicameraCaptureSource(0).autofocus_once()


def test_picamera_set_focus_before_open_is_noop():
    # set_focus() must be safe before the camera opens (no import, no raise): it
    # just records the desired value to apply on the next open.
    from edge.capture.picamera_source import PicameraCaptureSource

    source = PicameraCaptureSource(0)
    source.set_focus(2.0)  # must not raise even though picamera2 may be absent
    assert source._focus == 2.0


# --- White balance + tuning file (docs/NOIR_SWAP.md item 1) -------------------
#
# A fixed door scene wants a LOCKED white balance for the same reason it wants a
# locked lens: auto WB re-estimates the illuminant every frame, so a static scene's
# pixels drift — which moves the day/night colourfulness statistic and smears the
# day colour cue. These pin the plumbing without a Pi: capability gating, the
# settle-and-lock endpoint, persistence, and the ordering that stops a tuning-file
# change from discarding the gains pushed just before it.


class AwbCaptureSource(FakeCaptureSource):
    """A fake source advertising settable colour gains and a tuning file.

    Records every set_awb/set_tuning_file call in ONE ordered list, because the
    ordering is load-bearing: a tuning change rebuilds the camera, so gains pushed
    first would be thrown away with it.
    """

    LOCK_RESULT = (1.85, 2.10)  # gains awb_lock_once() "settles" on

    def __init__(self, device: "int | str" = 0) -> None:
        super().__init__(device)
        self.awb_value = None
        self.tuning_value = None
        self.calls: "list[tuple]" = []

    def awb_capabilities(self) -> "dict":
        return {"min": 0.0, "max": 32.0}

    def set_awb(self, gains) -> None:
        self.awb_value = gains
        self.calls.append(("awb", gains))

    def set_tuning_file(self, name) -> None:
        self.tuning_value = name
        self.calls.append(("tuning", name))

    def awb_lock_once(self):
        self.awb_value = self.LOCK_RESULT
        return self.LOCK_RESULT


@pytest.fixture
def awb_app(config_path):
    created = {}

    def factory(device):
        created["source"] = AwbCaptureSource(device)
        return created["source"]

    app = create_app(source_factory=factory, start_grabber=False)
    return app, created["source"]


def test_capabilities_reports_awb_range_for_an_awb_source(awb_app):
    app, _source = awb_app
    assert app.test_client().get("/api/capabilities").get_json()["awb"] == {
        "min": 0.0, "max": 32.0
    }


def test_boot_pushes_tuning_file_before_white_balance(awb_app):
    # Ordering, not just presence: set_tuning_file tears the camera down, so gains
    # applied first would be discarded on the reopen and the lock silently lost.
    _app, source = awb_app
    kinds = [k for k, _v in source.calls]
    assert kinds.index("tuning") < kinds.index("awb")


def test_post_config_awb_gains_persists_and_applies(awb_app, config_path):
    app, source = awb_app
    client = app.test_client()

    resp = client.post("/api/config", json={"awb_gains": [1.8, 2.2]})
    assert resp.status_code == 200
    assert resp.get_json()["awb_gains"] == [1.8, 2.2]
    assert client.get("/api/config").get_json()["awb_gains"] == [1.8, 2.2]
    assert json.loads(config_path.read_text())["awb_gains"] == [1.8, 2.2]
    # Pushed to the live source as a PAIR, the shape the CaptureSource contract wants.
    assert source.awb_value == (1.8, 2.2)


def test_post_config_awb_null_returns_to_auto(awb_app, config_path):
    app, source = awb_app
    client = app.test_client()
    client.post("/api/config", json={"awb_gains": [1.8, 2.2]})

    resp = client.post("/api/config", json={"awb_gains": None})
    assert resp.status_code == 200
    assert resp.get_json()["awb_gains"] is None
    assert json.loads(config_path.read_text())["awb_gains"] is None
    assert source.awb_value is None


@pytest.mark.parametrize(
    "bad",
    [[1.0], [1.0, 2.0, 3.0], [0, 2.0], [-1.0, 2.0], [1.0, 99.0], [True, 2.0], "auto", 1.5],
)
def test_post_config_rejects_bad_awb_gains(awb_app, bad):
    # A zero or negative gain would black out a channel; a bool would coerce to 1.0
    # silently. All rejected BEFORE reaching libcamera, as focus is.
    app, _source = awb_app
    resp = app.test_client().post("/api/config", json={"awb_gains": bad})
    assert resp.status_code == 400


@pytest.mark.parametrize("bad", ["../etc/passwd", "/abs/path.json", "sub\\dir.json", "", 5])
def test_post_config_rejects_a_pathlike_tuning_file(awb_app, bad):
    # The value is resolved against libcamera's tuning dirs, so it must stay a NAME.
    app, _source = awb_app
    resp = app.test_client().post("/api/config", json={"tuning_file": bad})
    assert resp.status_code == 400


def test_post_config_tuning_file_persists_and_applies(awb_app, config_path):
    app, source = awb_app
    client = app.test_client()

    resp = client.post("/api/config", json={"tuning_file": "imx708_noir.json"})
    assert resp.status_code == 200
    assert resp.get_json()["tuning_file"] == "imx708_noir.json"
    assert json.loads(config_path.read_text())["tuning_file"] == "imx708_noir.json"
    assert source.tuning_value == "imx708_noir.json"


def test_tuning_change_re_pushes_the_locked_white_balance(awb_app):
    # The regression this ordering exists to prevent: changing the tuning file
    # rebuilds the camera, so a previously-locked WB must be re-applied afterwards
    # or the scene silently reverts to auto — moving every downstream colour reading.
    app, source = awb_app
    client = app.test_client()
    client.post("/api/config", json={"awb_gains": [1.8, 2.2]})
    source.calls.clear()

    client.post("/api/config", json={"tuning_file": "imx708_noir.json"})
    assert source.calls == [("tuning", "imx708_noir.json"), ("awb", (1.8, 2.2))]


def test_awb_lock_endpoint_locks_persists_and_reports(awb_app, config_path):
    app, source = awb_app
    resp = app.test_client().post("/api/awb/lock")
    assert resp.status_code == 200
    assert resp.get_json() == {"awb_gains": [1.85, 2.10]}
    assert json.loads(config_path.read_text())["awb_gains"] == [1.85, 2.10]
    assert app.test_client().get("/api/config").get_json()["awb_gains"] == [1.85, 2.10]
    assert source.awb_value == AwbCaptureSource.LOCK_RESULT


def test_awb_lock_on_a_camera_without_gain_control_is_422(client):
    # The plain fake inherits the base no-op contract → awb_lock_once() returns None,
    # which means "no hardware" (a permanent 422), NOT a transient failure (503).
    resp = client.post("/api/awb/lock")
    assert resp.status_code == 422


def test_awb_lock_surfaces_a_failed_cycle_as_503(config_path):
    # A CaptureError from a CAPABLE camera is retryable — distinct from 422 above.
    class FailingAwb(AwbCaptureSource):
        def awb_lock_once(self):
            raise CaptureError("auto white balance reported no gains")

    app = create_app(source_factory=lambda d: FailingAwb(d), start_grabber=False)
    resp = app.test_client().post("/api/awb/lock")
    assert resp.status_code == 503
    assert "no gains" in resp.get_json()["error"]


def test_a_camera_only_post_preserves_the_locked_white_balance(awb_app, config_path):
    # save_settings overwrites the file wholesale, so a rotation-only POST must not
    # drop the colour settings — the same property the night_light block relies on.
    app, _source = awb_app
    client = app.test_client()
    client.post("/api/config", json={"awb_gains": [1.8, 2.2], "tuning_file": "imx708_noir.json"})

    client.post("/api/config", json={"rotation": 90})
    saved = json.loads(config_path.read_text())
    assert saved["awb_gains"] == [1.8, 2.2]
    assert saved["tuning_file"] == "imx708_noir.json"


# --- /audio and /api/mic (docs/specs/2026-12-30-mic-sound-in-visit-videos.md) -----------


def _mic_app(mic):
    return create_app(source_factory=FakeCaptureSource, start_grabber=False, mic=mic)


def _live_mic():
    from edge.tests.test_mic import FakeProc, Popen, block, wait_until
    from edge.actuators.mic import MicCapture

    proc = FakeProc()
    m = MicCapture(popen=Popen(proc), which=lambda _: "/usr/bin/arecord", device="hw:x")
    m.start()
    for _ in range(3):
        proc.stdout.feed(block(100, 200))
    assert wait_until(lambda: m._next_seq == 3 * 3200)
    return m


def _read_audio_parts(resp, n):
    from shared import wire

    buf = b""
    parts = []
    for chunk in resp.response:
        buf += chunk
        while True:
            end = buf.find(b"\r\n\r\n")
            if end < 0:
                break
            meta, length = wire.parse_audio_part_headers(buf[: end + 4])
            total = end + 4 + length + 2
            if len(buf) < total:
                break
            body = buf[end + 4 : end + 4 + length]
            assert buf[end + 4 + length : total] == b"\r\n"
            parts.append((meta, body))
            buf = buf[total:]
        if len(parts) >= n:
            break
    resp.close()
    return parts


def test_audio_streams_parts_with_wire_headers():
    mic = _live_mic()
    try:
        resp = _mic_app(mic).test_client().get(f"/audio?epoch={mic.epoch}&from=0", buffered=False)
        assert resp.status_code == 200
        assert resp.mimetype == "multipart/x-mixed-replace"
        parts = _read_audio_parts(resp, 3)
        assert [m.seq for m, _ in parts] == [0, 3200, 6400]
        for meta, body in parts:
            assert meta.epoch == mic.epoch
            assert len(body) % 2 == 0 and len(body) == 3200 * 2
            assert meta.age_ms >= 0
    finally:
        mic.stop()


def test_audio_live_edge_has_no_backlog_and_ends_when_mic_stops():
    import threading

    mic = _live_mic()
    # The test client pulls the first chunk inside get(), so arm the stop before it.
    threading.Timer(0.3, mic.stop).start()
    resp = _mic_app(mic).test_client().get("/audio", buffered=False)
    assert resp.status_code == 200
    assert list(resp.response) == []  # nothing new, and the stream ends on stop
    resp.close()


def test_audio_bad_from_is_400():
    mic = _live_mic()
    try:
        assert _mic_app(mic).test_client().get("/audio?from=abc").status_code == 400
    finally:
        mic.stop()


def test_audio_503_when_mic_down():
    from edge.actuators.mic import MicCapture
    from edge.tests.test_mic import Popen

    mic = MicCapture(popen=Popen(FileNotFoundError()), which=lambda _: None, retry_s=60)
    mic.start()
    try:
        from edge.tests.test_mic import wait_until

        assert wait_until(lambda: mic.status()["last_error"])
        r = _mic_app(mic).test_client().get("/audio")
        assert r.status_code == 503 and r.get_json() == {"error": "arecord not found"}
    finally:
        mic.stop()
    # The app-owned default (not started in tests) is down too.
    r = create_app(source_factory=FakeCaptureSource, start_grabber=False).test_client().get("/audio")
    assert r.status_code == 503


def test_api_mic_shape():
    mic = _live_mic()
    try:
        body = _mic_app(mic).test_client().get("/api/mic").get_json()
        assert set(body) == {"available", "capturing", "device", "epoch", "level_dbfs", "last_error"}
        assert body["capturing"] is True and body["device"] == "hw:x" and body["epoch"] == mic.epoch
        assert isinstance(body["level_dbfs"], float) and body["last_error"] is None
    finally:
        mic.stop()
    body = create_app(source_factory=FakeCaptureSource, start_grabber=False).test_client().get("/api/mic").get_json()
    assert body["capturing"] is False and body["epoch"] is None and body["level_dbfs"] is None
