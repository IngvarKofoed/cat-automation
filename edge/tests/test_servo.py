"""Tests for the manual servo driver and its routes. No real GPIO: a fake backend."""
from __future__ import annotations

import threading

import pytest

from edge.actuators.servo import Servo, ServoUnavailable
from edge.capture.fake_source import FakeCaptureSource
from edge.server.app import create_app


class FakeServoBackend:
    def __init__(self) -> None:
        self.pin = None
        self.writes: "list[float | None]" = []
        self.released = threading.Event()
        self.closed = False

    def __call__(self, pin):  # doubles as its own factory
        self.pin = pin
        return self

    def write(self, angle):
        self.writes.append(angle)
        if angle is None:
            self.released.set()

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def _no_pin_env(monkeypatch):
    monkeypatch.delenv("CAT_EDGE_SERVO_PIN", raising=False)


@pytest.fixture
def backend():
    return FakeServoBackend()


def _servo(backend, hat=False, hold_s=60.0):
    return Servo(backend_factory=backend, audio_hat_present=lambda: hat, hold_s=hold_s)


def test_starts_on_gpio18_without_moving(backend):
    s = _servo(backend).status()
    assert backend.pin == 18 and backend.writes == []
    assert s == {"available": True, "pin": 18, "angle": None,
                 "min_angle": 0, "max_angle": 180, "error": None}


def test_move_then_signal_released_but_angle_kept(backend):
    servo = _servo(backend, hold_s=0.01)
    servo.move(45)
    assert backend.released.wait(5)
    assert backend.writes == [45, None]
    assert servo.status()["angle"] == 45


def test_superseded_release_does_not_cut_newer_move(backend):
    servo = _servo(backend)
    servo.move(10)
    stale = servo._timer
    servo.move(170)
    servo._release(stale)
    assert backend.writes == [10, 170]
    servo.close()


def test_env_overrides_pin(backend, monkeypatch):
    monkeypatch.setenv("CAT_EDGE_SERVO_PIN", "12")
    # A free pin works beside the sound card.
    assert _servo(backend, hat=True).status()["available"] is True
    assert backend.pin == 12


def test_bad_pin_env_is_unavailable(backend, monkeypatch):
    monkeypatch.setenv("CAT_EDGE_SERVO_PIN", "GPIO12")
    s = _servo(backend).status()
    assert s["available"] is False and "CAT_EDGE_SERVO_PIN" in s["error"]
    assert backend.pin is None


@pytest.mark.parametrize("pin", ["", "18", "19", "20", "21"])
def test_sound_card_pins_are_never_claimed(backend, monkeypatch, pin):
    monkeypatch.setenv("CAT_EDGE_SERVO_PIN", pin)
    servo = _servo(backend, hat=True)
    assert backend.pin is None  # claiming it is what would mute the alarm
    assert "WM8960" in servo.status()["error"]
    with pytest.raises(ServoUnavailable, match="WM8960"):
        servo.move(90)


def test_close_releases_and_is_idempotent(backend):
    servo = _servo(backend)
    servo.move(90)
    servo.close()
    servo.close()
    assert backend.closed
    with pytest.raises(ServoUnavailable):
        servo.move(0)


def _client(tmp_path, monkeypatch, servo):
    monkeypatch.setenv("CAT_EDGE_CONFIG", str(tmp_path / "settings.json"))
    return create_app(source_factory=FakeCaptureSource, start_grabber=False,
                      start_scheduler=False, servo=servo).test_client()


def test_routes_move_and_report(tmp_path, monkeypatch, backend):
    client = _client(tmp_path, monkeypatch, _servo(backend))
    assert client.get("/api/servo").get_json()["angle"] is None
    resp = client.post("/api/servo", json={"angle": 120})
    assert resp.status_code == 200 and resp.get_json()["angle"] == 120
    assert backend.writes == [120]


@pytest.mark.parametrize(
    "body", ["{}", "[]", "nope", '{"angle": true}', '{"angle": "90"}', '{"angle": null}',
             '{"angle": -1}', '{"angle": 181}', '{"angle": NaN}', '{"angle": Infinity}'])
def test_route_rejects_bad_angle(tmp_path, monkeypatch, backend, body):
    client = _client(tmp_path, monkeypatch, _servo(backend))
    resp = client.post("/api/servo", data=body, content_type="application/json")
    assert resp.status_code == 400
    assert backend.writes == []


def test_route_503_with_reason_when_unavailable(tmp_path, monkeypatch, backend):
    client = _client(tmp_path, monkeypatch, _servo(backend, hat=True))
    resp = client.post("/api/servo", json={"angle": 90})
    assert resp.status_code == 503 and "WM8960" in resp.get_json()["error"]
