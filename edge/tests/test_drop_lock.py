"""Tests for the drop mechanism's lock: its two positions, the delayed lock, and /api/lock."""
from __future__ import annotations

import json
import time

import pytest

from edge.actuators import drop_lock
from edge.actuators.drop_lock import PC, DropLock, LockRefused
from edge.actuators.servo import Servo, ServoUnavailable
from edge.capture.fake_source import FakeCaptureSource
from edge.server.app import create_app


class Backend:
    timing = "hardware"

    def __init__(self) -> None:
        self.writes: "list[float | None]" = []

    def write(self, angle):
        self.writes.append(angle)

    def close(self):
        pass


@pytest.fixture
def backend():
    return Backend()


@pytest.fixture
def servo(backend, monkeypatch):
    monkeypatch.delenv("CAT_EDGE_SERVO_PIN", raising=False)
    return Servo(backend_factory=lambda pin: backend, audio_hat_present=lambda: False)


@pytest.fixture
def drop(servo):
    d = DropLock(servo)
    yield d
    d.close()


@pytest.fixture
def client(servo, tmp_path, monkeypatch):
    monkeypatch.setenv("CAT_EDGE_CONFIG", str(tmp_path / "settings.json"))
    app = create_app(source_factory=FakeCaptureSource, start_grabber=False,
                     start_scheduler=False, servo=servo)
    yield app.test_client()
    app.drop_lock.close()


def _wait_for(check):
    end = time.monotonic() + 5
    while not check():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.01)


def test_lock_and_unlock_positions(drop, backend):
    assert drop.status() == {"available": True, "locked": None, "by": None,
                             "lock_in_s": None, "lock_in_by": None, "pc_allowed": False, "error": None}
    assert backend.writes == []  # starting does not move the lock
    drop.lock()
    assert drop.status()["locked"] is True
    drop.unlock()
    assert drop.status()["locked"] is False
    assert backend.writes == [90, 160]
    drop.move(120)
    assert drop.status()["locked"] is None


def test_delayed_lock_waits_then_locks(drop, backend):
    drop.unlock()
    drop.lock(0.2)
    s = drop.status()
    assert s["locked"] is False and 0 < s["lock_in_s"] <= 0.2
    assert backend.writes == [160]
    _wait_for(lambda: drop.status()["locked"])
    assert drop.status()["lock_in_s"] is None
    assert backend.writes == [160, 90]


@pytest.mark.parametrize("command,angle", [
    (lambda d: d.unlock(), 160), (lambda d: d.lock(), 90), (lambda d: d.move(120), 120)])
def test_newer_command_cancels_delayed_lock(drop, backend, command, angle):
    drop.lock(0.1)
    command(drop)
    assert drop.status()["lock_in_s"] is None
    time.sleep(0.3)
    assert backend.writes == [angle]


def test_refused_angle_leaves_a_delayed_lock(drop, backend):
    drop.lock(60)
    with pytest.raises(ValueError):
        drop.move(500)
    assert drop.status()["lock_in_s"] > 50 and backend.writes == []


def test_unlock_beats_a_delayed_lock_already_firing(drop, backend):
    drop.lock(60)
    firing = drop._pending
    drop.unlock()
    drop._lock_due(firing)
    assert backend.writes == [160]


def test_failed_delayed_lock_is_reported_until_the_next_move(drop, backend, monkeypatch):
    drop.unlock()

    def fail(angle):
        raise OSError("Input/output error")

    with monkeypatch.context() as m:
        m.setattr(backend, "write", fail)
        drop.lock(0.01)
        _wait_for(lambda: drop.status()["error"])
    s = drop.status()
    assert s["locked"] is False and s["lock_in_s"] is None and "Input/output" in s["error"]
    drop.lock()
    assert drop.status()["error"] is None


def test_second_delayed_lock_restarts_the_count(drop):
    drop.lock(5)
    drop.lock(60)
    assert drop.status()["lock_in_s"] > 50


def test_delayed_lock_refused_at_once_without_a_servo(servo):
    servo.close()
    drop = DropLock(servo)
    with pytest.raises(ServoUnavailable):
        drop.lock(10)
    assert drop.status()["lock_in_s"] is None


def test_routes(client, backend):
    assert client.get("/api/lock").get_json()["locked"] is None
    assert client.post("/api/lock", json={"locked": False, "by": "person"}).get_json()["locked"] is False
    s = client.post("/api/lock", json={"locked": True, "delay_s": 10, "by": "person"}).get_json()
    assert s["locked"] is False and 9 < s["lock_in_s"] <= 10
    # Moving the servo by hand is a newer command too.
    client.post("/api/servo", json={"angle": 120})
    assert client.get("/api/lock").get_json()["lock_in_s"] is None
    assert client.post("/api/lock", json={"locked": True, "by": "person"}).get_json()["locked"] is True
    assert backend.writes == [160, 120, 90]


@pytest.mark.parametrize("body", [
    "{}", "[]", "nope", '{"locked": 1}', '{"locked": "yes"}',
    '{"locked": true, "delay_s": -1}', '{"locked": true, "delay_s": 301}',
    '{"locked": true, "delay_s": "10"}', '{"locked": true, "delay_s": true}',
    '{"locked": true, "delay_s": NaN}', '{"locked": false, "delay_s": 10, "by": "person"}'])
def test_route_rejects_bad_body(client, backend, body):
    resp = client.post("/api/lock", data=body, content_type="application/json")
    assert resp.status_code == 400
    assert backend.writes == [] and client.get("/api/lock").get_json()["lock_in_s"] is None


def test_route_503_without_a_servo(client, servo):
    servo.close()
    for body in ({"locked": True, "by": "person"}, {"locked": False, "by": "person"}, {"locked": True, "delay_s": 10, "by": "person"}):
        assert client.post("/api/lock", json=body).status_code == 503


# --- the PC's extra rules ---


def test_pc_refused_until_allowed(drop, backend):
    for command in (lambda: drop.lock(by=PC), lambda: drop.lock(10, by=PC),
                    lambda: drop.unlock(by=PC)):
        with pytest.raises(LockRefused) as e:
            command()
        assert e.value.status == 423
    assert backend.writes == []
    drop.allow_pc(True)
    drop.unlock(by=PC)
    assert backend.writes == [160] and drop.status()["by"] == "pc"


def test_pc_loop_is_bounded_but_unlock_is_never_held_up(drop, backend):
    drop.allow_pc(True)
    refused = 0
    for _ in range(50):
        drop.unlock(by=PC)
        for delay in (0, 0.01):  # a tiny delay is no way round it
            try:
                drop.lock(delay, by=PC)
            except LockRefused as e:
                assert e.status == 429
                refused += 1
    assert refused == 100 and set(backend.writes) == {160}
    drop.lock()  # a person is not limited
    drop.unlock(by=PC)
    assert backend.writes[-2:] == [90, 160]


def test_pc_unlock_then_delayed_lock(drop, monkeypatch, backend):
    monkeypatch.setattr(drop_lock, "PC_LOCK_GAP_S", 0.1)
    drop.allow_pc(True)
    drop.unlock(by=PC)
    drop.lock(0.2, by=PC)
    _wait_for(lambda: drop.status()["locked"])
    assert backend.writes == [160, 90] and drop.status()["by"] == "pc"
    drop.lock(by=PC)  # already locked: nothing moves, so nothing to refuse


def test_status_says_who_asked_for_the_delayed_lock(drop):
    drop.allow_pc(True)
    drop.unlock(by=PC)
    drop.lock(60)
    s = drop.status()
    assert s["by"] == "pc" and s["lock_in_by"] == "person"
    drop.lock(60, by=PC)
    assert drop.status()["lock_in_by"] == "pc"
    drop.unlock()
    assert drop.status()["lock_in_by"] is None


def test_refused_pc_lock_leaves_a_persons_delayed_lock(drop):
    drop.allow_pc(True)
    drop.unlock()
    drop.lock(60)
    with pytest.raises(LockRefused):
        drop.lock(by=PC)
    assert drop.status()["lock_in_s"] > 50


def test_switching_the_pc_off_drops_only_its_own_delayed_lock(drop):
    drop.allow_pc(True)
    drop.lock(60, by=PC)
    drop.allow_pc(False)
    assert drop.status()["lock_in_s"] is None
    drop.lock(60)
    drop.allow_pc(False)
    assert drop.status()["lock_in_s"] > 50


def test_pc_switch_route_persists_and_unmarked_callers_are_the_pc(client, servo, tmp_path):
    assert client.post("/api/lock", json={"locked": False}).status_code == 423
    assert client.post("/api/lock/pc", json={"allowed": "yes"}).status_code == 400
    assert client.post("/api/lock/pc", json={"allowed": True}).get_json()["pc_allowed"] is True
    assert client.post("/api/lock", json={"locked": False}).get_json()["by"] == "pc"
    assert client.post("/api/lock", json={"locked": True}).status_code == 429
    # A camera save rewrites the whole file, and a restart reads it back.
    client.post("/api/config", json={"fps": 10})
    assert json.loads((tmp_path / "settings.json").read_text())["lock_pc_allowed"] is True
    again = create_app(source_factory=FakeCaptureSource, start_grabber=False,
                       start_scheduler=False, servo=servo)
    assert again.test_client().get("/api/lock").get_json()["pc_allowed"] is True


def test_pc_switch_off_works_even_when_it_cannot_be_saved(client, monkeypatch):
    client.post("/api/lock/pc", json={"allowed": True})

    def full_disk(settings):
        raise OSError("no space left on device")

    monkeypatch.setattr("edge.server.app.save_settings", full_disk)
    assert client.post("/api/lock/pc", json={"allowed": False}).status_code == 500
    assert client.post("/api/lock", json={"locked": True}).status_code == 423
    # "On" is the other way round: not saved, not granted.
    assert client.post("/api/lock/pc", json={"allowed": True}).status_code == 500
    assert client.get("/api/lock").get_json()["pc_allowed"] is False
