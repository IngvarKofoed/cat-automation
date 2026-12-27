"""The alarm releases the drop mechanism while it sounds and the Pi locks it again after.

``AlarmDrop`` is driven against the REAL edge ``DropLock`` (on a fake servo), then through the
alarm over the simulated door, then over HTTP
against the real edge app, because the two tiers must agree on the contract.
"""
from __future__ import annotations

import threading

import pytest

from compute.ingest import EdgeClient, EdgeUnavailable
from compute.learning import deterrent
from compute.learning.alarm_drop import RELOCK_S, AlarmDrop
from compute.tests.test_api_deterrent import FakeEdge, _app, _store
from compute.tests.test_foreign_cat_alarm import Door
from edge.actuators.drop_lock import PC, DropLock, LockRefused
from edge.actuators.servo import Servo


class _Servo:
    timing = "hardware"

    def write(self, angle):
        pass

    def close(self):
        pass


class Drop:
    """The edge's own lock behind the two client calls; records each command sent."""

    def __init__(self, monkeypatch, allowed=True) -> None:
        monkeypatch.delenv("CAT_EDGE_SERVO_PIN", raising=False)
        self.pi_lock = DropLock(Servo(lambda pin: _Servo(), lambda: False))
        self.pi_lock.allow_pc(allowed)
        self.sent: "list[tuple[bool, float]]" = []
        self.lose_answer = False
        self.lose_relock = False  # drop the next delayed lock before it reaches the Pi
        self.down = False

    def get_lock(self):
        if self.down:
            raise EdgeUnavailable("connection refused")
        return self.pi_lock.status()

    def set_lock(self, locked, delay_s=0):
        self.sent.append((locked, delay_s))
        if locked and self.lose_relock:
            self.lose_relock = False
            raise EdgeUnavailable("connection refused")
        try:
            self.pi_lock.lock(delay_s, PC) if locked else self.pi_lock.unlock(PC)
        except LockRefused as e:
            return e.status, {"error": str(e)}
        if self.lose_answer:
            self.lose_answer = False
            raise EdgeUnavailable("timed out")
        return 200, self.pi_lock.status()


@pytest.fixture
def drop(monkeypatch):
    f = Drop(monkeypatch)
    yield f
    f.pi_lock.close()


def test_locked_drop_opens_and_every_clip_puts_the_lock_off(drop):
    drop.pi_lock.lock()
    af = AlarmDrop(drop)
    af.clip_played(2.0)
    assert drop.pi_lock.status()["locked"] is False
    assert drop.pi_lock.status()["lock_in_s"] == pytest.approx(2.0 + RELOCK_S, abs=0.5)
    af.clip_played(6.5)
    assert drop.pi_lock.status()["lock_in_s"] == pytest.approx(6.5 + RELOCK_S, abs=0.5)
    assert drop.sent == [(False, 0), (True, 12.0), (True, 16.5)]


def test_open_drop_is_left_open(drop):
    drop.pi_lock.unlock()
    af = AlarmDrop(drop)
    af.clip_played(2.0)
    af.clip_played(2.0)
    assert drop.sent == []


def test_unknown_state_opens_but_does_not_lock(drop):
    af = AlarmDrop(drop)
    af.clip_played(2.0)
    af.clip_played(2.0)
    assert drop.sent == [(False, 0)]


def test_a_pending_delayed_lock_is_put_off_not_lost(drop):
    # A person's "Lock in 10 s", or the last alarm's relock: a new alarm must still end locked.
    drop.pi_lock.unlock()
    drop.pi_lock.lock(5)
    af = AlarmDrop(drop)
    af.clip_played(2.0)
    af.clip_played(2.0)
    assert drop.sent == [(False, 0), (True, 12.0), (True, 12.0)]


@pytest.mark.parametrize("by_hand", ["lock", "unlock"])
def test_a_person_wins_for_the_rest_of_the_alarm(drop, by_hand):
    drop.pi_lock.lock()
    af = AlarmDrop(drop)
    af.clip_played(2.0)
    getattr(drop.pi_lock, by_hand)()
    n = len(drop.sent)
    af.clip_played(2.0)
    af.clip_played(2.0)
    assert len(drop.sent) == n
    s = drop.pi_lock.status()
    assert s["locked"] is (by_hand == "lock") and s["lock_in_s"] is None


def test_relocked_between_distant_clips_opens_again(drop):
    drop.pi_lock.lock()
    af = AlarmDrop(drop)
    af.clip_played(2.0)
    drop.pi_lock._lock_due(drop.pi_lock._pending)  # the delay ran out: clips kept failing
    af.clip_played(2.0)
    s = drop.pi_lock.status()
    assert s["locked"] is False and s["lock_in_s"] is not None


def test_lost_unlock_answer_still_ends_locked(drop):
    drop.pi_lock.lock()
    drop.lose_answer = True
    af = AlarmDrop(drop)
    af.clip_played(2.0)
    assert drop.pi_lock.status()["lock_in_s"] is None
    af.clip_played(2.0)
    assert drop.pi_lock.status()["lock_in_s"] is not None


def test_lost_unlock_answer_from_an_unknown_state_does_not_lock(drop):
    drop.lose_answer = True
    af = AlarmDrop(drop)
    af.clip_played(2.0)
    af.clip_played(2.0)
    af.finish()
    assert drop.sent == [(False, 0)] and drop.pi_lock.status()["lock_in_s"] is None


def test_a_persons_delayed_lock_during_the_alarm_wins(drop):
    drop.pi_lock.lock()
    af = AlarmDrop(drop)
    af.clip_played(2.0)
    drop.pi_lock.lock(60)
    n = len(drop.sent)
    af.clip_played(2.0)
    af.finish()
    assert len(drop.sent) == n and drop.pi_lock.status()["lock_in_s"] > 50


@pytest.mark.parametrize("lost", ["lose_answer", "lose_relock"])
def test_a_lock_lost_on_the_last_clip_is_sent_when_the_alarm_ends(drop, lost):
    drop.pi_lock.lock()
    setattr(drop, lost, True)
    af = AlarmDrop(drop)
    af.clip_played(2.0)
    assert drop.pi_lock.status()["locked"] is False and drop.pi_lock.status()["lock_in_s"] is None
    af.finish()
    assert drop.pi_lock.status()["lock_in_s"] == pytest.approx(RELOCK_S, abs=0.5)


def test_the_end_of_the_alarm_leaves_a_persons_unlock(drop):
    drop.pi_lock.lock()
    drop.lose_relock = True
    af = AlarmDrop(drop)
    af.clip_played(2.0)
    drop.pi_lock.unlock()
    af.finish()
    assert drop.pi_lock.status()["lock_in_s"] is None


def test_switched_off_on_the_pi_moves_nothing_and_never_raises(monkeypatch):
    drop = Drop(monkeypatch, allowed=False)
    drop.pi_lock.lock()
    af = AlarmDrop(drop)
    af.clip_played(2.0)
    assert drop.pi_lock.status()["locked"] is True
    drop.down = True
    af.clip_played(2.0)
    drop.down = False
    drop.pi_lock.allow_pc(True)  # switched on mid-alarm: the next clip opens it
    af.clip_played(2.0)
    assert drop.pi_lock.status()["locked"] is False
    drop.pi_lock.close()


def test_client_without_a_lock_is_ignored():
    AlarmDrop(object()).clip_played(2.0)
    AlarmDrop(None).clip_played(2.0)


# --- through the alarm ---------------------------------------------------------------


def _door_with(tmp_path, drop):
    door = Door(tmp_path)
    door.pi.get_lock, door.pi.set_lock = drop.get_lock, drop.set_lock
    return door


def test_foreign_cat_alarm_opens_the_drop_and_leaves_the_relock_to_the_pi(tmp_path, drop):
    drop.pi_lock.lock()
    door = _door_with(tmp_path, drop)
    for _ in range(8):
        door.second(door.tom_at())
    for _ in range(6):
        door.second()
    [row] = door.rows()
    assert row["ended"] == "gone" and row["clips_played"] >= 2
    assert drop.sent[0] == (False, 0)
    assert [locked for locked, _ in drop.sent[1:]] == [True] * row["clips_played"]
    assert drop.pi_lock.status()["lock_in_s"] is not None


def test_alarm_end_sends_the_lock_its_clips_lost(tmp_path, drop):
    drop.pi_lock.lock()
    door = _door_with(tmp_path, drop)
    real, up = drop.set_lock, [False]
    def no_locks(locked, delay_s=0):
        if locked and not up[0]:
            raise EdgeUnavailable("timed out")
        return real(locked, delay_s)
    door.pi.set_lock = no_locks
    for _ in range(8):
        door.second(door.tom_at())
    up[0] = True
    for _ in range(6):
        door.second()
    assert door.rows()[0]["ended"] == "gone"
    assert drop.pi_lock.status()["lock_in_s"] is not None


def test_no_unlock_for_a_resident_or_a_silent_pi(tmp_path, drop):
    drop.pi_lock.lock()
    door = _door_with(tmp_path, drop)
    for _ in range(8):
        door.second(door.mittens_at())
    for _ in range(10):
        door.second()
    door.pi.enabled = False
    for _ in range(8):
        door.second(door.tom_at())
    assert door.rows()[0]["clips_played"] == 0
    assert drop.sent == []


def test_a_test_play_never_opens_the_drop(tmp_path, drop):
    drop.pi_lock.lock()
    door = _door_with(tmp_path, drop)
    assert deterrent.play_test_clip(door.store, door.pi, "alarm1", door.now)["outcome"] == "played"
    assert drop.sent == []


# --- over HTTP, and the admin read ----------------------------------------------------


def test_contract_with_the_real_edge(tmp_path, monkeypatch, drop):
    from werkzeug.serving import make_server

    from edge.capture.fake_source import FakeCaptureSource
    from edge.server.app import create_app as create_edge

    monkeypatch.setenv("CAT_EDGE_CONFIG", str(tmp_path / "settings.json"))
    edge = create_edge(source_factory=FakeCaptureSource, start_grabber=False,
                       start_scheduler=False, servo=Servo(lambda pin: _Servo(), lambda: False))
    server = make_server("127.0.0.1", 0, edge, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = EdgeClient(f"http://127.0.0.1:{server.server_port}")
        edge.drop_lock.lock()
        assert client.set_lock(False)[0] == 423
        edge.drop_lock.allow_pc(True)
        AlarmDrop(client).clip_played(2.0)
        s = client.get_lock()
        assert s["locked"] is False and s["by"] == "pc" and 11 < s["lock_in_s"] <= 12
        assert client.set_lock(True)[0] == 429
        lock = _app(_store(tmp_path / "c"), client).get("/api/deterrent").json()["pi"]["lock"]
        assert lock["pc_allowed"] is True and lock["locked"] is False
    finally:
        edge.drop_lock.close()
        server.shutdown()


def test_admin_read_survives_a_pi_without_the_lock(tmp_path):
    pi = _app(_store(tmp_path), FakeEdge()).get("/api/deterrent").json()["pi"]
    assert pi["reachable"] is True and pi["lock"]["available"] is False


# --- the Test alarm button ------------------------------------------------------------


def _button(tmp_path, drop, **edge):
    pi = FakeEdge(play=edge.get("play", (200, {"sound": "alarm6", "duration_s": 1.0})))
    pi.get_lock, pi.set_lock = drop.get_lock, drop.set_lock
    store = _store(tmp_path)
    return store, pi, _app(store, pi).post("/api/deterrent/test-alarm")


def test_test_alarm_plays_releases_and_locks_again(tmp_path, drop):
    drop.pi_lock.lock()
    store, pi, resp = _button(tmp_path, drop)
    r = resp.json()
    assert r["outcome"] == "played" and [r["sound"]] == pi.played
    assert r["sound"] in deterrent.OPENING_CLIPS
    assert r["drop"] == {"released": True, "relocks": True, "error": None}
    assert drop.sent == [(False, 0), (True, 1.0 + RELOCK_S)]
    [row] = store.list_actions()
    assert row["mode"] == "test" and row["sound"] == r["sound"]


def test_test_alarm_says_when_nothing_was_released(tmp_path, drop):
    drop.pi_lock.unlock()
    assert _button(tmp_path / "a", drop)[2].json()["drop"] == {
        "released": False, "relocks": False, "error": None}
    drop.pi_lock.lock()
    drop.pi_lock.allow_pc(False)
    d = _button(tmp_path / "b", drop)[2].json()["drop"]
    assert d["released"] is False and "switched off" in d["error"]


def test_test_alarm_that_did_not_sound_releases_nothing(tmp_path, drop):
    drop.pi_lock.lock()
    r = _button(tmp_path, drop, play=(423, {"error": "disabled"}))[2].json()
    assert r["outcome"] == "disabled" and r["drop"] is None and drop.sent == []


def test_test_alarm_refused_while_a_real_one_sounds(tmp_path, drop, monkeypatch):
    from compute.learning.live_identify import LiveIdentifyManager

    monkeypatch.setattr(LiveIdentifyManager, "alarm_status", lambda self: {"sounding": True})
    drop.pi_lock.lock()
    _store_, pi, resp = _button(tmp_path, drop)
    assert resp.status_code == 409 and pi.played == [] and drop.sent == []
