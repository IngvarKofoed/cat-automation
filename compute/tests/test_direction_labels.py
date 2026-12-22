"""Saved direction labels: the store table, the replay's views over it, and the admin routes."""
from __future__ import annotations

import sqlite3
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from compute.api.app import create_app
from compute.tests.test_direction_replay import DAY, H10, MIDNIGHT, NEAR, FAR, Door, _labels, _run, cat
from compute.tools import direction_replay as dr

NOW = MIDNIGHT + 3 * 86_400_000


def _day(tmp_path):
    d = Door(tmp_path)
    return d, [d.entered(), d.left(), d.none()]


def _span(visit, step=200):
    start, ids = visit
    return start, start + (len(ids) - 1) * step


def test_relabel_replaces_every_overlapping_label(tmp_path):
    s = Door(tmp_path).store
    s.set_direction_label(100, 200, "left")
    s.set_direction_label(300, 400, "none")
    s.set_direction_label(500, 600, "entered")
    s.set_direction_label(150, 350, "cant_tell")
    assert [(r["start_ts"], r["label"]) for r in s.direction_labels()] == [(150, "cant_tell"), (500, "entered")]
    assert s.delete_direction_labels(340, 340) == 1
    assert [r["start_ts"] for r in s.direction_labels()] == [500]


def test_bad_labels_refused(tmp_path):
    s = Door(tmp_path).store
    for args in ((1, 2, "in"), (3, 2, "left")):
        with pytest.raises(ValueError):
            s.set_direction_label(*args)
    assert s.direction_labels() == []


def test_failed_relabel_keeps_the_old_label(tmp_path):
    d, (a, _, _) = _day(tmp_path)
    d.store.set_direction_label(*_span(a), "entered")
    d.store._conn.execute(
        "CREATE TRIGGER full BEFORE INSERT ON direction_labels BEGIN SELECT RAISE(ABORT, 'full'); END")
    with pytest.raises(sqlite3.Error):
        d.store.set_direction_label(*_span(a), "left")
    d.none()     # the collector's next commit, on the same connection
    assert [r["label"] for r in d.store.direction_labels()] == ["entered"]


def test_labels_survive_clear(tmp_path):
    d, (a, _, _) = _day(tmp_path)
    d.store.set_direction_label(*_span(a), "entered")
    d.store.clear()
    assert len(d.store.direction_labels()) == 1
    r = dr.results_view(d.store, now_ms=NOW)
    assert r["n_labels"] == 1 and r["report"] is None and r["refused"]


def test_saved_labels_score_as_a_csv_does(tmp_path):
    d, (a, b, c) = _day(tmp_path)
    words = [(a, "entered"), (b, "none"), (c, "none")]
    for v, w in words:
        d.store.set_direction_label(*_span(v), w)
    saved = _run(d, saved=d.store.direction_labels())
    filed = _run(d, labels=_labels(tmp_path, [(v[0], w) for v, w in words]))
    assert saved.score.confusion == filed.score.confusion
    assert (saved.verdict, saved.reasons, saved.sweep) == (filed.verdict, filed.reasons, filed.sweep)


def test_cant_tell_is_reviewed_but_not_scored(tmp_path):
    d, (a, _, _) = _day(tmp_path)
    d.store.set_direction_label(*_span(a), "cant_tell")
    p = dr.results_view(d.store, now_ms=NOW)["report"]
    assert p["have"]["scored"] == 0 and p["cant_tell"] == 1
    assert p["days"] == [{"date": DAY.isoformat(), "visits": 3, "reviewed": 1}]


def test_disagreeing_labels_on_one_visit_leave_it_open(tmp_path):
    # Two labels made while it read as two visits, which now read as one.
    d, (a, _, _) = _day(tmp_path)
    start, end = _span(a)
    d.store.set_direction_label(start, start, "left")
    d.store.set_direction_label(end, end, "entered")
    r = dr.results_view(d.store, now_ms=NOW)["report"]
    assert r["have"]["scored"] == 0 and len(r["unmatched"]) == 2
    assert dr.day_view(d.store, DAY, now_ms=NOW)["visits"][0]["label"] is None


def test_day_view_leaves_out_visits_under_way_and_without_boxes(tmp_path):
    d, (_, _, c) = _day(tmp_path)
    d.visit([None, None])
    end = d.t - 10_000
    day = dr.day_view(d.store, DAY, now_ms=NOW)
    assert (len(day["visits"]), day["no_cat_boxes"], day["under_way"]) == (3, 1, 0)
    day = dr.day_view(d.store, DAY, now_ms=end + 1000)
    assert day["under_way"] == 4 and day["visits"] == []


def test_midnight_visit_belongs_to_the_day_it_started(tmp_path):
    d = Door(tmp_path)
    nxt = MIDNIGHT + 86_400_000
    d.visit([[cat(NEAR)], [cat(FAR)], [cat(FAR)], [cat(FAR)]], step=1000, start=nxt - 1500)
    d.visit([[cat(FAR)]] * 3, start=nxt + 3_600_000)
    assert len(dr.day_view(d.store, DAY, now_ms=NOW)["visits"]) == 1
    after = dr.day_view(d.store, DAY + timedelta(days=1), now_ms=NOW)["visits"]
    assert [v["start_ts"] for v in after] == [nxt + 3_600_000]


def test_empty_day(tmp_path):
    d, _ = _day(tmp_path)
    r = dr.day_view(d.store, DAY - timedelta(days=9), now_ms=NOW)
    assert r["visits"] == [] and r["empty"]


def test_walk_stops_soon_after_the_day(tmp_path, monkeypatch):
    d, _ = _day(tmp_path)
    d.visit([[cat(FAR)]] * 3, start=H10 + 2 * 86_400_000)
    seen = []
    real = d.store._walk_events
    monkeypatch.setattr(d.store, "_walk_events", lambda *a, **k: seen.append(real(*a, **k)) or seen[-1])
    dr.day_view(d.store, DAY, now_ms=NOW)
    assert len(seen[0][0]) == 3      # the later day was not read


def test_cli_saves_a_files_labels(tmp_path, capsys):
    d, (a, _, _) = _day(tmp_path)
    p = tmp_path / "l.csv"
    p.write_text(f"start,label,note\n{dr._stamp(a[0])},entered,checked\n")
    args = ["--since", str(DAY), "--until", str(DAY), "--dir", str(tmp_path)]
    dr.main([*args, "--labels", str(p), "--save-labels"])
    assert "Saved 1 labels" in capsys.readouterr().out
    start, end = _span(a)
    assert d.store.direction_labels() == [
        {"start_ts": start, "end_ts": end, "label": "entered", "note": "checked"}]
    dr.main([*args, "--saved-labels"])
    assert "scored 1   correct 1" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        dr.main([*args, "--save-labels"])


def test_routes(tmp_path):
    d, (a, _, _) = _day(tmp_path)
    c = TestClient(create_app(store=d.store, start_collector=False))
    day = c.get("/api/direction/day", params={"date": DAY.isoformat()}).json()
    v = day["visits"][0]
    assert (v["guess"], v["label"]) == ("entered", None)
    span = {"start_ts": v["start_ts"], "end_ts": v["end_ts"]}
    assert c.post("/api/direction/label", json={**span, "label": "left"}).status_code == 200
    p = c.get("/api/direction/results").json()["report"]
    assert [w["guess"] for w in p["wrong"]] == ["entered"]
    assert c.post("/api/direction/label", json={**span, "label": None}).json() == {"deleted": 1}
    assert c.get("/api/direction/results").json()["report"] is None
    assert c.post("/api/direction/label", json={**span, "label": "in"}).status_code == 400
    assert c.post("/api/direction/label", json=span).status_code == 422
    assert c.get("/api/direction/day", params={"date": "soon"}).status_code == 422
    assert c.get("/api/direction/day").status_code == 200
