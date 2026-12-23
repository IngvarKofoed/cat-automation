"""Direction on the feed and who's home: the fold, the store, the routes."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from compute.api.app import create_app
from compute.tests.test_direction_replay import FAR, H10, JPEG, NEAR, Door, cat
from compute.tracking import occupancy as occ
from compute.tracking.direction import jpeg_size

DAY = 86_400_000
F, N = 0.6, 0.01


def _fold(*steps):
    return occ.fold([(i + 1, *s) for i, s in enumerate(steps)])[0]


IN, OUT = ("entered", F, N), ("left", N, F)
AWAY, AT_FLAP, UNSURE = ("none", F, F), ("none", N, N), ("unsure", None, None)


@pytest.mark.parametrize("steps,state,since,doubt", [
    ((), None, None, None),
    ((IN,), "home", 1, None),
    ((OUT, IN), "home", 2, None),
    ((IN, IN), "home", 2, "missed_crossing"),
    ((OUT, OUT), "out", 2, "missed_crossing"),
    ((IN, IN, OUT), "out", 3, None),
    ((IN, AWAY), "out", 2, "seen_outside"),
    ((IN, AWAY, AWAY), "out", 2, "seen_outside"),
    ((IN, AWAY, IN), "home", 3, None),
    ((OUT, AWAY), "out", 1, None),
    ((IN, AT_FLAP), "home", 1, None),
    ((IN, UNSURE), "home", 1, "unclear_visit"),
    ((IN, AWAY, UNSURE), "out", 2, "unclear_visit"),
    ((AWAY, UNSURE), None, None, None),
    ((IN, UNSURE, ("correction", "out", None)), "out", 3, None),
    ((("correction", "home", None), IN), "home", 2, "missed_crossing"),
])
def test_fold(steps, state, since, doubt):
    st = _fold(*steps)
    assert (st["state"], st["since_ts"], st["doubt"]) == (state, since, doubt)
    assert st["by_hand"] == (bool(steps) and steps[-1][0] == "correction")


def test_two_crossings_settle_the_answer():
    import itertools
    kinds = [IN, OUT, AWAY, AT_FLAP, UNSURE, ("correction", "home", None)]
    for tail in itertools.product(kinds, repeat=4):
        alone, n = occ.fold([(i + 10, *s) for i, s in enumerate(tail)])
        if n < 2:
            continue
        for head in kinds:
            assert occ.fold([(1, *head)] + [(i + 10, *s) for i, s in enumerate(tail)])[0] == alone


def test_jpeg_size(tmp_path):
    p = tmp_path / "a.jpg"
    p.write_bytes(JPEG)
    assert jpeg_size(str(p)) == (640, 480)
    for bad in (b"", b"nope", JPEG[:20], b"\xff\xd8\xff"):
        p.write_bytes(bad)
        assert jpeg_size(str(p)) is None
    assert jpeg_size(str(tmp_path / "gone.jpg")) is None


class House(Door):
    def __init__(self, tmp_path):
        super().__init__(tmp_path)
        s = self.store
        self.kali = s.create_cat("Kali", is_resident=True)["id"]
        self.saffi = s.create_cat("Saffi", is_resident=True)["id"]
        self.tom = s.create_cat("Tom", is_resident=False)["id"]
        (tmp_path / "gallery.npz").write_bytes(b"\0")      # promote only checks it exists
        self.model = s.add_model_version(
            status="draft", kind="gallery", backbone="b", imgsz=224, n_cats=3, n_vectors=3,
            threshold=0.5, quality="gallery", metrics=None, gallery_dir=str(tmp_path))
        s.promote_model(self.model)

    def by(self, who, visit):
        self.store.write_identifications_batch([(f, self.model, who, 0.1, None) for f in visit[1]])
        return visit[0]

    def home(self, now=None):
        r = self.store.home_status(self.t if now is None else now)
        assert r["incomplete"] is False
        return {c["cat_id"]: c for c in r["cats"]}


@pytest.fixture
def house(tmp_path):
    return House(tmp_path)


def test_arrow_only_for_our_cats(house):
    house.by(house.kali, house.entered())
    house.by(house.kali, house.left())
    house.by(house.kali, house.none())
    house.by(house.kali, house.visit([[cat(FAR), cat([400, 300, 500, 470, 0.8])]] * 3))
    house.by(house.tom, house.entered())
    house.entered()
    ev = house.store.events(None, None, with_direction=True)["events"]
    assert [e["direction"] for e in ev] == [None, None, "unsure", "none", "left", "entered"]
    assert "direction" not in house.store.events(None, None)["events"][0]


def test_home_follows_the_last_crossing(house):
    house.by(house.kali, house.left())
    t = house.by(house.kali, house.entered())
    house.by(house.tom, house.left())
    h = house.home()
    assert set(h) == {house.kali, house.saffi}
    assert (h[house.kali]["state"], h[house.kali]["since_ts"], h[house.kali]["doubt"]) == ("home", t, None)
    assert h[house.saffi]["state"] is None
    seen = house.by(house.kali, house.none())
    k = house.home()[house.kali]
    assert (k["state"], k["since_ts"], k["doubt"]) == ("out", seen, "seen_outside")


def test_correction_holds_until_the_next_crossing_and_survives_clear(house):
    house.by(house.kali, house.entered())
    house.store.set_home(house.kali, "out", now_ms=house.t)
    k = house.home(house.t + 1)[house.kali]
    assert (k["state"], k["by_hand"], k["since_ts"]) == ("out", True, house.t)
    house.t += 1000
    house.by(house.kali, house.entered())
    k = house.home()[house.kali]
    assert (k["state"], k["by_hand"], k["doubt"]) == ("home", False, None)
    house.store.clear()
    assert house.home()[house.kali]["by_hand"] is True


def test_reads_further_back_only_when_needed(house, monkeypatch):
    walks = []
    real = house.store._walk_events
    monkeypatch.setattr(house.store, "_walk_events",
                        lambda *a, **k: walks.append(k["max_pages"]) or real(*a, **k))
    for who in (house.kali, house.saffi):
        house.by(who, house.left())
        house.by(who, house.entered())
    house.home()
    assert len(walks) == 1
    assert house.home(house.t + 5 * DAY)[house.kali]["state"] == "home"
    assert max(walks) > walks[0]        # the wider window was read
    assert house.home(house.t + 15 * DAY)[house.kali]["state"] is None


def test_truncated_walk_reports_nothing(house, monkeypatch):
    house.by(house.kali, house.entered())
    monkeypatch.setattr(house.store, "_walk_events", lambda *a, **k: ([], True))
    r = house.store.home_status(house.t)
    assert r["incomplete"] is True and {c["state"] for c in r["cats"]} == {None}


def test_routes(house):
    c = TestClient(create_app(store=house.store, start_collector=False))
    r = c.post(f"/api/cats/{house.kali}/home", json={"state": "out"})
    assert r.status_code == 200 and r.json()["state"] == "out" and r.json()["by_hand"] is True
    got = {x["cat_id"]: x["state"] for x in c.get("/api/cats/home").json()["cats"]}
    assert got == {house.kali: "out", house.saffi: None}
    assert c.post("/api/cats/999/home", json={"state": "out"}).status_code == 404
    assert c.post(f"/api/cats/{house.tom}/home", json={"state": "out"}).status_code == 400
    assert c.post(f"/api/cats/{house.kali}/home", json={"state": "away"}).status_code == 400
    house.store.update_cat(house.saffi, {"active": False})
    assert c.post(f"/api/cats/{house.saffi}/home", json={"state": "home"}).status_code == 400
    assert len(c.get("/api/cats/home").json()["cats"]) == 1


def test_a_visits_frames_are_read_by_id_range(house):
    _t, ids = house.entered()
    seen = []
    house.store._conn.set_trace_callback(seen.append)
    house.store.direction_frames(ids[0], ids[-1])
    house.store._conn.set_trace_callback(None)
    sql = next(q for q in seen if "FROM frames f" in q)
    plan = " ".join(r[3] for r in house.store._conn.execute("EXPLAIN QUERY PLAN " + sql))
    assert "SEARCH f USING INTEGER PRIMARY KEY" in plan, plan


@pytest.mark.parametrize("said,visit,state,by_hand", [
    ("out", "entered", "home", False),    # came in after the correction, same visit
    ("out", "left", "out", False),        # the same trip out: no missed crossing
    ("home", "none", "home", True),       # a visit under way must not undo the correction
])
def test_correction_made_during_a_visit(house, said, visit, state, by_hand):
    start = house.by(house.kali, getattr(house, visit)())
    end = house.store.events(None, None)["events"][0]["end_ts"]
    assert start < end
    house.store.set_home(house.kali, said, now_ms=(start + end) // 2)
    k = house.home()[house.kali]
    assert (k["state"], k["by_hand"], k["doubt"]) == (state, by_hand, None)


# --- A visit marked for labelling (the ⚑) moves no one ---------------------------------


def _flag(house, visit):
    _t, ids = visit
    assert house.store.add_label_flag(min(ids), max(ids)) is not None
    return ids


def _state(house, cid):
    k = house.home()[cid]
    return k["state"], k["since_ts"], k["doubt"]


def test_flagged_crossing_falls_back_to_the_one_before(house):
    went = house.by(house.kali, house.left())
    came = house.entered()
    house.by(house.kali, came)
    assert _state(house, house.kali) == ("home", came[0], None)
    ids = _flag(house, came)
    assert _state(house, house.kali) == ("out", went, None)
    # Un-marking counts it again.
    assert house.store.delete_label_flags_overlapping(min(ids), max(ids)) == 1
    assert _state(house, house.kali) == ("home", came[0], None)


def test_flagged_crossing_falls_back_to_a_correction(house):
    house.store.set_home(house.kali, "out", now_ms=house.t)
    said = house.t
    house.t += 1000
    came = house.entered()
    house.by(house.kali, came)
    _flag(house, came)
    k = house.home()[house.kali]
    assert (k["state"], k["since_ts"], k["by_hand"]) == ("out", said, True)


def test_a_flag_on_part_of_the_visit_excludes_it(house):
    house.by(house.kali, house.left())
    came = house.entered()
    house.by(house.kali, came)
    mid = came[1][1]
    house.store.add_label_flag(mid, mid)
    assert _state(house, house.kali)[0] == "out"


def test_a_flag_on_another_cats_visit_leaves_this_cat_alone(house):
    house.by(house.kali, house.left())
    came = house.entered()
    house.by(house.kali, came)
    saffi = house.entered()
    house.by(house.saffi, saffi)
    _flag(house, saffi)
    assert _state(house, house.kali) == ("home", came[0], None)
    assert house.home()[house.saffi]["state"] is None


def test_a_flagged_none_visit_raises_no_doubt(house):
    house.by(house.kali, house.left())
    came = house.entered()
    house.by(house.kali, came)
    seen = house.none()
    house.by(house.kali, seen)
    assert _state(house, house.kali)[2] == "seen_outside"
    _flag(house, seen)
    assert _state(house, house.kali) == ("home", came[0], None)


def test_a_cats_only_crossing_flagged_reads_unknown(house):
    came = house.entered()
    house.by(house.kali, came)
    _flag(house, came)
    assert _state(house, house.kali) == (None, None, None)


def test_a_flag_leaves_the_feed_and_visits_counts_alone(house):
    house.by(house.kali, house.left())
    came = house.entered()
    house.by(house.kali, came)
    feed = house.store.events(None, None, with_direction=True)["events"]
    stats = house.store.door_stats(now_ms=house.t)
    _flag(house, came)
    assert house.store.events(None, None, with_direction=True)["events"] == feed
    assert [e["direction"] for e in feed] == ["entered", "left"]
    assert house.store.door_stats(now_ms=house.t) == stats
