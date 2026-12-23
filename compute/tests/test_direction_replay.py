"""The direction replay tool (``compute.tools.direction_replay``) and ``Store.direction_frames``.

Driven over a REAL ``Store`` with real small JPEGs (the tool reads the frame size from the
stored file) and ``yolo-serial`` boxes set per frame, so each visit's answer is known.
Frame size is 640x480; the flap is the bottom edge, so a box with y2 near 480 is "in the band".
"""
from __future__ import annotations

import os
from datetime import date, datetime

import cv2
import numpy as np
import pytest

from compute.collection.store import VISIT_BRIDGE_SINCE_KEY, Store
from compute.ingest import StreamFrame
from compute.tools import direction_replay as dr
from compute.tools.direction_replay import ReplayRefused, guess, replay
from compute.tracking.direction import edge_distance
from shared.wire import StreamFrameMeta

W, H = 640, 480
_OK, _BUF = cv2.imencode(".jpg", np.zeros((H, W, 3), dtype=np.uint8))
JPEG = _BUF.tobytes()
DAY = date(2026, 10, 26)
MIDNIGHT = int(datetime(DAY.year, DAY.month, DAY.day).timestamp() * 1000)
H10 = MIDNIGHT + 10 * 3_600_000

FAR = [200, 100, 300, 200, 0.8]      # y2=200 -> distance 0.58 from the bottom
NEAR = [200, 300, 300, 470, 0.8]     # y2=470 -> distance 0.02
MID = [200, 200, 300, 400, 0.8]      # y2=400 -> 0.17 (just outside the 0.15 band, inside 0.20)


def cat(b):
    return list(b) + [15]


class Door:
    def __init__(self, tmp_path):
        self.store = Store(
            db_path=str(tmp_path / "index.db"), media_root=str(tmp_path / "media"), max_bytes=10**9
        )
        self.seq = 0
        self.t = H10

    def visit(self, frames, *, step=200, start=None, motion=True, jpeg=JPEG):
        """One visit: ``frames`` is a list of per-frame box lists (full 6-element boxes)."""
        start = self.t if start is None else start
        ids, rows = [], []
        for k, boxes in enumerate(frames):
            self.seq += 1
            ts = start + k * step
            meta = StreamFrameMeta(frame_id=self.seq, ts=ts, motion=motion, bbox=None, area=0.05)
            fid = self.store.add(StreamFrame(meta, jpeg), recv_ts_ms=ts)
            ids.append(fid)
            if boxes is not None:
                cats = [b for b in boxes if b[5] == 15]
                best = max((b[4] for b in cats), default=None)
                rows.append((fid, "yolo-serial", bool(cats), best, {"boxes": boxes}))
        if rows:
            self.store.write_analysis_batch(rows)
        self.t = start + len(frames) * step + 10_000     # well past the 2 s visit gap
        return start, ids

    def entered(self):
        return self.visit([[cat(FAR)], [cat(FAR)], [cat(NEAR)]])

    def left(self):
        return self.visit([[cat(NEAR)], [cat(FAR)], [cat(FAR)]])

    def none(self):
        return self.visit([[cat(FAR)], [cat(FAR)], [cat(FAR)]])


def _fmt(ms):
    return datetime.fromtimestamp(ms / 1000.0).strftime("%Y-%m-%d %H:%M:%S")


def _run(door, **kw):
    return replay(door.store, DAY, DAY, now_ms=MIDNIGHT + 86_400_000, **kw)


def _labels(tmp_path, rows, name="labels.csv"):
    p = tmp_path / name
    p.write_text("start,label,note\n" + "".join(f"{_fmt(s)},{w},\n" for s, w in rows))
    return dr.parse_labels(str(p))


# --- Store.direction_frames -----------------------------------------------------------


def test_direction_frames_filters_and_orders(tmp_path):
    d = Door(tmp_path)
    person = [0, 0, 9, 9, 0.9, 0]
    low = [5, 5, 50, 50, 0.2, 15]
    _, ids = d.visit([
        [cat(FAR), cat([10, 10, 60, 60, 0.5])],      # two cat boxes, both kept
        [person, low],                               # nothing counted
        None,                                        # no verdict
        [cat(NEAR), person, low],                    # only the cat box >= 0.3
    ])
    _, nm = d.visit([[cat(FAR)]], motion=False)      # non-motion: excluded
    _, other = d.visit([[cat(FAR)]])                 # outside the id range
    got = d.store.direction_frames(ids[0], ids[-1])
    assert [g[0] for g in got] == [ids[0], ids[3]]
    assert got[0][3] == [FAR, [10, 10, 60, 60, 0.5]]
    assert got[1][3] == [NEAR]
    assert got[0][1] <= got[1][1]
    assert nm[0] not in [g[0] for g in got] and other[0] not in [g[0] for g in got]
    assert all(len(g) == 4 for g in got)


# --- the guess ------------------------------------------------------------------------


def _fr(*boxsets):
    return [(i, i, "p", list(b)) for i, b in enumerate(boxsets)]


def test_guess_directions():
    assert guess(_fr([FAR], [NEAR]), W, H, "bottom", 0.15)[0] == dr.ENTERED
    assert guess(_fr([NEAR], [FAR]), W, H, "bottom", 0.15)[0] == dr.LEFT
    assert guess(_fr([FAR], [FAR]), W, H, "bottom", 0.15)[0] == dr.NONE
    assert guess(_fr([NEAR], [NEAR]), W, H, "bottom", 0.15)[0] == dr.NONE
    g, first, last = guess(_fr([FAR], [NEAR]), W, H, "bottom", 0.15)
    assert first == pytest.approx(1 - 200 / H) and last == pytest.approx(1 - 470 / H)


def test_one_frame_is_unsure():
    assert guess(_fr([NEAR]), W, H, "bottom", 0.15)[0] == dr.UNSURE_ONE


def test_two_cats_unsure_but_nested_head_box_merged():
    other = [400, 100, 500, 200, 0.7]
    assert guess(_fr([FAR, other], [NEAR]), W, H, "bottom", 0.15)[0] == dr.UNSURE_TWO
    head = [210, 100, 260, 150, 0.6]                 # inside FAR
    assert guess(_fr([FAR, head], [NEAR]), W, H, "bottom", 0.15)[0] == dr.ENTERED


def test_other_edges():
    left_box, far_box = [5, 100, 100, 200, 0.8], [400, 100, 500, 200, 0.8]
    assert guess(_fr([far_box], [left_box]), W, H, "left", 0.15)[0] == dr.ENTERED
    top_box = [100, 5, 200, 100, 0.8]
    assert guess(_fr([top_box], [far_box]), W, H, "top", 0.15)[0] == dr.LEFT
    right_box = [560, 100, 635, 200, 0.8]
    assert guess(_fr([far_box], [right_box]), W, H, "right", 0.15)[0] == dr.ENTERED
    assert edge_distance(top_box, W, H, "top") == pytest.approx(5 / H)
    assert edge_distance(left_box, W, H, "left") == pytest.approx(5 / W)
    assert edge_distance(right_box, W, H, "right") == pytest.approx(1 - 635 / W)


def test_band_changes_guess():
    fr = _fr([FAR], [MID])
    assert guess(fr, W, H, "bottom", 0.15)[0] == dr.NONE
    assert guess(fr, W, H, "bottom", 0.20)[0] == dr.ENTERED


# --- replay on a fixture day ----------------------------------------------------------


def _day(tmp_path):
    d = Door(tmp_path)
    spec = [("entered", d.entered), ("left", d.left), ("none", d.none)]
    visits = []
    for k in range(12):
        word, fn = spec[k % 3]
        s, _ = fn()
        visits.append((s, word))
    return d, visits


def test_visit_under_way_at_midnight_reported_from_true_start(tmp_path):
    d = Door(tmp_path)
    start, _ = d.visit([[cat(FAR)], [cat(FAR)], [cat(NEAR)]], start=MIDNIGHT - 400, step=400)
    r = _run(d)
    assert [v.start_ts for v in r.visits] == [start]
    assert r.visits[0].guess == dr.ENTERED


def test_fixture_day_guesses(tmp_path):
    d, visits = _day(tmp_path)
    r = _run(d)
    assert [v.guess for v in r.visits] == [w for _, w in visits]
    assert r.totals[dr.ENTERED] == 4 and r.totals[dr.LEFT] == 4 and r.totals[dr.NONE] == 4
    assert all(v.name is None for v in r.visits)         # no gallery: works, no names


def test_labels_score_and_wrong_list(tmp_path):
    d, visits = _day(tmp_path)
    ok = _run(d, labels=_labels(tmp_path, visits))
    assert ok.score.accuracy == 1.0 and ok.score.n_scored == 12
    bad = list(visits)
    bad[0] = (bad[0][0], "none")                          # deliberately wrong
    r = _run(d, labels=_labels(tmp_path, bad, "b.csv"))
    assert r.score.n_scored == 12 and r.score.n_correct == 11
    assert r.score.accuracy == pytest.approx(11 / 12)
    assert len(r.score.wrong) == 1
    v, g, _, _ = r.score.wrong[0]
    assert (v.label, g) == ("none", "entered")


def test_two_cat_visit_labelled_is_unsure_not_scored(tmp_path):
    d = Door(tmp_path)
    s, _ = d.visit([[cat(FAR), cat([400, 100, 500, 200, 0.7])], [cat(NEAR)]])
    r = _run(d, labels=_labels(tmp_path, [(s, "entered")]))
    assert r.score.n_scored == 0 and r.score.n_unsure_labelled == 1
    assert r.totals[dr.UNSURE_TWO] == 1
    assert r.verdict == dr.NOT_ENOUGH


def test_missing_image_is_unsure(tmp_path):
    d = Door(tmp_path)
    d.visit([[cat(FAR)], [cat(NEAR)]], jpeg=JPEG)
    r0 = _run(d)
    for root, _, files in os.walk(d.store._media_root):
        for f in files:
            os.remove(os.path.join(root, f))
    r = _run(d)
    assert r0.visits[0].guess == dr.ENTERED
    assert r.visits[0].guess == dr.UNSURE_IMG and r.totals[dr.UNSURE_IMG] == 1


def test_no_cat_box_visit_counted(tmp_path):
    d = Door(tmp_path)
    s, _ = d.visit([None, None])
    d.entered()
    r = _run(d)
    assert r.totals[dr.NO_BOXES] == 1
    r2 = _run(d, labels=_labels(tmp_path, [(s, "none")]))
    assert len(r2.unmatched) == 1 and "no cat boxes" in r2.unmatched[0][1]


def test_label_matching(tmp_path):
    d = Door(tmp_path)
    s1, _ = d.entered()
    s2, _ = d.left()
    labels = _labels(tmp_path, [
        (s1 + 1_000, "entered"),                 # contained
        (s2 - 3_000, "left"),                    # nearest start within 5 s
        (s2 + 60_000, "none"),                   # matches nothing
        (s2 + 2 * 86_400_000, "none"),           # outside the range
    ])
    r = _run(d, labels=labels)
    assert [v.label for v in r.visits] == ["entered", "left"]
    assert len(r.unmatched) == 1 and r.ignored == 1


def test_refusals(tmp_path):
    d = Door(tmp_path)
    s, _ = d.entered()
    with pytest.raises(ReplayRefused):
        replay(d.store, date(2026, 10, 27), DAY)
    with pytest.raises(ReplayRefused):
        replay(d.store, date(2020, 1, 1), date(2020, 1, 1))
    with pytest.raises(ReplayRefused, match="lines 2 and 3"):
        _run(d, labels=_labels(tmp_path, [(s, "entered"), (s + 500, "left")]))
    bad = tmp_path / "bad.csv"
    bad.write_text("start,label\n" + f"{_fmt(s)},sideways\n")
    with pytest.raises(ReplayRefused, match="line 2"):
        dr.parse_labels(str(bad))
    bad.write_text("start,label\n2026-10-26 10:00,entered\n")
    with pytest.raises(ReplayRefused, match="line 2"):
        dr.parse_labels(str(bad))
    bad.write_text("start,label\nnonsense\n")
    with pytest.raises(ReplayRefused, match="line 2"):
        dr.parse_labels(str(bad))


def test_truncated_walk_refused(tmp_path, monkeypatch):
    d = Door(tmp_path)
    d.entered()
    monkeypatch.setattr(d.store, "_walk_events", lambda *a, **k: ([], True))
    with pytest.raises(ReplayRefused, match="truncated"):
        _run(d)


def test_visits_follow_the_saved_bridge_date(tmp_path):
    def build(sub, since):
        (tmp_path / sub).mkdir()
        d = Door(tmp_path / sub)
        if since is not None:
            d.store.set_setting(VISIT_BRIDGE_SINCE_KEY, str(since))
        # A cat sitting still: identical boxes either side of a 5 s gap.
        d.visit([[cat(NEAR)]] * 3, step=200)
        d.visit([[cat(NEAR)]] * 3, step=200, start=H10 + 5_400)
        return _run(d)
    assert len(build("a", H10 - 1).visits) == 1
    assert len(build("b", None).visits) == 2


def test_read_only(tmp_path, monkeypatch):
    d, visits = _day(tmp_path)
    store = d.store
    tables = [r[0] for r in store._conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]

    def snap():
        counts = {t: store._conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in tables}
        files = sorted(os.path.join(r, f) for r, _, fs in os.walk(store._media_root) for f in fs)
        return counts, files

    before = snap()
    writers = [n for n in dir(Store) if n.startswith(("write_", "add", "set_", "delete", "clear", "purge",
                                                      "ensure_", "create_", "promote", "evict"))]
    called = []
    for n in writers:
        monkeypatch.setattr(store, n, lambda *a, _n=n, **k: called.append(_n))
    _run(d, labels=_labels(tmp_path, visits))
    assert called == []
    assert snap() == before


# --- verdict --------------------------------------------------------------------------


def _score(entered=(15, 15), left=(15, 15), none=(25, 25), none_wrong=0):
    """A Score from (n, n_correct) per class."""
    sc = dr.Score()
    sc.confusion = {(a, b): 0 for a in dr.LABELS for b in dr.LABELS}
    sc.confusion[("entered", "entered")] = entered[1]
    sc.confusion[("entered", "none")] = entered[0] - entered[1]
    sc.confusion[("left", "left")] = left[1]
    sc.confusion[("left", "none")] = left[0] - left[1]
    sc.confusion[("none", "none")] = none[1] - none_wrong
    sc.confusion[("none", "entered")] = none_wrong + (none[0] - none[1])
    sc.n_by_label = {"entered": entered[0], "left": left[0], "none": none[0]}
    sc.n_scored = entered[0] + left[0] + none[0]
    sc.n_correct = entered[1] + left[1] + none[1] - none_wrong
    sc.accuracy = sc.n_correct / sc.n_scored
    sc.false_cross = (sc.confusion[("none", "entered")] + sc.confusion[("none", "left")]) / none[0]
    sc.recall = {"entered": entered[1] / entered[0], "left": left[1] / left[0]}
    return sc


def test_verdicts():
    assert dr.verdict(_score())[0] == dr.PASS
    # perfect but too few of one class: NOT ENOUGH wins
    assert dr.verdict(_score(entered=(5, 5)))[0] == dr.NOT_ENOUGH
    assert dr.verdict(_score(none=(10, 10)))[0] == dr.NOT_ENOUGH
    v, why = dr.verdict(_score(entered=(20, 12), none=(100, 100)))
    assert v == dr.FAIL and any("entered recall" in w for w in why)
    v, why = dr.verdict(_score(none=(25, 25), none_wrong=2))
    assert v == dr.FAIL and any("false-crossing" in w for w in why)


def test_all_none_rule_fails(tmp_path):
    sc = dr.Score()
    sc.confusion = {(a, b): 0 for a in dr.LABELS for b in dr.LABELS}
    sc.confusion[("entered", "none")] = 10
    sc.confusion[("left", "none")] = 10
    sc.confusion[("none", "none")] = 100
    sc.n_by_label = {"entered": 10, "left": 10, "none": 100}
    sc.n_scored, sc.n_correct = 120, 100
    sc.accuracy, sc.false_cross = 100 / 120, 0.0
    sc.recall = {"entered": 0.0, "left": 0.0}
    assert dr.verdict(sc)[0] == dr.FAIL


def test_band_sweep(tmp_path, capsys):
    d = Door(tmp_path)
    s1, _ = d.visit([[cat(FAR)], [cat(MID)]])            # last at 0.17: entered only for band >= 0.20
    r = _run(d, labels=_labels(tmp_path, [(s1, "entered")]))
    sweep = {b: acc for b, acc, _ in r.sweep}
    assert list(sweep) == [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]
    assert sweep[0.15] == 0.0 and sweep[0.2] == 1.0


# --- CLI ------------------------------------------------------------------------------


def test_cli_prints_verdict(tmp_path, capsys):
    d, visits = _day(tmp_path)
    lab = tmp_path / "l.csv"
    lab.write_text("start,label\n" + "".join(f"{_fmt(s)},{w}\n" for s, w in visits))
    del d
    dr.main(["--since", str(DAY), "--until", str(DAY), "--dir", str(tmp_path),
             "--labels", str(lab), "--list"])
    out = capsys.readouterr().out
    assert "VERDICT: NOT ENOUGH LABELS" in out and "Band sweep" in out


def test_cli_refusal_exits_nonzero(tmp_path):
    Door(tmp_path).entered()
    with pytest.raises(SystemExit) as e:
        dr.main(["--since", "2026-10-27", "--until", "2026-10-26", "--dir", str(tmp_path)])
    assert "before" in str(e.value) and e.value.code != 0


def test_help_runs(capsys):
    with pytest.raises(SystemExit) as e:
        dr.main(["--help"])
    assert e.value.code == 0
