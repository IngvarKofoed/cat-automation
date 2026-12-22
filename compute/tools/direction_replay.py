"""Guess entered / left / none per visit from where the cat was first and last seen — read-only.

Run on the compute PC. The camera sits above the flap, so the flap is one edge of the frame
(the bottom by default): a cat first seen away from that edge and last seen at it went
through the flap (``entered``); first at the edge and last away from it came out
(``left``); the same at both ends is ``none``. A visit with two cats in a frame, or only
one counted frame, is ``unsure``. The Store is only read, except by ``--save-labels``.
(docs/specs/2026-12-22-guess-direction-in-out-per-visit-replay.md; occupancy was parked
by 2026-09-23-whos-home-placeholder-removed until direction could be answered.)

Visits are the feed's own, cut with the SAVED bridge start date as the player shows them —
labels are written from the player, so a label must land on the visit the player shows.
A counted frame is a motion frame with a ``yolo-serial`` cat box at or above the feed's
noise floor; no gallery is needed.

With ``--labels file.csv`` (header ``start,label[,note]``; ``start`` = local
``YYYY-MM-DD HH:MM:SS``; label = entered|left|none) it scores the guesses, sweeps the band
width, and gives a PASS / FAIL / NOT ENOUGH LABELS verdict against the bar.
``--saved-labels`` scores the labels given on the admin Direction page instead, and
``--labels file.csv --save-labels`` copies a file's labels there. That page calls
``day_view`` and ``results_view`` here, so page and command line score alike.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from compute.collection.store import _BRIDGE_MAX_GAP_MS, Store, native_relpath
from compute.tools.alarm_replay import _PAGES_PER_DAY, _local_midnight_ms
from compute.tools.diagnose_misses import _build_store, _resolve_root

EDGE = "bottom"
BAND = 0.15
NEST_FRAC = 0.8
MATCH_TOL_MS = 5000
SWEEP_BANDS = tuple(round(0.05 * k, 2) for k in range(1, 9))   # 0.05 .. 0.40
ACC_MIN = 0.90
FALSE_CROSS_MAX = 0.05
RECALL_MIN = 0.80
MIN_SCORED = 30
MIN_NONE = 20
MIN_ENTERED = 10
MIN_LEFT = 10
_DAY_MS = 86_400_000
_STRADDLE_LOOKBACK_MS = 30 * 60_000   # walk this far before the first midnight and past the last
CANT_TELL = "cant_tell"               # a saved label that is reviewed but never scored

ENTERED, LEFT, NONE = "entered", "left", "none"
LABELS = (ENTERED, LEFT, NONE)
UNSURE_TWO = "unsure (two cats)"
UNSURE_ONE = "unsure (one frame)"
UNSURE_IMG = "unsure (no image)"
UNSURE = (UNSURE_TWO, UNSURE_ONE, UNSURE_IMG)
GUESSES = (ENTERED, LEFT, NONE) + UNSURE
NO_BOXES = "no cat boxes"

PASS, FAIL, NOT_ENOUGH = "PASS", "FAIL", "NOT ENOUGH LABELS"


class ReplayRefused(Exception):
    """The range or labels cannot be answered honestly; the message says why."""


# --- the guess (pure) ---------------------------------------------------------------


def edge_distance(box, w: float, h: float, edge: str) -> float:
    """Distance of the box side nearest ``edge`` from that edge, as a fraction of the frame."""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    if edge == "bottom":
        d = 1.0 - y2 / h
    elif edge == "top":
        d = y1 / h
    elif edge == "left":
        d = x1 / w
    elif edge == "right":
        d = 1.0 - x2 / w
    else:
        raise ValueError(f"unknown edge {edge!r}")
    return min(1.0, max(0.0, d))


def _area(b) -> float:
    return max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))


def same_cat(a, b) -> bool:
    """One box nested in the other: the intersection covers >= 80% of the smaller box."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0.0, iw) * max(0.0, ih)
    smaller = min(_area(a), _area(b))
    if smaller <= 0:
        return True   # a degenerate box cannot be a second cat
    return inter >= NEST_FRAC * smaller


def two_cats(boxes) -> bool:
    return any(
        not same_cat(boxes[i], boxes[j])
        for i in range(len(boxes)) for j in range(i + 1, len(boxes))
    )


def _best(boxes):
    return max(boxes, key=lambda b: b[4])


def guess(frames, w: float, h: float, edge: str, band: float):
    """``(guess, first_distance, last_distance)`` over ``frames`` — ``(id, ts, path, boxes)``
    oldest first. Distances are ``None`` when the guess is unsure before they are read."""
    if any(two_cats(f[3]) for f in frames):
        return UNSURE_TWO, None, None
    if len(frames) < 2:
        return UNSURE_ONE, None, None
    first = edge_distance(_best(frames[0][3]), w, h, edge)
    last = edge_distance(_best(frames[-1][3]), w, h, edge)
    in_first, in_last = first <= band, last <= band
    if not in_first and in_last:
        return ENTERED, first, last
    if in_first and not in_last:
        return LEFT, first, last
    return NONE, first, last


# --- labels -------------------------------------------------------------------------


@dataclass
class Label:
    line: int
    ts: int
    word: str
    note: str = ""
    text: str = ""


def parse_labels(path: str) -> "list[Label]":
    try:
        with open(path, newline="", encoding="utf-8-sig") as fh:
            rows = list(csv.reader(fh))
    except OSError as exc:
        raise ReplayRefused(f"cannot read labels file {path!r}: {exc}") from None
    out: "list[Label]" = []
    header_seen = False
    for n, row in enumerate(rows, start=1):
        if not row or all(not c.strip() for c in row):
            continue
        if not header_seen:
            header_seen = True
            if [c.strip().lower() for c in row[:2]] != ["start", "label"]:
                raise ReplayRefused(f"labels line {n}: expected the header 'start,label[,note]'")
            continue
        if len(row) < 2:
            raise ReplayRefused(f"labels line {n}: expected 'start,label[,note]', got {row!r}")
        text, word = row[0].strip(), row[1].strip().lower()
        try:
            ts = int(datetime.strptime(text, "%Y-%m-%d %H:%M:%S").timestamp() * 1000)
        except ValueError:
            raise ReplayRefused(
                f"labels line {n}: start {text!r} is not local 'YYYY-MM-DD HH:MM:SS' "
                "(to the second, as the player shows it)"
            ) from None
        if word not in LABELS:
            raise ReplayRefused(
                f"labels line {n}: label {row[1].strip()!r} is not one of entered / left / none"
            )
        out.append(Label(n, ts, word, row[2].strip() if len(row) > 2 else "", text))
    if not header_seen:
        raise ReplayRefused("labels file is empty")
    return out


@dataclass
class VisitRec:
    start_id: int
    end_id: int
    start_ts: int
    end_ts: int
    name: "str | None"
    frames: list = field(default_factory=list)
    guess: "str | None" = None          # None = no cat boxes
    first: "float | None" = None
    last: "float | None" = None
    label: "str | None" = None          # a scoreable label only
    reviewed: "str | None" = None       # the saved label, "cant_tell" included
    note: "str | None" = None
    wh: "tuple[int, int] | None" = None

    @property
    def cat_visit(self) -> bool:
        return bool(self.frames)


def match_labels(visits: "list[VisitRec]", labels: "list[Label]", rng: "tuple[int, int]"):
    """Assign labels to visits. Returns ``(unmatched, n_ignored)``; sets ``visit.label``.

    ``unmatched`` is ``[(Label, reason)]``. Raises ``ReplayRefused`` when two labels land on
    one visit.
    """
    unmatched: "list[tuple[Label, str]]" = []
    ignored = 0
    taken: "dict[int, Label]" = {}
    for lb in labels:
        if not (rng[0] <= lb.ts <= rng[1]):
            ignored += 1
            continue
        v = next((v for v in visits if v.start_ts <= lb.ts <= v.end_ts), None)
        if v is None:
            near = min(visits, key=lambda v: abs(v.start_ts - lb.ts), default=None)
            if near is not None and abs(near.start_ts - lb.ts) <= MATCH_TOL_MS:
                v = near
        if v is None:
            unmatched.append((lb, "matches no visit"))
            continue
        if not v.cat_visit:
            unmatched.append((lb, "visit has no cat boxes"))
            continue
        if id(v) in taken:
            raise ReplayRefused(
                f"labels lines {taken[id(v)].line} and {lb.line} both match the visit at "
                f"{_stamp(v.start_ts)}"
            )
        taken[id(v)] = lb
        v.label, v.note = lb.word, lb.note or None
    return unmatched, ignored


def match_saved(visits: "list[VisitRec]", rows: "list[dict]", rng: "tuple[int, int]"):
    """Put saved labels on the visits they overlap. Returns ``[(row, reason)]`` unmatched.

    A visit can be cut differently later (its head evicted, the bridge date moved), so a
    label goes to the visit it overlaps most. Two labels that disagree on one visit leave it
    unlabelled, to be answered again, rather than refusing the whole report.
    """
    unmatched: "list[tuple[dict, str]]" = []
    by_visit: "dict[int, list[dict]]" = {}
    for row in rows:
        if not (rng[0] <= row["start_ts"] <= rng[1]):
            continue
        best, best_len = None, -1
        for i, v in enumerate(visits):
            n = min(v.end_ts, row["end_ts"]) - max(v.start_ts, row["start_ts"])
            if n > best_len:
                best, best_len = i, n
        if best is None:
            unmatched.append((row, "matches no visit"))
        elif not visits[best].cat_visit:
            unmatched.append((row, "visit has no cat boxes"))
        else:
            by_visit.setdefault(best, []).append(row)
    for i, got in by_visit.items():
        if len({r["label"] for r in got}) > 1:
            unmatched.extend((r, "two different labels on one visit") for r in got)
            continue
        v, row = visits[i], got[0]
        v.reviewed, v.note = row["label"], row["note"]
        v.label = None if row["label"] == CANT_TELL else row["label"]
    return unmatched


# --- scoring ------------------------------------------------------------------------


def _rate(num: int, den: int) -> "float | None":
    return None if den == 0 else num / den


@dataclass
class Score:
    n_scored: int = 0
    n_correct: int = 0
    accuracy: "float | None" = None
    false_cross: "float | None" = None
    recall: dict = field(default_factory=dict)
    n_by_label: dict = field(default_factory=dict)
    confusion: dict = field(default_factory=dict)   # (label, guess) -> n
    n_unsure_labelled: int = 0
    wrong: list = field(default_factory=list)
    unsure_labelled: list = field(default_factory=list)


def score_visits(visits: "list[VisitRec]", w_h, edge: str, band: float,
                 regroup: bool = False) -> Score:
    """Score labelled visits. ``regroup`` re-runs the guess at ``band`` (the sweep); else the
    stored guesses are used."""
    sc = Score()
    sc.confusion = {(a, b): 0 for a in LABELS for b in LABELS}
    for v in visits:
        if v.label is None or not v.cat_visit:
            continue
        if regroup and v.wh is not None and v.guess not in (UNSURE_IMG,):
            g, first, last = guess(v.frames, v.wh[0], v.wh[1], edge, band)
        else:
            g, first, last = v.guess, v.first, v.last
        if g in UNSURE:
            sc.n_unsure_labelled += 1
            sc.unsure_labelled.append((v, g, first, last))
            continue
        sc.n_scored += 1
        sc.n_by_label[v.label] = sc.n_by_label.get(v.label, 0) + 1
        sc.confusion[(v.label, g)] += 1
        if g == v.label:
            sc.n_correct += 1
        else:
            sc.wrong.append((v, g, first, last))
    sc.accuracy = _rate(sc.n_correct, sc.n_scored)
    n_none = sc.n_by_label.get(NONE, 0)
    sc.false_cross = _rate(sc.confusion[(NONE, ENTERED)] + sc.confusion[(NONE, LEFT)], n_none)
    for lab in (ENTERED, LEFT):
        sc.recall[lab] = _rate(sc.confusion[(lab, lab)], sc.n_by_label.get(lab, 0))
    return sc


def verdict(sc: Score) -> "tuple[str, list[str]]":
    """``(verdict, reasons)``. Not-enough-labels is checked first and wins."""
    short = []
    if sc.n_scored < MIN_SCORED:
        short.append(f"scored {sc.n_scored} < {MIN_SCORED}")
    if sc.n_by_label.get(NONE, 0) < MIN_NONE:
        short.append(f"none {sc.n_by_label.get(NONE, 0)} < {MIN_NONE}")
    if sc.n_by_label.get(ENTERED, 0) < MIN_ENTERED:
        short.append(f"entered {sc.n_by_label.get(ENTERED, 0)} < {MIN_ENTERED}")
    if sc.n_by_label.get(LEFT, 0) < MIN_LEFT:
        short.append(f"left {sc.n_by_label.get(LEFT, 0)} < {MIN_LEFT}")
    if short:
        return NOT_ENOUGH, short
    missed = []
    if sc.accuracy < ACC_MIN:
        missed.append(f"accuracy {sc.accuracy:.1%} < {ACC_MIN:.0%}")
    if sc.false_cross >= FALSE_CROSS_MAX:
        missed.append(f"false-crossing {sc.false_cross:.1%} >= {FALSE_CROSS_MAX:.0%}")
    for lab in (ENTERED, LEFT):
        if sc.recall[lab] < RECALL_MIN:
            missed.append(f"{lab} recall {sc.recall[lab]:.1%} < {RECALL_MIN:.0%}")
    return (FAIL, missed) if missed else (PASS, [])


# --- replay -------------------------------------------------------------------------


@dataclass
class Report:
    since: date
    until: date
    rng: "tuple[int, int]"
    edge: str
    band: float
    visits: "list[VisitRec]" = field(default_factory=list)
    totals: Counter = field(default_factory=Counter)
    labelled: bool = False
    score: "Score | None" = None
    unmatched: list = field(default_factory=list)
    ignored: int = 0
    sweep: list = field(default_factory=list)    # (band, accuracy, false_cross)
    verdict: "str | None" = None
    reasons: list = field(default_factory=list)


def _image_size(store: Store, rel_path: str) -> "tuple[int, int] | None":
    """``(W, H)`` of a stored JPEG, or ``None`` when missing or unreadable."""
    import cv2

    try:
        img = cv2.imread(os.path.join(store._media_root, native_relpath(rel_path)))
    except Exception:
        return None
    if img is None:
        return None
    return int(img.shape[1]), int(img.shape[0])


def replay(store: Store, since: date, until: date, *, edge: str = EDGE, band: float = BAND,
           labels: "list[Label] | None" = None, saved: "list[dict] | None" = None,
           now_ms: "int | None" = None) -> Report:
    """The guess over local days ``since``..``until`` inclusive. Raises ``ReplayRefused``.

    ``labels`` are a CSV's, ``saved`` are ``Store.direction_labels`` rows; give at most one.
    """
    if until < since:
        raise ReplayRefused(f"--until {until} is before --since {since}")
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    start_ms = _local_midnight_ms(since)
    end_ms = _local_midnight_ms(until + timedelta(days=1))  # exclusive
    since_id, until_id = store.resolve_ts_range(start_ms, end_ms - 1)
    if since_id is None or until_id is None or since_id > until_id:
        raise ReplayRefused(f"the store holds no frames from {since} to {until}")

    # Walk from a little before the first midnight, so a visit under way then is read
    # from its true start rather than cut at the range's first frame (as alarm_replay's
    # lookback does). A visit begun more than _STRADDLE_LOOKBACK_MS earlier is still cut.
    walk_from, walk_to = store.resolve_ts_range(
        start_ms - _STRADDLE_LOOKBACK_MS, end_ms - 1 + _STRADDLE_LOOKBACK_MS
    )
    if walk_from is None:
        walk_from = since_id
    days_walked = max(1, math.ceil((max(now_ms, end_ms) - start_ms + _STRADDLE_LOOKBACK_MS) / _DAY_MS))
    # Saved bridge date (the default), so visits are cut as the player cuts them.
    events, truncated = store._walk_events(
        walk_from, max_pages=_PAGES_PER_DAY * days_walked, with_subject=False, until_id=walk_to
    )
    if truncated:
        raise ReplayRefused(
            "the feed walk came back truncated — a report on part of the range would read as the whole"
        )
    visits: "list[VisitRec]" = []
    for e in events:
        if not (e["start_ts"] < end_ms and e["end_ts"] >= start_ms):
            continue
        ident = e.get("identity")
        name = ident.get("cat_name") if isinstance(ident, dict) and ident.get("cat_id") is not None else None
        visits.append(VisitRec(e["start_id"], e["end_id"], e["start_ts"], e["end_ts"], name))
    visits.sort(key=lambda v: (v.start_ts, v.start_id))
    if not visits:
        raise ReplayRefused(f"the store holds frames but no visits from {since} to {until}")

    frames = store.direction_frames(min(v.start_id for v in visits), max(v.end_id for v in visits))
    for f in frames:
        for v in visits:
            if v.start_id <= f[0] <= v.end_id:
                v.frames.append(f)
                break
    report = Report(since, until, (start_ms, end_ms - 1), edge, band)
    report.visits = visits
    for v in visits:
        if not v.frames:
            continue
        v.frames.sort(key=lambda f: (f[1], f[0]))
        v.wh = _image_size(store, v.frames[0][2])
        if v.wh is None:
            v.guess = UNSURE_IMG
        else:
            v.guess, v.first, v.last = guess(v.frames, v.wh[0], v.wh[1], edge, band)
    for v in visits:
        report.totals[v.guess if v.cat_visit else NO_BOXES] += 1

    if labels is not None or saved is not None:
        report.labelled = True
        if labels is not None:
            report.unmatched, report.ignored = match_labels(visits, labels, report.rng)
        else:
            report.unmatched = [
                (Label(0, r["start_ts"], r["label"], r["note"] or "", _stamp(r["start_ts"])), why)
                for r, why in match_saved(visits, saved, report.rng)
            ]
        report.score = score_visits(visits, None, edge, band)
        report.verdict, report.reasons = verdict(report.score)
        for b in SWEEP_BANDS:
            s = score_visits(visits, None, edge, b, regroup=True)
            report.sweep.append((b, s.accuracy, s.false_cross))
    return report


# --- the admin Direction page -------------------------------------------------------


def _local_date(ms: int) -> date:
    return datetime.fromtimestamp(ms / 1000.0).date()


def _under_way(v: VisitRec, now_ms: int) -> bool:
    """The visit may still grow: a later motion frame could bridge onto it."""
    return now_ms - v.end_ts <= _BRIDGE_MAX_GAP_MS


def _visit_json(v: VisitRec, g=None, first=None, last=None) -> dict:
    if g is None:
        g, first, last = v.guess, v.first, v.last
    return {"start_id": v.start_id, "end_id": v.end_id, "start_ts": v.start_ts, "end_ts": v.end_ts,
            "date": _local_date(v.start_ts).isoformat(), "name": v.name, "label": v.reviewed,
            "note": v.note, "guess": g, "first": first, "last": last}


def day_view(store: Store, day: date, now_ms: "int | None" = None) -> dict:
    """One local day's cat visits to label. A visit belongs to the day it STARTED on, so one
    straddling midnight is offered once."""
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    out = {"date": day.isoformat(), "today": _local_date(now_ms).isoformat(),
           "visits": [], "no_cat_boxes": 0, "under_way": 0, "empty": None}
    try:
        r = replay(store, day, day, saved=store.direction_labels(
            _local_midnight_ms(day), _local_midnight_ms(day + timedelta(days=1)) - 1), now_ms=now_ms)
    except ReplayRefused as exc:
        out["empty"] = str(exc)
        return out
    for v in r.visits:
        if _local_date(v.start_ts) != day:
            continue
        if _under_way(v, now_ms):
            out["under_way"] += 1
        elif not v.cat_visit:
            out["no_cat_boxes"] += 1
        else:
            out["visits"].append(_visit_json(v))
    return out


def results_view(store: Store, now_ms: "int | None" = None) -> dict:
    """The verdict over every saved label, at the shipped edge and band."""
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    rows = store.direction_labels()
    need = {"scored": MIN_SCORED, ENTERED: MIN_ENTERED, LEFT: MIN_LEFT, NONE: MIN_NONE}
    out = {"n_labels": len(rows), "need": need, "bar": {
        "accuracy": ACC_MIN, "false_cross": FALSE_CROSS_MAX, "recall": RECALL_MIN},
        "edge": EDGE, "band": BAND, "report": None, "refused": None}
    if not rows:
        return out
    days = sorted({_local_date(r["start_ts"]) for r in rows})
    # A label older than the oldest stored frame has no visit left to score.
    try:
        r = replay(store, days[0], days[-1], saved=rows, now_ms=now_ms)
    except ReplayRefused as exc:
        out["refused"] = str(exc)
        return out
    s = r.score
    per_day: "dict[date, list[int]]" = {}
    for v in r.visits:
        if v.cat_visit and not _under_way(v, now_ms):
            d = per_day.setdefault(_local_date(v.start_ts), [0, 0])
            d[0] += 1
            d[1] += v.reviewed is not None
    out["report"] = {
        "verdict": r.verdict, "reasons": r.reasons,
        "have": {"scored": s.n_scored, **{w: s.n_by_label.get(w, 0) for w in LABELS}},
        "correct": s.n_correct, "accuracy": s.accuracy, "false_cross": s.false_cross,
        "recall": s.recall,
        "confusion": {a: {b: s.confusion[(a, b)] for b in LABELS} for a in LABELS},
        "wrong": [_visit_json(*w) for w in s.wrong],
        "unsure": [_visit_json(*w) for w in s.unsure_labelled],
        "cant_tell": sum(1 for v in r.visits if v.reviewed == CANT_TELL),
        "unmatched": [{"start_ts": lb.ts, "label": lb.word, "reason": why} for lb, why in r.unmatched],
        "sweep": [{"band": b, "accuracy": a, "false_cross": f} for b, a, f in r.sweep],
        "days": [{"date": d.isoformat(), "visits": n, "reviewed": k}
                 for d, (n, k) in sorted(per_day.items()) if k],
    }
    return out


# --- printing -----------------------------------------------------------------------


def _stamp(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0).strftime("%Y-%m-%d %H:%M:%S")


def _pct(x: "float | None") -> str:
    return "n/a" if x is None else f"{x:.1%}"


def _d(x: "float | None") -> str:
    return "-" if x is None else f"{x:.2f}"


def _visit_line(v: VisitRec, g, first, last, label: "str | None" = None) -> str:
    lab = f"  label={label}" if label else ""
    return (f"  {_stamp(v.start_ts)}  {v.name or '(no name)':<14} {g or NO_BOXES:<19}"
            f" first={_d(first)} last={_d(last)}{lab}")


def print_report(report: Report, *, list_all: bool = False) -> None:
    r = report
    n_cat = sum(1 for v in r.visits if v.cat_visit)
    print(f"Direction replay {r.since} .. {r.until}   edge={r.edge}  band={r.band}")
    print(f"  visits: {len(r.visits)}   cat visits: {n_cat}   no-cat-box visits: {len(r.visits) - n_cat}")
    print("Guesses over every cat visit:")
    for g in GUESSES:
        print(f"  {g:<19} {r.totals.get(g, 0)}")
    if list_all:
        print("Visits:")
        for v in r.visits:
            print(_visit_line(v, v.guess, v.first, v.last, v.label))
    if not r.labelled:
        return
    s = r.score
    print("Confusion (rows = label, columns = guess), scored visits:")
    print("  " + " " * 8 + "".join(f"{g:>9}" for g in LABELS))
    for a in LABELS:
        print(f"  {a:<8}" + "".join(f"{s.confusion[(a, b)]:>9}" for b in LABELS))
    print(f"  scored {s.n_scored}   correct {s.n_correct}   accuracy {_pct(s.accuracy)}")
    print(f"  false-crossing rate {_pct(s.false_cross)}   entered recall {_pct(s.recall[ENTERED])}"
          f"   left recall {_pct(s.recall[LEFT])}")
    print(f"  labelled visits called unsure (not scored): {s.n_unsure_labelled}")
    line = f"VERDICT: {r.verdict}"
    if r.reasons:
        line += " (" + "; ".join(r.reasons) + ")"
    print(f"{line}   [unsure labelled: {s.n_unsure_labelled}]")
    print(f"Wrong ({len(s.wrong)}):  start, cat, label, guess, first/last distance")
    for v, g, first, last in s.wrong:
        print(_visit_line(v, g, first, last, v.label))
    print(f"Labelled but unsure ({len(s.unsure_labelled)}):")
    for v, g, first, last in s.unsure_labelled:
        print(_visit_line(v, g, first, last, v.label))
    if r.unmatched:
        print("Unmatched labels:")
        for lb, why in r.unmatched:
            where = f"line {lb.line}: " if lb.line else ""
            print(f"  {where}{lb.text} {lb.word} — {why}")
    if r.ignored:
        print(f"Labels outside the range, ignored: {r.ignored}")
    print("Band sweep:  band  accuracy  false-crossing")
    for b, acc, fc in r.sweep:
        print(f"  {b:>10.2f}  {_pct(acc):>8}  {_pct(fc):>14}")


def _date(text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a date (YYYY-MM-DD): {text!r}") from exc


def _band(text: str) -> float:
    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not 0.0 < v < 1.0:
        raise argparse.ArgumentTypeError("--band must be between 0 and 1 (exclusive)")
    return v


def main(argv: "list[str] | None" = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", type=_date, required=True, help="first local day, YYYY-MM-DD (inclusive)")
    ap.add_argument("--until", type=_date, required=True, help="last local day, YYYY-MM-DD (inclusive)")
    ap.add_argument("--dir", default=None, help="store root (default: $CAT_COLLECT_DIR or ./data/collection)")
    ap.add_argument("--edge", choices=("bottom", "top", "left", "right"), default=EDGE,
                    help="which frame edge is the flap (default bottom)")
    ap.add_argument("--band", type=_band, default=BAND, help="band depth as a fraction of the frame (default 0.15)")
    ap.add_argument("--labels", default=None, help="CSV of start,label[,note]")
    ap.add_argument("--saved-labels", action="store_true",
                    help="score the labels given on the admin Direction page")
    ap.add_argument("--save-labels", action="store_true",
                    help="also save the --labels file's matched labels to the store, for that page")
    ap.add_argument("--list", action="store_true", help="print the per-visit line for every visit")
    args = ap.parse_args(argv)
    if args.labels and args.saved_labels:
        ap.error("--labels and --saved-labels cannot be combined")
    if args.save_labels and not args.labels:
        ap.error("--save-labels needs --labels")
    try:
        labels = parse_labels(args.labels) if args.labels else None
    except ReplayRefused as exc:
        raise SystemExit(f"refused: {exc}") from None
    root = _resolve_root(args.dir)
    store = _build_store(root)
    print(f"DB: {os.path.join(root, 'index.db')}")
    try:
        report = replay(store, args.since, args.until, edge=args.edge, band=args.band, labels=labels,
                        saved=store.direction_labels() if args.saved_labels else None)
    except ReplayRefused as exc:
        raise SystemExit(f"refused: {exc}") from None
    print_report(report, list_all=args.list)
    if args.save_labels:
        done = [v for v in report.visits if v.label is not None]
        for v in done:
            store.set_direction_label(v.start_ts, v.end_ts, v.label, v.note)
        print(f"Saved {len(done)} labels to the store.")


if __name__ == "__main__":
    main()
