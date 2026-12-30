"""The bounded frame store: a SQLite index over JPEGs on the filesystem.

One row per collected frame in ``index.db`` (stdlib ``sqlite3`` — no new
dependency), each pointing at a JPEG written verbatim to a date/hour-bucketed
media dir. SQLite buys fast time-ordered paging and motion/area filtering at
10 fps volume — the exact operations the tuning workflow leans on — which a flat
folder or a JSONL manifest can't (see the spec's *Alternatives considered*).

Retention is a rolling cap on total media bytes: after each insert, the oldest
rows (and their files) are evicted until the running total is back under the cap.
The total is kept in memory and recomputed from ``SUM(bytes)`` on startup, so it
never has to walk the disk per-add.

Concurrency (per the spec): the collector thread is the sole writer; the API
handlers read, and ``clear`` writes. There is ONE connection opened
``check_same_thread=False`` and a SINGLE ``threading.Lock`` held around *every*
operation — including ``add``'s file write — so the collector and a racing
``clear`` are fully serialized and can never leave a row without its file or a
file without its row. Writes are tiny (~67 KB) and browse reads are human-paced,
so the coarse lock costs nothing in practice.
"""
from __future__ import annotations

import bisect
import json
import math
import os
import shutil
import sqlite3
import threading
import time
from datetime import date, datetime
from typing import Callable

from compute.analysis import ANALYZER_NAMES  # import-light registry (no ML); single source of oracle ids
from compute.analysis.yolo import (  # import-light COCO class-id constants (yolo.py holds no ML at module scope)
    _COCO_CAT_CLASS_ID,
    _COCO_PERSON_CLASS_ID,
)
from compute.tracking import direction, occupancy  # pure rules, no ML and no store import
from shared.motion import corruption_thresholds, lighting_version  # import-light (cv2/numpy are lazy in shared.motion)

# Oldest-first eviction batch size: eviction selects and deletes rows in chunks
# rather than one round-trip per row, so freeing space after a burst stays cheap.
_EVICT_BATCH = 64

# The three operating stages (see docs/specs/2026-08-02-operating-stages.md). ONE
# persisted setting is the single intent for capture mode and the always-on
# workers, replacing the hand-assembled `motion_only` / `yolo_oracle` /
# `live_identify` switch trio — which is what made the stage-2 "nothing detects"
# hole reachable at all.
#
# `collecting` and `running` are the SAME configuration by design; `running` adds
# only the assertion that no human input is expected (the UI reflects it). Stated
# rather than dressed up as a third recipe.
STAGE_TUNING = "tuning"
STAGE_COLLECTING = "collecting"
STAGE_RUNNING = "running"
STAGES = (STAGE_TUNING, STAGE_COLLECTING, STAGE_RUNNING)

# Which stages keep every frame. Only `tuning` does: a gate MISS is a non-motion
# frame that in fact held a cat, visible nowhere else and unrecoverable once the
# frame was never written — that single fact is what licenses the disk cost.
_STAGE_KEEPS_ALL = (STAGE_TUNING,)


def native_relpath(rel_path: str) -> str:
    """A stored media/crop relpath rewritten with THIS host's path separator.

    ``frames.path`` and ``dataset_items.crop_path`` are written with the separator of
    the host that wrote them, and one store is shared by the compute PC's Windows and
    Linux installs: a Windows-written row reads ``2026-07-28\\18\\x.jpg``, which on
    Linux is a single filename containing backslashes, not a path. Every join of a
    stored relpath onto a root goes through here, so a row resolves to its file
    whichever host wrote it. No stored name contains a literal backslash or slash of
    its own (dates, hours, ids, geometry descriptors), so the rewrite is lossless.
    """
    return rel_path.replace("\\", "/").replace("/", os.sep)


def _relpath_key(rel_path: str) -> str:
    """Separator-independent form of a relpath, for comparing a disk path with a row."""
    return rel_path.replace("\\", "/")


def _recv_ts_from_relpath(rel_path: str) -> "int | None":
    """Recover ``recv_ts`` from a media relpath, or ``None`` if it doesn't parse.

    ``add`` composes the name as ``<date>/<hour>/<recv_ts_ms>_f<edge_frame_id>.jpg``,
    so the millisecond — which ``idx_frames_recv_ts`` indexes — is recoverable from
    the filename. That is what lets the orphan sweep probe by an INDEXED column
    instead of the unindexed ``path`` (a full table scan per file). Splits on the
    LAST ``_f`` so a future dir or prefix change can't silently mis-parse, and
    returns ``None`` for anything unexpected so the caller falls back rather than
    guessing a file is garbage.
    """
    base = os.path.basename(rel_path.replace("\\", "/"))
    head, sep, _ = base.rpartition("_f")
    if not sep or not head.isdigit():
        return None
    return int(head)


def stage_keeps_all_frames(stage: str) -> bool:
    """Whether ``stage`` persists non-motion frames (``tuning`` only).

    The ONE place the stage→capture-mode mapping lives, so the API route that
    writes the collector's flag and the eviction policy that decides whether
    non-motion frames are still precious cannot disagree about a stage.
    """
    return stage in _STAGE_KEEPS_ALL

# Settings-KV keys owned by the stage model.
_STAGE_KEY = "stage"
# How far the id axis has had its non-motion frames stripped by PREFERENTIAL
# eviction (see `_evict_locked`). Always a prefix `[1, N]`, because eviction works
# from the oldest end — so one advancing integer expresses it exactly, where a
# `purge_spans` row per batch would bloat a table `motion_only_spans` then unions.
_NONMOTION_EVICTED_KEY = "nonmotion_evicted_through"

# The columns every query selects, in this order, so _row_to_dict can unpack a
# fetched tuple positionally without re-stating the layout at each call site.
_ROW_COLUMNS = "id, recv_ts, edge_ts, frame_id, motion, area, bbox"

# The same columns qualified to the ``frames`` alias ``f``, for the disagreement
# query that JOINs the analysis table (where bare "id"/"motion" would be
# ambiguous). Derived from _ROW_COLUMNS so the two lists can never drift.
_ROW_COLUMNS_F = ", ".join("f." + c for c in _ROW_COLUMNS.split(", "))

_ALLOWED_MOTION = ("all", "motion", "still")
_ALLOWED_ORDER = ("time", "area_desc", "area_asc")

# The corruption-review feed's filters (see the corruption-review-page spec):
# "all" = every frame in the window; "corrupt" = only frames the guard flagged;
# "corrupt-and-cat" = the fail-non-safe danger set (flagged corrupt AND a cat
# oracle says a cat is present). Validated in ``corruption_feed`` so a typo is a
# 400, mirroring ``query``'s motion/order handling.
_ALLOWED_CORRUPT_FILTER = ("all", "corrupt", "corrupt-and-cat")

# The analyzer name the corruption sweep persists under (a NON-registered analyzer
# — deliberately absent from ANALYZER_NAMES so it never appears in the scorecard /
# disagreement / oracle-coverage paths; see compute/analysis/corruption.py).
_CORRUPTION_ANALYZER = "corruption"

# The analyzer name the day/night lighting sweep persists under — likewise NON-
# registered (see compute/analysis/lighting.py). Its rows carry a continuous
# colourfulness STATISTIC in ``analysis.score``; the day/night threshold that
# interprets it lives in the settings KV and is applied at READ time, so it can be
# recalibrated without re-sweeping.
_LIGHTING_ANALYZER = "lighting"
# Bucket count for ``lighting_histogram``. Coarse on purpose: its job is to show
# whether the day's values fall into TWO separated modes (colour vs IR-mono) and
# roughly where they part — enough to pick a threshold, not a distribution study.
_LIGHTING_HIST_BUCKETS = 24

# The cat oracles the corruption page's "cat" flag / danger filter consults: a
# frame reads cat-present if EITHER a batched-``yolo`` or a ``yolo-serial`` verdict
# says so. A subset of ANALYZER_NAMES, named here so the corruption JOINs have one
# source; the page shows "cat where a yolo sweep covered it", so an un-swept frame
# reports cat = None (not covered), never a false negative.
_CAT_ORACLES = ("yolo", "yolo-serial")
# Disagreement modes for query_disagreements: which side of an oracle verdict vs.
# the edge's MOG2 motion flag we want to eyeball. "missed" = MOG2 saw no motion
# but the oracle says the subject is present (a genuine gate miss); "false" =
# MOG2 fired but the oracle sees nothing (a false trigger — leaf/shadow/person).
_ALLOWED_DISAGREE = ("missed", "false")

# Sentinel distinguishing "no score column was selected" from a genuine NULL
# score, so _row_to_dict adds the "score" key only for disagreement rows and
# leaves the plain browse feed's row shape exactly as it was.
_NO_SCORE = object()

# Oracles gate_scorecard scores a motion source against — the ground-truth
# analyzers (see the motion-gate-oracles layer). A `source` is either the live
# gate ("live") or an analysis slot name (e.g. "mog2:candidate"). Derived from the
# registry's ANALYZER_NAMES — the single source of truth — so a newly registered
# oracle (e.g. "yolo-serial") is scoreable without a second list to keep in sync;
# hardcoding these once let a new oracle 500 the scorecard endpoint.
_SCORECARD_ORACLES = ANALYZER_NAMES

# Visit clustering (gate_scorecard): consecutive oracle-present frames whose
# recv_ts gap is within _VISIT_GAP_MS belong to the same visit; a visit counts
# as caught if any source-motion frame falls inside its recv_ts span expanded by
# _VISIT_WINDOW_MS on each side (the gate may fire just before/after the oracle
# sees the cat — on approach, or in the tail — so an exact-frame match is too
# strict for "did this visit cost a GPU trigger?"). Both are in milliseconds,
# matching recv_ts.
_VISIT_GAP_MS = 2000
_VISIT_WINDOW_MS = 3000

# The household's visit BRIDGES a cat sitting still (one-visit-for-feed-and-alarm spec). Under
# motion-only storage a still cat stores nothing, so the feed's 2 s split cut one sit into
# several cards and the alarm restarted its vote from zero. Two consecutive motion clusters
# are one visit when the last motion frame before the gap and the first after it both carry a
# `yolo-serial` cat box (`_best_box`) at or above `_ANNOTATE_MIN_CONF`, those two boxes overlap
# by IoU >= `_BRIDGE_MIN_IOU`, every cat box of the frame after the gap (any confidence)
# overlaps some cat box of the frame before it by the same IoU — so a stranger walking up to a
# resident sitting still blocks the bridge whenever it shows in that first frame — the gap is
# at most `_BRIDGE_MAX_GAP_MS` (an outage also looks like stillness; past the cap the visit
# splits as before), and the later frame is at or after the saved start date
# (`VISIT_BRIDGE_SINCE_KEY`), so nothing before it is regrouped. Computed on read from stored
# frames and boxes, never saved: timing can only make a bridge MISSING (a boundary frame not
# yet detected has no box), never wrong. `Store._bridges` is the one rule; `events()` and
# `visit_start` both go through it, so the feed and the alarm agree on where a visit starts.
_BRIDGE_MIN_IOU = 0.5
# Matches the alarm's two-minute lookback (`deterrent.ALARM_PRESENCE_MAX_S`).
_BRIDGE_MAX_GAP_MS = 120_000

# `home_status`: the days it reads first, then the most it ever reads; how far before the
# window it starts walking; and its page budget.
_HOME_DAYS = (2, 14)
_HOME_EDGE_MS = 30 * 60_000
_HOME_PAGES_PER_DAY = 20

# What a person can say a visit did at the flap (`direction_labels`).
DIRECTION_LABELS = ("entered", "left", "none", "cant_tell")
# The bridge start date, ms epoch, in the settings KV. Written once by the API app at launch
# when absent (`ensure_visit_bridge_since`) — never by a CLI tool. A TIMESTAMP, not an id, so
# it stays valid across a Clear. Absent reads as "bridge nothing".
VISIT_BRIDGE_SINCE_KEY = "visit_bridge_since_ms"
# Default of the `bridge_since_ms` override on `events` / `visit_start`: read the saved date.
# Only the replay tool overrides it (0 = bridge every gap; it simulates and stores nothing).
_BRIDGE_SAVED = object()
# Rows per page of `visit_start`'s backward walk (as `open_visit` pages its own), and ids per
# statement of the boundary-box read (well under SQLite's bound-parameter limit).
_VISIT_START_PAGE = 512
_BRIDGE_IDS_PER_READ = 500

# Server-side cap on how many frames ``sample_frames`` returns, so a wide window
# can never request tens of thousands of thumbnails: the density viewer computes
# ``count = X × span-minutes`` and this clamps it into ``[1, _MAX_SAMPLE]``.
_MAX_SAMPLE = 4000

# Server-side cap on how many activity events ``events`` returns. This bounds the
# response and the client's DOM/JSON size: a busy multi-day store could yield
# thousands of clusters, and the activity grid renders one card each. When the cap
# bites, ``events`` flags ``truncated`` so the UI can prompt for a narrower date.
_MAX_EVENTS = 500

# Cap on how many motion frames ``events`` scans to build the newest-first feed.
# The returned events are always the newest ``_MAX_EVENTS``, which live in the TAIL
# of recv_ts order — so ``events`` reads only the newest ``_EVENT_SCAN_FRAMES``
# motion frames (idx_frames_motion_recv, DESC + LIMIT, no sort) instead of the whole
# motion history. Without this the scan was O(all motion frames), growing without
# bound under continuous capture — the activity feed slowed as the store grew. Sized
# to comfortably hold ``_MAX_EVENTS`` complete clusters with headroom for long
# lingering visits; a window with more motion frames than this returns the newest
# events with ``truncated`` set (older ones need a narrower date range).
_EVENT_SCAN_FRAMES = 200_000

# How many ``events`` pages ``door_stats`` will walk before giving up and reporting
# ``truncated``. The stats page counts VISITS rather than rendering them, so it needs
# more than one ``_MAX_EVENTS`` page of a busy day — but it must still be bounded, and
# widening ``_MAX_EVENTS`` itself is wrong: that cap exists to bound a *feed response*.
# 8 × 500 = 4000 visits in the widest window, far past a real day at this door.
_MAX_STATS_PAGES = 8

# How many ``events`` pages ``daily_visits`` (the per-cat daily chart) walks before
# reporting ``truncated``: its own budget, not ``_MAX_STATS_PAGES``, because it counts
# 90 DAYS rather than 24 h. 40 × 500 = 20k visits — measured, the last 60 days on the
# real store were ~6,500 visits (13 pages), so 90 days is ~20.
_MAX_DAILY_PAGES = 40

# The Visits card's named-total buckets the daily count keeps per day, for the card's
# per-line charts (user-door-totals-daily-chart spec): the identity half of
# ``Store._classify_stats_event``. All movement is the day's ``events`` count beside them;
# ``unidentified`` is absent because it needs the subject, which this walk skips.
_DAILY_TOTALS = ("resident", "neighbour", "unknown_cat")

# A run of at least this many consecutive hours with no stored frame marks every local
# day it touches as only PARTLY recorded on the per-cat daily chart. Measured over 60
# days of the real store, with runs crossing midnight: ordinary quiet stretches never
# exceeded 6 empty hours, and every real outage measured 8-143 h. A very quiet night
# that reaches 7 reads partial — the safe direction (claiming less), accepted not tuned.
_DAILY_GAP_HOURS = 7

# The per-hour existence probe behind the daily chart's recording states. ~2,200 run per
# request, uncached, on a store with no ANALYZE stats — so its plan (a seek on
# idx_frames_recv_ts) is pinned by a test, the lesson of entries 229/265/276/307/385/391.
_HOUR_PROBE_SQL = "SELECT 1 FROM frames WHERE recv_ts >= ? AND recv_ts < ? LIMIT 1"

# Widest frame-id span a single "mark for labelling" flag may cover. A flag comes from a
# client posting ONE activity event's [start_id, end_id], so any real value is tens to a
# few hundred frames — but nothing else bounds it, and `_resolve_flag` materialises every
# live frame in the span, so an absurd width (a fat-fingered or hostile id) would load the
# whole `frames` table into one response. Sized at the event scan cap: generous against any
# real visit at ~5 fps, and it also keeps such a flag from overlapping (and so ⚑-marking)
# every event in the feed.
_MAX_FLAG_SPAN = _EVENT_SCAN_FRAMES

# Schema-independent version of what a `calendar_days` row MEANS. Bump it whenever a
# column's computation changes (a different event-clustering rule, a different day
# boundary), and every previously cached row is ignored and recomputed — the columns
# are unchanged, so nothing but the numbers would otherwise reveal the drift. Not the
# same thing as an `analyzed` key set changing, which `tuning_calendar` detects per row.
_CAL_CACHE_VERSION = 1

# The largest value a `frames.id` (an INTEGER PRIMARY KEY, i.e. the rowid) can take.
# Used as the open upper bound when an unscoped operation invalidates the calendar
# cache across the whole id axis.
_MAX_ROWID = 2**63 - 1

_DAY_MS = 86_400_000

# How far below the requested calendar window a memoized day is kept before pruning.
# The window rolls forward a day at a time, so a little slack absorbs a page loaded
# either side of local midnight without re-earning those days.
_CAL_KEEP_DAYS = 7

# Ceiling on one ``list_label_flags`` read (newest first). The household flags a handful of
# visits, but nothing prunes them automatically and the user app fetches this list on every
# feed load, so the read gets a bound instead of trusting the list to stay short. Reaching
# it means the Flagged list has gone unworked for a very long time.
_MAX_FLAGS_READ = 500

# The visit-inbox error modes ``visits`` clusters and ranks (see the
# motion-detection-workflow spec). "missed"/"false" judge the LIVE edge gate
# (``frames.motion``) against one oracle; "conflict" compares the two oracles
# (YOLO vs BSUV) and ignores the ``oracle`` argument.
_VISIT_MODES = ("missed", "false", "conflict")

# Why one missed FRAME was dropped, and which MOG2 knob would recover it. The four
# buckets mirror the gate's own reject paths in ``shared.motion.MotionGate.process``
# (``min_area <= area <= max_area_fraction``, then the persistence debounce), so a
# bucket names the exact test the frame failed:
#
#   near_zero  area < min_area/10 — MOG2 found essentially NO foreground. Usually the
#              blob was classified as a SHADOW (detectShadows=True marks it grey 127
#              and the 254 threshold drops it — the classic dark-cat-on-lighter-floor
#              case) or it was absorbed into the background. Lowering var_threshold
#              helps at the margin; a true shadow classification NO param recovers,
#              which is why the UI renders this one's fix as a hedge, not a
#              prescription (the other three are genuine one-knob fixes).
#   below_min  min_area/10 <= area < min_area — a real but sub-threshold blob.
#   above_max  area > max_area_fraction — rejected as a whole-ROI illumination jump.
#              The common top-down case: a cat directly under the camera fills the ROI.
#   in_band    min_area <= area <= max_area_fraction yet still no motion, so ONLY the
#              persistence debounce dropped it (the streak never reached the count).
#
# NOTE these are EXCLUSIVE (each frame lands in exactly one), unlike
# ``gate_scorecard``'s window-wide ``area_buckets`` where near_zero is a SUBSET of
# below_min. Per-visit attribution wants a partition; the window-wide counts want the
# subset relationship they have always had.
_MISS_BUCKETS = ("near_zero", "below_min", "above_max", "in_band")
_MISS_FIX = {
    "near_zero": {"param": "var_threshold", "direction": "down"},
    "below_min": {"param": "min_area", "direction": "down"},
    "above_max": {"param": "max_area_fraction", "direction": "up"},
    "in_band": {"param": "persistence", "direction": "down"},
}
# Tie-break when two buckets hold the same frame count: most specific diagnosis first.
# above_max is unambiguous; near_zero beats below_min because at ~0 area lowering
# min_area buys nothing; in_band last (it only ever means "the debounce dropped it").
_MISS_BUCKET_PRIORITY = ("above_max", "near_zero", "below_min", "in_band")


def classify_miss(area: "float | None", min_area: float, max_area: float) -> str:
    """Which ``_MISS_BUCKETS`` reject path one missed frame's blob ``area`` fell down.

    Mirrors ``MotionGate.process``'s band test exactly. A NULL/absent area (no stored
    reading) is treated as 0.0 — i.e. ``near_zero``, "MOG2 saw nothing" — which is
    what an absent measurement means here, not an unknown to be hidden.
    """
    a = 0.0 if area is None else float(area)
    if a > max_area:
        return "above_max"
    if a < min_area / 10.0:
        return "near_zero"
    if a < min_area:
        return "below_min"
    return "in_band"

# Annotation-tool enums for the durable ``dataset_items`` table (see the
# cat-identity annotation-tool spec). ``label_kind`` is the NOT NULL discriminator
# (``cat_id`` set only for ``identified``); ``quality`` is the per-crop signal a
# future gallery build filters on (NULL for a ``not_cat``/``ignored`` row, which has
# no crop). Both are validated in ``add_dataset_items`` so a typo can never silently
# poison the precious, eviction-surviving label set.
# ``ignored`` (admin-next P4) is a crop-less "skip this event" decision: like
# ``not_cat`` it stores no crop/cat/quality/bbox, but it means "reviewed, not worth
# labelling" rather than "not a cat". Its only job is to mark the event DECIDED so the
# queue's absence-of-a-row "undecided" test drops it; it is deliberately excluded from
# every crop/gallery reader (``labeled_crops``/``count_identified_crops`` default to
# ``identified``, ``labeled_cat_motion_floor`` to identified+unknown_cat), and it is
# reversible via the existing delete/relabel paths like any other label.
_LABEL_KINDS = ("identified", "unknown_cat", "not_cat", "ignored")
_QUALITIES = ("gallery", "ok", "poor")

# Crop-grade gates. A crop is graded on its detection confidence AND how much of the
# visit's BEST box it fills — `ratio` is relative to that visit's own peak area, so the
# grade says "how fully was the cat in view compared to its own best moment here", not
# how good the crop is in absolute terms.
#   These lived in the admin page's JavaScript until the annotation queue needed to FILTER
# on the result: a filter server-side and a tally client-side computed by two copies of one
# formula is a queue that can contradict its own readout, so Python is now the single source
# of truth and the client displays and echoes what it is given.
_GRADE_GALLERY_MIN_SCORE = 0.6
_GRADE_GALLERY_MIN_RATIO = 0.7
_GRADE_POOR_MAX_SCORE = 0.35
_GRADE_POOR_MAX_RATIO = 0.3


def seed_quality(
    score: "float | None", bbox_area: float, peak_area: "float | None"
) -> str:
    """Grade one crop: ``gallery`` | ``ok`` | ``poor``.

    ``bbox_area``/``peak_area`` are the frame's own box area and its VISIT's peak (the
    largest box in the cluster), so ``ratio`` is within-visit and the peak-area frame
    always scores 1.0.

    KNOWN DEFECT, deliberately preserved here rather than fixed in passing: on a
    single-frame visit the frame IS the peak, so ``ratio`` is 1.0 by construction and the
    area gate cannot fail — meaning any lone frame at or above the score gate grades
    ``gallery`` on a comparison with itself. That is why the annotation queue's frame-count
    floor is NOT subsumed by its gallery-grade filter and both are kept (see
    ``annotation_queue_page``). Fixing it means either an absolute area gate (which
    re-grades every crop) or a rule that a lone frame caps at ``ok``; both are their own
    change with their own before/after count.

    A ``None`` score grades ``poor``, matching the JavaScript this replaces (``null <
    0.35`` coerced to ``0 < 0.35``). Pure — no store, no cv2 — so it is unit-testable on
    plain numbers, as ``cap_per_cat`` is.
    """
    s = 0.0 if score is None else float(score)
    ratio = (bbox_area / peak_area) if peak_area else 0.0
    if s >= _GRADE_GALLERY_MIN_SCORE and ratio >= _GRADE_GALLERY_MIN_RATIO:
        return "gallery"
    if s < _GRADE_POOR_MAX_SCORE or ratio < _GRADE_POOR_MAX_RATIO:
        return "poor"
    return "ok"

# Minimum yolo-serial detection confidence for a frame to enter the annotation
# queue (see ``_present_frames``). The oracle runs recall-first at conf 0.15 and
# hallucinates cats on empty frames (a bare tile floor reads as a low-conf "cat"),
# so without a floor the queue fills with empty-scene phantoms the annotator would
# just mark "not a cat" — pure noise, since an empty scene isn't a useful negative.
# Mirrors the gate scorecard's default oracle floor; fixed (not per-request) because
# the queue's clean-crop purpose wants a stable, meaningful universe, not a knob.
_ANNOTATE_MIN_CONF = 0.3

# Bounding for the paginated annotation queue (``annotation_queue_page``, admin-next
# P4). The unpaginated ``annotation_visits`` returns EVERY undecided visit's EVERY
# frame (changelog 57's known scaling limit); the paginated reader instead scans only
# the newest ``_ANNOTATE_SCAN_FRAMES`` present-and-undecided frames in the window (the
# events()/``_EVENT_SCAN_FRAMES`` technique — the queue's freshest visits live in the
# recv_ts tail) and returns at most ``_ANNOTATE_PAGE_DEFAULT`` visits (clamped to
# ``_ANNOTATE_PAGE_MAX``), so neither the SQL result nor the Python clustering grows
# with the store (entries 102–104). A scan that hits the cap drops its oldest
# (possibly head-truncated) visit and sets ``truncated`` — a narrower window sees the rest.
_ANNOTATE_PAGE_DEFAULT = 100
_ANNOTATE_PAGE_MAX = 500
_ANNOTATE_SCAN_FRAMES = 50_000

# Ids per ``... WHERE id IN (?, ?, ...)`` chunk, well under SQLite's default 999-host-
# parameter limit, so a batched read over an arbitrarily long id list can't raise.
_ID_PARAM_CHUNK = 500

# Pre-calibration default for the event-subject motion floor (see ``events()`` and
# ``labeled_cat_motion_floor``). ``min_area`` is a FRACTION of the downscaled MOG2
# ROI — the exact axis ``frames.area`` stores (largest-blob px / downscaled total,
# in [0, 1], the same axis the tuning workbench shows); ``min_frames`` a per-event
# motion-frame count. The floor only separates a NO-detection event into
# ``unrecognized`` (>= floor: cat-scale motion YOLO couldn't name — worth a look)
# vs ``motion_only`` (< floor: trivially small/brief — almost certainly noise). This
# default is deliberately LOW — below the edge gate's own typical ``min_area`` (0.01),
# so essentially every real motion cluster clears it — so that BEFORE any labelled
# cat visits exist to learn a real floor (see ``labeled_cat_motion_floor``), an
# un-nameable event ERRS TOWARD ``unrecognized`` (surface it for a human) rather than
# ``motion_only`` (hide it as noise). Failing safe here means showing motion, not
# swallowing it; the learned floor later sharpens the split from real cat data.
_SUBJECT_FLOOR_DEFAULT = {"min_area": 0.005, "min_frames": 2}


def _percentile(sorted_vals: "list[float]", pct: float) -> float:
    """Linear-interpolated ``pct`` percentile of an ASCENDING-sorted non-empty list.

    Plain Python (no numpy needed for a handful of per-visit values). ``pct`` is in
    ``[0, 100]``; a length-1 list falls straight through the general path (k=0 →
    ``sorted_vals[0]``). Used by ``labeled_cat_motion_floor`` to take a low percentile
    across labelled cat visits.
    """
    n = len(sorted_vals)
    k = (n - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return float(sorted_vals[int(k)])
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo))


def _parse_id_cursor(cursor: str) -> int:
    """Decode a time-order cursor (an id). Raises ValueError if malformed."""
    try:
        return int(cursor)
    except (TypeError, ValueError):
        raise ValueError(f"invalid time cursor: {cursor!r}")


def _parse_area_cursor(cursor: str) -> "tuple[float, int]":
    """Decode an area-order cursor, formatted ``"<area>:<id>"``.

    The compound (area, id) key is what lets the area/triage views page beyond a
    single top-N slice (id breaks ties within an equal area). ``rsplit`` on the
    last ``:`` so a float like ``"0.05"`` is unambiguous. Raises ValueError if
    malformed — since the value only ever comes from our own ``next_cursor``,
    that signals a bug/tamper, surfaced as a 400 rather than silently ignored.
    """
    try:
        area_str, id_str = str(cursor).rsplit(":", 1)
        return float(area_str), int(id_str)
    except (ValueError, AttributeError):
        raise ValueError(f"invalid area cursor: {cursor!r}")


def _like_escape(s: str) -> str:
    """Escape ``s`` for a SQLite ``LIKE ... ESCAPE '\\'`` exact-substring match.

    ``%`` and ``_`` are LIKE wildcards; a serialized JSON fragment contains ``_``
    (in keys like ``cast_chroma``), so without escaping ``_`` would match any char
    and a stale-threshold count could over-match. Escaping ``\\`` first (it is the
    escape char) then ``%``/``_`` makes the pattern a literal substring test.
    """
    return s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _range_bounds(col: str, since_id: "int | None", until_id: "int | None") -> "tuple[list, list]":
    """Inclusive id-range SQL fragments + bind params for one column.

    The single owner of the ``since_id`` / ``until_id`` scope semantics every
    scoped read shares (see the frame-range-groups spec): returns
    ``(fragments, params)`` where ``fragments`` is 0–2 of ``"<col> >= ?"`` /
    ``"<col> <= ?"`` and ``params`` the matching ``int`` bounds, in the same
    order — so a caller splices the fragments into its WHERE (joined with AND) and
    extends its params. Empty on both sides when unbounded, so an unscoped read is
    byte-for-byte unchanged. ``col`` is a fixed identifier (``"id"``, ``"f.id"``,
    ``"frame_id"``), never user input, so interpolating it is safe. Centralizing it
    means a future change to the range semantics can't scope one of the seven-plus
    call sites differently from the rest.
    """
    fragments: list = []
    params: list = []
    if since_id is not None:
        fragments.append(f"{col} >= ?")
        params.append(int(since_id))
    if until_id is not None:
        fragments.append(f"{col} <= ?")
        params.append(int(until_id))
    return fragments, params


def _coalesce_id_spans(spans: "list[dict]") -> "list[dict]":
    """Merge a list of ``{"start_id", "end_id"}`` intervals into sorted, disjoint ones.

    Used by ``motion_only_spans`` when it unions its motion-only step-function
    segments with cleanup purge spans: overlapping intervals from the two sources
    are collapsed so a consumer never double-covers the same ids. Only genuinely
    OVERLAPPING intervals merge (``start <= running_end``) — abutting-but-disjoint
    ranges stay separate — so a set of already-disjoint motion-only segments (the
    no-purge case never reaches here) would round-trip unchanged. Empty in, empty out.
    """
    if not spans:
        return []
    ordered = sorted(spans, key=lambda s: (s["start_id"], s["end_id"]))
    merged: "list[dict]" = [dict(ordered[0])]
    for span in ordered[1:]:
        last = merged[-1]
        if int(span["start_id"]) <= int(last["end_id"]):
            last["end_id"] = max(int(last["end_id"]), int(span["end_id"]))
        else:
            merged.append(dict(span))
    return merged


class Store:
    """SQLite index + media dir + size-based retention for collected frames."""

    def __init__(
        self, db_path: str, media_root: str, max_bytes: int, dataset_root: "str | None" = None
    ) -> None:
        self._db_path = db_path
        self._media_root = media_root
        self._max_bytes = max_bytes
        # Durable annotation crops live in a dir SIBLING to the rolling media/ (a
        # default derived from db_path's parent — ``<root>/dataset`` — so existing
        # three-arg callers and tests keep working). Kept separate from media/ so
        # crops persist when the frames they came from age out or ``clear``. The
        # store itself never writes crop files here (that is the dataset/crops
        # module's job); it only makes the root exist and hands out its path.
        self._dataset_root = dataset_root or os.path.join(os.path.dirname(db_path) or ".", "dataset")
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        os.makedirs(media_root, exist_ok=True)
        os.makedirs(self._dataset_root, exist_ok=True)
        # One shared connection across the collector and API threads; the lock
        # (not sqlite's own thread check) is what makes that safe, so disable the
        # check. A short busy_timeout is belt-and-braces against any stray lock.
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA busy_timeout = 5000")
        # WAL + synchronous=NORMAL make each commit cheap — fsync is deferred to
        # the next checkpoint instead of running on every commit. Because a single
        # connection under one lock serializes ALL access, the win is commit COST,
        # not reader/writer concurrency (there is none to gain). Accepted
        # consequence: a hard power loss may lose the last few un-checkpointed
        # commits, which can leave an orphan JPEG on the collector (file written,
        # its row lost) that _total_bytes never counts and so never evicts — a
        # small, non-self-healing leak, NOT corruption. WAL persists on the DB
        # file (adds -wal/-shm sidecars); `close` bounds the exposure.
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._lock = threading.Lock()
        # Serializes `tuning_calendar` COMPUTES, so two browser tabs opening Motion
        # tuning at once don't each pay the same multi-second scan for identical numbers.
        # The trade is a real wait, not a free one: the second caller blocks for the
        # whole of the first's compute, and only the days the first MEMOIZED are then
        # free — while the collector runs, today is invalidated ~10x/s and the waiter
        # still recomputes it. Ordering is always `_cal_lock` -> `_lock`, never the
        # reverse (nothing outside `tuning_calendar` takes it), so it cannot deadlock.
        self._cal_lock = threading.Lock()
        self._init_schema()
        # Recompute the running byte total AND frame/motion counts once from the DB
        # rather than tracking them across restarts — they must survive a process
        # restart and stay exact. Kept in memory and maintained in lockstep by add /
        # _evict_locked / clear (like _total_bytes), so stats() never re-scans the
        # whole table: COUNT(*)/SUM(motion) over a growing store is an O(store) scan,
        # and stats() is polled every few seconds by the dashboard — that recurring
        # full scan held the shared lock and dragged down every concurrent reader/
        # writer (the collector, sweeps). This one-time seed pays that scan once.
        row = self._conn.execute(
            "SELECT COALESCE(SUM(bytes), 0), COUNT(*), COALESCE(SUM(motion), 0) FROM frames"
        ).fetchone()
        self._total_bytes = int(row[0])
        self._count = int(row[1])
        self._motion_count = int(row[2])
        # The operating stage, and the preferential-eviction frontier, both held in
        # memory for the SAME reason as the counters above: `_evict_locked` consults
        # them while it already holds `self._lock`, and `get_setting`/`set_setting`
        # acquire that lock themselves (a plain non-reentrant `threading.Lock`), so
        # reading either through the KV from inside eviction would deadlock the store.
        # Seeded once here, then maintained in lockstep — `set_stage` for the stage,
        # `_evict_locked` for the frontier — and persisted through the caller's
        # already-open connection rather than via `set_setting`.
        self._stage = self._load_stage()
        self._nonmotion_evicted_through = self._load_nonmotion_evicted()

    def _init_schema(self) -> None:
        # Schema is fixed by the spec; the (motion, area) index is what makes the
        # triage views (top-area still / bottom-area motion) fast.
        #
        # The `analysis` table holds one offline-oracle verdict per (frame, analyzer)
        # — an observation *about* a frame, kept separate from the collector's hot
        # `frames` write table so a new oracle is new rows, not a migration (see
        # the motion-gate-oracles spec). `PRIMARY KEY (frame_id, analyzer)` makes a
        # re-run an INSERT OR REPLACE; there is no FK to `frames` — the cascade on
        # eviction/clear is handled in code, under the same lock, so a verdict
        # never outlives its frame. The (analyzer, verdict) index serves the
        # disagreement query's verdict filter and the present-count summary.
        #
        # The `groups` table is a thin name→bounds bookmark: a saved, contiguous
        # frame window [start_id, end_id] that scopes the tuning tools to a slice
        # (see the frame-range-groups spec). It stores no membership — a group is
        # id *bounds* evaluated live against `frames`, so its `count` is a
        # primary-key range scan, not a stored set. That is why it needs no
        # eviction cascade (a wholly-evicted group simply counts zero, its bounds
        # still valid as ids advance monotonically) and, unlike `analysis`, is
        # dropped only by a full `clear` (see the note there). `start_ts`/`end_ts`
        # denormalize the endpoints' recv_ts so the window's wall-clock span
        # survives those endpoint frames aging out.
        #
        # The `settings` table is a tiny key→value config store (motion-only
        # capture flag + the last operator collector-running intent) that reuses
        # this same connection + lock instead of a second settings.json file. It
        # is CONFIG, not frame data, so — unlike `analysis`/`groups`/`mode_changes`
        # — `clear` does NOT wipe it (see the note there).
        #
        # The `mode_changes` table is an append-only log of motion-only capture
        # toggles: one row per flip (and one for the initial state on first
        # collect), stamped with the store's latest frame id + recv_ts AT the flip.
        # That is a step function over the id axis, from which `motion_only_spans`
        # reconstructs the ON sub-ranges overlapping any window — so a window that
        # spans a motion-only stretch is flagged "misses unmeasurable" rather than
        # read as perfect recall. Like `groups` it is keyed to frame ids, so a full
        # `clear` (which reuses rowids from 1) drops it too, or stale boundaries
        # would misalign against new frames. `idx_frames_recv_ts` makes the clock→id
        # resolution and the density timeline's recv_ts binning indexed lookups.
        #
        # The `cats` + `dataset_items` tables back the cat-identity annotation tool
        # (see its spec). `cats` is the editable roster (residents + named
        # neighbours); `dataset_items` is one self-contained labelled crop per row
        # (`cat_id`/`label_kind`/`quality`/`bbox`/`crop_path` + the source frame
        # linkage). Unlike every frame-keyed table above, NEITHER is touched by
        # `_evict_locked` OR `clear` — they hold hand-made labels, the precious
        # output, and carry no FK to `frames` (only a `src_frame_id`/`src_recv_ts`
        # snapshot), so they outlive the rolling buffer exactly like `settings`.
        # The queue's "already decided" check keys on BOTH `src_frame_id` AND
        # `src_recv_ts` (idx_dataset_src), so a `clear` + rowid-reuse can't make an
        # old label mask a brand-new frame that reused its id: recv_ts won't match.
        # idx_dataset_src is UNIQUE (not just an index): the dedup key is enforced at
        # WRITE time, not only read time, so a double-submit / stale second tab can't
        # insert a second, possibly-conflicting row for the same crop (see add_dataset_items).
        # idx_dataset_cat serves the per-cat label rollups a later gallery build wants.
        #
        # The `feasibility_runs` table is one row per validation (feasibility-probe)
        # run from the Training page (see the training-page spec): the separability
        # metrics (kNN accuracy, same-vs-different-cat AUC, suggested threshold) over
        # the labelled crops of a chosen `quality` selection, plus the `report_dir`
        # basename of the run's rendered HTML report. Like `cats`/`dataset_items` it is
        # precious hand-derived output, so — unlike every frame-keyed table above —
        # NEITHER `_evict_locked` NOR `clear` touches it: run history is decoupled from
        # the rolling frame buffer and survives a wipe. Rows are kept indefinitely (a
        # row is tiny); only the on-disk report DIRS are bounded (prune_feasibility_reports),
        # so an aged-out run keeps its metrics row while its report endpoint 404s.
        #
        # The `model_versions` + `identifications` tables back the runtime
        # identification pass (see the identification-gallery-activity spec).
        # `model_versions` is one row per built gallery: `id` IS the human-facing
        # version number (`v<id>`, AUTOINCREMENT so it is never reused even across
        # deletes), `status` is draft|active|retired with EXACTLY ONE active enforced
        # by `promote_model`, and `gallery_dir` is the `models_root`-relative basename
        # holding the on-disk `gallery.npz` (vectors live on the filesystem, not in the
        # row — mirroring the architecture's file-based model store). Like
        # `cats`/`dataset_items`/`feasibility_runs` it is PRECIOUS hand-derived output:
        # NEITHER `_evict_locked` NOR `clear` touches it, so a promoted model is
        # decoupled from the rolling frame buffer and survives a wipe.
        # `identifications` is one row per (frame, model): the NEAREST gallery cat and
        # its cosine `distance`, ALWAYS stored — "unknown" is derived at READ time by
        # `events()` comparing that distance to the model's tunable `threshold`, never
        # baked into the row (so editing the threshold re-renders the feed with no
        # re-identify). `PRIMARY KEY (frame_id, model_version_id)` makes an identify
        # re-run an INSERT OR REPLACE; and — exactly like `analysis` — it is
        # FRAME-KEYED with no FK to `frames`, so BOTH `_evict_locked` and `clear`
        # cascade-delete it in code under the same lock (an identification about a gone
        # frame is meaningless and cheaply recomputed from the durable gallery).
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS frames (
              id       INTEGER PRIMARY KEY,
              recv_ts  INTEGER NOT NULL,
              edge_ts  INTEGER NOT NULL,
              frame_id INTEGER NOT NULL,
              motion   INTEGER NOT NULL,
              area     REAL    NOT NULL,
              bbox     TEXT,
              path     TEXT    NOT NULL,
              bytes    INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_frames_motion_area ON frames(motion, area);
            -- Serves the activity feed's newest-first scan: WHERE motion=1 ORDER BY
            -- recv_ts (id=rowid is the implicit tiebreak), so a DESC + LIMIT tail read
            -- streams in exact order with no temp b-tree sort (see events()/_EVENT_SCAN_FRAMES).
            CREATE INDEX IF NOT EXISTS idx_frames_motion_recv ON frames(motion, recv_ts);
            CREATE TABLE IF NOT EXISTS analysis (
              frame_id INTEGER NOT NULL,
              analyzer TEXT    NOT NULL,
              verdict  INTEGER NOT NULL,
              score    REAL,
              detail   TEXT,
              ran_at   INTEGER NOT NULL,
              PRIMARY KEY (frame_id, analyzer)
            );
            CREATE INDEX IF NOT EXISTS idx_analysis_analyzer_verdict ON analysis(analyzer, verdict);
            CREATE TABLE IF NOT EXISTS groups (
              id         INTEGER PRIMARY KEY,
              name       TEXT    NOT NULL,
              start_id   INTEGER NOT NULL,   -- frames.id lower bound (inclusive)
              end_id     INTEGER NOT NULL,   -- frames.id upper bound (inclusive)
              start_ts   INTEGER NOT NULL,   -- recv_ts of the start frame, captured at create
              end_ts     INTEGER NOT NULL,   -- recv_ts of the end frame, captured at create
              created_ts INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS settings (
              key   TEXT PRIMARY KEY,
              value TEXT
            );
            CREATE TABLE IF NOT EXISTS mode_changes (
              at_id       INTEGER NOT NULL,   -- frames.id at the flip (latest id at the time)
              at_ts       INTEGER NOT NULL,   -- recv_ts at the flip
              motion_only INTEGER NOT NULL    -- 1 = motion-only capture on, 0 = full capture
            );
            CREATE INDEX IF NOT EXISTS idx_frames_recv_ts ON frames(recv_ts);
            CREATE TABLE IF NOT EXISTS cats (
              id          INTEGER PRIMARY KEY,
              name        TEXT    NOT NULL UNIQUE,
              is_resident INTEGER NOT NULL DEFAULT 0,   -- 1 = our cat, 0 = named foreign/neighbour
              active      INTEGER NOT NULL DEFAULT 1,   -- retire without deleting labels
              notes       TEXT,
              created_ts  INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS dataset_items (
              id           INTEGER PRIMARY KEY,
              cat_id       INTEGER,                     -- set iff label_kind = 'identified'
              label_kind   TEXT    NOT NULL,            -- 'identified' | 'unknown_cat' | 'not_cat' | 'ignored'
              quality      TEXT,                        -- 'gallery' | 'ok' | 'poor' (NULL for not_cat/ignored)
              bbox         TEXT,                        -- "x1,y1,x2,y2" px in the source frame (NULL for not_cat/ignored)
              crop_path    TEXT,                        -- dataset-media-relative jpg (NULL for not_cat/ignored)
              src_frame_id INTEGER NOT NULL,            -- frames.id at label time (linkage only)
              src_recv_ts  INTEGER NOT NULL,            -- frames.recv_ts, the clear()-safe dedup guard
              source       TEXT    NOT NULL DEFAULT 'detector',
              labeled_ts   INTEGER NOT NULL,
              geometry     TEXT                         -- crop convention; NULL = legacy squash, margin 0
            );
            CREATE UNIQUE INDEX IF NOT EXISTS idx_dataset_src ON dataset_items(src_frame_id, src_recv_ts);
            CREATE INDEX IF NOT EXISTS idx_dataset_cat ON dataset_items(cat_id);
            CREATE TABLE IF NOT EXISTS feasibility_runs (
              id           INTEGER PRIMARY KEY AUTOINCREMENT,
              ts           INTEGER NOT NULL,          -- ms epoch at the run's completion
              quality      TEXT    NOT NULL,          -- slug: 'all' | 'gallery' | 'gallery+ok' | ...
              n_crops      INTEGER NOT NULL,
              n_cats       INTEGER NOT NULL,
              knn_accuracy REAL,
              auc          REAL,
              threshold    REAL,
              report_dir   TEXT    NOT NULL,          -- training_root-relative basename of the report dir
              notes        TEXT
            );
            CREATE TABLE IF NOT EXISTS model_versions (
              id          INTEGER PRIMARY KEY AUTOINCREMENT,  -- IS the version number ("v3"); never reused (precious)
              status      TEXT    NOT NULL,        -- 'draft' | 'active' | 'retired'
              kind        TEXT    NOT NULL,        -- 'gallery' (only kind for now)
              backbone    TEXT    NOT NULL,        -- resolved embedder backbone, e.g. 'dinov2_vits14'
              imgsz       INTEGER NOT NULL,        -- resolved embedder input side
              n_cats      INTEGER NOT NULL,
              n_vectors   INTEGER NOT NULL,
              threshold   REAL,                    -- suggested same/different cutoff; NULL when uncomputable
              quality     TEXT    NOT NULL,        -- slug: 'all' | 'gallery' | 'gallery+ok' | ...
              metrics     TEXT,                    -- JSON: per-cat counts + build separability
              gallery_dir TEXT    NOT NULL,        -- models_root-relative basename holding gallery.npz
              created_ts  INTEGER NOT NULL,
              notes       TEXT
            );
            CREATE TABLE IF NOT EXISTS identifications (
              frame_id         INTEGER NOT NULL,   -- frames.id (the identified frame)
              model_version_id INTEGER NOT NULL,   -- which gallery produced this
              cat_id           INTEGER,            -- NEAREST gallery cat (match); NULL = "processed, un-embeddable" marker
              distance         REAL,               -- cosine distance to that nearest vector; NULL for a marker row
              bbox             TEXT,               -- "x1,y1,x2,y2" the crop was cut from (audit)
              ran_at           INTEGER NOT NULL,
              PRIMARY KEY (frame_id, model_version_id)
            );
            -- `purge_spans` marks id windows the cleanup non-motion purge stripped of
            -- their non-motion frames (admin-next P7). Once a window's motion=0 frames
            -- are gone, a gate MISS there (a cat present while the flag was 0) can no
            -- longer be observed, so recall over it must read "unmeasurable" — exactly
            -- like a motion-only capture span (changelog 32). `motion_only_spans` folds
            -- these in so every existing scorecard/coverage consumer warns for free,
            -- with NO change to those endpoints. Keyed to frame ids like `mode_changes`/
            -- `groups`, so a full `clear` (which reuses rowids from 1) drops it too.
            CREATE TABLE IF NOT EXISTS purge_spans (
              start_id INTEGER NOT NULL,   -- inclusive lower id of the purged window
              end_id   INTEGER NOT NULL,   -- inclusive upper id actually purged
              at_ts    INTEGER NOT NULL    -- ms epoch the purge recorded this span
            );
            -- `label_flags` is the household user's "mark this for labelling" gesture
            -- from the user dashboard (see the user-flag-for-labelling spec): one row
            -- per flagged ACTIVITY EVENT, keyed by that event's frame span rather than
            -- per frame or per crop. Span-keyed is what makes a `motion_only` /
            -- `unrecognized` event flaggable at all — it has no YOLO box, so it cannot
            -- appear in the annotation queue, yet it is exactly what a user flags.
            -- A flag is a WORK ITEM, not precious output: resolving one deletes its row
            -- (no `resolved_ts` history), and being frame-id keyed it is dropped by
            -- `clear` for the same rowid-reuse reason as `groups`/`mode_changes`/
            -- `purge_spans`. NOT cascaded by eviction — a flag whose frames aged out
            -- reads as `gone` and waits to be dismissed, because a mark that silently
            -- disappears hides that the work was lost to retention.
            --   The index is deliberately NOT unique: flag identity is span OVERLAP
            -- (an event's cluster grows as later motion lands within _VISIT_GAP_MS),
            -- which no column constraint expresses — `add_label_flag` probes for it.
            CREATE TABLE IF NOT EXISTS label_flags (
              id         INTEGER PRIMARY KEY,
              start_id   INTEGER NOT NULL,   -- frames.id lower bound (inclusive) of the flagged event
              end_id     INTEGER NOT NULL,   -- frames.id upper bound (inclusive)
              start_ts   INTEGER NOT NULL,   -- recv_ts of the span's first live frame, at flag time
              created_ts INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_label_flags_span ON label_flags(start_id, end_id);
            -- `calendar_days` memoizes ONE row of the Motion-tuning calendar (see
            -- `tuning_calendar`). It is a pure CACHE: every row is derivable from
            -- `frames` + `analysis`, so dropping the table costs one slow recompute and
            -- never loses information. It exists because that recompute is O(window):
            -- counting a 4-week window's frames and verdicts exactly means walking every
            -- one of their index entries, measured at 11 s on a 6M-frame / 16M-verdict
            -- replica and growing with the store.
            --   Keyed by (tz_offset_ms, day) because the day BOUNDARIES are the browser's,
            -- not UTC's — a row computed under one offset says nothing about another.
            -- `version` lets a change to how a column is COMPUTED retire every stale row
            -- at once (bump `_CAL_CACHE_VERSION`); `analyzed` is JSON {analyzer: count},
            -- read only when it covers every analyzer the caller asked for, so adding one
            -- to `_CALENDAR_ANALYZERS` self-heals rather than reporting it as zero.
            --   `pending` + `token` are the write protocol, not data: a row is inserted
            -- pending BEFORE the slow passes run and filled in after, so an invalidation
            -- landing mid-compute deletes the placeholder and the fill-in `UPDATE` then
            -- matches nothing. That is what keeps a stale count from being cached; a
            -- pending row is never read as a result.
            CREATE TABLE IF NOT EXISTS calendar_days (
              tz_offset_ms INTEGER NOT NULL,   -- the browser offset the day boundaries came from
              day          INTEGER NOT NULL,   -- (recv_ts + tz_offset_ms) / 86400000
              day_ms       INTEGER NOT NULL,   -- that local midnight as an epoch-ms instant
              since_id     INTEGER NOT NULL,   -- frames.id span of the day, inclusive; also
              until_id     INTEGER NOT NULL,   --   what an invalidation intersects against
              frames       INTEGER NOT NULL,
              events       INTEGER NOT NULL,
              analyzed     TEXT    NOT NULL,   -- JSON {analyzer: frames carrying a verdict}
              version      INTEGER NOT NULL,
              pending      INTEGER NOT NULL,   -- 1 = placeholder, not yet a result
              token        TEXT,               -- identifies the compute allowed to fill it in
              PRIMARY KEY (tz_offset_ms, day)
            );
            -- `actions` is ARCHITECTURE's *Action* entity made real: one row per thing the
            -- system DID with an actuator — today one foreign-cat alarm episode (mode 'on')
            -- or one deliberate test play (mode 'test'). See the foreign-cat-alarm spec.
            -- An AUDIT LOG, so unlike `label_flags` (a work list) it survives `clear()` and
            -- eviction, as the labels do: the question it answers is "did it ever sound at
            -- one of our cats", which must outlive the frames. AUTOINCREMENT so an id is
            -- never reused. The deciding frame is held as the (`frame_id`, `frame_recv_ts`)
            -- PAIR, never the id alone: `frames.id` has no AUTOINCREMENT, and a Clear or the
            -- non-motion purge can hand that id to a different frame, so a reader resolves
            -- the pair and reads "gone" where the id now names someone else (entries 490/504).
            -- `end_ts` NULL = still sounding; a row left open by a restart is completed as
            -- `interrupted` at the next launch.
            CREATE TABLE IF NOT EXISTS actions (
              id               INTEGER PRIMARY KEY AUTOINCREMENT,
              kind             TEXT    NOT NULL,   -- the actuator: 'sound' (the only one so far)
              mode             TEXT    NOT NULL,   -- 'on' (an alarm episode) | 'test' (a test play)
              start_ts         INTEGER NOT NULL,   -- ms epoch, compute clock (recv_ts axis)
              end_ts           INTEGER,            -- NULL while the episode is still sounding
              verdict          TEXT    NOT NULL,   -- 'neighbour' | 'unknown' | 'test'
              cat_id           INTEGER,            -- the named neighbour (verdict 'neighbour')
              n_counted        INTEGER,            -- counted frames in the start window
              n_votes          INTEGER,            -- the winner's below-threshold votes
              distance         REAL,               -- the winner's (or nearest) distance
              model_version_id INTEGER,            -- the gallery the verdict came from
              threshold        REAL,               -- its threshold at the time
              frame_id         INTEGER,            -- the deciding frame: id ...
              frame_recv_ts    INTEGER,            --   ... AND recv_ts, resolved as a pair
              visit_start_ts   INTEGER,            -- recv_ts of the open visit's first frame at start
              sound            TEXT,               -- 'test' rows: the clip asked for
              clips_played     INTEGER NOT NULL DEFAULT 0,
              clips_failed     INTEGER NOT NULL DEFAULT 0,   -- a 409 (Pi busy) is not a failure
              ended            TEXT,               -- gone | switched_off | uncalibrated | error | interrupted
              pi_disabled      INTEGER NOT NULL DEFAULT 0,   -- the Pi refused a play with 423
              last_error       TEXT,
              trigger          TEXT                -- the start path: 'presence' | 'takeover'; NULL before it existed
            );
            -- `direction_labels` is what a person saw one visit do at the flap, given on the
            -- admin Direction page and scored by `compute.tools.direction_replay`. Hand-made
            -- output like `dataset_items`, so it survives `clear()` and eviction. Keyed by
            -- TIME, never frame ids: a Clear restarts ids at 1. At most one row overlaps any
            -- instant — `set_direction_label` replaces what it overlaps.
            CREATE TABLE IF NOT EXISTS direction_labels (
              id         INTEGER PRIMARY KEY AUTOINCREMENT,
              start_ts   INTEGER NOT NULL,   -- the visit's first / last recv_ts when labelled
              end_ts     INTEGER NOT NULL,
              label      TEXT    NOT NULL,   -- entered | left | none | cant_tell
              note       TEXT,
              created_ts INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_direction_labels_start ON direction_labels(start_ts);
            -- `home_corrections`: a person saying a cat is home or out, counted as a crossing
            -- at `ts` (see `home_status`). Hand-made and keyed by time, so kept like the above.
            CREATE TABLE IF NOT EXISTS home_corrections (
              id     INTEGER PRIMARY KEY AUTOINCREMENT,
              cat_id INTEGER NOT NULL,
              ts     INTEGER NOT NULL,   -- ms epoch, compute clock (recv_ts axis)
              state  TEXT    NOT NULL    -- home | out
            );
            CREATE INDEX IF NOT EXISTS idx_home_corrections_cat ON home_corrections(cat_id, ts);
            """
        )
        self._conn.commit()
        self._migrate_schema()

    def _migrate_schema(self) -> None:
        """Additive column migrations for tables that already exist in a live store.

        Everything above is ``CREATE TABLE IF NOT EXISTS``, which does NOT add a column
        to a table that predates it — so a column added to an existing table needs an
        explicit ``ALTER TABLE``. Each entry is idempotent (probed via ``PRAGMA
        table_info``) and purely ADDITIVE: ``ADD COLUMN`` does not rewrite the table, and
        older rows read NULL, which every consumer must present as "not measured" rather
        than as a zero. Rolling the code back simply leaves an unread column behind.
        """
        wanted = {
            # `feasibility_runs.metrics` carries the visit-held-out block (JSON, mirroring
            # `model_versions.metrics`) so the runs list can rank runs by the honest
            # number instead of only the crop-level one. Rows written before it read NULL.
            "feasibility_runs": [("metrics", "TEXT")],
            # `dataset_items.geometry` records HOW a crop was cut — the preprocessing
            # convention its pixels follow. NULL = legacy (squash resize, no context
            # margin), which is every row written before this column. Without it, the
            # second geometry change after any frame eviction would leave old- and
            # new-geometry crops side by side with no record of which is which, and a
            # later `build_gallery` would blend feature conventions silently.
            "dataset_items": [("geometry", "TEXT")],
            # `actions.trigger` says which start path fired an alarm — the presence vote or
            # the takeover net (docs/specs/2026-11-05-alarm-presence-vote.md). The net has no
            # labelled data behind it, so how often it fires, and on what, is how its numbers
            # get checked. Rows written before it (and test plays) read NULL.
            "actions": [("trigger", "TEXT")],
        }
        with self._lock:
            for table, columns in wanted.items():
                have = {
                    r[1] for r in self._conn.execute(f"PRAGMA table_info({table})").fetchall()
                }
                if not have:
                    continue  # table absent entirely — CREATE above owns it
                for name, decl in columns:
                    if name not in have:
                        try:
                            self._conn.execute(
                                f"ALTER TABLE {table} ADD COLUMN {name} {decl}"
                            )
                        except sqlite3.OperationalError as exc:
                            # The probe above and this write are not atomic ACROSS PROCESSES
                            # — `self._lock` is per-instance, and busy_timeout only bounds
                            # waiting for the write lock, it does not serialize check-then-act.
                            # Several processes legitimately open the same index.db (the API
                            # plus the CLI tools), so on the first post-upgrade launch two can
                            # both see the column missing and both ALTER; the loser would
                            # otherwise die inside Store.__init__ with what reads like schema
                            # corruption. Losing that race is a no-op — the column now exists.
                            # Narrow on purpose: "database is locked" and disk-full must stay
                            # loud, which a blanket except would swallow.
                            if "duplicate column" not in str(exc).lower():
                                raise
            self._conn.commit()

    def add(self, frame, recv_ts_ms: int) -> int:
        """Persist one stream frame and return its new row id.

        Writes ``frame.jpeg`` verbatim (the edge already encoded q90 — never
        decode/re-encode here), inserts the row, adds its size to the running
        total, then evicts oldest rows+files while the total exceeds the cap.
        The ENTIRE operation — file write included — runs under the lock so it is
        atomic against a concurrent ``clear`` (which walks live rows): the row
        and its file always appear and disappear together.
        """
        meta = frame.meta
        jpeg = frame.jpeg
        # Per-hour buckets keep any one dir near ~36k files at 10 fps. recv_ts is
        # the compute receive clock (the reliable axis; the Pi has no RTC).
        dt = datetime.fromtimestamp(recv_ts_ms / 1000.0)
        rel_dir = os.path.join(dt.strftime("%Y-%m-%d"), dt.strftime("%H"))
        rel_path = os.path.join(rel_dir, f"{recv_ts_ms}_f{meta.frame_id}.jpg")
        abs_path = os.path.join(self._media_root, rel_path)
        # bbox is None when motion is inactive (no blob → no box); store the
        # normalized 4-tuple as "x,y,w,h" text, NULL otherwise.
        bbox_text = ",".join(str(v) for v in meta.bbox) if meta.bbox is not None else None

        with self._lock:
            try:
                os.makedirs(os.path.join(self._media_root, rel_dir), exist_ok=True)
                with open(abs_path, "wb") as fh:
                    fh.write(jpeg)
                n_bytes = len(jpeg)
                cur = self._conn.execute(
                    "INSERT INTO frames (recv_ts, edge_ts, frame_id, motion, area, bbox, path, bytes)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        int(recv_ts_ms),
                        int(meta.ts),
                        int(meta.frame_id),
                        1 if meta.motion else 0,
                        float(meta.area),
                        bbox_text,
                        rel_path,
                        n_bytes,
                    ),
                )
                new_id = cur.lastrowid
                self._total_bytes += n_bytes
                self._count += 1
                if meta.motion:
                    self._motion_count += 1
                # This frame lengthens its local day, so the calendar's memo of that day
                # is now short by one. Matched by timestamp, not id — see the helper.
                self._calendar_invalidate_day_locked(recv_ts_ms)
                self._evict_locked()
                self._conn.commit()
                return int(new_id)
            except Exception:
                # A failure ANYWHERE in the write→insert→evict sequence (a
                # disk-full write, a DB error, an eviction error) must leave the
                # store consistent: don't leave a half-done transaction on this
                # shared connection — the NEXT add's commit would flush it — an
                # uncounted orphan file on disk, or the in-memory total diverged
                # from the DB. Roll the DB back, drop this frame's just-written
                # file if it reached disk (its row no longer exists), and resync
                # the total from the committed rows. Then re-raise for the caller.
                self._conn.rollback()
                self._unlink(rel_path)
                row = self._conn.execute(
                    "SELECT COALESCE(SUM(bytes), 0), COUNT(*), COALESCE(SUM(motion), 0) FROM frames"
                ).fetchone()
                self._total_bytes = int(row[0])
                self._count = int(row[1])
                self._motion_count = int(row[2])
                # Resync the preferential-eviction frontier for the SAME reason as the
                # counters: `_evict_locked` may have advanced it in memory before the
                # failure, and the rollback just discarded the matching KV write. Left
                # advanced it would sit ahead of the persisted value, and the `>` guard
                # would then never re-persist it — so a restart would silently REGRESS
                # the marker to the older DB value and stop warning over a window whose
                # non-motion frames really are gone.
                self._nonmotion_evicted_through = self._load_nonmotion_evicted()
                raise

    def _evict_locked(self) -> None:
        """Delete rows+files while the running total exceeds the cap.

        Caller holds the lock. Keeps ``_total_bytes`` / ``_count`` /
        ``_motion_count`` in lockstep as each file is removed (all via
        ``_delete_frame_locked``, the single accounting path). A missing file
        (already gone) is ignored — the row is still dropped and its recorded size
        still subtracted, so the total can't drift.

        **Victim order depends on the stage.** In ``tuning`` this is byte-for-byte
        the historical behaviour: plain ascending ``id``, motion and non-motion
        alike. Note what that does NOT mean — non-motion frames are not spared
        there, they age out at the same rate as everything else; they are merely
        never *preferentially* targeted, because in that stage they are the data the
        stage exists to collect (a gate miss lives in one).

        Outside ``tuning`` the gate is trusted and non-motion frames earn nothing,
        so they are reclaimed FIRST (oldest of those first), falling back to plain
        oldest-first once none are left. The effect is that the store keeps motion
        history — the annotatable part — much further back for the same disk, and a
        leftover keep-all window from a previous tuning stint is shed gradually
        under real disk pressure rather than wiped on a mode toggle.

        That preference is what makes the frontier marker necessary: it strips
        windows PARTIALLY (motion frames present, non-motion gone), where plain
        oldest-first removes whole windows and so leaves nothing to misread. An
        unmarked partially-stripped window would report near-perfect gate recall
        over frames that were deleted, so every preferential delete advances
        ``_nonmotion_evicted_through`` and ``motion_only_spans`` folds it in.
        """
        prefer_nonmotion = not stage_keeps_all_frames(self._stage)
        # Highest non-motion id dropped by the PREFERENTIAL path this call. Only that
        # path advances the frontier: under plain oldest-first the whole window goes,
        # so there is nothing left to misread, and keeping the marker untouched is
        # what makes `tuning` byte-for-byte identical to before.
        stripped_through = 0
        while self._total_bytes > self._max_bytes:
            rows = []
            preferential = False
            if prefer_nonmotion:
                # ORDER BY recv_ts, NOT id — `idx_frames_motion_recv (motion, recv_ts)`
                # serves this in index order with no sort, whereas `ORDER BY id` under
                # `WHERE motion = 0` has no index to satisfy it and makes SQLite
                # temp-b-tree-sort the ENTIRE remaining non-motion partition to return
                # 64 rows. That ran once per `add` (~10/s) inside the write lock, for
                # the whole multi-day shedding this feature exists to do: measured
                # 66 ms at 1.9M non-motion rows and linear in them, i.e. 0.8-2.6 s of
                # lock hold per second of capture — the entries 102-105 starvation, and
                # the same plan-not-correctness trap as the orphan sweep above.
                # Equivalent victims: recv_ts is non-decreasing with id (the invariant
                # entries 103/276/278 already lean on) and the index's implicit rowid
                # tiebreak resolves a shared millisecond into id order.
                # Chose this over adding `(motion, id)` — also measured fast — because
                # an index costs write time on every insert forever to speed a
                # maintenance path, and this one already exists. The trade: if recv_ts
                # ever DID step backwards, victims stop being an exact id-prefix, so
                # the `max()`-tracked marker below over-claims unmeasurability rather
                # than under-claiming it. That is the fail-safe direction (entries
                # 97/126/167) and the same tolerance entry 278 already accepts.
                rows = self._conn.execute(
                    "SELECT id, path, bytes, motion FROM frames WHERE motion = 0"
                    " ORDER BY recv_ts ASC LIMIT ?",
                    (_EVICT_BATCH,),
                ).fetchall()
                preferential = bool(rows)
            if not rows:
                rows = self._conn.execute(
                    "SELECT id, path, bytes, motion FROM frames ORDER BY id ASC LIMIT ?",
                    (_EVICT_BATCH,),
                ).fetchall()
            if not rows:
                # Total says we're over cap but there are no rows to drop — the
                # total is authoritative-from-DB, so this can't happen; guard
                # anyway so a bad cap (< one frame) can't spin forever.
                self._total_bytes = 0
                self._count = 0
                self._motion_count = 0
                break
            for row_id, rel_path, n_bytes, motion in rows:
                self._delete_frame_locked(row_id, rel_path, n_bytes, bool(motion))
                if preferential:
                    stripped_through = max(stripped_through, int(row_id))
                if self._total_bytes <= self._max_bytes:
                    break
        if stripped_through > self._nonmotion_evicted_through:
            # Persist through the caller's connection, NOT `set_setting` — that
            # acquires `self._lock`, which this call already holds, and the lock is
            # not reentrant. No commit here either: the caller commits (see `add`),
            # so the marker lands in the SAME transaction as the row deletes it
            # describes and the two can never diverge on disk. The caller's rollback
            # path re-reads it for the same reason.
            self._nonmotion_evicted_through = stripped_through
            self._conn.execute(
                "INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)",
                (_NONMOTION_EVICTED_KEY, str(stripped_through)),
            )

    def _delete_frame_locked(self, row_id: int, rel_path: str, n_bytes: int, motion: bool) -> None:
        """Delete one frame's file + row + cascaded rows; decrement counters in lockstep.

        The SINGLE accounting path shared by size-based eviction (``_evict_locked``)
        and the cleanup purges (see the CleanupManager). Caller holds the lock and
        commits. It removes the JPEG, the ``frames`` row, and the two frame-keyed
        cascade tables (``analysis`` + ``identifications`` — an oracle verdict or an
        identification about a gone frame is meaningless and cheaply recomputed),
        then subtracts the frame's recorded size from ``_total_bytes`` and drops
        ``_count`` (and ``_motion_count`` for a motion frame). Routing every frame
        delete through here is what keeps a purge from ever doing a raw ``DELETE``
        that would leave the in-memory bookkeeping — and thus the retention cap
        (changelog 104) — drifted from the DB. It NEVER touches ``dataset_items``,
        durable crops, or ``model_versions``: those carry no FK to ``frames`` and are
        the precious hand-made output, untouched by eviction or purge alike.
        """
        self._unlink(rel_path)
        self._conn.execute("DELETE FROM frames WHERE id = ?", (row_id,))
        # Cascade: drop any oracle verdicts about this frame in the same locked
        # section, so retention can never leave an analysis row pointing at a frame
        # (and its file) that no longer exists.
        self._conn.execute("DELETE FROM analysis WHERE frame_id = ?", (row_id,))
        # Same frame-keyed cascade for identifications (identification-gallery spec):
        # an identification describes a frame, so it goes with it — cheap to recompute
        # from the durable gallery, so never precious.
        self._conn.execute("DELETE FROM identifications WHERE frame_id = ?", (row_id,))
        # This frame's disappearance changes its day's frame count AND (via the analysis
        # cascade above) its coverage, so the calendar's memo of that day is now wrong.
        # Hooked HERE rather than in the two callers for the reason the docstring gives
        # for everything else in this method: it is the single accounting path, so a
        # future third caller cannot forget it. It scans the memo table, which is why
        # that table is pruned to a few dozen rows — at that size both this and `add`'s
        # day-shaped sibling measure single-digit microseconds against a ~300 us `add`,
        # so this is not the entry-309 class it superficially resembles.
        self._calendar_invalidate_locked(row_id, row_id)
        self._total_bytes -= int(n_bytes)
        # Keep the in-memory counts in lockstep with the byte total (stats() reads
        # them instead of re-scanning): every deleted frame drops the frame count,
        # and a motion frame also drops the motion count.
        self._count -= 1
        if motion:
            self._motion_count -= 1

    def _unlink(self, rel_path: str) -> None:
        """Remove one media file by its DB-relative path; best-effort.

        Swallows FileNotFoundError (already gone) AND any other OSError. Letting a
        stray delete error escape eviction would propagate into ``add``'s rollback
        and RESURRECT rows whose files were already deleted earlier in the same
        batch — a worse, inconsistent state (rows pointing at missing files, an
        inflated total). A file we genuinely can't delete is a rare, pathological
        leak; keeping the DB and byte total consistent matters more.
        """
        try:
            os.remove(os.path.join(self._media_root, native_relpath(rel_path)))
        except OSError:
            pass

    def query(
        self,
        cursor: "str | None",
        limit: int,
        motion: str,
        order: str,
        since_id: "int | None" = None,
        until_id: "int | None" = None,
    ):
        """Return ``(rows, next_cursor)`` for one page of the browse feed.

        ``motion`` ∈ {all, motion, still}; ``order`` ∈ {time, area_desc, area_asc}.
        Every order is keyset-paginated (no OFFSET), so paging stays stable and
        deep even while the collector keeps inserting newer frames. ``cursor`` is
        an OPAQUE token — the caller passes back whatever the prior page returned
        as ``next_cursor`` (``None`` for the first page); ``next_cursor`` is
        ``None`` once a page is short (fewer than ``limit`` → no more rows).

        - ``time``: newest-first (``id DESC``); the window advances with
          ``id < cursor``. Token is the last id.
        - ``area_desc`` / ``area_asc``: ordered by ``area`` then ``id DESC``; the
          window advances over the compound ``(area, id)`` key. Token is
          ``"<area>:<id>"``.

        ``since_id`` / ``until_id`` are an optional inclusive id-range scope
        (``None`` = unbounded on that side), so a group can scope the feed to its
        window (see the frame-range-groups spec). They AND with the keyset cursor
        predicate, so paging is unaffected; absent, the feed is the whole store
        exactly as before.
        """
        if motion not in _ALLOWED_MOTION:
            raise ValueError(f"motion must be one of {_ALLOWED_MOTION}, got {motion!r}")
        if order not in _ALLOWED_ORDER:
            raise ValueError(f"order must be one of {_ALLOWED_ORDER}, got {order!r}")

        where = []
        params: list = []
        if motion == "motion":
            where.append("motion = 1")
        elif motion == "still":
            where.append("motion = 0")

        if order == "time":
            order_by = "id DESC"
            if cursor is not None:
                where.append("id < ?")
                params.append(_parse_id_cursor(cursor))
        else:
            # Compound (area, id) keyset. id DESC breaks ties within an equal
            # area; the seek predicate is the standard row-value comparison
            # unrolled into an OR so SQLite can use the (motion, area) index.
            area_dir = "DESC" if order == "area_desc" else "ASC"
            order_by = f"area {area_dir}, id DESC"
            if cursor is not None:
                c_area, c_id = _parse_area_cursor(cursor)
                cmp = "<" if order == "area_desc" else ">"
                where.append(f"(area {cmp} ? OR (area = ? AND id < ?))")
                params.extend([c_area, c_area, c_id])

        # Optional id-range scope; ANDs with the motion filter and keyset cursor.
        range_frags, range_params = _range_bounds("id", since_id, until_id)
        where.extend(range_frags)
        params.extend(range_params)

        clause = (" WHERE " + " AND ".join(where)) if where else ""
        params.append(int(limit))
        with self._lock:
            fetched = self._conn.execute(
                f"SELECT {_ROW_COLUMNS} FROM frames{clause} ORDER BY {order_by} LIMIT ?",
                params,
            ).fetchall()

        rows = [self._row_to_dict(r) for r in fetched]
        # A full page implies there may be more → hand back an opaque token the
        # caller passes straight back. str(float) round-trips exactly through
        # float(), so the area token seeks to precisely this row's key.
        next_cursor = None
        if len(rows) == limit:
            last = rows[-1]
            next_cursor = str(last["id"]) if order == "time" else f"{last['area']}:{last['id']}"
        return rows, next_cursor

    @staticmethod
    def _row_to_dict(row, score=_NO_SCORE) -> dict:
        row_id, recv_ts, edge_ts, frame_id, motion, area, bbox = row
        result = {
            "id": row_id,
            "recv_ts": recv_ts,
            "edge_ts": edge_ts,
            "frame_id": frame_id,
            "motion": bool(motion),
            "area": area,
            "bbox": [float(v) for v in bbox.split(",")] if bbox else None,
            "url": f"/media/{row_id}",
        }
        # Disagreement rows carry the oracle's score alongside the frame fields;
        # the plain browse feed omits it. The sentinel default keeps query()'s row
        # shape byte-for-byte unchanged while query_disagreements() adds "score"
        # (which may itself be None — a verdict with no numeric score).
        if score is not _NO_SCORE:
            result["score"] = score
        return result

    def path_for(self, frame_row_id: int) -> "str | None":
        """Absolute path to a row's JPEG, or ``None`` if the row is unknown.

        Returns the path even if the file is missing on disk — existence is the
        caller's (the media route's) check — so a stale row still resolves to
        where its file *would* be.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT path FROM frames WHERE id = ?", (int(frame_row_id),)
            ).fetchone()
        if row is None:
            return None
        return os.path.join(self._media_root, native_relpath(row[0]))

    def span_frame_paths(self, start_id: int, end_id: int) -> "list[tuple[int, int, str]]":
        """``(id, recv_ts, absolute_jpeg_path)`` for every frame row in ``[start_id, end_id]``,
        id ASC — the visit-clip download's read (see
        docs/specs/2026-11-02-user-visit-clip-download.md).

        ``path_for`` for a whole span: one rowid range read under one lock hold, where a
        per-id loop would queue behind the collector's inserts once per frame, up to the
        10 000-id per-visit cap. Like ``path_for`` it leaves file existence to the caller,
        and the caller stats only AFTER this returns: thousands of stats under the store
        lock would stall the collector.

        Paths are ABSOLUTE, unlike ``path_for``'s: ffmpeg's concat demuxer resolves a
        relative entry against the LIST file's directory, not the process's working
        directory, and the default media root (``./data/collection``) is relative.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, recv_ts, path FROM frames WHERE id >= ? AND id <= ? ORDER BY id",
                (int(start_id), int(end_id)),
            ).fetchall()
        root = os.path.abspath(self._media_root)
        return [(int(fid), int(ts), os.path.join(root, native_relpath(path))) for fid, ts, path in rows]

    def frame_sources(self, frame_ids: "list[int]") -> "dict[int, tuple[int, str]]":
        """``{frame_id: (recv_ts, absolute_jpeg_path)}`` for the ids that are LIVE rows.

        The batched form of ``frame_recv_ts`` + ``path_for``, which the label commit
        needs for EVERY frame of a visit — tens of frames, so the per-frame pair of
        calls took the shared write lock 2N times, each acquisition queueing behind
        the collector's continuous inserts (the contention class entries 102–105
        removed). One lock hold, one indexed read.

        An id with no row is simply ABSENT from the map, which the caller skips exactly
        as it skipped a ``None`` from the two single-id reads; whether the file is still
        on disk stays the caller's check, as with ``path_for``.
        """
        ids = [int(f) for f in frame_ids]
        out: "dict[int, tuple[int, str]]" = {}
        if not ids:
            return out
        with self._lock:
            # Chunked: a long visit can carry more ids than SQLite's host-parameter limit.
            for start in range(0, len(ids), _ID_PARAM_CHUNK):
                chunk = ids[start:start + _ID_PARAM_CHUNK]
                placeholders = ",".join("?" for _ in chunk)
                for fid, recv_ts, path in self._conn.execute(
                    "SELECT id, recv_ts, path FROM frames WHERE id IN (" + placeholders + ")",
                    chunk,
                ).fetchall():
                    out[int(fid)] = (int(recv_ts), os.path.join(self._media_root, native_relpath(path)))
        return out

    @property
    def media_root(self) -> str:
        """Root dir of the rolling frame media (``<root>/media``). The door-mic's
        ``audio/`` dir is its sibling (``compute.collection.audio_files.audio_root``)."""
        return self._media_root

    @property
    def dataset_root(self) -> str:
        """Root dir for durable annotation crops (sibling of ``media/``).

        The dataset/crops module materialises labelled crops under here and stores
        their ``crop_path`` relative to it; the store only guarantees the dir
        exists (``__init__``) and never writes into it itself.
        """
        return self._dataset_root

    def stats(self) -> dict:
        """Store summary: counts, size vs cap, and the recv_ts time span.

        ``oldest_ts`` / ``newest_ts`` are ``recv_ts`` (the reliable compute axis)
        and are ``None`` when the store is empty.

        Frame/motion counts come from the in-memory ``_count`` / ``_motion_count``
        (maintained in lockstep by add/evict/clear), NOT a ``COUNT(*)/SUM(motion)``
        scan — this method is polled every few seconds by the dashboard, and a
        full-store scan each time held the shared lock and starved the collector and
        tuning sweeps. The time span is two O(1) index-endpoint seeks
        (``idx_frames_recv_ts``), so nothing here scans the table.
        """
        with self._lock:
            oldest_ts, newest_ts = self._conn.execute(
                "SELECT (SELECT MIN(recv_ts) FROM frames), (SELECT MAX(recv_ts) FROM frames)"
            ).fetchone()
            count = self._count
            motion_count = self._motion_count
            total_bytes = self._total_bytes
        return {
            "count": count,
            "bytes": total_bytes,
            "cap_bytes": self._max_bytes,
            "motion_count": motion_count,
            "oldest_ts": oldest_ts,
            "newest_ts": newest_ts,
        }

    def clear(self) -> int:
        """Delete all rows and their media files; reset the total. Returns count.

        Runs under the lock, so it is atomic against ``add`` (which also holds the
        lock for its whole write): ``clear`` only ever sees complete rows, and
        deletes each row's file by its recorded path before dropping the row.
        """
        with self._lock:
            rows = self._conn.execute("SELECT path FROM frames").fetchall()
            for (rel_path,) in rows:
                self._unlink(rel_path)
            self._conn.execute("DELETE FROM frames")
            # Cascade: wiping the frames wipes every oracle verdict too, so a
            # cleared store starts with no analysis rows dangling.
            self._conn.execute("DELETE FROM analysis")
            # Same frame-keyed cascade for identifications: they describe frames, so a
            # full wipe drops them alongside the analysis verdicts (identification-
            # gallery spec). `model_versions` is NOT dropped — see the note below.
            self._conn.execute("DELETE FROM identifications")
            # Also drop every saved group — unlike eviction, which leaves groups
            # alone. ``_evict_locked`` only removes the OLDEST rows while ids keep
            # advancing monotonically, so a surviving group's [start_id, end_id]
            # still bounds valid (if fewer) live frames. ``clear`` is a FULL wipe,
            # after which SQLite reuses rowids from 1 — a stale group's old id
            # range would then spuriously match brand-new, unrelated frames, so a
            # full clear must drop groups too.
            self._conn.execute("DELETE FROM groups")
            # Drop the motion-only change log for the SAME rowid-reuse reason as
            # groups: its `at_id` boundaries are frame ids, and a full clear resets
            # ids from 1, so stale spans would misalign against brand-new frames. A
            # clear during a live motion-only run leaves the mode active over an
            # EMPTY log, so re-seeding the current mode (latest id after the wipe)
            # is the caller's job (the /api/clear route) — NOT clear()'s, which
            # doesn't know whether collection is live. `settings` is deliberately
            # NOT dropped — it is config, so `motion_only` survives the wipe. For the
            # SAME reason, `cats`, `dataset_items`, `feasibility_runs`, and
            # `model_versions` are NOT dropped here (nor by `_evict_locked`): they are
            # precious hand-made output (the annotation tool's labels, the Training
            # page's validation history, and the built/promoted gallery versions),
            # self-contained (no FK to `frames`), and the annotation tables' queue-dedup
            # keys on (`src_frame_id`, `src_recv_ts`) so a post-clear rowid reuse can't
            # collide (recv_ts advances) — see the annotation-tool + training-page +
            # identification-gallery specs. `direction_labels` and `home_corrections` are kept for
            # the same reason (hand-made, keyed by recv_ts and not by frame id).
            self._conn.execute("DELETE FROM mode_changes")
            # Drop purge spans for the SAME rowid-reuse reason as mode_changes/groups:
            # their [start_id, end_id] are frame ids, and a full clear resets ids from
            # 1, so a stale purge span would spuriously flag brand-new frames as
            # "misses unmeasurable". A cleared store has no purged history.
            self._conn.execute("DELETE FROM purge_spans")
            # Drop the user's labelling flags for the SAME rowid-reuse reason: a flag is
            # a [start_id, end_id] frame span, and a full clear restarts ids at 1, so a
            # stale flag would point at brand-new unrelated frames. Unlike `cats` /
            # `dataset_items`, a flag is a work item, not output — nothing is lost that
            # a fresh look at the new frames can't re-flag.
            self._conn.execute("DELETE FROM label_flags")
            # Reset the preferential-eviction frontier for the SAME rowid-reuse reason
            # as mode_changes / purge_spans / label_flags above: it is a frame id, and a
            # full clear restarts ids at 1, so a stale value would mark every brand-new
            # frame as non-motion-stripped and banner a fresh store as "misses
            # unmeasurable". `settings` as a whole is deliberately KEPT (it is config,
            # so `stage` and `motion_only` survive the wipe) — this ONE key is frame-id
            # state living in that table, so it is reset explicitly here rather than
            # riding along with the config. Entries 141/143/144 each hit this hazard
            # from a different direction.
            self._conn.execute(
                "INSERT OR REPLACE INTO settings (key, value) VALUES (?, '0')",
                (_NONMOTION_EVICTED_KEY,),
            )
            # Drop the calendar memo for the SAME rowid-reuse reason: its rows are keyed
            # by a [since_id, until_id] frame span, and a full clear restarts ids at 1,
            # so a surviving row would both describe frames that are gone AND intersect
            # brand-new unrelated ones — which is worse than being merely stale, since
            # the invalidation hooks match on exactly that span.
            self._conn.execute("DELETE FROM calendar_days")
            self._conn.commit()
            self._total_bytes = 0
            self._count = 0
            self._motion_count = 0
            self._nonmotion_evicted_through = 0
            return len(rows)

    # --- Settings + collector-mode persistence ------------------------------
    #
    # A tiny KV (`settings`) plus the motion-only change log (`mode_changes`),
    # both on the store's single connection + lock. The store stays policy-free:
    # it records what it is told and reconstructs spans, but the WHEN of writing
    # intent (only on operator start/stop, never on the process-exit hook) is the
    # API route's decision, not the store's.

    def get_setting(self, key: str) -> "str | None":
        """Value stored under ``key`` in the settings KV, or ``None`` if unset."""
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM settings WHERE key = ?", (key,)
            ).fetchone()
        return row[0] if row is not None else None

    def set_setting(self, key: str, value: str) -> None:
        """Upsert ``key`` → ``value`` in the settings KV (INSERT OR REPLACE)."""
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (key, value)
            )
            self._conn.commit()

    def visit_bridge_since(self) -> "int | None":
        """The bridge start date (ms epoch), or ``None`` — bridge nothing — when unset or
        unreadable. See ``_BRIDGE_MIN_IOU`` for the rule it gates."""
        raw = self.get_setting(VISIT_BRIDGE_SINCE_KEY)
        try:
            return None if raw is None else int(raw)
        except ValueError:
            return None

    def ensure_visit_bridge_since(self, now_ms: int) -> "int | None":
        """Save ``now_ms`` as the bridge start date if none is saved yet; return the saved one.

        Called once at launch by the API app (a live app only), so the first run of this
        build fixes the date and every later launch keeps it: no visit, count, label or flag
        from before it is regrouped. ``INSERT OR IGNORE`` makes it a no-op when present.
        """
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)",
                (VISIT_BRIDGE_SINCE_KEY, str(int(now_ms))),
            )
            self._conn.commit()
        return self.visit_bridge_since()

    # --- The operating stage ------------------------------------------------
    #
    # See docs/specs/2026-08-02-operating-stages.md. The stage owns capture mode
    # and (via the API layer) which always-on workers run; it is read here from an
    # in-memory field because `_evict_locked` consults it under the store lock.

    def _load_stage(self) -> str:
        """Read the persisted stage at open, falling back to ``tuning``.

        A missing key is NOT derived here — that is ``derive_stage_if_unset``'s
        job, which the API layer calls once at launch so a bare ``Store(...)`` (a
        test, a CLI tool) never writes. An unrecognised value degrades to
        ``tuning``: the conservative stage, since it is the only one that keeps
        every frame and you cannot recover frames you did not store.
        """
        row = self._conn.execute(
            "SELECT value FROM settings WHERE key = ?", (_STAGE_KEY,)
        ).fetchone()
        value = row[0] if row else None
        return value if value in STAGES else STAGE_TUNING

    def _load_nonmotion_evicted(self) -> int:
        """Read the preferential-eviction frontier at open; 0 when unset or junk."""
        row = self._conn.execute(
            "SELECT value FROM settings WHERE key = ?", (_NONMOTION_EVICTED_KEY,)
        ).fetchone()
        try:
            return max(0, int(row[0])) if row and row[0] is not None else 0
        except (TypeError, ValueError):
            return 0

    def get_stage(self) -> str:
        """The current operating stage — one of ``STAGES``, never ``None``."""
        with self._lock:
            return self._stage

    def set_stage(self, stage: str) -> None:
        """Persist ``stage`` and update the in-memory copy eviction reads.

        Raises ``ValueError`` on an unknown stage rather than silently coercing —
        the value drives what eviction is allowed to delete first, so a typo must
        not degrade into a policy change.
        """
        if stage not in STAGES:
            raise ValueError(f"unknown stage: {stage!r}")
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)",
                (_STAGE_KEY, stage),
            )
            self._conn.commit()
            self._stage = stage

    def derive_stage_if_unset(self) -> str:
        """Seed the stage ONCE from the pre-stage settings; return the current one.

        Called at launch by the API layer. When ``stage`` is already persisted this
        is a pure read. When it is absent — an install predating the stage model —
        it is derived from the capture flag those installs did have:

        - ``motion_only`` unset or ``"0"`` → ``tuning``
        - ``motion_only == "1"``          → ``collecting``

        ``running`` is NEVER derived. It and ``collecting`` are the same
        configuration, so nothing in the store distinguishes them: it is a claim the
        household makes, not a state that can be inferred. Guessing it from "a
        gallery is promoted" would be wrong precisely when it matters — a model is
        promoted *during* active learning too, so that would flip the console into
        "nobody is watching" mid-work.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM settings WHERE key = ?", (_STAGE_KEY,)
            ).fetchone()
            if row and row[0] in STAGES:
                self._stage = row[0]
                return self._stage
            mo = self._conn.execute(
                "SELECT value FROM settings WHERE key = ?", ("motion_only",)
            ).fetchone()
            derived = STAGE_COLLECTING if (mo and mo[0] == "1") else STAGE_TUNING
            self._conn.execute(
                "INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)",
                (_STAGE_KEY, derived),
            )
            self._conn.commit()
            self._stage = derived
            return derived

    def nonmotion_evicted_through(self) -> int:
        """How far preferential eviction has stripped non-motion frames (0 = never).

        Exposed for tests and diagnostics; the consumer that matters is
        ``motion_only_spans``, which folds it in as the prefix span ``[1, N]``.
        """
        with self._lock:
            return self._nonmotion_evicted_through

    # The compute-side location setting (admin-next P1; gates the P2 day/night
    # split). Three plain KV keys under the same `settings` table/lock as every
    # other flag here — no new table needed. `location_source` records HOW the
    # coordinates were obtained ("manual" = the operator's POST, "edge" = seeded
    # once from the Pi's night-light config) so a reader can tell a deliberate
    # setting from a one-time borrow; `get_location()` itself is source-agnostic
    # (the API layer reads `location_source` directly via `get_setting`, mirroring
    # how `motion_only`/`collector_running` are read elsewhere in app.py).
    _LOCATION_LAT_KEY = "location_lat"
    _LOCATION_LON_KEY = "location_lon"
    _LOCATION_SOURCE_KEY = "location_source"

    def get_location(self) -> "tuple[float, float] | None":
        """(latitude, longitude) from the settings KV, or ``None`` if unset/corrupt.

        Thin projection of :meth:`get_location_with_source` (which does the ONE
        locked read + parse) for callers — the day/night split — that don't need
        the source label. ``None`` covers unset AND a corrupt/unparseable/non-finite
        stored value: callers must treat that exactly like "never configured".
        """
        loc = self.get_location_with_source()
        return None if loc is None else (loc[0], loc[1])

    def get_location_with_source(self) -> "tuple[float, float, str | None] | None":
        """(latitude, longitude, source) in ONE locked read, or ``None`` if unset/corrupt.

        Reads all three keys in a single locked query so a concurrent
        ``set_location`` (which writes lat/lon/source in one transaction) can't be
        observed torn — neither a new longitude paired with the old latitude, nor a
        fresh source label paired with stale coordinates (what ``GET /api/location``
        would otherwise risk reading coords and source in two separate locked calls).
        ``None`` covers unset OR a corrupt/unparseable/non-finite coordinate (never
        raises), so every caller treats a bad store like "never configured".
        """
        with self._lock:
            rows = dict(
                self._conn.execute(
                    "SELECT key, value FROM settings WHERE key IN (?, ?, ?)",
                    (self._LOCATION_LAT_KEY, self._LOCATION_LON_KEY, self._LOCATION_SOURCE_KEY),
                ).fetchall()
            )
        lat_raw = rows.get(self._LOCATION_LAT_KEY)
        lon_raw = rows.get(self._LOCATION_LON_KEY)
        if lat_raw is None or lon_raw is None:
            return None
        try:
            lat, lon = float(lat_raw), float(lon_raw)
        except (TypeError, ValueError):
            return None
        # float() also parses "nan"/"inf"/"-inf" without raising; a non-finite
        # coordinate would poison the day/night classifier, so treat it exactly
        # like a corrupt/unset value (the docstring's contract) and degrade to None.
        if not (math.isfinite(lat) and math.isfinite(lon)):
            return None
        return (lat, lon, rows.get(self._LOCATION_SOURCE_KEY))

    def set_location(self, lat: float, lon: float, *, source: str = "manual") -> None:
        """Persist ``(lat, lon)`` (+ how they were obtained) in the settings KV.

        Writes all three keys in ONE locked transaction (not three separate
        ``set_setting`` calls) so a concurrent ``get_location`` can never observe
        a half-written pair. ``source`` defaults to ``"manual"`` — the shape
        ``POST /api/location`` uses. The one-time edge-seed path (``GET
        /api/location`` on first read, when the Pi's night-light config supplies
        a value) passes ``source="edge"`` explicitly so a later read can tell
        the two apart. Range validation (lat -90..90, lon -180..180) is the API
        layer's job (422 on bad input) — the store just persists what it's given.
        """
        lat_str, lon_str = str(float(lat)), str(float(lon))
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)",
                [
                    (self._LOCATION_LAT_KEY, lat_str),
                    (self._LOCATION_LON_KEY, lon_str),
                    (self._LOCATION_SOURCE_KEY, source),
                ],
            )
            self._conn.commit()

    # The day/night lighting threshold (see docs/specs/2026-07-27-lighting-flag.md).
    # One plain KV key beside the location ones. Deliberately NOT part of
    # MotionParams: the lighting statistic is not a gate knob, and binding it to the
    # tuning params would let a MOG2 retune disturb an already-calibrated threshold.
    _LIGHTING_THRESHOLD_KEY = "lighting_threshold"

    def get_lighting_threshold(self) -> "float | None":
        """The colourfulness cutoff below which a frame reads ``night``, or ``None``.

        ``None`` means UNCALIBRATED — unset, or a corrupt/unparseable/non-finite
        stored value, which callers must treat identically to never-configured (the
        same contract ``get_location`` gives). An uncalibrated threshold does not
        block reading: ``resolve_lighting`` still labels a measured frame ``day``,
        flagging ``calibrated: false`` so the assumption stays visible.
        """
        raw = self.get_setting(self._LIGHTING_THRESHOLD_KEY)
        if raw is None:
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return None
        # float() parses "nan"/"inf" without raising; a non-finite cutoff would make
        # every comparison below it false (or true), so degrade it to uncalibrated.
        return value if math.isfinite(value) else None

    def set_lighting_threshold(self, threshold: "float | None") -> None:
        """Persist the cutoff, or clear it (``None``) back to uncalibrated.

        Clearing is a real operation, not just an absence: a threshold picked from a
        pre-NoIR distribution is wrong for the new sensor, and removing it is how the
        operator says "measured, but I no longer trust where the line sits" — which
        reads back as ``calibrated: false`` rather than a stale ``night`` label.
        Range validation is the API layer's job, as with ``set_location``.
        """
        if threshold is None:
            with self._lock:
                self._conn.execute(
                    "DELETE FROM settings WHERE key = ?", (self._LIGHTING_THRESHOLD_KEY,)
                )
                self._conn.commit()
            return
        self.set_setting(self._LIGHTING_THRESHOLD_KEY, str(float(threshold)))

    @staticmethod
    def resolve_lighting(
        score: "float | None", threshold: "float | None"
    ) -> "tuple[str | None, bool]":
        """``(lighting, calibrated)`` for one frame's stored colourfulness.

        The single read-time resolution rule, shared by every consumer so none of
        them can invent its own:

        =======  ==========  ==================  =============
        swept    threshold   lighting            calibrated
        =======  ==========  ==================  =============
        no       any         ``None``            ``False``
        yes      unset       ``"day"``           ``False``
        yes      set         ``"night"``/day     ``True``
        =======  ==========  ==================  =============

        An uncalibrated but MEASURED frame reads ``"day"`` — true of the whole
        pre-NoIR store — so consumers get a usable label from the first sweep instead
        of a null to special-case; ``calibrated`` carries the caveat rather than the
        label swallowing it. An UNSWEPT frame stays ``None``: there is no statistic
        behind it, and a sweep that never ran must not present as a measurement
        (the "unmeasured must not read as clean" rule the corruption page learned).
        """
        if score is None:
            return None, False
        if threshold is None:
            return "day", False
        return ("night" if score < threshold else "day"), True

    def lighting_histogram(
        self,
        since_id: "int | None" = None,
        until_id: "int | None" = None,
        buckets: int = _LIGHTING_HIST_BUCKETS,
    ) -> dict:
        """Coarse distribution of swept colourfulness over ``[since_id, until_id]``.

        This is what makes "calibrate the threshold later" actually doable: two
        separated modes means IR-night is distinguishable from colour-day, and where
        they part is the threshold. Without a distribution to look at, the read-time
        threshold would be a number with nowhere to come from.

        Returns ``{"count", "min", "max", "buckets": [{"lo", "hi", "n"}, ...]}`` over
        the frames that HAVE a lighting row; ``count`` 0 (with ``min``/``max`` null and
        no buckets) when the window is unswept. Bucket edges span the observed
        min..max rather than a fixed range, since the statistic's useful scale depends
        on the scene. A degenerate range (every value identical) yields one bucket.

        Bucketing is done in SQL over the scoped rows — an aggregate, so it never
        materializes a value per frame.

        Runs on its OWN short-lived WAL read connection, NOT the shared write-locked
        one — the same move ``tuning_calendar`` makes, and for the same reason. A day
        at ~5 fps is a few hundred thousand rows, and the UI calls this on every day
        click and after every sweep; holding the write lock for two aggregates that
        size is exactly the collector starvation entries 102-105 removed.
        """
        buckets = max(1, int(buckets))
        frags, params = _range_bounds("frame_id", since_id, until_id)
        where = " WHERE analyzer = ?" + "".join(" AND " + f for f in frags)
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.execute("PRAGMA busy_timeout = 5000")
        try:
            row = conn.execute(
                "SELECT COUNT(*), MIN(score), MAX(score) FROM analysis" + where
                + " AND score IS NOT NULL",
                [_LIGHTING_ANALYZER] + params,
            ).fetchone()
            count = int(row[0] or 0)
            if not count:
                return {"count": 0, "min": None, "max": None, "buckets": []}
            lo, hi = float(row[1]), float(row[2])
            # A zero-width range would make the bucket index divide by zero; one
            # bucket is the honest answer when every frame measured the same.
            width = (hi - lo) / buckets if hi > lo else 0.0
            if width <= 0:
                return {
                    "count": count, "min": lo, "max": hi,
                    "buckets": [{"lo": lo, "hi": hi, "n": count}],
                }
            # MIN(..., buckets - 1) keeps the max value in the last bucket rather
            # than overflowing into a phantom bucket of its own.
            rows = conn.execute(
                "SELECT MIN(CAST((score - ?) / ? AS INTEGER), ?) AS b, COUNT(*)"
                " FROM analysis" + where + " AND score IS NOT NULL"
                " GROUP BY b ORDER BY b",
                [lo, width, buckets - 1, _LIGHTING_ANALYZER] + params,
            ).fetchall()
        finally:
            conn.close()
        by_bucket = {int(b): int(n) for b, n in rows}
        return {
            "count": count,
            "min": lo,
            "max": hi,
            "buckets": [
                {"lo": lo + i * width, "hi": lo + (i + 1) * width, "n": by_bucket.get(i, 0)}
                for i in range(buckets)
            ],
        }

    def lighting_staleness(
        self, since_id: "int | None" = None, until_id: "int | None" = None
    ) -> dict:
        """``{analyzed, stale}`` for the ``lighting`` rows in a window.

        ``stale`` = rows whose stamped ``detail.version`` differs from the current
        ``lighting_version()`` — i.e. measured under an earlier formula. The corruption
        page's ``corruption_staleness`` counterpart, and needed for the same reason: the
        version stamp is only worth writing if something reads it. Without this the
        histogram would superimpose two incompatible distributions after a bump, and the
        operator would pick a cutoff off humps that are a version artefact rather than
        day-vs-IR — then ``resolve_lighting`` would apply it to both populations with
        ``calibrated: true``.

        Matched with ``json_extract``, NOT corruption's substring LIKE: the stamp here
        is a bare integer, and `"version": 1` is a substring of `"version": 10`, so a
        LIKE would silently under-count staleness on the tenth bump. A NULL/absent
        stamp counts stale. Runs on its own short-lived WAL read connection, off the
        shared write lock, for the same reason ``lighting_histogram`` does.
        """
        frags, params = _range_bounds("frame_id", since_id, until_id)
        where = " WHERE analyzer = ?" + "".join(" AND " + f for f in frags)
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.execute("PRAGMA busy_timeout = 5000")
        try:
            analyzed, current = conn.execute(
                "SELECT COUNT(*),"
                " COALESCE(SUM(CASE WHEN json_extract(detail, '$.version') = ?"
                " THEN 1 ELSE 0 END), 0)"
                " FROM analysis" + where,
                [lighting_version(), _LIGHTING_ANALYZER] + params,
            ).fetchone()
        finally:
            conn.close()
        analyzed = int(analyzed or 0)
        return {"analyzed": analyzed, "stale": analyzed - int(current or 0)}

    def record_mode_change(self, motion_only: bool) -> None:
        """Append one ``mode_changes`` row for a motion-only capture flip.

        Stamps the row with ``at_id = COALESCE(MAX(id), 0)`` and ``at_ts =
        COALESCE(MAX(recv_ts), now_ms)`` from ``frames`` — i.e. the store's latest
        frame at the moment of the flip, so the new mode applies to frames
        collected AFTER it. Called for the initial mode on first collect, on every
        operator toggle, and again after a mid-run ``clear`` re-seeds the current
        mode (see ``clear``). ``motion_only`` is coerced to a 0/1 int.
        """
        now_ms = int(time.time() * 1000)
        with self._lock:
            (at_id,) = self._conn.execute("SELECT COALESCE(MAX(id), 0) FROM frames").fetchone()
            (at_ts,) = self._conn.execute(
                "SELECT COALESCE(MAX(recv_ts), ?) FROM frames", (now_ms,)
            ).fetchone()
            self._conn.execute(
                "INSERT INTO mode_changes (at_id, at_ts, motion_only) VALUES (?, ?, ?)",
                (int(at_id), int(at_ts), 1 if motion_only else 0),
            )
            self._conn.commit()

    def motion_only_spans(
        self, since_id: "int | None" = None, until_id: "int | None" = None
    ) -> "list[dict]":
        """The motion-only ON sub-ranges overlapping ``[since_id, until_id]``.

        Reconstructs the motion-only step function from ``mode_changes`` (ordered
        by ``at_id`` ASC, ties by insertion ``rowid``), coalescing consecutive
        equal states, and returns the ON segments that overlap the window as
        ``{"start_id", "end_id"}`` dicts clipped to it. Each segment runs from its
        change's ``at_id`` to the NEXT change's ``at_id``; the final segment (no
        successor) runs to ``until_id`` — or, when ``until_id`` is ``None``, to
        ``COALESCE(MAX(frames.id), 0)`` (the store end). ``since_id``/``until_id``
        ``None`` mean the store start / end. Empty list when the window is wholly
        full-capture (the common, default-off case).

        A window overlapping any returned span is where a *miss* — a cat present
        while the motion flag is 0 — was never stored, so recall reads as
        unmeasurable rather than perfect (and BSUV / MOG2-rerun verdicts across the
        span are unreliable too, since those oracles assume contiguous frames).

        Cleanup **purge spans** (a non-motion purge stripped the window of its
        motion=0 frames — admin-next P7) are folded in here too: a purged window is
        exactly as unmeasurable as a motion-only one, so every existing scorecard/
        coverage consumer of this method warns over it with NO change of its own.
        When there are no purge spans the output is byte-for-byte the motion-only
        step-function result (the common case); purge spans are only ever ADDED,
        never removing or altering a motion-only span.

        The **preferential-eviction frontier** is folded in the same way, as the
        prefix span ``[1, nonmotion_evicted_through]``: outside ``tuning``, eviction
        reclaims non-motion frames first, which strips a window PARTIALLY (its
        motion frames survive) and so leaves a scorecard able to read near-perfect
        recall over frames that were deleted. Unlike a purge, that region is always
        a prefix, so one integer describes it exactly. Zero (never evicted
        preferentially, e.g. any store that has only ever been in ``tuning``)
        contributes nothing.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT at_id, motion_only FROM mode_changes ORDER BY at_id ASC, rowid ASC"
            ).fetchall()
            purge_rows = self._conn.execute(
                "SELECT start_id, end_id FROM purge_spans"
            ).fetchall()
            evicted_through = self._nonmotion_evicted_through
            if until_id is None:
                (store_end,) = self._conn.execute(
                    "SELECT COALESCE(MAX(id), 0) FROM frames"
                ).fetchone()
                store_end = int(store_end)
            else:
                store_end = int(until_id)

        # Coalesce consecutive equal states into change points; a redundant flip
        # (same state as the running one) leaves the step function unchanged.
        changes: "list[tuple[int, bool]]" = []
        for at_id, mo in rows:
            state = bool(mo)
            if changes and changes[-1][1] == state:
                continue
            changes.append((int(at_id), state))

        spans: "list[dict]" = []
        for i, (start, state) in enumerate(changes):
            if not state:
                continue  # only ON segments are motion-only spans
            end = changes[i + 1][0] if i + 1 < len(changes) else store_end
            lo = start if since_id is None else max(start, int(since_id))
            hi = end if until_id is None else min(end, int(until_id))
            if lo <= hi:  # overlaps the window after clipping
                spans.append({"start_id": lo, "end_id": hi})

        # The frontier is an implicit purge span over the id prefix it has stripped.
        stripped = list(purge_rows)
        if evicted_through > 0:
            stripped.append((1, evicted_through))

        if not stripped:
            # Nothing stripped → identical to the historical motion-only result,
            # including the empty-mode_changes case (spans == []).
            return spans

        # Fold in the stripped spans, clipped to the same window, then coalesce the
        # union into sorted, non-overlapping intervals so a consumer never sees a
        # motion-only and a purge span double-cover the same ids.
        for ps_start, ps_end in stripped:
            lo = int(ps_start) if since_id is None else max(int(ps_start), int(since_id))
            hi = int(ps_end) if until_id is None else min(int(ps_end), int(until_id))
            if lo <= hi:
                spans.append({"start_id": lo, "end_id": hi})
        return _coalesce_id_spans(spans)

    # --- Cleanup purges (admin-next P7) -------------------------------------
    #
    # Two DATA-DESTRUCTIVE operations the CleanupManager drives as batched
    # background jobs (progress + cancel, lock released between batches — entries
    # 102-105): dropping non-motion frames, and sweeping orphaned JPEGs. Both go
    # through the SAME accounting path as size-based eviction so counters never
    # drift, and NEITHER ever touches the precious hand-made output
    # (`dataset_items`, durable crops, `model_versions`) — those have no FK to
    # `frames` and live outside the media dir entirely.

    def frame_id_bounds(self) -> "tuple[int | None, int | None]":
        """``(min_id, max_id)`` over ``frames``, or ``(None, None)`` when empty.

        Two O(1) primary-key endpoint seeks. The cleanup endpoint snapshots these
        BEFORE a purge so a whole-store non-motion purge has a fixed upper bound
        (``max_id`` at start) — otherwise it would chase the live collector's newer
        non-motion frames forever — and a stable lower bound for the recorded span.
        """
        with self._lock:
            row = self._conn.execute("SELECT MIN(id), MAX(id) FROM frames").fetchone()
        lo = int(row[0]) if row[0] is not None else None
        hi = int(row[1]) if row[1] is not None else None
        return (lo, hi)

    def purge_nonmotion_estimate(self, until_id: "int | None") -> dict:
        """``{"count", "bytes"}`` for the non-motion purge with ``id <= until_id``.

        ``until_id`` ``None`` = the whole store. What the cleanup *estimate*
        endpoint shows as the reclaim before the operator commits. ``count`` is
        exact (an index-only COUNT); ``bytes`` is an ESTIMATE (count x mean frame
        size). An exact SUM(bytes) would table-look-up every non-motion row — an
        O(store) scan under the lock, the changelog-104 anti-pattern that starves
        the collector — and a reclaim preview doesn't need byte-exactness.
        """
        clause, params = "", []
        if until_id is not None:
            clause = " AND id <= ?"
            params.append(int(until_id))
        with self._lock:
            n = int(
                self._conn.execute(
                    f"SELECT COUNT(*) FROM frames WHERE motion = 0{clause}", params
                ).fetchone()[0]
            )
            mean_bytes = (self._total_bytes / self._count) if self._count else 0
        return {"count": n, "bytes": int(n * mean_bytes)}

    def purge_nonmotion_batch(
        self, until_id: "int | None", batch_size: int
    ) -> "tuple[int, int | None]":
        """Delete up to ``batch_size`` non-motion frames (``id <= until_id``); one lock hold.

        Returns ``(deleted, max_deleted_id)`` — ``(0, None)`` when the window is
        drained. Each frame goes through ``_delete_frame_locked`` (the eviction
        accounting path: file + row + analysis + identifications, and the
        ``_total_bytes``/``_count`` decrements — ``_motion_count`` is untouched here
        because every selected row is ``motion = 0``). The CALLER loops this,
        releasing the lock between calls, so a millions-row purge never holds the
        store lock across the whole store (entries 102-105). Deleting oldest-first
        (``id ASC``) makes ``max_deleted_id`` the precise upper bound of what was
        actually purged, so a cancel mid-run records only the span it truly stripped.
        """
        clause, params = "", []
        if until_id is not None:
            clause = " AND id <= ?"
            params.append(int(until_id))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT id, path, bytes FROM frames WHERE motion = 0{clause} ORDER BY id ASC LIMIT ?",
                (*params, int(batch_size)),
            ).fetchall()
            if not rows:
                return (0, None)
            max_id = max(int(r[0]) for r in rows)
            try:
                for row_id, rel_path, n_bytes in rows:
                    self._delete_frame_locked(int(row_id), rel_path, int(n_bytes), motion=False)
                self._conn.commit()
            except Exception:
                # A mid-batch failure (DB error, SQLITE_BUSY) must not leave a
                # half-done DELETE on the shared connection for the next add()'s
                # commit to flush while the in-memory counters — already partly
                # decremented by _delete_frame_locked — diverge from the DB. Roll
                # the batch back and resync counters from the committed rows,
                # mirroring add()'s recovery, so a purge can never drift
                # _count/_motion_count/_total_bytes.
                self._conn.rollback()
                row = self._conn.execute(
                    "SELECT COALESCE(SUM(bytes), 0), COUNT(*), COALESCE(SUM(motion), 0) FROM frames"
                ).fetchone()
                self._total_bytes = int(row[0])
                self._count = int(row[1])
                self._motion_count = int(row[2])
                raise
        return (len(rows), max_id)

    def record_purge_span(self, start_id: int, end_id: int) -> None:
        """Append a ``purge_spans`` row marking ``[start_id, end_id]`` as non-motion-purged.

        Recorded by the non-motion purge job once it finishes (or is canceled), for
        the id range it actually stripped — so ``motion_only_spans`` folds it in and
        later scorecards/coverage over that window warn "misses unmeasurable" rather
        than reading a false ~100% recall (a purged window has no non-motion frames
        left to hold an unrecorded miss). ``start_id``/``end_id`` are normalized to
        ``min``/``max`` so click/computation order can't invert the range.
        """
        lo, hi = min(int(start_id), int(end_id)), max(int(start_id), int(end_id))
        now_ms = int(time.time() * 1000)
        with self._lock:
            self._conn.execute(
                "INSERT INTO purge_spans (start_id, end_id, at_ts) VALUES (?, ?, ?)",
                (lo, hi, now_ms),
            )
            self._conn.commit()

    def iter_media_relpaths(self):
        """Yield every ``.jpg`` under the FRAMES media dir, as media-root-relative paths.

        A pure filesystem walk of ``_media_root`` ONLY — never the sibling
        ``dataset``/``avatars`` dirs, whose files legitimately have no ``frames`` row
        and must not be swept. Holds NO lock (it touches no DB), so the orphan sweep
        can iterate it lazily and take the lock only per delete batch. A generator so
        a huge tree is never fully materialized in memory.
        """
        root = self._media_root
        for dirpath, _dirs, files in os.walk(root):
            for name in files:
                if not name.endswith(".jpg"):
                    continue
                yield os.path.relpath(os.path.join(dirpath, name), root)

    def _frame_row_references_locked(self, rel: str, confirm: bool) -> bool:
        """Whether some ``frames`` row names the media file ``rel`` (a disk relpath). Lock held.

        Separator-independent: a row written on Windows stores ``a\\b\\c.jpg`` and one
        written on Linux ``a/b/c.jpg``, while ``rel`` comes from walking the disk with
        THIS host's separator. Comparing raw strings made every Windows-written row look
        absent on Linux, and the launch sweep deleted live frames as "orphans"
        (2026-12-19-store-paths-any-separator).

        The ``recv_ts`` index narrows the candidates (entry 307); the paths are then
        compared by ``_relpath_key``. With ``confirm`` a negative is re-checked with the
        unindexed path equality in both separator forms (entry 312), so a filename that
        parses to a wrong millisecond degrades to slow, never to a deletion.
        """
        key = _relpath_key(rel)
        recv_ts = _recv_ts_from_relpath(rel)
        if recv_ts is not None:
            for (path,) in self._conn.execute(
                "SELECT path FROM frames WHERE recv_ts = ?", (recv_ts,)
            ):
                if _relpath_key(path) == key:
                    return True
            if not confirm:
                return False
        return self._conn.execute(
            "SELECT 1 FROM frames WHERE path IN (?, ?)", (key, key.replace("/", "\\"))
        ).fetchone() is not None

    def delete_orphan_batch(self, rel_paths: "list[str]", max_delete: "int | None" = None) -> dict:
        """Delete the media files in ``rel_paths`` that have NO ``frames`` row; one lock hold.

        Returns ``{"deleted", "bytes"}``. The orphan-sweep primitive (changelog-42
        leak): a JPEG left on disk after a crash lost its row. Under the lock, each
        candidate is kept if a ``frames`` row still references its path — so a file
        the live collector is mid-write (its row+file appear atomically under this
        same lock in ``add``) can never be swept — and removed only when genuinely
        unreferenced. It touches ONLY files under ``_media_root`` and NO DB rows (an
        orphan has none), so durable crops, labels, and models are structurally out
        of reach. Dedups the input so a repeated path isn't double-counted.

        The referenced-row probe goes through the ``recv_ts`` INDEX, not a bare
        ``WHERE path = ?``. ``frames.path`` is unindexed, so the bare form is a FULL
        TABLE SCAN per candidate file — O(files x rows), which at millions of each is
        effectively unbounded (measured: 11 s for 20k files against 20k rows, and the
        cost is quadratic, not linear, in store size). Since ``add`` composes the name
        as ``<date>/<hour>/<recv_ts_ms>_f<edge_frame_id>.jpg``, the millisecond is
        recoverable from the filename and ``idx_frames_recv_ts`` turns each probe into
        a seek. The ``path`` equality is still checked, on the handful of rows sharing
        that millisecond, so the answer is identical — only the plan changes. Same
        de-indexing trick as entries 229/265/276.

        A filename that does NOT parse falls back to the slow scan rather than being
        assumed orphaned: correctness must not depend on the naming convention holding
        (a file written by an older scheme is still not garbage).

        ``max_delete`` is a circuit breaker: when this batch holds MORE orphans than that,
        nothing is deleted and the result carries ``refused`` (the orphan count). Orphans
        exist only after a crash, a handful at a time, so a batch full of them means the
        probe is wrong, not that the disk is full of garbage.
        """
        if not rel_paths:
            return {"deleted": 0, "bytes": 0}
        uniq = list(dict.fromkeys(rel_paths))
        deleted, freed = 0, 0
        with self._lock:
            # Indexed probe first, so the breaker trips BEFORE any slow confirm scan: an
            # unconfirmed candidate can only be a false orphan, and refusing deletes nothing.
            # A file already gone is not counted: the walk holds no lock, so eviction or a
            # purge may have removed row and file since it was listed, and those must not
            # trip the breaker as "orphans".
            candidates = [
                r for r in uniq
                if not self._frame_row_references_locked(r, confirm=False)
                and os.path.lexists(os.path.join(self._media_root, r))
            ]
            if max_delete is not None and len(candidates) > max_delete:
                return {"deleted": 0, "bytes": 0, "refused": len(candidates)}
            orphans = [r for r in candidates if not self._frame_row_references_locked(r, confirm=True)]
            for rel in orphans:
                abs_path = os.path.join(self._media_root, rel)
                try:
                    size = os.path.getsize(abs_path)
                except OSError:
                    size = 0
                try:
                    os.remove(abs_path)
                    deleted += 1
                    freed += size
                except OSError:
                    pass  # already gone / unremovable — best-effort, mirrors _unlink
        return {"deleted": deleted, "bytes": freed}

    def orphan_estimate(self, batch_size: int = 500) -> dict:
        """``{"count", "bytes"}`` of orphaned media files (JPEG on disk with no row).

        Walks ``_media_root`` in chunks, taking the lock only per chunk (never across
        the whole walk) to test which paths lack a ``frames`` row and sum their sizes.
        Read-only — deletes nothing.

        Probes through the ``recv_ts`` index per file, for the same reason
        ``delete_orphan_batch`` does: the ``path IN (...)`` form this used to run is
        one FULL TABLE SCAN per batch (``path`` is unindexed), so its cost grew with
        the store on every batch. An indexed seek per file is cheaper than a scan per
        500. Falls back to the unindexed equality for a name that doesn't parse.
        """
        count, total = 0, 0
        buf: "list[str]" = []

        def _flush(paths: "list[str]") -> None:
            nonlocal count, total
            if not paths:
                return
            uniq = list(dict.fromkeys(paths))
            missing: "list[str]" = []
            with self._lock:
                for rel in uniq:
                    if not self._frame_row_references_locked(rel, confirm=False):
                        missing.append(rel)
            for rel in missing:
                count += 1
                try:
                    total += os.path.getsize(os.path.join(self._media_root, rel))
                except OSError:
                    pass

        for rel in self.iter_media_relpaths():
            buf.append(rel)
            if len(buf) >= batch_size:
                _flush(buf)
                buf = []
        _flush(buf)
        return {"count": count, "bytes": total}

    # --- Frame-range groups -------------------------------------------------
    #
    # A named, contiguous frame window [start_id, end_id] the tuning tools scope
    # to (see the frame-range-groups spec). The store stays group-agnostic
    # everywhere else: a group is just a saved (name, bounds) bookmark, and the
    # scoped reads below take raw since_id/until_id bounds a caller expands a
    # group into. Same single connection + single lock as every other op.

    @staticmethod
    def _group_to_dict(row) -> dict:
        """Map a groups row + its live count to the API dict shape.

        ``row`` is ``(id, name, start_id, end_id, start_ts, end_ts, created_ts,
        count)`` — the fixed column order both ``create_group`` and
        ``list_groups`` build, so the returned key set can never drift between the
        two (the same discipline ``_row_to_dict`` gives the frame feed).
        """
        group_id, name, start_id, end_id, start_ts, end_ts, created_ts, count = row
        return {
            "id": group_id,
            "name": name,
            "start_id": start_id,
            "end_id": end_id,
            "start_ts": start_ts,
            "end_ts": end_ts,
            "created_ts": created_ts,
            "count": int(count),
        }

    def create_group(self, name: str, start_id: int, end_id: int) -> dict:
        """Save a contiguous frame window and return it (with a live ``count``).

        The two endpoint ids may arrive in either click order, so they are
        normalized to ``start_id = min`` / ``end_id = max``. Each endpoint's
        ``recv_ts`` is resolved from ``frames`` and denormalized into the row, so
        the window's wall-clock span survives the endpoint frames aging out. If
        EITHER id is not a current frame row the range can't be anchored — a
        client-input error — so this raises ``ValueError`` (the API maps it to a
        400), before inserting anything.
        """
        lo = min(int(start_id), int(end_id))
        hi = max(int(start_id), int(end_id))
        created_ts = int(time.time() * 1000)
        with self._lock:
            lo_row = self._conn.execute("SELECT recv_ts FROM frames WHERE id = ?", (lo,)).fetchone()
            hi_row = self._conn.execute("SELECT recv_ts FROM frames WHERE id = ?", (hi,)).fetchone()
            if lo_row is None or hi_row is None:
                raise ValueError(f"group endpoints must be current frame ids: {start_id!r}, {end_id!r}")
            start_ts, end_ts = int(lo_row[0]), int(hi_row[0])
            cur = self._conn.execute(
                "INSERT INTO groups (name, start_id, end_id, start_ts, end_ts, created_ts)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (name, lo, hi, start_ts, end_ts, created_ts),
            )
            group_id = int(cur.lastrowid)
            # A fast primary-key range scan; taken under the same lock as the
            # insert so the returned count is consistent with the just-saved row.
            (count,) = self._conn.execute(
                "SELECT COUNT(*) FROM frames WHERE id BETWEEN ? AND ?", (lo, hi)
            ).fetchone()
            self._conn.commit()
        return self._group_to_dict((group_id, name, lo, hi, start_ts, end_ts, created_ts, count))

    def list_groups(self) -> "list[dict]":
        """All saved groups, newest-first (``id DESC``), each with a live ``count``.

        ``count`` is a correlated ``COUNT(*) FROM frames WHERE id BETWEEN
        start_id AND end_id`` — a primary-key range scan per group — so it
        reflects the live frames still in the window, not a stored membership
        (which lets a wholly-evicted group report 0 rather than vanish).
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT g.id, g.name, g.start_id, g.end_id, g.start_ts, g.end_ts, g.created_ts,"
                " (SELECT COUNT(*) FROM frames WHERE id BETWEEN g.start_id AND g.end_id)"
                " FROM groups g ORDER BY g.id DESC"
            ).fetchall()
        return [self._group_to_dict(r) for r in rows]

    def delete_group(self, group_id: int) -> int:
        """Delete one saved group by id; return the rowcount (0 if unknown).

        Removes only the bookmark row — never touches ``frames`` (a group is id
        *bounds*, not a membership set), so deleting a group leaves every frame it
        spanned in place.
        """
        with self._lock:
            cur = self._conn.execute("DELETE FROM groups WHERE id = ?", (int(group_id),))
            self._conn.commit()
            return cur.rowcount

    def count_in_range(
        self,
        since_id: "int | None" = None,
        until_id: "int | None" = None,
        motion_only: bool = False,
    ) -> int:
        """Count of frames whose id is in the inclusive ``[since_id, until_id]`` range.

        Both bounds are optional (``None`` = unbounded on that side, so an
        all-``None`` call counts the whole store), matching the scope params the
        reads below take. Backs the windowed sweep's progress denominator (frames
        in the scoped window) and the range-count endpoint the UI shows as "N
        frames in range" while picking a pending range. A fast primary-key range
        scan — ``id`` is the primary key.

        ``motion_only`` (opt-in) adds ``AND motion = 1`` so a caller can estimate the
        candidate set of a motion-scoped stateless re-run without over-counting the
        non-motion majority (the queue-view frame estimate) — mirroring
        ``count_unanalyzed(motion_only=...)`` over a fully-cleared window.
        """
        where, params = _range_bounds("id", since_id, until_id)
        if motion_only:
            where = where + ["motion = 1"]
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        with self._lock:
            (count,) = self._conn.execute(
                "SELECT COUNT(*) FROM frames" + clause, params
            ).fetchone()
        return int(count)

    def count_before_capped(self, frame_id: int, cap: int) -> int:
        """How many frames precede ``frame_id``, counted no further than ``cap``.

        For a caller that only needs to know whether *at least* ``cap`` frames precede a
        point — the compare's warm-up shortfall (``max(0, WARMUP - preceding)``) is the
        only one — an exact count is wasted work: ``COUNT(*) FROM frames WHERE id <= ?``
        is a rowid scan from id 1 to the window, so a compare over a RECENT day walked
        almost the whole store (66 ms at 6M frames, growing with it) to learn a number
        that saturates at 500. Bounding the scan with a ``LIMIT`` subquery makes it O(cap)
        — measured 66 ms -> 0.0 ms.

        It matters more than the milliseconds suggest: this runs on the shared write
        connection, so the scan held the store lock against the collector's continuous
        inserts on every Compare click (the starvation class of changelog 102-105).

        Returns ``min(preceding, cap)`` — deliberately NOT an exact count, hence the
        separate name: a caller that needs the true total wants ``count_in_range``.
        """
        cap = max(0, int(cap))
        if cap == 0:
            return 0
        with self._lock:
            (count,) = self._conn.execute(
                "SELECT COUNT(*) FROM (SELECT 1 FROM frames WHERE id <= ? LIMIT ?)",
                (int(frame_id), cap),
            ).fetchone()
        return int(count)

    def resolve_ts_range(
        self, start_ts: "int | None", end_ts: "int | None"
    ) -> "tuple[int | None, int | None]":
        """Resolve a wall-clock window to inclusive frame-id bounds.

        Maps the clock-picker range to the id axis every scoped read shares:
        ``since_id`` = the nearest frame at-or-after the start, ``until_id`` = the
        nearest at-or-before the end. A ``None`` bound stays ``None`` (unbounded on
        that side); a bound that matches no frame also resolves to ``None`` on that
        side. Returns ``(since_id, until_id)``.

        The "nearest" frame is the first/last by ``recv_ts``, written as an indexed
        ``ORDER BY recv_ts … LIMIT 1`` off ``idx_frames_recv_ts`` — an O(log n) seek.
        (The earlier ``MIN(id) WHERE recv_ts >= ?`` form could NOT use the recv_ts
        index for the MIN — SQLite fell back to a rowid scan from ``id = 1`` until the
        first match, so a recent "from" bound walked almost the whole table, growing
        with the store.) The two agree exactly because ``recv_ts`` is non-decreasing
        with ``id`` — frames are added in receive order under the write lock — so the
        first frame by ``recv_ts`` is also the min ``id`` in range; this form also
        matches the stated intent ("nearest at-or-after/before") more directly.
        """
        since_id: "int | None" = None
        until_id: "int | None" = None
        with self._lock:
            if start_ts is not None:
                row = self._conn.execute(
                    "SELECT id FROM frames WHERE recv_ts >= ?"
                    " ORDER BY recv_ts ASC, id ASC LIMIT 1",
                    (int(start_ts),),
                ).fetchone()
                since_id = row[0] if row else None
            if end_ts is not None:
                row = self._conn.execute(
                    "SELECT id FROM frames WHERE recv_ts <= ?"
                    " ORDER BY recv_ts DESC, id DESC LIMIT 1",
                    (int(end_ts),),
                ).fetchone()
                until_id = row[0] if row else None
        return (
            int(since_id) if since_id is not None else None,
            int(until_id) if until_id is not None else None,
        )

    def frame_recv_ts(self, frame_id: "int | None") -> "int | None":
        """The ``recv_ts`` of one frame id, or ``None`` if it isn't a live row.

        Lets the resolve endpoint report each id bound's wall-clock instant
        without a second round trip, so the Buckets viewer can label a
        whole-window ("Select all") selection with real frame times rather than
        the requested clock instants. ``None`` id passes through as ``None``.
        """
        if frame_id is None:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT recv_ts FROM frames WHERE id = ?", (int(frame_id),)
            ).fetchone()
        return int(row[0]) if row is not None else None

    def motion_recv_ts_between(self, t0_ms: int, t1_ms: int) -> "list[int]":
        """``recv_ts`` of every MOTION frame with ``t0 <= recv_ts <= t1``, ascending.

        The audio keeper's capture decision reads the motion clusters around a 5 s
        chunk with this: a bounded range seek on ``idx_frames_motion_recv`` that
        touches only ``recv_ts``.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT recv_ts FROM frames WHERE motion = 1 AND recv_ts BETWEEN ? AND ?"
                " ORDER BY recv_ts",
                (int(t0_ms), int(t1_ms)),
            ).fetchall()
        return [int(r[0]) for r in rows]

    def sample_frames(
        self, since_id: "int | None", until_id: "int | None", count: int,
        detections: "str | None" = None,
        identify: bool = False,
        flags: bool = False,
    ) -> "list[dict]":
        """~``count`` frames evenly spread across ``[since_id, until_id]`` by INDEX, id ASC.

        A count-based decimation: pick ~``count`` frames uniformly over the id
        range. ``count`` is clamped server-side into ``[1, _MAX_SAMPLE]`` so a wide
        window can't request tens of thousands of thumbnails. Selects every
        ``stride``-th row where ``stride = max(1, ceil(matched / count))`` via
        ``ROW_NUMBER() OVER (ORDER BY id)`` with ``(rn - 1) % stride = 0`` — the
        ``rn - 1`` offset keeps the FIRST frame (``rn = 1``) always included.

        NOTE: this spaces frames by index, not by time, so it only tracks a
        wall-clock rate when the capture is uniform. The density viewer's "per
        minute / per hour" uses ``sample_frames_by_interval`` instead, which is a
        true time rate. Each row is ``{"id", "recv_ts", "url"}`` with
        ``url = f"/media/{id}"``. Empty list when the window matches no frame.

        ``detections`` (an analyzer name, e.g. ``"yolo-serial"``) OPTIONALLY joins
        that analyzer's stored per-frame detection over just the sampled ids and
        adds four keys per frame — ``analyzed`` (a verdict row exists, i.e. the
        frame was swept), ``score``/``box``/``cls`` (the highest-confidence
        {cat, person} box, or ``None`` when the row holds no such box).

        ``identify`` (a flag) OPTIONALLY attaches an ``identity`` key per frame: the
        ACTIVE gallery's nearest match, resolved through the SAME threshold/fail-safe
        rule ``events()`` uses (uncalibrated model or a match beyond the cutoff →
        "unknown", never a confident name — see ``_aggregate_identity`` and
        ``_frame_identity``). ``identity`` is ``{cat_id, cat_name, is_resident,
        distance, resolved}`` (``resolved`` ∈ resident|neighbour|unknown) when the
        frame has an embeddable identification row for the active model, else
        ``None`` (no active model, or the frame is un-identified / un-embeddable).

        ``flags`` also attaches ``area`` — the LIVE gate's largest-blob fraction for
        this frame (``frames.area``, the same number the edge config UI's Area badge
        shows), populated on EVERY frame including non-motion ones. It reads off the
        row already fetched, so it costs nothing. Note it is always the live gate's
        reading: a caller comparing an offline slot's re-run must use that slot's own
        ``score``, not this.

        ``flags`` (a flag) OPTIONALLY attaches the two per-frame REVIEW markers a grid
        outlines its tiles by: ``motion`` (bool — the edge gate fired on this frame, read
        straight off ``frames.motion``) and ``corrupt``, which is TRI-STATE:
        ``True``/``False`` from a stored ``corruption`` verdict, or ``None`` when no
        corruption sweep has reached the frame. ``None`` must NOT be shown as clean —
        that is the "an empty danger set reads as safe" trap the corruption page calls
        out; it means unmeasured.

        With ALL of ``detections is None``, ``identify`` false and ``flags`` false the
        shape is EXACTLY ``{"id", "recv_ts", "url"}`` and no extra read runs, so the
        density/buckets viewers are byte-identical; the overlays compose independently
        otherwise.
        """
        count = max(1, min(int(count), _MAX_SAMPLE))
        frags, params = _range_bounds("id", since_id, until_id)
        clause = (" WHERE " + " AND ".join(frags)) if frags else ""
        # Read the active model OUTSIDE the store lock (active_model() acquires it
        # itself — the lock is non-reentrant, so this mirrors events()'s ordering).
        # A benign promotion race (a new model between here and the read below) is
        # harmless: the old model's identifications stay valid until re-identify.
        model = self.active_model() if identify else None
        with self._lock:
            (matched,) = self._conn.execute(
                "SELECT COUNT(*) FROM frames" + clause, params
            ).fetchone()
            if not matched:
                return []
            stride = max(1, math.ceil(matched / count))
            rows = self._conn.execute(
                "SELECT id, recv_ts, motion, area FROM ("
                "  SELECT id, recv_ts, motion, area, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM frames"
                + clause +
                ") WHERE (rn - 1) % ? = 0 ORDER BY id ASC",
                params + [stride],
            ).fetchall()
            out = [{"id": int(r[0]), "recv_ts": r[1], "url": f"/media/{int(r[0])}"} for r in rows]
            if detections is None and not identify and not flags:
                # Byte-identical {id, recv_ts, url} path: no overlay requested, no
                # extra read, so the density/buckets viewers are untouched. `motion`
                # rides along in the SELECT (free — same row) but is only surfaced
                # under `flags`, so this shape is unchanged.
                return out
            # Either overlay reads ONLY the sampled ids (bounded by `count` <=
            # _MAX_SAMPLE), so both are one indexed read over the same id set.
            ids = [f["id"] for f in out]
            placeholders = ",".join("?" for _ in ids)
            detail_by_id: "dict[int, str | None] | None" = None
            if detections is not None:
                # Join the analyzer's stored detail so each tile can be colored /
                # boxed by what YOLO detected — no re-detection.
                detail_by_id = {
                    int(fid): detail
                    for fid, detail in self._conn.execute(
                        "SELECT frame_id, detail FROM analysis"
                        " WHERE analyzer = ? AND frame_id IN (" + placeholders + ")",
                        [detections] + ids,
                    ).fetchall()
                }
            corrupt_by_id: "dict[int, bool] | None" = None
            light_by_id: "dict[int, float] | None" = None
            if flags:
                # The corruption sweep's verdict per sampled frame. A frame with NO row
                # is absent from the map and reads `None` below (unmeasured), never False.
                corrupt_by_id = {
                    int(fid): bool(verdict)
                    for fid, verdict in self._conn.execute(
                        "SELECT frame_id, verdict FROM analysis"
                        " WHERE analyzer = ? AND frame_id IN (" + placeholders + ")",
                        [_CORRUPTION_ANALYZER] + ids,
                    ).fetchall()
                }
                # The lighting sweep's colourfulness per sampled frame — the STATISTIC,
                # not a label; `resolve_lighting` applies the threshold below. Same
                # absent-means-unswept rule as corrupt above.
                light_by_id = {
                    int(fid): float(score)
                    for fid, score in self._conn.execute(
                        "SELECT frame_id, score FROM analysis"
                        " WHERE analyzer = ? AND score IS NOT NULL"
                        " AND frame_id IN (" + placeholders + ")",
                        [_LIGHTING_ANALYZER] + ids,
                    ).fetchall()
                }
            ident_by_id: "dict[int, tuple[int, float]]" = {}
            cat_names: dict = {}
            cat_residents: dict = {}
            if identify and model is not None:
                # The active gallery's nearest match per sampled frame; marker rows
                # (cat_id NULL — a processed-but-un-embeddable frame) are dropped, as
                # in events(). One cats lookup gives name + resident flag.
                for fid, cat_id, dist in self._conn.execute(
                    "SELECT frame_id, cat_id, distance FROM identifications"
                    " WHERE model_version_id = ? AND cat_id IS NOT NULL"
                    " AND frame_id IN (" + placeholders + ")",
                    [int(model["id"])] + ids,
                ).fetchall():
                    if dist is not None:
                        ident_by_id[int(fid)] = (int(cat_id), float(dist))
                cat_rows = self._conn.execute(
                    "SELECT id, name, is_resident FROM cats"
                ).fetchall()
                cat_names = {cid: name for cid, name, _res in cat_rows}
                cat_residents = {cid: bool(res) for cid, _name, res in cat_rows}
        # Attach the requested overlay(s) outside the lock (pure Python over the
        # fetched rows). They compose: a frame can carry both a detection box and an
        # identity, keyed independently on the sampled id.
        if flags:
            # One threshold read for the whole sample (it is a single KV row, and a
            # per-frame read would take the lock N times for the same value).
            light_threshold = self.get_lighting_threshold()
            for f, r in zip(out, rows):
                f["motion"] = bool(r[2])
                f["area"] = (float(r[3]) if r[3] is not None else None)
                f["corrupt"] = corrupt_by_id.get(f["id"])
                score = light_by_id.get(f["id"])
                f["colourfulness"] = score
                f["lighting"], f["lighting_calibrated"] = self.resolve_lighting(
                    score, light_threshold
                )
        if detections is not None:
            for f in out:
                if f["id"] not in detail_by_id:
                    # No verdict row → not swept ("not measured"), distinct from a
                    # swept miss (below), so the caller can render the two differently.
                    f["analyzed"] = False
                    f["score"] = None
                    f["box"] = None
                    f["cls"] = None
                    continue
                f["analyzed"] = True
                best = self._best_detection_box(detail_by_id[f["id"]])
                if best is None:
                    f["score"] = None
                    f["box"] = None
                    f["cls"] = None
                else:
                    box, conf, cls = best
                    f["box"] = box
                    f["score"] = conf
                    f["cls"] = cls
        if identify:
            # Resolve each frame's nearest match with events()'s exact fail-safe
            # (via _aggregate_identity on a single-frame span): a NULL threshold
            # (uncalibrated model) or a match beyond the cutoff degrades to
            # "unknown", never a confident name. `identity` is None when no model is
            # active or the frame has no embeddable identification row for it.
            threshold = model["threshold"] if model is not None else None
            for f in out:
                pair = ident_by_id.get(f["id"])
                if pair is None:
                    f["identity"] = None
                else:
                    agg = self._aggregate_identity(
                        [pair], threshold, cat_names, cat_residents
                    )
                    f["identity"] = self._frame_identity(agg)
        return out

    def sample_frames_by_interval(
        self, since_id: "int | None", until_id: "int | None", interval_ms: int
    ) -> "list[dict]":
        """One frame per ``interval_ms`` of wall-clock ``recv_ts`` across the window, id ASC.

        The density viewer's TRUE "X per minute / per hour" rate: unlike
        ``sample_frames`` (which decimates by frame index and so only tracks a time
        rate when capture is uniform), this buckets the window's frames into fixed
        ``interval_ms`` recv_ts intervals and returns the EARLIEST frame in each
        non-empty bucket — so the result is ~one frame per interval regardless of
        the capture fps, of how wide the (mostly-empty) clock window is, or of gaps
        where the collector was stopped. Empty intervals simply yield no thumbnail.

        ``interval_ms`` is the requested spacing (e.g. 60000 for 1/min, 30000 for
        2/min, 3600000 for 1/hour); it is raised if needed so the number of buckets
        can't exceed ``_MAX_SAMPLE`` (a very fine rate over a very wide window can't
        return tens of thousands of thumbs). Buckets are measured from the window's
        first ``recv_ts``. Each row is ``{"id", "recv_ts", "url"}``; empty list when
        the window matches no frame.
        """
        interval_ms = max(1, int(interval_ms))
        frags, params = _range_bounds("id", since_id, until_id)
        clause = (" WHERE " + " AND ".join(frags)) if frags else ""
        with self._lock:
            mn, _mx, matched = self._conn.execute(
                "SELECT MIN(recv_ts), MAX(recv_ts), COUNT(*) FROM frames" + clause, params
            ).fetchone()
            if not matched:
                return []
            mn, mx = int(mn), int(_mx)
            # Raise the interval if a finer one would bucket into more than
            # _MAX_SAMPLE thumbnails (span/interval buckets). +1 so a single-instant
            # window still asks for at least one bucket-width.
            floor_interval = max(1, math.ceil((mx - mn + 1) / _MAX_SAMPLE))
            interval_ms = max(interval_ms, floor_interval)
            rows = self._conn.execute(
                "SELECT id, recv_ts FROM ("
                "  SELECT id, recv_ts,"
                "    ROW_NUMBER() OVER (PARTITION BY (recv_ts - ?) / ? ORDER BY recv_ts ASC, id ASC) AS rn"
                "  FROM frames" + clause +
                ") WHERE rn = 1 ORDER BY id ASC",
                [mn, interval_ms] + params,
            ).fetchall()
        return [{"id": int(r[0]), "recv_ts": r[1], "url": f"/media/{int(r[0])}"} for r in rows]

    # --- Analysis layer -----------------------------------------------------
    #
    # Offline-oracle verdicts *about* stored frames (see the motion-gate-oracles
    # spec). The store deliberately knows nothing of the analysis package: these
    # methods take and return raw values (bool/float/dict), never an
    # AnalysisResult, so the dependency points one way (runner → store) and the
    # store stays importable without the heavy CV/ML deps. Every op still goes
    # through the single connection + single lock, exactly like the frames path.
    #
    # The iterators are the exception to "hold the lock for the whole op": a sweep
    # over the store is long, and inference between rows is slow and must run
    # UNLOCKED so the always-on collector keeps writing `frames`. So they fetch
    # one keyset batch under the lock, RELEASE it, then yield that batch's rows;
    # keyseting on ``id`` (not OFFSET) makes them correct across the concurrent
    # inserts and evictions that happen while a batch is being consumed.

    def write_analysis(
        self, frame_id: int, analyzer: str, verdict: bool, score: "float | None", detail: "dict | None"
    ) -> None:
        """Record one oracle verdict for a frame; idempotent per (frame, analyzer).

        INSERT OR REPLACE keyed on the primary key, so a re-run of the same
        analyzer over the same frame overwrites its prior verdict rather than
        erroring or duplicating — which is what lets a windowed sweep revisit
        every frame and a stateless sweep resume without special-casing done rows.
        ``detail`` is JSON-serialized (NULL when None); ``ran_at`` is the compute
        wall clock in epoch ms, the same axis ``recv_ts`` uses.
        """
        detail_text = json.dumps(detail) if detail is not None else None
        with self._lock:
            # Guard against a race with the collector's eviction: a sweep lists a
            # frame, releases the lock, decodes+infers slowly, then writes here —
            # meanwhile ``_evict_locked`` may have dropped that oldest frame. INSERT
            # only if the frames row still exists (INSERT ... SELECT ... WHERE
            # EXISTS), so a verdict can never outlive its frame — the orphan row the
            # schema comment forbids. If the frame is gone the verdict is simply
            # dropped; it describes a frame that no longer exists.
            self._conn.execute(
                "INSERT OR REPLACE INTO analysis (frame_id, analyzer, verdict, score, detail, ran_at)"
                " SELECT ?, ?, ?, ?, ?, ? WHERE EXISTS (SELECT 1 FROM frames WHERE id = ?)",
                (
                    int(frame_id),
                    analyzer,
                    1 if verdict else 0,
                    float(score) if score is not None else None,
                    detail_text,
                    int(time.time() * 1000),
                    int(frame_id),
                ),
            )
            # A verdict landing in a day changes its calendar coverage count.
            self._calendar_invalidate_locked(frame_id, frame_id)
            self._conn.commit()

    def write_analysis_batch(self, rows: "list[tuple[int, str, bool, float | None, dict | None]]") -> None:
        """Record many oracle verdicts at once; one lock hold, one commit.

        The batched sibling of ``write_analysis`` for the stateless sweep's
        prefetch/batch path (see the yolo-sweep-throughput spec). ``rows`` is a
        list of ``(frame_id, analyzer, verdict, score, detail)`` tuples — the exact
        argument order of ``write_analysis``, and a CONTRACT the runner builds to.
        Each ``detail`` is JSON-serialized (NULL when None); ``ran_at`` is the
        compute wall clock in epoch ms (same axis as ``write_analysis`` and
        ``recv_ts``). Under a SINGLE lock hold it runs ONE ``executemany`` of the
        IDENTICAL INSERT OR REPLACE guard ``write_analysis`` uses, then ONE
        ``commit`` — so it preserves both idempotency (INSERT OR REPLACE on the
        (frame_id, analyzer) key) and the eviction guard (WHERE EXISTS on the
        frames row, so a verdict can never outlive its frame). Empty ``rows`` is a
        no-op — no commit, no error.
        """
        if not rows:
            return
        ran_at = int(time.time() * 1000)
        params = [
            (
                int(frame_id),
                analyzer,
                1 if verdict else 0,
                float(score) if score is not None else None,
                json.dumps(detail) if detail is not None else None,
                ran_at,
                int(frame_id),
            )
            for frame_id, analyzer, verdict, score, detail in rows
        ]
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO analysis (frame_id, analyzer, verdict, score, detail, ran_at)"
                " SELECT ?, ?, ?, ?, ?, ? WHERE EXISTS (SELECT 1 FROM frames WHERE id = ?)",
                params,
            )
            # ONE invalidation for the batch's whole id envelope, not one per row. The
            # cache is keyed by day span, so an envelope wider than the rows actually
            # written can only over-invalidate (a day recomputed needlessly), never
            # under-invalidate — and a sweep batch is contiguous anyway.
            ids = [int(row[0]) for row in rows]
            self._calendar_invalidate_locked(min(ids), max(ids))
            self._conn.commit()

    def close(self) -> None:
        """Checkpoint the WAL and close the connection; safe to call once at shutdown.

        ``PRAGMA wal_checkpoint(TRUNCATE)`` flushes the WAL back into the main DB
        file and truncates the ``-wal`` sidecar, bounding the orphan-file exposure
        the ``__init__`` PRAGMA note describes (only frames committed since the
        last checkpoint are at risk on a hard power loss). Idempotent: a second
        call after the connection is closed swallows the resulting error, so wiring
        it to the app's shutdown hook can never itself raise.
        """
        with self._lock:
            try:
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                self._conn.close()
            except sqlite3.Error:
                pass

    def iter_unanalyzed(
        self,
        analyzer: str,
        batch: int = 512,
        since_id: "int | None" = None,
        until_id: "int | None" = None,
        motion_only: bool = False,
    ):
        """Yield ``(frame_id, abs_path)`` for frames lacking a verdict for ``analyzer``.

        Oldest-first (id ASC), the driver for a STATELESS sweep (e.g. YOLO): a
        LEFT JOIN with ``analysis.frame_id IS NULL`` skips already-done frames, so
        a re-run resumes cheaply and only pays for new work. Fetched in keyset
        batches (``f.id > last``, lock acquired per batch, rows yielded outside the
        lock) so inference between rows never blocks the collector. Because it
        advances by ascending id, frames the sweep verdicts mid-iteration simply
        fall behind the cursor — no infinite loop, no re-yield.

        ``until_id`` caps the sweep to frames present when it started (``f.id <=
        until_id``): paired with the same cap on ``count_unanalyzed``, it keeps the
        progress denominator honest — frames the collector inserts mid-sweep are
        out of scope for this pass (the next sweep picks them up) rather than
        pushing ``done`` past ``total``. ``since_id`` is the symmetric floor
        (``f.id >= since_id``) that scopes the sweep to a group's window; both
        ``None`` sweeps the whole store exactly as before.

        ``motion_only`` (opt-in, default off) additionally restricts the sweep to
        ``frames.motion = 1`` — the tight/fast path the Activity "Analyze" button
        uses: at continuous ~5 fps capture the non-motion frames are the vast
        majority, so a motion-only re-detect over a visit window costs a fraction of
        a full sweep. Off, every frame is a candidate exactly as before.
        """
        last_id = 0
        range_frags, range_params = _range_bounds("f.id", since_id, until_id)
        range_sql = "".join(" AND " + frag for frag in range_frags)
        motion_sql = " AND f.motion = 1" if motion_only else ""
        while True:
            params: list = [analyzer, last_id] + range_params + [int(batch)]
            with self._lock:
                rows = self._conn.execute(
                    "SELECT f.id, f.path FROM frames f"
                    " LEFT JOIN analysis a ON a.frame_id = f.id AND a.analyzer = ?"
                    " WHERE a.frame_id IS NULL AND f.id > ?" + range_sql + motion_sql +
                    " ORDER BY f.id ASC LIMIT ?",
                    params,
                ).fetchall()
            if not rows:
                return
            for row_id, rel_path in rows:
                yield int(row_id), os.path.join(self._media_root, native_relpath(rel_path))
            last_id = rows[-1][0]

    def iter_time_order(self, batch: int = 512, since_id: "int | None" = None, until_id: "int | None" = None):
        """Yield ``(frame_id, abs_path)`` for EVERY frame, oldest-first (id ASC).

        The driver for a WINDOWED sweep (e.g. BSUV), which must see frames in
        strict time order to keep its rolling recent-background window contiguous
        — hence it revisits every frame each run rather than skipping done work.
        Same keyset-per-batch, yield-outside-the-lock discipline as
        ``iter_unanalyzed`` so a long sweep never starves the collector.
        ``until_id`` caps the pass to frames present at start (see
        ``iter_unanalyzed``), keeping ``done`` bounded by the snapshot ``total``;
        ``since_id`` is the symmetric floor (``id >= since_id``) that scopes a
        windowed re-run to a group's window. Both ``None`` sweeps the whole store
        exactly as before.
        """
        last_id = 0
        range_frags, range_params = _range_bounds("id", since_id, until_id)
        range_sql = "".join(" AND " + frag for frag in range_frags)
        while True:
            params: list = [last_id] + range_params + [int(batch)]
            with self._lock:
                rows = self._conn.execute(
                    "SELECT id, path FROM frames WHERE id > ?" + range_sql + " ORDER BY id ASC LIMIT ?",
                    params,
                ).fetchall()
            if not rows:
                return
            for row_id, rel_path in rows:
                yield int(row_id), os.path.join(self._media_root, native_relpath(rel_path))
            last_id = rows[-1][0]

    def recent_before(self, frame_id: int, n: int) -> "list[str]":
        """Absolute paths of the ``n`` frames just before ``frame_id`` in time order.

        Returned in CHRONOLOGICAL (ascending id) order, so a windowed analyzer can
        replay them to prime its recent-background window on (re)start instead of
        cold-starting at the resume point. Queried ``id DESC LIMIT n`` (the newest
        preceding frames) then reversed into chronological order for replay.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT path FROM frames WHERE id < ? ORDER BY id DESC LIMIT ?",
                (int(frame_id), int(n)),
            ).fetchall()
        return [os.path.join(self._media_root, native_relpath(rel_path)) for (rel_path,) in reversed(rows)]

    def recent_before_rows(self, frame_id: int, n: int) -> "list[dict]":
        """The ``n`` frames just before ``frame_id`` as ``{id, recv_ts, url}`` dicts.

        The row-shaped sibling of ``recent_before`` (which returns bare filesystem
        paths for a windowed analyzer's warm-start): the visit inbox's filmstrip
        needs frame ids → ``/media/{id}`` URLs to show the gate's warm-up context
        (a few frames preceding the visit). Returned in CHRONOLOGICAL (id ASC)
        order — queried ``id DESC LIMIT n`` (the newest preceding frames), then
        reversed for replay order.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, recv_ts FROM frames WHERE id < ? ORDER BY id DESC LIMIT ?",
                (int(frame_id), int(n)),
            ).fetchall()
        return [
            {"id": int(r[0]), "recv_ts": r[1], "url": f"/media/{int(r[0])}"}
            for r in reversed(rows)
        ]

    def count_unanalyzed(
        self,
        analyzer: str,
        since_id: "int | None" = None,
        until_id: "int | None" = None,
        motion_only: bool = False,
    ) -> int:
        """Count of frames with no verdict for ``analyzer`` — a stateless sweep's TODO.

        ``until_id`` caps to frames present at sweep start (``f.id <= until_id``),
        matching ``iter_unanalyzed``'s cap so this count is the true denominator
        for exactly the frames that pass will visit; ``since_id`` (``f.id >=
        since_id``) is the symmetric floor for a scoped sweep. Both ``None`` counts
        the whole store's un-analyzed frames exactly as before. ``motion_only`` mirrors
        ``iter_unanalyzed``'s opt-in ``frames.motion = 1`` restriction so the progress
        denominator matches exactly what a motion-only pass will visit.
        """
        range_frags, range_params = _range_bounds("f.id", since_id, until_id)
        range_sql = "".join(" AND " + frag for frag in range_frags)
        motion_sql = " AND f.motion = 1" if motion_only else ""
        params: list = [analyzer] + range_params
        with self._lock:
            (count,) = self._conn.execute(
                "SELECT COUNT(*) FROM frames f"
                " LEFT JOIN analysis a ON a.frame_id = f.id AND a.analyzer = ?"
                " WHERE a.frame_id IS NULL" + range_sql + motion_sql,
                params,
            ).fetchone()
        return int(count)

    def latest_id(self) -> int:
        """Largest frame row id currently stored, or 0 when empty.

        A sweep snapshots this at start and caps its iteration + count to it, so
        concurrent collector inserts during a long pass can't overrun the progress
        denominator (see ``iter_unanalyzed``'s ``until_id``).
        """
        with self._lock:
            (mx,) = self._conn.execute("SELECT COALESCE(MAX(id), 0) FROM frames").fetchone()
        return int(mx)

    def activity_signal(self) -> dict:
        """A cheap fingerprint of the user-facing feed, for the SSE change-push.

        Returns ``{motion_id, ident_rev, model_id, alarm_rev}`` — four counters that move
        exactly when the Activity feed's CONTENT could change, so the events-stream
        endpoint pushes a "refetch" nudge only on a real change instead of every tick:

        - ``motion_id`` = ``MAX(frames.id)`` over motion frames → bumps when a NEW
          motion frame is stored (a new door event, or a new frame of an ongoing one).
          Scoped to the id, not ``recv_ts``/``COUNT``, so eviction of old motion frames
          (the smallest ids) never lowers it — no spurious nudge on the eviction path.
          The collector saves EVERY frame continuously, so a whole-store "newest frame"
          signal would change every tick; motion-scoping is what makes the push
          motion-driven, not capture-driven.
        - ``ident_rev`` = ``MAX(rowid)`` over identifications → bumps when the live or
          manual identify pass writes a new match, i.e. a recent event gets NAMED after
          the fact (its frames already moved ``motion_id`` when they arrived).
        - ``model_id`` = the active model version's id → bumps on a promotion/rollback,
          which re-names every event.
        - ``alarm_rev`` = ``COUNT(*) + COUNT(end_ts)`` over alarm episodes (``actions``
          rows with ``mode='on'``) → moves once when an episode opens and once when it
          closes, so a feed whose cat has left stops reading "Sounding now" without a
          manual reload. Twice per alarm — unlike a verdict counter (changelog 285), which
          the always-on oracle would move every tick. ``actions`` rows are never deleted
          (the log survives Clear and eviction), so it never moves backwards.
        """
        with self._lock:
            motion_id, ident_rev, model_id, alarm_rev = self._conn.execute(
                "SELECT"
                " (SELECT COALESCE(MAX(id), 0) FROM frames WHERE motion = 1),"
                " (SELECT COALESCE(MAX(rowid), 0) FROM identifications),"
                " (SELECT COALESCE(MAX(id), 0) FROM model_versions WHERE status = 'active'),"
                " (SELECT COUNT(*) + COUNT(end_ts) FROM actions WHERE mode = 'on')"
            ).fetchone()
        return {
            "motion_id": int(motion_id),
            "ident_rev": int(ident_rev),
            "model_id": int(model_id),
            "alarm_rev": int(alarm_rev),
        }

    def analysis_summary(self, analyzer: str) -> dict:
        """``{analyzed, present}`` verdict counts for ``analyzer`` — coverage/progress.

        ``analyzed`` is the number of verdict rows; ``present`` is how many say the
        subject is present (SUM over the 0/1 verdict, COALESCE'd so an
        never-analyzed analyzer reports 0 rather than None).
        """
        with self._lock:
            analyzed, present = self._conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(verdict), 0) FROM analysis WHERE analyzer = ?",
                (analyzer,),
            ).fetchone()
        return {"analyzed": int(analyzed), "present": int(present)}

    def analysis_coverage(
        self, analyzer: str, since_id: "int | None" = None, until_id: "int | None" = None
    ) -> dict:
        """``{total, analyzed, present}`` for ``analyzer`` over an id WINDOW.

        Unlike ``analysis_summary`` (whole-store verdict counts), this scopes to
        ``[since_id, until_id]`` and reports the counts against the window's frame
        ``total`` — so the UI can show what a bucket-scoped sweep will actually
        cover ("0/356 analyzed in this bucket") instead of whole-store numbers.
        ``total`` = frames in the window; ``analyzed`` = those carrying a verdict
        for ``analyzer``; ``present`` = those whose verdict says the subject is
        present. One LEFT JOIN pass (a frame with no verdict contributes to
        ``total`` only). Both bounds ``None`` = the whole store.
        """
        frags, params = _range_bounds("f.id", since_id, until_id)
        where = (" WHERE " + " AND ".join(frags)) if frags else ""
        with self._lock:
            total, analyzed, present = self._conn.execute(
                "SELECT COUNT(*),"
                " COALESCE(SUM(CASE WHEN a.frame_id IS NOT NULL THEN 1 ELSE 0 END), 0),"
                " COALESCE(SUM(CASE WHEN a.verdict = 1 THEN 1 ELSE 0 END), 0)"
                " FROM frames f"
                " LEFT JOIN analysis a ON a.frame_id = f.id AND a.analyzer = ?"
                + where,
                [analyzer] + params,
            ).fetchone()
        return {"total": int(total), "analyzed": int(analyzed), "present": int(present)}

    def _calendar_invalidate_locked(self, lo: int, hi: int) -> None:
        """Drop cached calendar days whose id span intersects ``[lo, hi]``.

        Called by the mutations whose effect is expressible as an id range: a frame
        delete (``_delete_frame_locked`` — changes both the day's frame count and, via
        the analysis cascade, its coverage) and every ``analysis`` write or clear. A
        frame INSERT is the one that is not, since its id is above every existing span;
        that goes through ``_calendar_invalidate_day_locked`` instead.

        Caller holds the lock and COMMITS; this rides the caller's transaction rather
        than opening its own, for the same two reasons ``_evict_locked``'s frontier
        write does (changelog 305): ``self._lock`` is not reentrant, and landing the
        invalidation in the same transaction as the rows it describes is what stops the
        two diverging when the caller rolls back.

        Intersection, not containment: an analysis sweep's ``[lo, hi]`` and a day's
        ``[since_id, until_id]`` overlap partially all the time (a sweep chunk straddles
        midnight), and any overlap at all makes that day's count stale.
        """
        self._conn.execute(
            "DELETE FROM calendar_days WHERE since_id <= ? AND until_id >= ?",
            (int(hi), int(lo)),
        )

    def _calendar_invalidate_day_locked(self, recv_ts: int) -> None:
        """Drop the cached calendar day that ``recv_ts`` falls in. For frame INSERTS.

        A new frame's id is above every existing day's ``until_id``, so the id-span
        predicate ``_calendar_invalidate_locked`` uses cannot see it — the day it
        LENGTHENS is matched by timestamp instead. ``day_ms`` is that day's local
        midnight, so ``[day_ms, day_ms + _DAY_MS)`` is its extent under whatever offset
        the row was computed for, and the test is exact for all of them at once.

        This is why no day needs to be excluded from the memo on the grounds that it is
        still being written to: while the collector runs, the current day is invalidated
        ~10x/s and so is simply always recomputed, and once collection stops it memoizes
        like any other. Caller holds the lock and commits (see the sibling above).
        """
        self._conn.execute(
            "DELETE FROM calendar_days WHERE ? >= day_ms AND ? < day_ms + ?",
            (int(recv_ts), int(recv_ts), _DAY_MS),
        )

    def tuning_calendar(
        self, since_ts: int, until_ts: int, tz_offset_ms: int, analyzers: "tuple[str, ...]"
    ) -> "list[dict]":
        """Per LOCAL-day aggregates over ``recv_ts`` in ``[since_ts, until_ts]``.

        Backs the Motion-tuning calendar/day-picker. Buckets frames by local day —
        ``day = (recv_ts + tz_offset_ms) // 86_400_000`` — so a single caller-supplied
        offset (the browser's) defines the day boundaries; a fixed offset can misplace
        frames within ~1 h of a midnight across a DST change inside the window, which
        is acceptable for an overview. One dict per day that HAS frames::

            {day_ms, since_id, until_id, frames, events, analyzed: {name: count, ...}}

        ``day_ms`` is that local midnight as an epoch-ms instant (round-trips to the
        same browser-local date). ``events`` counts motion-frame clusters
        (``_VISIT_GAP_MS`` gap, by cluster-START day) — the SAME clustering the
        activity feed uses, but UNCAPPED. ``analyzed[name]`` = frames in the day
        carrying a verdict for that analyzer (the sweep-coverage numerator; the
        denominator is ``frames``).

        **Every number here is a property of the DAY, not of the requested window** —
        which is what makes a day memoizable at all. The event pass therefore looks
        ``_VISIT_GAP_MS`` back past local midnight for a cluster's predecessor rather
        than treating the window edge as a cluster boundary, so a visit straddling
        midnight is counted once, on the day it started, however the window is asked for.

        Cost + concurrency: every pass is served by a COVERING index and touches no
        table row — the frame count/id-span and event passes off ``idx_frames_recv_ts``
        / ``idx_frames_motion_recv``, the coverage pass off ``analysis``'s
        ``(frame_id, analyzer)`` PK. But each scans O(day) index entries, and counting
        a fully-swept 4-week window exactly means walking every one of them: measured
        11.3 s on a 6M-frame / 16.2M-verdict replica (of which 10.1 s was coverage
        alone), and growing with the store. So the passes run on their OWN short-lived
        connection, NOT ``self._conn`` under ``self._lock`` — WAL lets them read the
        committed snapshot while the collector writes, so a scan can't stall inserts
        (entries 102-105) — and each completed day is MEMOIZED in ``calendar_days``.

        What is and isn't memoized, and why:

        - A day only PARTLY inside ``[since_ts, until_ts]`` is not, since its numbers
          would then describe the window rather than the day. Nothing else is excluded:
          every mutation that can move a day's numbers invalidates it — frame inserts by
          day (``_calendar_invalidate_day_locked``), frame deletes and every ``analysis``
          write or clear by id span (``_calendar_invalidate_locked``).
        - So while the collector runs, the CURRENT day is invalidated ~10x/s and is in
          practice always recomputed. That is the intended cost, not an exclusion: when
          collection stops, it memoizes like every other day and the whole calendar is
          served from the memo.
        - A memoized row is used only when it covers every requested analyzer, so
          adding one to the caller's set recomputes rather than reporting it as zero.

        The write protocol is what keeps a stale count from being memoized. A day's row
        is INSERTED pending — carrying an id span wide enough to cover the whole day —
        before the slow passes run, and filled in afterwards by an ``UPDATE`` guarded on
        its token. Any mutation to that span meanwhile deletes the placeholder (see
        ``_calendar_invalidate_locked``), so the fill-in matches nothing and the day is
        simply recomputed next call. Nothing reads a pending row.
        """
        off, s, u = int(tz_offset_ms), int(since_ts), int(until_ts)
        if s > u:
            return []
        want = tuple(analyzers)
        out: "dict[int, dict]" = {}
        # One compute at a time: two tabs opening the page would otherwise each pay the
        # same multi-second scan for the same numbers. The second waits, then hits the memo.
        with self._cal_lock:
            conn = sqlite3.connect(self._db_path, check_same_thread=False)
            conn.execute("PRAGMA busy_timeout = 5000")
            try:
                first_day, last_day = (s + off) // _DAY_MS, (u + off) // _DAY_MS
                self._calendar_prune(first_day, last_day)
                for day in range(first_day, last_day + 1):
                    # Re-read per day, NOT once up front: computing a day takes seconds,
                    # and an invalidation landing on an already-read day during that time
                    # would otherwise be invisible to this call, which would then serve
                    # the numbers the mutation just falsified. A point lookup on the PK.
                    memo = self._calendar_read_day(day, off, want)
                    if memo is not None:
                        out[day] = memo
                        continue
                    day_lo, day_hi = day * _DAY_MS - off, (day + 1) * _DAY_MS - off - 1
                    ts_lo, ts_hi = max(day_lo, s), min(day_hi, u)
                    span = self._calendar_day_span(conn, ts_lo, ts_hi)
                    if span is None:
                        continue  # no frames that day — two seeks, no scan, no row
                    # A day the WINDOW clips is not memoized: its numbers would then
                    # describe the request rather than the day, and the memo is keyed by
                    # day alone. Nothing else is excluded — every mutation that can move
                    # a day has an invalidation hook.
                    token = os.urandom(8).hex() if day_lo >= s and day_hi <= u else None
                    if token is not None:
                        # Reserve BEFORE the slow passes, with the seek-derived span (a
                        # superset of the day's live ids) so any mutation to the day
                        # during them can find and delete this placeholder.
                        self._calendar_reserve(day, off, span[0], span[1], token)
                    row = self._calendar_compute(conn, day, off, ts_lo, ts_hi, want)
                    if row is None:
                        continue
                    out[day] = row
                    # Memoize only if the ids actually COUNTED lie inside the ids that
                    # were reserved — otherwise a mutation to the difference would have
                    # missed the placeholder, and this row could be stale on arrival.
                    # They coincide unless `recv_ts` stepped backwards (assumed
                    # non-decreasing with `id`, never enforced — entry 278), which is
                    # exactly when the seek-derived span stops being a superset. Declining
                    # to cache costs one recompute; caching here would persist a wrong
                    # count with nothing left to correct it.
                    if token is not None and span[0] <= row["since_id"] and row["until_id"] <= span[1]:
                        self._calendar_store(day, off, row, token)
            finally:
                conn.close()
        return [out[k] for k in sorted(out)]

    def _calendar_day_span(
        self, conn: "sqlite3.Connection", ts_lo: int, ts_hi: int
    ) -> "tuple[int, int] | None":
        """Id span covering ``[ts_lo, ts_hi]``, or ``None`` when it holds no frame.

        Two O(log n) seeks on ``idx_frames_recv_ts``, no scan — which is also how an
        EMPTY day is settled here for free, where the old whole-window ``GROUP BY``
        had to scan to discover the same thing.

        The span is deliberately a SUPERSET of the ids actually in the range: the upper
        bound is one below the first frame after ``ts_hi`` (or ``_MAX_ROWID`` when there
        is none), so an evicted tail leaves it wider rather than shorter. It is used
        only to make the pending row catch invalidations, where wider is the safe
        direction; the span REPORTED for the day is the exact MIN/MAX ``_calendar_compute``
        reads.
        """
        first = conn.execute(
            "SELECT id, recv_ts FROM frames WHERE recv_ts >= ? ORDER BY recv_ts LIMIT 1",
            (int(ts_lo),),
        ).fetchone()
        if first is None or int(first[1]) > int(ts_hi):
            return None
        after = conn.execute(
            "SELECT id FROM frames WHERE recv_ts > ? ORDER BY recv_ts LIMIT 1",
            (int(ts_hi),),
        ).fetchone()
        return (int(first[0]), (int(after[0]) - 1) if after is not None else _MAX_ROWID)

    def _calendar_compute(
        self,
        conn: "sqlite3.Connection",
        day: int,
        off: int,
        ts_lo: int,
        ts_hi: int,
        want: "tuple[str, ...]",
    ) -> "dict | None":
        """The three scans behind one calendar day. Reader connection; no lock held."""
        frames, since_id, until_id = conn.execute(
            "SELECT COUNT(*), MIN(id), MAX(id) FROM frames WHERE recv_ts BETWEEN ? AND ?",
            (ts_lo, ts_hi),
        ).fetchone()
        if not frames:
            return None
        # Motion-cluster (event) count. A cluster begins at a motion frame whose
        # predecessor is > _VISIT_GAP_MS earlier; it is counted on its OWN (start) day,
        # matching events()'s start_ts bucketing. The scan reaches _VISIT_GAP_MS BEFORE
        # the day so a cluster running over midnight finds its predecessor and is not
        # double-counted — the day boundary is not a cluster boundary. Index-served over
        # idx_frames_motion_recv; only recv_ts is touched.
        (events,) = conn.execute(
            "SELECT COALESCE(SUM(CASE WHEN recv_ts >= ?"
            "                          AND (prev IS NULL OR recv_ts - prev > ?)"
            "                         THEN 1 ELSE 0 END), 0)"
            " FROM (SELECT recv_ts, LAG(recv_ts) OVER (ORDER BY recv_ts, id) AS prev"
            "       FROM frames WHERE motion = 1 AND recv_ts BETWEEN ? AND ?)",
            (ts_lo, _VISIT_GAP_MS, ts_lo - _VISIT_GAP_MS, ts_hi),
        ).fetchone()
        analyzed = {a: 0 for a in want}
        if want:
            # Per-analyzer sweep coverage, counted over the day's OWN id span — NOT by
            # joining `frames` for each verdict's recv_ts. Equivalent because `recv_ts`
            # is non-decreasing with `id` (frames are added in receive order — the same
            # invariant `resolve_ts_range` relies on), so a day's frames occupy one
            # contiguous id block, and because `analysis` cascade-deletes with its frame,
            # so no orphan verdict can be counted into a day.
            #
            # That invariant is ASSUMED, not enforced: the collector stamps `recv_ts`
            # from the wall clock, so a backward step across a local midnight makes two
            # days' spans overlap and the earlier day counts the later one's verdicts
            # too. It fails LOUDLY and in one direction only — a day reads
            # `analyzed > frames`, i.e. coverage above 100% — never as a silent
            # under-report. Left unguarded deliberately: clamping to the next day's first
            # id regresses the OPPOSITE skew into a fully-swept day reading 0%, and only
            # the join this replaced is actually immune. See CHANGELOG 277.
            #
            # Conditional SUMs rather than `GROUP BY analyzer`: with no analyzer
            # predicate at all there is nothing for the planner to mis-choose, so this
            # cannot regress into the `idx_analysis_analyzer_verdict` scan that the
            # `+analyzer` hint had to fend off (entries 229/265/276/307 — measured 45x
            # worse here when the hint was dropped from the GROUP BY form), and it drops
            # the temp b-tree that form needed. Same rows visited either way; measured
            # 10.1 s -> 8.0 s over 16.2M verdicts.
            sums = ", ".join("COALESCE(SUM(analyzer = ?), 0)" for _ in want)
            counts = conn.execute(
                f"SELECT {sums} FROM analysis WHERE frame_id BETWEEN ? AND ?",
                list(want) + [int(since_id), int(until_id)],
            ).fetchone()
            analyzed = {a: int(c) for a, c in zip(want, counts)}
        return {
            "day_ms": day * _DAY_MS - off,
            "since_id": int(since_id),
            "until_id": int(until_id),
            "frames": int(frames),
            "events": int(events),
            "analyzed": analyzed,
        }

    def _calendar_prune(self, first_day: int, last_day: int) -> None:
        """Drop memo rows outside the reachable window, in BOTH directions.

        The calendar window rolls forward, so days below it are never read again; days
        ABOVE it accumulate the same way whenever an older window is requested, and the
        row key includes ``tz_offset_ms`` while this does not — so one DST flip would
        otherwise leave a full parallel set for the same days. Bounding the table is what
        keeps the invalidation DELETE, which scans it on every frame insert and delete, a
        few microseconds.

        Reads before it writes: a fully memoized call would otherwise open a write
        transaction and commit on the SHARED connection to delete nothing, which is
        exactly the traffic ``tuning_calendar`` moved off that connection.
        """
        lo, hi = first_day - _CAL_KEEP_DAYS, last_day + _CAL_KEEP_DAYS
        with self._lock:
            if self._conn.execute(
                "SELECT 1 FROM calendar_days WHERE day < ? OR day > ? LIMIT 1", (lo, hi)
            ).fetchone() is None:
                return
            self._conn.execute("DELETE FROM calendar_days WHERE day < ? OR day > ?", (lo, hi))
            self._conn.commit()

    def _calendar_read_day(self, day: int, off: int, want: "tuple[str, ...]") -> "dict | None":
        """One memoized day, or ``None`` if it must be recomputed.

        Skips pending rows (a compute in flight, or one abandoned by a crash — neither
        is a result) and rows from an older ``_CAL_CACHE_VERSION``. A row whose
        ``analyzed`` lacks an analyzer the caller asked for is skipped too, so
        registering a new one recomputes the day instead of reporting it as swept 0%.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT day_ms, since_id, until_id, frames, events, analyzed"
                " FROM calendar_days"
                " WHERE tz_offset_ms = ? AND day = ? AND pending = 0 AND version = ?",
                (off, day, _CAL_CACHE_VERSION),
            ).fetchone()
        if row is None:
            return None
        day_ms, since_id, until_id, frames, events, analyzed = row
        try:
            counts = json.loads(analyzed)
        except (TypeError, ValueError):
            return None
        if not all(a in counts for a in want):
            return None
        return {
            "day_ms": int(day_ms),
            "since_id": int(since_id),
            "until_id": int(until_id),
            "frames": int(frames),
            "events": int(events),
            "analyzed": {a: int(counts[a]) for a in want},
        }

    def _calendar_reserve(self, day: int, off: int, lo: int, hi: int, token: str) -> None:
        """Insert the pending row that guards one day's compute. See ``tuning_calendar``.

        It carries its REAL ``day_ms`` and a day-covering id span, not placeholder
        values, because those two columns are exactly what the invalidation predicates
        match on — a pending row that no mutation can find would guard nothing.
        """
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO calendar_days (tz_offset_ms, day, day_ms,"
                " since_id, until_id, frames, events, analyzed, version, pending, token)"
                " VALUES (?, ?, ?, ?, ?, 0, 0, '{}', ?, 1, ?)",
                (off, day, day * _DAY_MS - off, int(lo), int(hi), _CAL_CACHE_VERSION, token),
            )
            self._conn.commit()

    def _calendar_store(self, day: int, off: int, row: dict, token: str) -> None:
        """Fill in the reserved row — or match nothing, if it was invalidated meanwhile."""
        with self._lock:
            self._conn.execute(
                "UPDATE calendar_days SET day_ms = ?, since_id = ?, until_id = ?,"
                " frames = ?, events = ?, analyzed = ?, pending = 0, token = NULL"
                " WHERE tz_offset_ms = ? AND day = ? AND pending = 1 AND token = ?",
                (
                    row["day_ms"],
                    row["since_id"],
                    row["until_id"],
                    row["frames"],
                    row["events"],
                    json.dumps(row["analyzed"]),
                    off,
                    day,
                    token,
                ),
            )
            self._conn.commit()

    def clear_analysis(
        self,
        analyzer: str,
        since_id: "int | None" = None,
        until_id: "int | None" = None,
        motion_only: bool = False,
    ) -> int:
        """Delete verdicts for ``analyzer``; return the rowcount.

        The reanalyze path: dropping prior rows makes the next sweep re-verdict
        the store (e.g. after swapping the model/threshold). Only this analyzer's
        rows go; other oracles' verdicts are untouched.

        ``since_id`` / ``until_id`` optionally restrict the delete to an inclusive
        ``frame_id`` range (``None`` = unbounded). A *scoped* reanalyze clears only
        the window's verdicts, so re-running an oracle (or a MOG2 slot) over one
        group re-verdicts just that window instead of discarding every verdict
        OUTSIDE it — the whole-store clear a scoped run does NOT want. Unscoped
        (both ``None``) it clears the analyzer's whole slot exactly as before.

        ``motion_only`` (opt-in) further restricts the delete to MOTION frames'
        verdicts, so a motion-only reanalyze (the Activity "Analyze" button) re-detects
        the visit's motion frames WITHOUT wiping the non-motion frames' verdicts a
        breadth sweep produced — the tight button must not degrade the store's wider
        coverage. Paired with ``iter_unanalyzed(motion_only=True)`` so cleared and
        re-visited frames are the same set.
        """
        range_frags, range_params = _range_bounds("frame_id", since_id, until_id)
        range_sql = "".join(" AND " + frag for frag in range_frags)
        # Motion scoping is enforced via the shared frames.motion flag: only rows whose
        # frame is a motion frame are cleared (the range on frame_id already bounds it).
        motion_sql = " AND frame_id IN (SELECT id FROM frames WHERE motion = 1)" if motion_only else ""
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM analysis WHERE analyzer = ?" + range_sql + motion_sql,
                [analyzer] + range_params,
            )
            # Dropping verdicts lowers a day's calendar coverage, so the memo must go
            # with them. An unscoped clear passes the whole id axis, which drops every
            # cached day — correct, since it wiped the analyzer everywhere. This is the
            # one invalidation that can make a cached number read too HIGH if it were
            # missed, which is the direction that matters (entries 97/126/167).
            self._calendar_invalidate_locked(
                since_id if since_id is not None else 0,
                until_id if until_id is not None else _MAX_ROWID,
            )
            self._conn.commit()
            return cur.rowcount

    def query_disagreements(
        self,
        analyzer: str,
        mode: str,
        cursor: "str | None",
        limit: int,
        since_id: "int | None" = None,
        until_id: "int | None" = None,
    ):
        """Return ``(rows, next_cursor)`` for frames where MOG2 and ``analyzer`` disagree.

        The analysis analogue of ``query``'s "Missed?"/"False triggers" triage
        presets, and it honors the SAME keyset contract: newest-first on
        ``frames.id`` (``id DESC``), an OPAQUE token (the last id) the caller
        passes back as ``cursor`` (``None`` for the first page), and a ``None``
        ``next_cursor`` once a page is short. ``mode``:

        - ``missed`` → ``frames.motion = 0 AND analysis.verdict = 1`` — the edge
          gate stayed still but the oracle sees the subject: a genuine miss.
        - ``false``  → ``frames.motion = 1 AND analysis.verdict = 0`` — the gate
          fired but the oracle sees nothing: a false trigger.

        An unknown ``mode`` raises ValueError, mirroring ``query``'s handling of a
        bad ``motion``/``order``. The INNER JOIN restricts the result to analyzed
        frames only. Each row is exactly what ``_row_to_dict`` produces plus a
        ``score`` key carrying the oracle's ``analysis.score``. ``since_id`` /
        ``until_id`` are the same optional inclusive id-range scope as ``query``
        (``None`` = unbounded), so the disagreement view scopes to a group's
        window without touching the keyset paging.
        """
        if mode == "missed":
            disagree_clause = "f.motion = 0 AND a.verdict = 1"
        elif mode == "false":
            disagree_clause = "f.motion = 1 AND a.verdict = 0"
        else:
            raise ValueError(f"mode must be one of {_ALLOWED_DISAGREE}, got {mode!r}")

        where = [disagree_clause]
        # The analyzer binds the JOIN's ON (evaluated before WHERE), so it is the
        # first param; the optional cursor id, range bounds, and the limit follow,
        # in SQL order.
        params: list = [analyzer]
        if cursor is not None:
            where.append("f.id < ?")
            params.append(_parse_id_cursor(cursor))
        range_frags, range_params = _range_bounds("f.id", since_id, until_id)
        where.extend(range_frags)
        params.extend(range_params)
        params.append(int(limit))

        with self._lock:
            fetched = self._conn.execute(
                f"SELECT {_ROW_COLUMNS_F}, a.score FROM frames f"
                " JOIN analysis a ON a.frame_id = f.id AND a.analyzer = ?"
                f" WHERE {' AND '.join(where)} ORDER BY f.id DESC LIMIT ?",
                params,
            ).fetchall()

        # The trailing column is a.score; the leading ones match _ROW_COLUMNS, so
        # reuse _row_to_dict for the frame fields and attach score as the extra key.
        rows = [self._row_to_dict(r[:-1], score=r[-1]) for r in fetched]
        next_cursor = str(rows[-1]["id"]) if len(rows) == limit else None
        return rows, next_cursor

    # --- Corruption-review feed --------------------------------------------
    #
    # The corruption-review page's read layer (see the corruption-review-page
    # spec): a range-scoped, keyset-paged feed joining each frame to its persisted
    # ``corruption`` verdict AND its cat-oracle (``yolo``/``yolo-serial``) verdict,
    # plus a staleness count and a cat-coverage readout. Mirrors the analyzer-JOIN
    # in ``query_disagreements``; corruption stays a NON-registered analyzer, so it
    # is queried by the literal name and never enters the ANALYZER_NAMES paths.

    # The cat presence per frame across the two cat oracles: MAX(verdict) over
    # ``yolo``/``yolo-serial`` rows for a frame (1 iff either says present; 0 iff
    # covered-but-none; NULL iff neither oracle has swept the frame). One place so
    # the feed and the coverage readout can't drift. ``?, ?`` bind ``_CAT_ORACLES``.
    _CAT_SUBQUERY = (
        "SELECT frame_id, MAX(verdict) AS cat_verdict FROM analysis"
        " WHERE analyzer IN (?, ?) GROUP BY frame_id"
    )

    def corruption_feed(
        self,
        filter: str,
        cursor: "str | None",
        limit: int,
        since_id: "int | None" = None,
        until_id: "int | None" = None,
    ):
        """Return ``(rows, next_cursor)`` for the corruption-review feed over a window.

        Oldest-first on ``frames.id`` (``id ASC``) with the SAME opaque keyset
        contract as ``query`` / ``query_disagreements`` (token = last id; ``None``
        once a page is short). Each frame LEFT JOINs its ``corruption`` verdict and
        a MAX-over-cat-oracles presence, so an un-swept frame still appears (with
        ``corrupt``/``cat`` = ``None``) under the ``all`` filter.

        ``filter`` ∈ ``_ALLOWED_CORRUPT_FILTER``:

        - ``all`` — every frame in the window.
        - ``corrupt`` — only frames whose ``corruption`` verdict = 1.
        - ``corrupt-and-cat`` — the fail-non-safe danger set: ``corruption`` = 1
          AND a cat oracle verdict = 1. Operates over whatever cat verdicts exist,
          so an empty danger set means "none found so far" — the caller pairs it
          with ``cat_coverage`` to flag un-swept ranges (see the spec).

        An unknown ``filter`` raises ``ValueError`` (→ 400, like ``query``'s bad
        ``motion``/``order``). ``since_id``/``until_id`` are the usual optional
        inclusive id scope. Each row is ``_row_to_dict``'s frame fields plus
        ``corrupt`` (bool | None), ``reason`` (``"cast"``/``"line"``/None), and
        ``cat`` (bool | None — None = no cat oracle covered the frame).
        """
        if filter not in _ALLOWED_CORRUPT_FILTER:
            raise ValueError(
                f"filter must be one of {_ALLOWED_CORRUPT_FILTER}, got {filter!r}"
            )

        where: list = []
        if filter in ("corrupt", "corrupt-and-cat"):
            where.append("c.verdict = 1")
        if filter == "corrupt-and-cat":
            where.append("cat.cat_verdict = 1")

        # Param order follows the SQL TEXT order of the placeholders: the corruption
        # LEFT JOIN's ``c.analyzer = ?`` comes first, then the cat subquery's
        # ``IN (?, ?)``, then the optional cursor + range + limit.
        params: list = [_CORRUPTION_ANALYZER, _CAT_ORACLES[0], _CAT_ORACLES[1]]
        if cursor is not None:
            where.append("f.id > ?")  # oldest-first: page forward past the last id seen
            params.append(_parse_id_cursor(cursor))
        range_frags, range_params = _range_bounds("f.id", since_id, until_id)
        where.extend(range_frags)
        params.extend(range_params)
        params.append(int(limit))

        clause = (" WHERE " + " AND ".join(where)) if where else ""
        with self._lock:
            fetched = self._conn.execute(
                f"SELECT {_ROW_COLUMNS_F}, c.verdict, c.detail, cat.cat_verdict FROM frames f"
                " LEFT JOIN analysis c ON c.frame_id = f.id AND c.analyzer = ?"
                f" LEFT JOIN ({self._CAT_SUBQUERY}) cat ON cat.frame_id = f.id"
                f"{clause} ORDER BY f.id ASC LIMIT ?",
                params,
            ).fetchall()

        rows = [self._corruption_row_to_dict(r) for r in fetched]
        next_cursor = str(rows[-1]["id"]) if len(rows) == limit else None
        return rows, next_cursor

    @staticmethod
    def _corruption_row_to_dict(row) -> dict:
        """Map a corruption-feed row (frame cols + corrupt verdict/detail + cat verdict).

        ``row`` is ``_ROW_COLUMNS`` (7 fields) then ``c.verdict``, ``c.detail``,
        ``cat.cat_verdict``. ``corrupt``/``cat`` are ``None`` when the frame carries
        no verdict for that analyzer (un-swept), so the UI can distinguish
        "not corrupt" from "not yet checked". ``reason`` comes from the verdict's
        stamped ``detail`` (``None`` for an un-swept or reasonless row).
        """
        base = Store._row_to_dict(row[:7])
        corrupt_verdict, detail_text, cat_verdict = row[7], row[8], row[9]
        base["corrupt"] = None if corrupt_verdict is None else bool(corrupt_verdict)
        reason = None
        if detail_text:
            try:
                reason = json.loads(detail_text).get("reason")
            except (ValueError, AttributeError):
                reason = None
        base["reason"] = reason
        base["cat"] = None if cat_verdict is None else bool(cat_verdict)
        return base

    def corruption_staleness(
        self, since_id: "int | None" = None, until_id: "int | None" = None
    ) -> dict:
        """``{analyzed, stale}`` for the ``corruption`` verdicts in a window.

        ``analyzed`` = corruption verdict rows whose frame is in ``[since_id,
        until_id]``; ``stale`` = those whose stamped ``detail.thresholds`` differ
        from the CURRENT ``corruption_thresholds()`` — i.e. verdicts computed under
        an earlier set of the ``_CORRUPT_*`` constants, which the page warns should
        be re-swept. "Current" is matched by an exact substring test of the
        serialized thresholds fragment (``ESCAPE`` makes JSON key underscores
        literal, not LIKE wildcards); every verdict from one sweep shares one
        thresholds stamp, so the count is exact. A NULL/absent stamp counts stale.
        """
        # The exact serialized thresholds dict, as it appears inside a stored
        # detail JSON (``write_analysis`` json.dumps the detail with default
        # separators, and ``corruption_thresholds`` returns a fixed key order, so
        # an unchanged stamp reproduces this fragment byte-for-byte).
        fragment = json.dumps(corruption_thresholds())
        like = "%" + _like_escape(fragment) + "%"
        frags, range_params = _range_bounds("f.id", since_id, until_id)
        range_sql = "".join(" AND " + frag for frag in frags)
        with self._lock:
            analyzed, current = self._conn.execute(
                "SELECT COUNT(*),"
                " COALESCE(SUM(CASE WHEN a.detail LIKE ? ESCAPE '\\' THEN 1 ELSE 0 END), 0)"
                " FROM analysis a JOIN frames f ON f.id = a.frame_id"
                " WHERE a.analyzer = ?" + range_sql,
                [like, _CORRUPTION_ANALYZER] + range_params,
            ).fetchone()
        analyzed = int(analyzed)
        return {"analyzed": analyzed, "stale": analyzed - int(current)}

    def cat_coverage(
        self, since_id: "int | None" = None, until_id: "int | None" = None
    ) -> dict:
        """``{total, analyzed, present}`` cat-oracle coverage over a window.

        The corruption page's cat-coverage readout: ``total`` = frames in the
        window, ``analyzed`` = those carrying a ``yolo`` OR ``yolo-serial`` verdict,
        ``present`` = those a cat oracle says hold a cat. Lets the page flag
        INCOMPLETE cat coverage so an empty ``corrupt-and-cat`` set reads as "none
        found so far", never a false "safe" over an un-swept range (see the spec).
        Mirrors ``analysis_coverage`` but folds the two cat oracles into one
        presence via the shared cat subquery.
        """
        frags, range_params = _range_bounds("f.id", since_id, until_id)
        where = (" WHERE " + " AND ".join(frags)) if frags else ""
        with self._lock:
            total, analyzed, present = self._conn.execute(
                "SELECT COUNT(*),"
                " COALESCE(SUM(CASE WHEN cat.frame_id IS NOT NULL THEN 1 ELSE 0 END), 0),"
                " COALESCE(SUM(CASE WHEN cat.cat_verdict = 1 THEN 1 ELSE 0 END), 0)"
                " FROM frames f"
                f" LEFT JOIN ({self._CAT_SUBQUERY}) cat ON cat.frame_id = f.id"
                + where,
                [_CAT_ORACLES[0], _CAT_ORACLES[1]] + range_params,
            ).fetchone()
        return {"total": int(total), "analyzed": int(analyzed), "present": int(present)}

    # --- Gate tuning scorecards --------------------------------------------
    #
    # The offline motion-gate compare (see the motion-gate-diagnostic spec):
    # score a motion *source* — the live gate (`frames.motion`/`frames.area`) or
    # a re-run slot (`mog2:candidate`, motion=`analysis.verdict`,
    # area=`analysis.score`) — against a ground-truth *oracle* (`yolo`/`bsuv`).
    # Everything runs under the single store lock: these are on-demand,
    # human-paced reads, so serializing them against the collector costs nothing,
    # and it keeps the connection discipline identical to the rest of the store.

    def gate_scorecard(
        self,
        source: str,
        oracle: str,
        *,
        warmup: int = 500,
        min_area: float,
        max_area: float,
        persistence: int,
        oracle_floor: float = 0.0,
        since_id: "int | None" = None,
        until_id: "int | None" = None,
        is_night: "Callable[[int], bool] | None" = None,
        missed_visits: bool = False,
        regime: "str | None" = None,
    ) -> dict:
        """Recall / false-trigger / miss-breakdown scorecard for one (source, oracle).

        ``source`` is ``"live"`` (motion = ``frames.motion``, area =
        ``frames.area``) or an analysis slot name such as ``"mog2:candidate"``
        (motion = ``analysis.verdict``, area = ``analysis.score`` for that
        analyzer, JOINed in). ``oracle`` ∈ ``{yolo, bsuv}`` supplies ground truth
        (its ``verdict`` = subject present, ``score`` = detection confidence /
        foreground fraction).

        Scoring is restricted to the frames **past the warmup prefix**: the
        scored set (frames carrying an oracle verdict — and, for a slot source, a
        source verdict too) is ordered by ``id`` ASC and its oldest ``warmup``
        rows are dropped, since a cold-started MOG2 re-run hasn't stabilized its
        background over that prefix.

        ``min_area``/``max_area`` bucket the *missed* frames by their source area
        (which knob would recover them); ``persistence`` names the knob for the
        in-band bucket (misses with adequate area that the debounce dropped) and
        is not otherwise used in the computation — the source's motion flag
        already reflects the persistence it was produced with.

        ``oracle_floor`` re-slices "present" to ``oracle verdict = 1 AND score >=
        floor`` — the same stored verdicts, counted only where the oracle was at
        least this sure. It exists because the YOLO oracle runs at a recall-first
        ``conf 0.15`` and hallucinates cats on empty frames (an empty tile floor
        reads as a low-conf "cat"), so those phantoms inflate ``present``, the
        ``missed`` count, and — fragmenting into tiny clusters — the visit count,
        making recall look far worse than the gate is. A floor of ~0.3 drops them
        without re-running the oracle. ``<= 0`` disables the filter and the
        scorecard is byte-for-byte the unfloored one. ``score`` semantics differ
        per oracle (YOLO: detection confidence; BSUV: foreground fraction), so a
        floor means "how sure", scaled to whichever oracle is scored.

        Returns a dict of the shape::

            {source, oracle, warmup, analyzed, present,
             recall: {caught, missed, rate},
             false_triggers: {count},
             confidence: {high, medium, low},
             area_buckets: {below_min, near_zero, above_max, in_band},
             visits: {total, caught, wholly_missed}}

        except that a slot ``source`` with **zero** analysis rows short-circuits
        to ``{source, oracle, needs_rerun: True}`` — nothing to score until the
        re-run has populated the slot. ``near_zero`` (area < ``min_area``/10, MOG2
        saw ~nothing) is a subset of ``below_min``, so ``below_min + above_max +
        in_band`` equals the total missed count.

        ``since_id`` / ``until_id`` optionally scope every scored-set query below
        to an inclusive id range (``None`` = unbounded), so all four compare
        columns (live / baseline / candidate / oracle) score the same window and
        the numbers stay comparable (see the frame-range-groups spec). ``warmup``
        is still honored as passed — a scoped caller supplies ``warmup=0`` because
        a scoped re-run is warm-started from the frames just before the window, so
        its first frames are already warm and must not be dropped.

        ``is_night(recv_ts_ms) -> bool`` opts into a **day/night split** of the
        visit counts (admin-next redesign, P2): when supplied, the result gains a
        ``"split"`` key::

            "split": {"day":   {"total", "caught", "wholly_missed"},
                      "night": {"total", "caught", "wholly_missed"}}

        The split is **per-visit, not per-frame** — visit recall (changelog 46) is
        the metric, so each visit is assigned whole to one bucket by ``is_night``
        of its **first present frame's recv_ts**; a dusk/dawn-straddling visit
        counts once. The warm-up prefix is applied **once** (above) before
        splitting, over the same ``interesting`` rows the combined counts use, so
        ``split.day + split.night`` equals the combined ``visits`` counts exactly.
        Absent ``is_night`` (the default), **no** ``"split"`` key is added and the
        returned dict is byte-for-byte the unsplit one. The ``needs_rerun``
        short-circuit never carries a split (nothing to score yet).

        ``missed_visits=True`` additionally returns the per-visit records for the
        WHOLLY-MISSED visits — the same spans the ``visits.wholly_missed`` count is
        derived from (see ``_missed_visit_records``), so the list length equals that
        count and cannot drift from it. Deliberately **uncapped**: a reader must
        never wonder whether they are looking at a sample. Affordable because each
        record is a handful of scalars — the expensive part (the frames) is fetched
        separately, per visit, by the UI. Absent the flag no ``"missed_visits"`` key
        is added (the same additive contract as ``is_night``), and ``needs_rerun``
        never carries one.

        ``regime`` (``"day"`` / ``"night"``) SCOPES the whole card to one lighting
        state instead of reporting both side by side — what the tuning page's
        All/Day/Night selector drives, so the headline visit-recall reflects the
        regime being tuned rather than a blend. Requires ``is_night`` (there is no
        other way to bucket), and raises without it. Two different — each internally
        correct — assignment rules apply, and both are exact partitions, so day + night
        still equals ``All``:

        - **Frame** metrics (present / recall / false_triggers / confidence /
          area_buckets) filter by each frame's OWN ``is_night(recv_ts)``: a frame at
          03:00 is a night frame.
        - **Visit** counts come from the same ``_cluster_visits_split`` the ``split``
          key uses, so a visit is assigned whole by its FIRST present frame and a
          dusk-straddling one is never cut in half.

        ``analyzed`` is deliberately NOT scoped — it counts every scored row in the
        window, including the uninteresting majority that carries no regime-relevant
        signal, and re-deriving it would mean a second aggregate for a number nothing
        displays. The card carries ``"regime"`` so a reader knows the rest is scoped.
        """
        if oracle not in _SCORECARD_ORACLES:
            raise ValueError(f"oracle must be one of {_SCORECARD_ORACLES}, got {oracle!r}")
        if regime is not None:
            if regime not in ("day", "night"):
                raise ValueError(f"regime must be 'day' or 'night', got {regime!r}")
            if is_night is None:
                raise ValueError("regime scoping requires is_night (no location set?)")
        warmup = max(0, int(warmup))
        is_live = source == "live"

        # Optional id-range scope, applied to EVERY scored-set query below so a
        # scoped compare scores exactly the window. ``scope_where`` is the
        # standalone WHERE for the threshold probe (which has no other predicate);
        # ``scope_and`` is the AND-continuation for the two queries that already
        # filter on the warmup threshold id. Both empty (and no params) when
        # unscoped, so an unscoped scorecard is byte-for-byte unchanged.
        #
        # Resolved BEFORE the FROM clause because the join ORDER depends on it (below).
        scope_fragments, scope_params = _range_bounds("f.id", since_id, until_id)
        scope_where = (" WHERE " + " AND ".join(scope_fragments)) if scope_fragments else ""
        scope_and = "".join(" AND " + frag for frag in scope_fragments)

        # A SCOPED card pins ``frames`` as the outer loop with CROSS JOIN, which in
        # SQLite constrains the join order without changing the join's meaning (results
        # verified byte-identical). Left to choose, and with no ``ANALYZE`` stats — what
        # the real store has (entry 266) — SQLite drives from
        # ``idx_analysis_analyzer_verdict (analyzer=?)`` and walks the oracle's WHOLE
        # partition, probing ``frames`` per row and only THEN applying the window bound:
        # a one-day compare pays for every verdict in the store, three queries deep, three
        # columns wide. Pinned, the window becomes a ``frames`` rowid range scan probing
        # ``analysis`` by its ``(frame_id, analyzer)`` PK. Entries 229/265/276/307/385,
        # fifth instance.
        #
        # Measured on a 6M-frame / 13.5M-verdict replica (VDBE steps, since this box's
        # page cache made wall clock swing 2x on an unchanged plan), one 750k-frame day:
        # live 214.0M -> 63.3M steps, a slot column 233.6M -> 81.4M, i.e. ~3x less work
        # per Compare click. The warmup-threshold probe goes to LITERALLY zero steps —
        # ``ORDER BY f.id`` is free in rowid order, so ``LIMIT 1`` stops at the first
        # scored row instead of materializing the window into a temp b-tree.
        #
        # UNSCOPED it is deliberately NOT pinned: there is no range to seek, so pinning
        # buys nothing (live 518M -> 471M) and costs a little on a slot column (263M ->
        # 276M). Absent bounds the SQL is byte-for-byte today's, so an unscoped card
        # carries none of this risk.
        scoped = bool(scope_fragments)
        join_kw = "CROSS JOIN" if scoped else "JOIN"

        # Source column expressions + the optional source-slot JOIN. These are
        # fixed identifiers (never user input), so interpolating them is safe; the
        # analyzer/oracle names and thresholds all bind through ``?`` params.
        if is_live:
            src_motion, src_area = "f.motion", "f.area"
            src_join, src_params = "", []
        else:
            src_motion, src_area = "s.verdict", "s.score"
            src_join = f" {join_kw} analysis s ON s.frame_id = f.id AND s.analyzer = ?"
            src_params = [source]

        # FROM + oracle JOIN (its analyzer param leads) + optional source JOIN.
        base_from = (
            f" FROM frames f {join_kw} analysis o ON o.frame_id = f.id AND o.analyzer = ?"
            + src_join
        )
        join_params = [oracle] + src_params
        near_zero_area = min_area / 10.0
        # "Present" = the oracle called the subject here AND (when a floor is set) it
        # was at least this sure. The floor re-slices the SAME stored verdicts; a
        # low-conf oracle (YOLO at conf 0.15, recall-first) hallucinates cats on empty
        # frames, inflating present / missed / the visit count, and a floor of ~0.3
        # drops those phantoms without a re-sweep. ``oracle_floor <= 0`` restores the
        # exact unfloored predicate (byte-for-byte). Formatted as a validated float
        # literal (never ``?``) so it needn't thread a param through the nine CASE arms
        # that reference "present"; parenthesized so ``NOT {present_core}`` is safe.
        if oracle_floor and oracle_floor > 0:
            present_core = f"(o.verdict = 1 AND o.score >= {float(oracle_floor)!r})"
        else:
            present_core = "(o.verdict = 1)"
        missed = f"({src_motion} = 0 AND {present_core})"

        with self._lock:
            if not is_live:
                # Scope the "has this slot been run?" check to the SAME window
                # (analysis.frame_id, not the JOINed f.id — this query hits only
                # `analysis`). Otherwise a scoped compare over a window with no
                # verdicts for this slot would see the slot's OTHER-window rows,
                # skip needs_rerun, and fall through to fabricate an all-zero
                # scorecard from an empty scored set instead of reporting
                # "Not yet run".
                slot_frags, slot_params = _range_bounds("frame_id", since_id, until_id)
                slot_and = "".join(" AND " + frag for frag in slot_frags)
                (slot_rows,) = self._conn.execute(
                    "SELECT COUNT(*) FROM analysis WHERE analyzer = ?" + slot_and,
                    [source] + slot_params,
                ).fetchone()
                if slot_rows == 0:
                    return {"source": source, "oracle": oracle, "needs_rerun": True}

            # Warmup threshold: the id at rank ``warmup`` (0-indexed) in the scored
            # set ordered id ASC — rows with id >= it are scored. None when the
            # scored set has <= warmup rows (nothing past the cold-start prefix).
            # The scope narrows the scored set here too, so the threshold ranks
            # within the window rather than the whole store.
            threshold_row = self._conn.execute(
                "SELECT f.id" + base_from + scope_where + " ORDER BY f.id ASC LIMIT 1 OFFSET ?",
                join_params + scope_params + [warmup],
            ).fetchone()

            if threshold_row is None:
                counts = [0] * 11
                interesting: list = []
            else:
                threshold_id = threshold_row[0]
                # One aggregate pass over the scored set (id >= threshold). Every
                # SUM(CASE ...) returns an int over the >= 1 scored rows, so the
                # int(x or 0) coercion is belt-and-braces, not load-bearing.
                counts = list(
                    self._conn.execute(
                        "SELECT COUNT(*),"
                        f" SUM(CASE WHEN {present_core} THEN 1 ELSE 0 END),"
                        f" SUM(CASE WHEN {src_motion} = 1 AND {present_core} THEN 1 ELSE 0 END),"
                        f" SUM(CASE WHEN {missed} THEN 1 ELSE 0 END),"
                        f" SUM(CASE WHEN {src_motion} = 1 AND NOT {present_core} THEN 1 ELSE 0 END),"
                        f" SUM(CASE WHEN {missed} AND o.score >= 0.5 THEN 1 ELSE 0 END),"
                        f" SUM(CASE WHEN {missed} AND o.score >= 0.3 AND o.score < 0.5 THEN 1 ELSE 0 END),"
                        f" SUM(CASE WHEN {missed} AND {src_area} < ? THEN 1 ELSE 0 END),"
                        f" SUM(CASE WHEN {missed} AND {src_area} < ? THEN 1 ELSE 0 END),"
                        f" SUM(CASE WHEN {missed} AND {src_area} > ? THEN 1 ELSE 0 END),"
                        f" SUM(CASE WHEN {missed} AND {src_area} >= ? AND {src_area} <= ? THEN 1 ELSE 0 END)"
                        + base_from + " WHERE f.id >= ?" + scope_and,
                        [min_area, near_zero_area, max_area, min_area, max_area]
                        + join_params + [threshold_id] + scope_params,
                    ).fetchone()
                )
                # Visit clustering needs only the "interesting" rows — present
                # (floored: seeds a visit) or source-motion (tests each visit's
                # window) — in time order, not the whole scored set. The third column
                # is the floored present flag, not the raw verdict, so a below-floor
                # detection that coincides with motion can't masquerade as present.
                # Columns 4-6 (f.id, o.score, the SOURCE area) are carried ONLY so
                # ``missed_visits`` can name each wholly-missed span's frames, pick its
                # rep, and attribute each frame to the gate test it failed; the counting
                # paths ignore them, reading rows positionally (r[0..2]). The area is
                # ``src_area``, not ``f.area``, so a slot column attributes against the
                # SLOT's own re-run rather than the live gate's stored reading.
                # The present flag is THREE-valued, matching SQL's own evaluation of
                # ``present_core``: 1 true, 0 false, NULL unknown (a positive verdict
                # with a NULL score under a positive floor). The aggregate above counts
                # an unknown in NEITHER ``present`` nor ``false_triggers`` — both arms
                # test the same NULL — so collapsing it to 0 here would make the
                # regime-scoped Python recount invent false triggers the unscoped card
                # does not have, breaking the day + night == All partition. NULL is
                # falsy in Python, so the counting paths that read this positionally
                # are unaffected.
                interesting = self._conn.execute(
                    f"SELECT f.recv_ts, {src_motion},"
                    f" CASE WHEN {present_core} THEN 1 WHEN NOT {present_core} THEN 0 ELSE NULL END,"
                    f" f.id, o.score, {src_area}" + base_from
                    + " WHERE f.id >= ?" + scope_and + f" AND ({present_core} OR {src_motion} = 1)"
                    " ORDER BY f.recv_ts ASC, f.id ASC",
                    join_params + [threshold_id] + scope_params,
                ).fetchall()

        (analyzed, present, caught, missed_n, false_n, conf_high, conf_med,
         below_min, near_zero, above_max, in_band) = (int(x or 0) for x in counts)

        # ``interesting`` (present OR source-motion) holds every frame the metrics
        # below count, so a regime-scoped card recomputes them in Python from the
        # filtered rows rather than re-running the aggregate with a Python predicate
        # SQL cannot express. Kept AFTER the unscoped read so the visit split (which
        # must see every visit whole) still gets the full row set.
        scoped = interesting
        if regime is not None:
            want_night = regime == "night"
            scoped = [r for r in interesting if bool(is_night(r[0])) == want_night]
            (present, caught, missed_n, false_n, conf_high, conf_med,
             below_min, near_zero, above_max, in_band) = self._count_interesting(
                scoped, min_area, max_area
            )
        # low = every miss not already high/medium, i.e. oracle score < 0.3 OR NULL.
        conf_low = missed_n - conf_high - conf_med

        # Computed at most ONCE and read by both the visit counts and the ``split``
        # key — it re-sorts every visit's timestamps and re-runs the caught test, and
        # `is_night` itself sorts a sun-event list per call, so doing it twice per
        # scorecard (three per Compare click) is seconds of avoidable latency.
        visit_split = (
            self._cluster_visits_split(interesting, is_night) if is_night is not None else None
        )
        if regime is None:
            total_visits, caught_visits = self._cluster_visits(interesting)
        else:
            # Read the SPLIT rather than clustering `scoped`: clustering the filtered
            # rows could cut a dusk-straddling visit into two, breaking the
            # day + night == All property the split is built to preserve.
            total_visits, caught_visits = visit_split[regime]

        card = {
            "source": source,
            "oracle": oracle,
            "warmup": warmup,
            "analyzed": analyzed,
            "present": present,
            "recall": {
                "caught": caught,
                "missed": missed_n,
                "rate": (caught / present) if present else 0.0,
            },
            "false_triggers": {"count": false_n},
            "confidence": {"high": conf_high, "medium": conf_med, "low": conf_low},
            "area_buckets": {
                "below_min": below_min,
                "near_zero": near_zero,
                "above_max": above_max,
                "in_band": in_band,
            },
            "visits": {
                "total": total_visits,
                "caught": caught_visits,
                "wholly_missed": total_visits - caught_visits,
            },
        }
        if visit_split is not None and regime is None:
            # Additive day/night split of the visit counts, over the SAME warmed-up
            # ``interesting`` rows — absent ``is_night`` this key is never added, so
            # the card is byte-for-byte the unsplit one (the byte-identical contract).
            #
            # Deliberately OMITTED on a regime-scoped card: the split covers both
            # buckets while ``visits`` covers one, so shipping both would put
            # ``split.day.total + split.night.total`` next to a contradicting
            # ``visits.total`` under a heading that says "Day only". On a scoped card
            # ``visits`` IS that regime's split entry.
            card["split"] = {
                bucket: {
                    "total": total,
                    "caught": bucket_caught,
                    "wholly_missed": total - bucket_caught,
                }
                for bucket, (total, bucket_caught) in visit_split.items()
            }
        if regime is not None:
            card["regime"] = regime
        if missed_visits:
            # Built from the SAME warmed-up ``interesting`` rows the counts above
            # use, so len(...) == card["visits"]["wholly_missed"] structurally. The
            # thresholds are this source's own (the ones the area buckets above use),
            # so a slot's per-frame attribution is against the params IT ran with.
            records = self._missed_visit_records(
                interesting, is_night, min_area, max_area
            )
            if regime is not None:
                # Filter on the record's OWN ``night`` field (set by
                # _missed_visit_records from the same first-present-frame rule the
                # visit split uses), so the list stays exactly the misses the scoped
                # ``visits.wholly_missed`` above counts — the two cannot drift.
                want_night = regime == "night"
                records = [r for r in records if bool(r.get("night")) == want_night]
            card["missed_visits"] = records
        return card

    @staticmethod
    def _count_interesting(
        rows: "list", min_area: float, max_area: float
    ) -> "tuple[int, ...]":
        """Recompute the frame-level scorecard metrics from ``interesting`` rows.

        The Python twin of ``gate_scorecard``'s ``SUM(CASE ...)`` aggregate, used only
        on the regime-scoped path where the filter is a Python predicate SQL can't
        express. Rows are ``(recv_ts, src_motion, present, f.id, o.score, src_area)``.

        Mirrors SQL's NULL semantics deliberately, in two places:

        - A comparison against a NULL score or area is UNKNOWN in SQL and so counts as
          false, whereas Python's ``None < 0.1`` raises. Every comparison below guards
          on ``is not None``.
        - The present flag is THREE-valued (see the query that builds these rows). A
          ``None`` means SQL could not evaluate ``present_core`` — a positive verdict
          with a NULL score under a positive ``oracle_floor`` — and the aggregate counts
          such a row in NEITHER ``present`` nor ``false_triggers``, because both arms
          test the same unknown. Treating it as "not present" would fabricate a false
          trigger and break the day + night == All partition.

        Together these are what keep a scoped card's numbers equal to the unscoped
        aggregate's when the filter admits every row.
        """
        present = caught = missed_n = false_n = 0
        conf_high = conf_med = 0
        below_min = near_zero = above_max = in_band = 0
        near_zero_area = min_area / 10.0
        for _ts, motion, is_present, _fid, score, area in rows:
            if is_present is None:
                continue                 # unknown to SQL — counted on neither side
            motion_on = bool(motion)
            if is_present:
                present += 1
                if motion_on:
                    caught += 1
                    continue
                missed_n += 1
                if score is not None:
                    if score >= 0.5:
                        conf_high += 1
                    elif score >= 0.3:
                        conf_med += 1
                if area is not None:
                    if area < min_area:
                        below_min += 1
                        if area < near_zero_area:
                            near_zero += 1
                    elif area > max_area:
                        above_max += 1
                    else:
                        in_band += 1
            elif motion_on:
                false_n += 1
        return (present, caught, missed_n, false_n, conf_high, conf_med,
                below_min, near_zero, above_max, in_band)

    @staticmethod
    def _gap_split(items: "list", gap_ms: int, ts_of) -> "list[list]":
        """Cluster a recv_ts-ascending sequence into runs split at recv_ts gaps.

        The single gap-clustering primitive BOTH the scorecard's visit counts
        (``_cluster_visits`` → ``_split_into_visits``) and the visit inbox's
        per-visit records (``visits``) share, so the two can never cluster the same
        frames differently. ``items`` must already be sorted ascending by the
        recv_ts that ``ts_of(item)`` extracts; a new run starts wherever
        consecutive timestamps differ by more than ``gap_ms``. Returns a list of
        runs (each a non-empty list of the original items, order preserved); an
        empty input yields an empty list.
        """
        runs: "list[list]" = []
        run: "list" = []
        prev_ts: "int | None" = None
        for item in items:
            ts = ts_of(item)
            if prev_ts is not None and ts - prev_ts > gap_ms:
                runs.append(run)
                run = []
            run.append(item)
            prev_ts = ts
        if run:
            runs.append(run)
        return runs

    @classmethod
    def _split_into_visits(cls, present_ts: "list[int]") -> "list[tuple[int, int]]":
        """Scorecard visit spans: sorted present timestamps → ``(lo_ts, hi_ts)``.

        Thin wrapper over ``_gap_split`` for ``_cluster_visits``: ``present_ts`` is
        ascending, and each run of frames closer than ``_VISIT_GAP_MS`` collapses
        to its ``(first, last)`` recv_ts span — the span shape the caught test
        consumes. Kept separate so ``gate_scorecard``'s counts stay byte-for-byte
        while ``visits`` builds full records over the same primitive.
        """
        return [
            (run[0], run[-1])
            for run in cls._gap_split(present_ts, _VISIT_GAP_MS, lambda ts: ts)
        ]

    @staticmethod
    def _visit_caught(lo_ts: int, hi_ts: int, motion_ts: "list[int]") -> bool:
        """Whether any source-motion frame lands in ``[lo_ts, hi_ts]`` ±window.

        A visit counts as caught when a source-motion recv_ts falls inside its span
        expanded by ``_VISIT_WINDOW_MS`` on each side (the gate may fire just
        before/after the oracle sees the cat — on approach or in the tail — so an
        exact-frame match is too strict). ``motion_ts`` must be sorted ascending;
        found by binary search.
        """
        lo, hi = lo_ts - _VISIT_WINDOW_MS, hi_ts + _VISIT_WINDOW_MS
        i = bisect.bisect_left(motion_ts, lo)
        return i < len(motion_ts) and motion_ts[i] <= hi

    @staticmethod
    def _conflict_present_score(row) -> float:
        """Presence confidence of a YOLO-vs-BSUV conflict row.

        ``row`` is ``(id, recv_ts, yolo_verdict, yolo_score, bsuv_verdict,
        bsuv_score)`` where the two verdicts differ, so exactly one oracle claims
        the subject present — its score is the presence confidence used to pick the
        representative frame. Returns ``-inf`` when that oracle stored no numeric
        score, so it never wins the representative pick over a scored peer.
        """
        score = row[3] if row[2] == 1 else row[5]
        return score if score is not None else float("-inf")

    @classmethod
    def _cluster_visits(cls, interesting: "list") -> "tuple[int, int]":
        """Cluster oracle-present frames into visits and count how many were caught.

        ``interesting`` is ``(recv_ts, source_motion, present_flag, frame_id,
        oracle_score)`` rows in recv_ts order (only present-or-motion rows), where
        ``present_flag`` is the oracle verdict after ``gate_scorecard``'s
        ``oracle_floor`` (1 = present). Read POSITIONALLY (``r[0..2]``): the last
        two columns exist only for ``_missed_visit_records`` and are ignored here.
        Present frames split into a new visit wherever the recv_ts gap exceeds
        ``_VISIT_GAP_MS``; a visit is
        caught when any source-motion frame lands in its span ±``_VISIT_WINDOW_MS``.
        Returns ``(total_visits, caught_visits)`` — the counts ``gate_scorecard``
        reports, now computed over the shared ``_split_into_visits`` /
        ``_visit_caught`` primitives so it can never drift from ``visits``.
        """
        present_ts = sorted(r[0] for r in interesting if r[2] == 1)
        if not present_ts:
            return 0, 0
        motion_ts = sorted(r[0] for r in interesting if r[1] == 1)
        spans = cls._split_into_visits(present_ts)
        caught = sum(1 for lo_ts, hi_ts in spans if cls._visit_caught(lo_ts, hi_ts, motion_ts))
        return len(spans), caught

    @classmethod
    def _cluster_visits_split(
        cls, interesting: "list", is_night: "Callable[[int], bool]"
    ) -> "dict[str, tuple[int, int]]":
        """Same visit clustering as ``_cluster_visits``, split into day/night buckets.

        Reuses the exact ``_split_into_visits`` / ``_visit_caught`` primitives, so a
        split card can never cluster the frames differently from the combined one:
        each visit is assigned to ``"night"`` or ``"day"`` by ``is_night`` applied to
        its **first present frame's recv_ts** — the span's ``lo_ts`` (``_split_into_visits``
        collapses each recv_ts-ascending run to ``(first, last)``). A visit that
        straddles dusk/dawn therefore counts **once**, in the bucket of its first
        present frame — never split into two half-visits (visit recall, changelog 46,
        is the metric, so the unit is the whole visit). Returns
        ``{"day": (total, caught), "night": (total, caught)}`` whose totals sum to
        exactly ``_cluster_visits``' combined counts. Rows are read positionally
        (``r[0..2]``), like ``_cluster_visits``.
        """
        present_ts = sorted(r[0] for r in interesting if r[2] == 1)
        if not present_ts:
            return {"day": (0, 0), "night": (0, 0)}
        motion_ts = sorted(r[0] for r in interesting if r[1] == 1)
        totals = {"day": 0, "night": 0}
        caughts = {"day": 0, "night": 0}
        for lo_ts, hi_ts in cls._split_into_visits(present_ts):
            bucket = "night" if is_night(lo_ts) else "day"
            totals[bucket] += 1
            if cls._visit_caught(lo_ts, hi_ts, motion_ts):
                caughts[bucket] += 1
        return {
            "day": (totals["day"], caughts["day"]),
            "night": (totals["night"], caughts["night"]),
        }

    @classmethod
    def _missed_visit_records(
        cls,
        interesting: "list",
        is_night: "Callable[[int], bool] | None",
        min_area: float,
        max_area: float,
    ) -> "list[dict]":
        """Per-visit records for the WHOLLY-MISSED visits ``_cluster_visits`` counts.

        Same ``interesting`` rows, same ``_gap_split`` gap, same ``_visit_caught``
        test as ``_cluster_visits`` — it just keeps the present *rows* per run
        instead of collapsing each to a ``(lo_ts, hi_ts)`` pair, so a span can name
        its frames. That shared derivation is the point: ``len(...)`` is exactly the
        ``visits.wholly_missed`` count, and neither can drift from the other.

        Returns, per uncaught visit::

            {start_id, end_id, start_ts, end_ts, n_present, rep_frame_id,
             peak_score, buckets, reason, fix, frames[, night]}

        ``frames`` is the visit's present frames as ``{id, area, bucket}`` — the
        SOURCE area (``f.area`` live, the slot's own ``score`` for a re-run) and which
        gate test it failed (``classify_miss``). ``buckets`` counts them, ``reason`` is
        the dominant bucket (``_MISS_BUCKET_PRIORITY`` breaks ties) and ``fix`` is the
        ``{param, direction}`` that would recover it — so a row can say "raise
        max_area_fraction" instead of leaving the operator to infer it. These per-visit
        buckets are EXCLUSIVE, unlike the window-wide ``area_buckets`` (see
        ``_MISS_BUCKETS``).

        Payload note: ``frames`` makes the response O(total missed FRAMES) rather than
        O(missed visits). Fine at real miss counts (a few scalars each), but a window
        where the gate missed everything, with long lingering visits, ships a
        correspondingly large list — the deliberate cost of never truncating.

        ``start_id``/``end_id`` bound the visit's present frames — load-bearing,
        since the UI fetches the strip via ``/api/frames/sample?since_id=&until_id=``.
        ``rep_frame_id`` is the highest-oracle-score present frame (ties by id),
        matching ``visits()``' ``missed`` rule *including* its NULL handling: an
        unscored row sorts as ``-inf`` so it never beats a scored peer, and
        ``peak_score`` is ``None`` when the whole span is unscored.

        Ordered **chronologically** by ``start_ts``, deliberately NOT ``visits()``'
        worst-first: one column's panel is open at a time, so a stable time order
        makes toggling Live gate → Candidate a visual diff (a recovered visit simply
        disappears) rather than a reshuffle of every row.

        ``night`` is added per visit only when ``is_night`` is supplied, bucketed by
        the span's FIRST present frame exactly as ``_cluster_visits_split`` does, so
        a dusk-straddling visit is tagged the same way it is counted.
        """
        present = sorted((r for r in interesting if r[2] == 1), key=lambda r: (r[0], r[3]))
        if not present:
            return []
        motion_ts = sorted(r[0] for r in interesting if r[1] == 1)
        out: "list[dict]" = []
        for run in cls._gap_split(present, _VISIT_GAP_MS, lambda r: r[0]):
            lo_ts, hi_ts = int(run[0][0]), int(run[-1][0])
            if cls._visit_caught(lo_ts, hi_ts, motion_ts):
                continue
            ids = [int(r[3]) for r in run]
            rep = max(run, key=lambda r: (r[4] if r[4] is not None else float("-inf"), r[3]))
            # Attribute every present frame to the gate test it failed, then let the
            # dominant bucket name the knob. Counted per VISIT (not window-wide), so a
            # single lingering miss can't drown out four separate short ones the way
            # the frame-weighted ``area_buckets`` does.
            frames = [
                {
                    "id": int(r[3]),
                    "area": (float(r[5]) if r[5] is not None else None),
                    "bucket": classify_miss(r[5], min_area, max_area),
                }
                for r in run
            ]
            counts = {b: 0 for b in _MISS_BUCKETS}
            for fr in frames:
                counts[fr["bucket"]] += 1
            reason = max(
                _MISS_BUCKET_PRIORITY,
                key=lambda b: (counts[b], -_MISS_BUCKET_PRIORITY.index(b)),
            )
            record = {
                "start_id": min(ids),
                "end_id": max(ids),
                "start_ts": lo_ts,
                "end_ts": hi_ts,
                "n_present": len(run),
                "rep_frame_id": int(rep[3]),
                "peak_score": (float(rep[4]) if rep[4] is not None else None),
                "buckets": counts,
                "reason": reason,
                "fix": dict(_MISS_FIX[reason]),
                "frames": frames,
            }
            if is_night is not None:
                record["night"] = bool(is_night(lo_ts))
            out.append(record)
        out.sort(key=lambda rec: (rec["start_ts"], rec["start_id"]))
        return out

    def gate_fidelity(self, slot: str, since_id: "int | None" = None, until_id: "int | None" = None) -> dict:
        """How faithfully a re-run slot reproduces the live gate it was seeded from.

        Over the frames that carry a verdict for ``slot`` (INNER JOIN, so only
        frames still present), returns ``{compared, agree, rate}`` where ``agree``
        counts the frames whose ``analysis.verdict`` equals the stored
        ``frames.motion`` and ``rate`` is ``agree / compared`` (0.0 when nothing is
        compared). High agreement empirically validates the offline method; low
        agreement quantifies the transfer gap. No warmup exclusion — this is the
        raw reproduction check across the whole slot. ``since_id`` / ``until_id``
        optionally restrict the check to an inclusive id range (``None`` =
        unbounded) so a scoped compare reports fidelity over the same window.
        """
        range_frags, range_params = _range_bounds("f.id", since_id, until_id)
        range_sql = "".join(" AND " + frag for frag in range_frags)
        params: list = [slot] + range_params
        with self._lock:
            compared, agree = self._conn.execute(
                "SELECT COUNT(*),"
                " COALESCE(SUM(CASE WHEN a.verdict = f.motion THEN 1 ELSE 0 END), 0)"
                " FROM analysis a JOIN frames f ON f.id = a.frame_id"
                " WHERE a.analyzer = ?" + range_sql,
                params,
            ).fetchone()
        compared, agree = int(compared), int(agree)
        return {"compared": compared, "agree": agree, "rate": (agree / compared) if compared else 0.0}

    def latest_analysis_detail(self, analyzer: str) -> "dict | None":
        """The parsed ``detail`` of ``analyzer``'s most recent verdict, or ``None``.

        The newest (highest ``frame_id``) row carrying a non-NULL ``detail``,
        JSON-decoded to a dict — or ``None`` when the analyzer has no such row or the
        stored detail isn't a JSON object. Lets a caller recover, e.g., the
        ``MotionParams`` a re-run slot recorded (``detail['params']``) without reaching
        into the connection. Read-only, under the store lock like every other accessor.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT detail FROM analysis WHERE analyzer = ? AND detail IS NOT NULL"
                " ORDER BY frame_id DESC LIMIT 1",
                (analyzer,),
            ).fetchone()
        if row is None or row[0] is None:
            return None
        try:
            detail = json.loads(row[0])
        except (ValueError, TypeError):
            return None
        return detail if isinstance(detail, dict) else None

    # --- Density timeline + visit inbox ------------------------------------
    #
    # The two read endpoints the motion-detection workflow's drill-down leans on
    # (see the motion-detection-workflow spec). Both judge disagreements against
    # the LIVE edge gate — the stored ``frames.motion`` flag, NOT a ``mog2:*``
    # re-run slot — because that flag came from a MOG2 model already warm at
    # capture time, so there is no un-primed warm-up prefix to drop (unlike
    # ``gate_scorecard``, whose offline re-run must). Their totals therefore
    # legitimately differ from a scorecard's over the same window. Both scope to
    # an id window and run under the single store lock like every other read.

    def timeline_bins(
        self, since_id: "int | None", until_id: "int | None", oracle: str, bins: int
    ) -> "list[dict]":
        """Per-bin disagreement counts across the window — the density overview.

        Bins the window's frames by ``recv_ts`` into ``bins`` equal-width bins
        spanning ``[min(recv_ts), max(recv_ts)]`` of the window (so quiet hours
        read as sparse bins — bins with no frames are simply absent — which
        equal-id-count bins would hide). Returns one dict per NON-empty bin, time
        ordered::

            {t0, t1, total, motion, present, missed, false}

        ``motion = SUM(frames.motion)`` (the live gate). ``present``/``missed``/
        ``false`` come from a LEFT JOIN on ``analysis`` for ``oracle`` and are 0
        in bins where it has no verdicts: ``present`` = oracle verdict 1,
        ``missed`` = ``frames.motion = 0 AND verdict = 1`` (a gate miss),
        ``false`` = ``frames.motion = 1 AND verdict = 0`` (a false trigger).
        ``t0``/``t1`` are the bin's nominal recv_ts boundaries. Empty list when the
        window has no frames. One grouped query does the binning.
        """
        bins = max(1, int(bins))
        # Range fragments for the aliased-``f`` grouped query and the bare-``id``
        # bounds probe; the recv_ts index backs the min/max lookup.
        f_frags, f_params = _range_bounds("f.id", since_id, until_id)
        id_frags, id_params = _range_bounds("id", since_id, until_id)
        id_clause = (" WHERE " + " AND ".join(id_frags)) if id_frags else ""
        with self._lock:
            mn, mx, total_all = self._conn.execute(
                "SELECT MIN(recv_ts), MAX(recv_ts), COUNT(*) FROM frames" + id_clause,
                id_params,
            ).fetchone()
            if not total_all or mn is None:
                return []
            mn, mx = int(mn), int(mx)
            span = mx - mn
            # span == 0 (a single distinct recv_ts) would divide by zero; a
            # divisor of 1 with recv_ts - mn == 0 for every row lands them all in
            # bin 0, which is exactly the one-bin degenerate we want.
            divisor = span if span > 0 else 1
            f_where = (" WHERE " + " AND ".join(f_frags)) if f_frags else ""
            grouped = self._conn.execute(
                "SELECT bin_idx, COUNT(*),"
                " COALESCE(SUM(motion), 0),"
                " COALESCE(SUM(present), 0),"
                " COALESCE(SUM(missed), 0),"
                " COALESCE(SUM(false_ct), 0)"
                " FROM ("
                "   SELECT MIN(?, (f.recv_ts - ?) * ? / ?) AS bin_idx,"
                "          f.motion AS motion,"
                "          CASE WHEN o.verdict = 1 THEN 1 ELSE 0 END AS present,"
                "          CASE WHEN f.motion = 0 AND o.verdict = 1 THEN 1 ELSE 0 END AS missed,"
                "          CASE WHEN f.motion = 1 AND o.verdict = 0 THEN 1 ELSE 0 END AS false_ct"
                "   FROM frames f"
                "   LEFT JOIN analysis o ON o.frame_id = f.id AND o.analyzer = ?"
                + f_where +
                " ) GROUP BY bin_idx ORDER BY bin_idx",
                [bins - 1, mn, bins, divisor, oracle] + f_params,
            ).fetchall()

        result: "list[dict]" = []
        for bin_idx, total, motion, present, missed, false_ct in grouped:
            i = int(bin_idx)
            result.append(
                {
                    "t0": mn + (span * i) // bins,
                    "t1": mn + (span * (i + 1)) // bins,
                    "total": int(total),
                    "motion": int(motion),
                    "present": int(present),
                    "missed": int(missed),
                    "false": int(false_ct),
                }
            )
        return result

    def visits(
        self, since_id: "int | None", until_id: "int | None", oracle: str, mode: str
    ) -> "list[dict]":
        """The ranked visit inbox for one error mode over the window (worst-first).

        ``mode`` ∈ ``{"missed", "false", "conflict"}`` (ValueError otherwise).
        Clusters the mode's candidate frames into visits by the shared
        ``_gap_split`` recv_ts-gap primitive and returns per-visit records::

            {start_id, end_id, start_ts, end_ts, rep_frame_id, n_frames,
             present_count, caught}

        ``start_id``/``end_id`` are the id bounds of the visit's clustered frames
        and are load-bearing: the inbox fetches the visit's own frames via
        ``/api/frames?since_id=&until_id=``, so a record must hand back the id
        window it clustered. ``caught`` is whether any live-gate motion frame lands
        in the visit's span ±``_VISIT_WINDOW_MS`` (the same rule for every mode).

        - ``missed``: cluster oracle-present frames (verdict 1). ``rep_frame_id`` =
          highest oracle-score frame; ``present_count`` = oracle-present count in
          the visit. Sorted wholly-missed (``caught`` False) before caught, then
          ``n_frames`` desc, then peak oracle score desc — the wholly-missed, long
          visits that cost a real GPU trigger surface first.
        - ``false``: cluster ``frames.motion = 1 AND`` oracle verdict 0.
          ``rep_frame_id`` = highest-area frame. Sorted ``n_frames`` desc, then
          peak area desc.
        - ``conflict``: cluster frames where YOLO and BSUV verdicts differ (needs
          both oracles run for the frame); ignores ``oracle``. ``rep_frame_id`` =
          the frame whose present oracle is most confident. Sorted ``n_frames``
          desc, then peak score-gap desc.

        ``present_count`` is the oracle-present count for ``missed`` and the cluster
        size otherwise. Judged against the LIVE gate, so no warm-up prefix is
        dropped — totals may differ from a scorecard's over the same window.
        """
        if mode not in _VISIT_MODES:
            raise ValueError(f"mode must be one of {_VISIT_MODES}, got {mode!r}")

        f_frags, f_params = _range_bounds("f.id", since_id, until_id)
        f_and = "".join(" AND " + frag for frag in f_frags)
        mo_frags, mo_params = _range_bounds("id", since_id, until_id)
        mo_where = " AND ".join(["motion = 1"] + mo_frags)

        with self._lock:
            # Live-gate motion timestamps for the shared caught test.
            motion_ts = sorted(
                int(r[0])
                for r in self._conn.execute(
                    "SELECT recv_ts FROM frames WHERE " + mo_where, mo_params
                ).fetchall()
            )
            if mode == "missed":
                rows = self._conn.execute(
                    "SELECT f.id, f.recv_ts, o.score FROM frames f"
                    " JOIN analysis o ON o.frame_id = f.id AND o.analyzer = ?"
                    " WHERE o.verdict = 1" + f_and +
                    " ORDER BY f.recv_ts ASC, f.id ASC",
                    [oracle] + f_params,
                ).fetchall()
            elif mode == "false":
                rows = self._conn.execute(
                    "SELECT f.id, f.recv_ts, f.area FROM frames f"
                    " JOIN analysis o ON o.frame_id = f.id AND o.analyzer = ?"
                    " WHERE f.motion = 1 AND o.verdict = 0" + f_and +
                    " ORDER BY f.recv_ts ASC, f.id ASC",
                    [oracle] + f_params,
                ).fetchall()
            else:  # conflict — compare the two oracles, ignore `oracle`
                rows = self._conn.execute(
                    "SELECT f.id, f.recv_ts, y.verdict, y.score, b.verdict, b.score FROM frames f"
                    " JOIN analysis y ON y.frame_id = f.id AND y.analyzer = ?"
                    " JOIN analysis b ON b.frame_id = f.id AND b.analyzer = ?"
                    " WHERE y.verdict <> b.verdict" + f_and +
                    " ORDER BY f.recv_ts ASC, f.id ASC",
                    ["yolo", "bsuv"] + f_params,
                ).fetchall()

        # Cluster + build records outside the lock (pure Python over the fetched
        # rows, already recv_ts-ordered by the query's ORDER BY).
        scored: "list[tuple]" = []
        for cluster in self._gap_split(rows, _VISIT_GAP_MS, lambda r: r[1]):
            ids = [int(r[0]) for r in cluster]
            start_ts, end_ts = int(cluster[0][1]), int(cluster[-1][1])
            n_frames = len(cluster)
            caught = self._visit_caught(start_ts, end_ts, motion_ts)
            record = {
                "start_id": min(ids),
                "end_id": max(ids),
                "start_ts": start_ts,
                "end_ts": end_ts,
                "n_frames": n_frames,
                "present_count": n_frames,
                "caught": caught,
            }
            if mode == "missed":
                rep = max(
                    cluster,
                    key=lambda r: (r[2] if r[2] is not None else float("-inf"), r[0]),
                )
                peak = max((r[2] for r in cluster if r[2] is not None), default=float("-inf"))
                record["rep_frame_id"] = int(rep[0])
                sort_key: "tuple" = (caught, -n_frames, -peak)
            elif mode == "false":
                rep = max(cluster, key=lambda r: (r[2], r[0]))  # area is NOT NULL
                peak_area = max(r[2] for r in cluster)
                record["rep_frame_id"] = int(rep[0])
                sort_key = (-n_frames, -peak_area)
            else:  # conflict
                rep = max(cluster, key=lambda r: (self._conflict_present_score(r), r[0]))
                peak_gap = max(abs((r[3] or 0.0) - (r[5] or 0.0)) for r in cluster)
                record["rep_frame_id"] = int(rep[0])
                sort_key = (-n_frames, -peak_gap)
            scored.append((sort_key, record))

        scored.sort(key=lambda x: x[0])
        return [rec for _, rec in scored]

    def closed_visits(
        self, since_id: "int | None", now_ms: int, *, gap_ms: int = _VISIT_GAP_MS
    ) -> "list[tuple[int, int]]":
        """The ``(start_id, end_id)`` spans of SETTLED motion clusters after ``since_id``.

        The live-identify worker's read: it names each *closed* motion cluster —
        the same visit unit ``events()`` renders — and must never touch one a later
        frame could still extend. Clusters ``frames.motion = 1`` with ``id >
        since_id`` (``since_id`` ``None`` = whole store) through the SAME
        ``_gap_split`` recv_ts-gap primitive ``events()``/``visits()`` use, so the
        worker's visit boundaries can never drift from the feed's, and returns
        ``(start_id, end_id) = (min id, max id)`` of each cluster's motion frames.

        A cluster is CLOSED only once its last (most recent) frame's ``recv_ts`` is
        older than ``now_ms - gap_ms``: while still inside that trailing gap another
        motion frame could arrive and merge into it, so the newest cluster is left
        OUT until it settles — identifying an open visit would re-cluster (and
        possibly re-name) it on a later tick. Returned oldest-first (``start_id``
        ASC) so the worker can advance its watermark monotonically to the last
        processed ``end_id``. ``gap_ms`` defaults to ``_VISIT_GAP_MS`` (matching the
        feed, the production path) and governs BOTH the split and the settled cutoff
        so the two can never disagree; it is a param only so the clustering is
        drivable in a test.
        """
        where = ["motion = 1"]
        params: list = []
        if since_id is not None:
            # Strict ``>`` (not the shared inclusive ``_range_bounds``): ``since_id``
            # is the worker's watermark — the last ``end_id`` already processed — so a
            # rescan must begin at the first UNSEEN frame and never re-emit that id.
            where.append("id > ?")
            params.append(int(since_id))
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, recv_ts FROM frames WHERE " + " AND ".join(where) +
                " ORDER BY recv_ts ASC, id ASC",
                params,
            ).fetchall()

        # Cluster + filter outside the lock (pure Python over the recv_ts-ordered
        # rows), exactly as events()/visits() do.
        cutoff = int(now_ms) - int(gap_ms)
        spans: "list[tuple[int, int]]" = []
        for cluster in self._gap_split(rows, gap_ms, lambda r: r[1]):
            # Rows are recv_ts-ascending, so cluster[-1] is the cluster's newest
            # frame; a cluster whose newest frame is still within the trailing gap
            # is open — skip it (only the last cluster in time can be open).
            if int(cluster[-1][1]) >= cutoff:
                continue
            ids = [int(r[0]) for r in cluster]
            spans.append((min(ids), max(ids)))
        # recv_ts order already yields start_id ASC (id is assigned in recv order),
        # but sort explicitly so the oldest-first contract holds unconditionally.
        spans.sort()
        return spans

    # Rows per page of ``open_visit``'s backward walk. A cat sitting at the door with
    # continuous motion for minutes is thousands of motion frames, so the walk pages
    # rather than fetching the whole cluster at once.
    _OPEN_VISIT_PAGE = 512

    def open_visit(
        self, since_id: "int | None", now_ms: int, *, gap_ms: int = _VISIT_GAP_MS
    ) -> "tuple[int, int] | None":
        """``(start_id, latest_id)`` of the newest motion cluster that is NOT yet closed, or ``None``.

        Exactly the cluster ``closed_visits`` leaves out: the same ``motion = 1 AND id >
        since_id`` universe, the same recv_ts-gap split (a gap ``> gap_ms`` starts a new
        cluster), the same cutoff (open iff its newest frame's ``recv_ts >= now_ms -
        gap_ms``), and the same ``start_id = min(id)`` of its motion frames. ``latest_id``
        is the store's NEWEST FRAME, motion or not — the alarm step processes the visit's
        whole id span, which in Tuning includes the non-motion frames inside it.

        Read once a second by the alarm step on the shared connection, so it is built to
        cost the OPEN cluster, never the backlog behind it: it walks backwards from the
        newest motion frame off ``idx_frames_motion_recv`` and stops at the first gap. The
        forward clustering ``closed_visits`` does would read every motion frame since the
        watermark — which lags by hours while a manual job holds the closed pass off the GPU
        — and an unbounded read once a second is the entries 102-105 starvation class.
        ``since_id`` (the worker's watermark) still floors the walk, so the answer matches
        ``closed_visits``' universe exactly.
        """
        floor = int(since_id) if since_id is not None else 0
        cutoff = int(now_ms) - int(gap_ms)
        with self._lock:
            # `+id`: keep the planner on idx_frames_motion_recv (motion equality, recv_ts
            # order, rowid in the entry) rather than a rowid range + sort. Pinned by a test.
            newest = self._conn.execute(
                "SELECT id, recv_ts FROM frames WHERE motion = 1 AND +id > ?"
                " ORDER BY recv_ts DESC, id DESC LIMIT 1",
                (floor,),
            ).fetchone()
            if newest is None or int(newest[1]) < cutoff:
                return None
            start_id = int(newest[0])
            prev_ts = int(newest[1])
            cur_ts, cur_id = int(newest[1]), int(newest[0])
            done = False
            while not done:
                rows = self._conn.execute(
                    # Keyset on (recv_ts, id) descending. `recv_ts <= ?` is the range the
                    # index seeks on; the OR only trims the equal-timestamp tie.
                    "SELECT id, recv_ts FROM frames WHERE motion = 1 AND +id > ?"
                    " AND recv_ts <= ? AND (recv_ts < ? OR id < ?)"
                    " ORDER BY recv_ts DESC, id DESC LIMIT ?",
                    (floor, cur_ts, cur_ts, cur_id, self._OPEN_VISIT_PAGE),
                ).fetchall()
                for row_id, ts in rows:
                    if prev_ts - int(ts) > gap_ms:
                        done = True
                        break
                    start_id = min(start_id, int(row_id))
                    prev_ts = int(ts)
                    cur_ts, cur_id = int(ts), int(row_id)
                if len(rows) < self._OPEN_VISIT_PAGE:
                    done = True
            (latest,) = self._conn.execute("SELECT COALESCE(MAX(id), 0) FROM frames").fetchone()
        return start_id, int(latest)

    def visit_start(
        self,
        frame_id: int,
        floor_ts: "int | None",
        *,
        bridge_since_ms=_BRIDGE_SAVED,
    ) -> "int | None":
        """The ``recv_ts`` the household visit holding ``frame_id`` starts at — floored.

        The alarm's read of the visit ``events()`` shows (one-visit-for-feed-and-alarm spec):
        it walks BACK over motion frames from the newest one at or before ``frame_id`` (in
        ``(recv_ts, id)`` order), through every gap of at most ``_VISIT_GAP_MS`` and every
        longer gap ``_bridges`` joins, and returns the first frame of that run. For a frame
        after a visit's last motion frame (a non-motion frame, in Tuning) that is the latest
        visit starting at or before it.

        ``floor_ts`` bounds the walk: when the visit reaches back past it, ``floor_ts`` is
        returned. The alarm passes its vote's own floor (the two-minute lookback, or the
        previous alarm's end if later) — nothing older can vote — so the read once a second
        costs at most two minutes of motion frames however long a cat naps, the starvation
        class of entries 102-105 that ``open_visit``'s bounded walk also avoids. ``None`` is
        the one unbounded walk made when an alarm starts, to record the exact start.

        ``frame_id`` gone (evicted, cleared) or no motion frame at or before it: ``floor_ts``.
        Not ``open_visit``: that walk is floored at the live-naming watermark, which sits
        above the earlier, already-named part of a still cat's visit — the frames the vote needs.
        """
        since = self.visit_bridge_since() if bridge_since_ms is _BRIDGE_SAVED else bridge_since_ms
        floor = None if floor_ts is None else int(floor_ts)
        # Keyset on (recv_ts, id) descending off idx_frames_motion_recv, as open_visit walks;
        # `recv_ts <= ?` is the range the index seeks on, the OR only trims the tie. Plans
        # pinned by a test.
        prev_sql = (
            "SELECT id, recv_ts FROM frames WHERE motion = 1"
            " AND recv_ts <= ? AND (recv_ts < ? OR id < ?)"
        )
        with self._lock:
            row = self._conn.execute("SELECT recv_ts FROM frames WHERE id = ?", (int(frame_id),)).fetchone()
            if row is None:
                return floor
            ts = int(row[0])
            first = self._conn.execute(
                prev_sql + " ORDER BY recv_ts DESC, id DESC LIMIT 1", (ts, ts, int(frame_id) + 1)
            ).fetchone()
        if first is None:
            return floor
        cur_id, cur_ts = int(first[0]), int(first[1])
        if floor is not None and cur_ts < floor:
            return floor
        while True:
            if floor is None:
                sql, params = prev_sql, [cur_ts, cur_ts, cur_id]
            else:
                sql, params = prev_sql + " AND recv_ts >= ?", [cur_ts, cur_ts, cur_id, floor]
            with self._lock:
                rows = self._conn.execute(
                    sql + " ORDER BY recv_ts DESC, id DESC LIMIT ?", params + [_VISIT_START_PAGE]
                ).fetchall()
            for pid, pts in rows:
                if not self._joins((int(pid), int(pts)), (cur_id, cur_ts), since):
                    return cur_ts
                cur_id, cur_ts = int(pid), int(pts)
            if len(rows) < _VISIT_START_PAGE:
                break
        if floor is None:
            return cur_ts  # the oldest motion frame in the store
        # The walk reached the floor: one probe below it says whether the visit goes on past it.
        with self._lock:
            pred = self._conn.execute(
                prev_sql + " ORDER BY recv_ts DESC, id DESC LIMIT 1", (cur_ts, cur_ts, cur_id)
            ).fetchone()
        if pred is not None and self._joins((int(pred[0]), int(pred[1])), (cur_id, cur_ts), since):
            return floor
        return cur_ts

    def _joins(self, before: "tuple[int, int]", after: "tuple[int, int]", since_ms: "int | None") -> bool:
        """Whether two consecutive motion frames ``(id, recv_ts)`` are in one household visit:
        within ``_VISIT_GAP_MS`` (one cluster), or a longer gap ``_bridges`` joins. Reads the
        two frames' boxes only when the gap could bridge."""
        gap = after[1] - before[1]
        if gap <= _VISIT_GAP_MS:
            return True
        if since_ms is None or after[1] < since_ms or gap > _BRIDGE_MAX_GAP_MS:
            return False
        details = self._yolo_details([before[0], after[0]])
        return self._bridges(
            (before[1], details.get(before[0])), (after[1], details.get(after[0])), since_ms
        )

    def alarm_frames(
        self,
        model_version_id: int,
        since_ts: int,
        *,
        until_ts: "int | None" = None,
        oracle: str = "yolo-serial",
    ) -> "list[tuple[int, int, int, float]]":
        """The alarm step's COUNTED frames received at or after ``since_ts``, oldest first.

        ``until_ts`` (inclusive) bounds the read above, for the replay tool
        (``compute.tools.alarm_replay``); the worker reads up to the newest frame.

        A counted frame is one the feed would call a cat AND the gallery has placed: it
        carries an ``oracle`` present verdict whose (cat-only) max-box score is at or
        above ``_ANNOTATE_MIN_CONF`` — the floor the feed's subject rule and the
        annotation queue use, because boxes between the recall-first 0.15 and 0.3 are what
        the feed files as noise — and an ``identifications`` MATCH row (``cat_id`` not
        NULL) for ``model_version_id``. Returns ``(frame_id, recv_ts, cat_id, distance)``;
        the threshold is NOT applied (the caller votes with ``_aggregate_identity``, which
        applies it, exactly as the feed does).

        Read once a second over up to two minutes of frames (~1,400 rows during a long
        presence), so the join order is PINNED
        (``CROSS JOIN``, which constrains order in SQLite without changing meaning):
        ``frames`` outer via the ``idx_frames_recv_ts`` seek, then each side probed by its
        primary key. Left to the planner with no ANALYZE stats it drives from
        ``idx_analysis_analyzer_verdict`` and walks the oracle's whole partition — the
        mis-plan of entries 229/265/276/307/385/391. Pinned by a test.
        """
        upper = "" if until_ts is None else " AND f.recv_ts <= ?"
        params: list = [int(since_ts)] + ([] if until_ts is None else [int(until_ts)])
        with self._lock:
            rows = self._conn.execute(
                "SELECT f.id, f.recv_ts, i.cat_id, i.distance"
                " FROM frames f CROSS JOIN analysis a CROSS JOIN identifications i"
                " WHERE f.recv_ts >= ?" + upper +
                " AND a.frame_id = f.id AND a.analyzer = ? AND a.verdict = 1 AND a.score >= ?"
                " AND i.frame_id = f.id AND i.model_version_id = ? AND i.cat_id IS NOT NULL"
                " ORDER BY f.recv_ts ASC, f.id ASC",
                params + [oracle, _ANNOTATE_MIN_CONF, int(model_version_id)],
            ).fetchall()
        return [(int(fid), int(ts), int(cid), float(dist)) for fid, ts, cid, dist in rows]

    def direction_frames(
        self, since_id: int, until_id: int, *, oracle: str = "yolo-serial"
    ) -> "list[tuple[int, int, str, list[list[float]]]]":
        """Motion frames ``since_id``..``until_id`` that carry a cat box, oldest first.

        For the direction replay tool (``compute.tools.direction_replay``). A frame is
        returned when it is a motion frame with an ``oracle`` present verdict whose
        (cat-only) max-box score is at or above ``_ANNOTATE_MIN_CONF`` — the feed's own
        noise floor — and is left with at least one cat box at or above that floor.
        Returns ``(frame_id, recv_ts, path, cat_boxes)``, ordered by ``(recv_ts, id)``,
        ``cat_boxes`` being EVERY such box as ``[x1, y1, x2, y2, conf]``.

        Not ``_present_frames``: that keeps only the best box and ignores motion, so it
        cannot see a second cat. Not ``alarm_frames``: that needs a gallery match per
        frame, and direction does not depend on who the cat is. The join order is pinned
        (``CROSS JOIN`` from ``frames``, then ``analysis`` by its key) as in ``alarm_frames``.
        The unary ``+`` keeps the planner on the id range: without it, it takes the motion
        index and walks every motion frame ever stored (60 ms a visit). Pinned by a test.
        Read-only; one lock hold for the query, the box parsing is outside it.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT f.id, f.recv_ts, f.path, a.detail"
                " FROM frames f CROSS JOIN analysis a"
                " WHERE f.id >= ? AND f.id <= ? AND +f.motion = 1"
                " AND a.frame_id = f.id AND a.analyzer = ? AND a.verdict = 1 AND a.score >= ?"
                " ORDER BY +f.recv_ts ASC, f.id ASC",
                (int(since_id), int(until_id), oracle, _ANNOTATE_MIN_CONF),
            ).fetchall()
        out: "list[tuple[int, int, str, list[list[float]]]]" = []
        for fid, ts, path, detail in rows:
            cats: "list[list[float]]" = []
            for box in self._detail_boxes(detail):
                if self._box_class(box) != _COCO_CAT_CLASS_ID:
                    continue
                try:
                    x1, y1, x2, y2, conf = (float(v) for v in box[:5])
                except (TypeError, ValueError):
                    continue
                if conf >= _ANNOTATE_MIN_CONF:
                    cats.append([x1, y1, x2, y2, conf])
            if cats:
                out.append((int(fid), int(ts), path, cats))
        return out

    def events(
        self,
        since_id: "int | None",
        until_id: "int | None",
        *,
        min_frames: int = 1,
        limit: int = _MAX_EVENTS,
        with_subject: bool = True,
        with_labels: bool = False,
        with_alarms: bool = False,
        with_direction: bool = False,
        bridge_since_ms=_BRIDGE_SAVED,
    ) -> dict:
        """The user-facing activity feed: motion frames clustered into events, newest-first.

        Returns ``{"events": [...], "truncated": bool}``. Each event is a run of
        MOTION frames close in time — "something happened at the door" — built for
        the activity page (see the activity-page spec), the oracle-free, human-facing
        cousin of ``visits``: it needs no oracle sweep, so the view is populated the
        moment any frames are collected.

        Clusters ONLY ``frames.motion = 1``. This is the load-bearing choice: the
        collector saves EVERY frame continuously (~5–10 fps), so gap-splitting *all*
        frames would find no gaps and yield one blob per collection session — time
        gaps only exist among the sparse motion frames. Clustering reuses the shared
        ``_gap_split`` primitive with ``_VISIT_GAP_MS``, exactly as ``visits`` does,
        so the two clusterings can never drift.

        ``since_id`` / ``until_id`` are the same optional inclusive id scope every
        windowed read shares (``None`` = unbounded on that side; both ``None`` =
        whole store), which the client resolves a date filter into via
        ``resolve_ts_range``. Clusters with fewer than ``min_frames`` motion frames
        are dropped (a per-event noise floor; default 1 keeps every cluster).

        Only the newest ``_EVENT_SCAN_FRAMES`` motion frames in scope are read (the
        feed's events are the newest ``limit``, which live in the recv_ts TAIL), so
        the scan is bounded no matter how large the store grows — reading the whole
        motion history is what made this feed degrade as frames accumulated. If more
        motion frames than the cap fall in scope, the oldest event in the read window
        may be partial, so it is dropped and ``truncated`` is set (see below).

        Per surviving cluster the record is::

            {start_id, end_id, start_ts, end_ts, n_frames, rep_frame_id,
             identity, subject, detection}

        ``start_id``/``end_id`` = min/max frame id in the cluster (the id span the
        player fetches its frames over); ``start_ts``/``end_ts`` = first/last
        ``recv_ts``; ``n_frames`` = motion-frame count; ``rep_frame_id`` = the
        highest-``area`` frame (tie-break by id), matching how ``visits`` picks a
        representative — the peak-area frame is likelier to show the cat prominently
        than a middle-by-time one.

        ``identity`` answers *which cat* (the active-gallery join below; ``None``
        without a promoted model). ``subject`` answers *what is it* — the read-time
        classification (event-subject-classification spec) from the span's
        ``yolo-serial`` boxes plus a motion floor::

            {kind: 'cat'|'person'|'unanalyzed'|'corrupted'|'unrecognized'|'motion_only', ...}

        A positive cat detection always wins (``kind='cat'``; ``identity`` then
        carries resident/neighbour/unknown-cat). Otherwise ``person`` if YOLO named
        one; else ``unanalyzed`` when the span carries no ``yolo-serial`` row at all
        (the detector has never looked — not a measurement, so none of the rungs below
        may speak for it); else ``corrupted`` when YOLO saw NOTHING and any frame in the
        visit carries a ``corruption`` verdict (glitch-explained,
        deprioritised-not-hidden); else the motion floor splits substantial-but-unnamed
        motion (``unrecognized``) from trivial noise (``motion_only``) — so no event is
        ever a silent blank. See ``_classify_subject`` for the ladder.

        ``detection`` records per-visit ``yolo-serial`` detection aggregates over the
        visit's MOTION frames — ``{ratio, conf_max, conf_mean}`` — combining the
        cat/person classes into one detection-density signal, RAW (no
        ``_ANNOTATE_MIN_CONF`` floor, unlike the subject ladder). ``ratio`` = (motion
        frames with >=1 such box) / ``n_frames``; ``conf_max``/``conf_mean`` are over
        those per-frame max confidences, ``null`` when the visit has none. ``ratio`` is
        ``null`` (not 0.0) when NONE of the visit's motion frames were swept — "not
        measured", distinct from a swept-but-zero-detection ``ratio`` of 0.0 (a real
        miss) — so a not-measured visit → ``{ratio: null, conf_max: null, conf_mean: null}``.
        Read-time (not persisted); the data layer for a future YOLO-recall evaluation feature.

        Events are sorted NEWEST-FIRST (``start_ts`` desc, tie-break ``start_id``
        desc) and capped at ``limit`` (clamped into ``[1, _MAX_EVENTS]``).
        ``truncated`` is True when the ``limit`` cap dropped events OR the frame-scan
        cap was hit (older events exist beyond the read window) — either way the UI
        prompts for a narrower date range.

        ``with_subject=False`` skips the ``subject``/``detection`` annotation (and the
        per-span ``analysis`` reads that feed it), returning records WITHOUT those two
        keys. For identity-only callers — ``cats_overview`` reuses this feed purely for
        "which cat, when", and computing a subject it never reads is the single most
        expensive part of the call.

        ``with_labels=True`` adds ``labelled`` — whether the span holds a
        ``dataset_items`` row, i.e. whether anyone has already decided this visit (see
        the skip-handled-visits spec). Opt-IN, the mirror of ``with_subject``'s opt-out:
        only the activity feed's own route reads it, while ``cats_overview`` and
        ``door_stats`` (which pages this call for counts alone) must not pay a per-span
        read for a key they never look at. A BOOLEAN, not a count — every consumer
        reduces it to yes-or-no, and ``EXISTS`` stops at a span's first row where
        ``COUNT`` would walk them all.

        ``with_direction=True`` adds ``direction`` — ``entered`` | ``left`` | ``none`` |
        ``unsure`` on an event named as one of our cats, ``None`` on every other.

        ``with_alarms=True`` adds ``alarms`` — the foreign-cat alarm episodes this visit
        SET OFF (see the user-visit-alarm-mark spec): the ``actions`` rows (``mode='on'``)
        whose deciding frame's ``frame_recv_ts`` lies in ``[start_ts, end_ts +
        _VISIT_GAP_MS]``, in start order, each ``{start_ts, end_ts, ended, verdict,
        cat_id, cat_name, clips_played, clips_failed, pi_disabled}``. Always present under
        the opt-in, as an empty list when none. Opt-in for the same reason as
        ``with_labels``: only the activity route reads it. An episode decided under the
        bridged-visit vote — ``start_ts`` at or after the bridge start date — also carries
        ``frame_recv_ts``, ``n_votes``, ``n_counted`` and ``trigger``, which the player's
        Alarm row explains it with (one-visit-for-feed-and-alarm spec). An older episode's
        vote could reach into earlier cards, so those fields would mislead about it and it
        carries none.

        **Bridging** (one-visit-for-feed-and-alarm spec): after ``_gap_split``, consecutive
        clusters the bridge rule joins (``_bridges`` — a cat sitting still across a gap the
        motion-only store left empty) become ONE event, BEFORE ``min_frames`` and the page
        cap, since bridging changes how many events there are. A bridged event is the union
        of its clusters: ``start_*`` from the first, ``end_*`` from the last, ``n_frames``
        summed, ``rep_frame_id`` the peak-area frame over all. Only gaps ending at or after
        the saved bridge start date bridge; ``bridge_since_ms`` overrides that date (the
        replay tool passes 0, "bridge everything"). Every per-span read below then runs over
        the bridged span, unchanged.
        """
        limit = max(1, min(int(limit), _MAX_EVENTS))
        min_frames = max(1, int(min_frames))

        frags, params = _range_bounds("id", since_id, until_id)
        where = " AND ".join(["motion = 1"] + frags)
        # Read only the newest _EVENT_SCAN_FRAMES motion frames, not the whole motion
        # history: the feed returns the newest _MAX_EVENTS events, which are the most
        # recent in time and therefore live in the TAIL of recv_ts order. Fetching DESC
        # + LIMIT is served in exact order by idx_frames_motion_recv (no temp b-tree),
        # so the scan is bounded regardless of how large the store grows — the whole-
        # history scan is what made this feed slow more and more as frames accumulated.
        # Fetch one extra row to detect whether older motion frames exist beyond the cap.
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, recv_ts, area FROM frames WHERE " + where +
                " ORDER BY recv_ts DESC, id DESC LIMIT ?",
                params + [_EVENT_SCAN_FRAMES + 1],
            ).fetchall()
        scan_capped = len(rows) > _EVENT_SCAN_FRAMES
        rows = rows[:_EVENT_SCAN_FRAMES]
        rows.reverse()  # back to recv_ts ASC, id ASC for gap-clustering

        # Cluster + build records outside the lock (pure Python over the fetched
        # rows, restored to recv_ts-ascending order above).
        events: "list[dict]" = []
        # start_id → the cluster's PEAK motion area, fed to the subject floor branch
        # below. Kept out of the returned record (subject carries it when relevant);
        # start_id is unique per event (clusters are disjoint id ranges).
        peak_area_by_start: "dict[int, float]" = {}
        bridge_since = self.visit_bridge_since() if bridge_since_ms is _BRIDGE_SAVED else bridge_since_ms
        # Bridging runs HERE — after the gap split, before the min_frames floor and the page
        # cap — because it changes how many events there are. A group is one cluster, or the
        # several a cat sitting still was split into; it is built as the union of its rows.
        for group in self._bridge_clusters(self._gap_split(rows, _VISIT_GAP_MS, lambda r: r[1]), bridge_since):
            cluster = group[0] if len(group) == 1 else [r for c in group for r in c]
            n_frames = len(cluster)
            if n_frames < min_frames:
                continue
            ids = [int(r[0]) for r in cluster]
            # area is NOT NULL; tie-break by id so the pick is deterministic,
            # matching ``visits``'s ``(area, id)`` representative rule. rep's area
            # IS the cluster's peak area (max), reused for the subject motion floor.
            rep = max(cluster, key=lambda r: (r[2], r[0]))
            start_id = min(ids)
            peak_area_by_start[start_id] = float(rep[2])
            events.append(
                {
                    "start_id": start_id,
                    "end_id": max(ids),
                    "start_ts": int(cluster[0][1]),
                    "end_ts": int(cluster[-1][1]),
                    "n_frames": n_frames,
                    "rep_frame_id": int(rep[0]),
                }
            )

        # Newest-first: most recent event on top, ties broken by id so ordering is
        # stable across calls.
        events.sort(key=lambda e: (e["start_ts"], e["start_id"]), reverse=True)
        # When the scan hit its cap, older motion frames exist beyond the read window,
        # so (a) more events exist than we can show → truncated, and (b) the OLDEST
        # cluster in the window may be missing its head (earlier frames fell just past
        # the tail), so drop it as potentially-partial. It's the last element after the
        # newest-first sort; if there were already > limit clusters it sits beyond the
        # cap and the pop is a no-op on the returned slice, so the pop is always safe.
        # The same drop covers a BRIDGED visit whose head lies past the window: its
        # earliest cluster is the window's oldest, so it is that oldest event.
        truncated = len(events) > limit or scan_capped
        if scan_capped and events:
            events.pop()
        events = events[:limit]

        # Nothing survived the cluster/cap → nothing to annotate.
        if not events:
            return {"events": events, "truncated": truncated}

        # The active model serves BOTH the identity join (below) and the subject
        # motion floor (next): fetched once, lock free (clustering released it), and
        # `active_model()` re-acquires the lock per the single-lock discipline.
        model = self.active_model()
        # Every annotation read below is scoped to each event's OWN id span, one
        # indexed range read per event, NOT one read over the events' overall
        # [min start_id, max end_id] envelope. The envelope is the wrong unit: the
        # returned events are the newest `limit` clusters, so it stretches across
        # every frame between the oldest and newest of them — and under continuous
        # capture the ~95% of those frames that fall BETWEEN visits carry rows that
        # match no event and are discarded after being materialised. Measured at 1.5M
        # frames with a full yolo-serial sweep: 530 ms for 1.5M envelope rows vs 9 ms
        # for the 20k that actually lie inside a span, all of it under the shared write
        # lock (so the envelope read also stalled the collector). Per-span keeps the
        # cost proportional to what the feed shows, flat in store size.
        spans = [(e["start_id"], e["end_id"]) for e in events]

        # --- Read-time subject classification (event-subject-classification spec).
        # Annotate each RETURNED event with a `subject` — YOLO's "what is it" — from
        # the span's `yolo-serial` analysis rows plus a motion floor. Read regardless
        # of verdict: a person box rides a verdict=0 row (verdict stays cat-only),
        # so the classifier must see those rows the identify path ignores. The floor
        # is resolved ONCE from the same active model's `metrics.subject_floor` (learned
        # at gallery-build), falling back to a conservative hardcoded default so the
        # feed still labels motion pre-calibration (no model, or a model with no floor).
        # Resolve the floor from the active model's stamped subject_floor, MERGED over the
        # conservative default so a missing/partial stamp always yields BOTH min_area and
        # min_frames — no model, metrics None, no subject_floor key, a too-few-visits None,
        # or even a floor dict lacking a key all fall back per-key. _classify_subject indexes
        # both, so a partial floor must never KeyError the whole feed.
        # Skipped wholesale for an identity-only caller (`with_subject=False`), which is
        # what makes `cats_overview`'s reuse of this feed cheap — these two reads plus
        # their per-row JSON parse are the bulk of the call.
        if with_subject:
            _metrics = (model or {}).get("metrics") or {}
            _stamped_floor = _metrics.get("subject_floor")
            floor = {**_SUBJECT_FLOOR_DEFAULT, **(_stamped_floor if isinstance(_stamped_floor, dict) else {})}
            with self._lock:
                # One read PER EVENT SPAN (see `spans` above), each an indexed range seek,
                # and ALL verdicts (no verdict filter).
                # JOIN frames.motion so the per-visit detection aggregates can count only
                # the visit's MOTION frames (a yolo-serial row can ride a non-motion frame
                # whose id falls inside the span under continuous capture — that must NOT
                # count toward the ratio; the subject ladder's class_conf still merges over
                # all rows, unchanged).
                # `+a.analyzer` DE-INDEXES that term, exactly as `_resolve_flag` does
                # (changelog 229, which warned this query shape here still carried the
                # mis-plan). The store runs no ANALYZE, so with no `sqlite_stat1` SQLite
                # prefers `idx_analysis_analyzer_verdict` on the equality and scans the
                # WHOLE yolo-serial partition — once PER SPAN, which the always-on oracle's
                # full coverage makes as big as the store. Measured at 1.5M frames over one
                # 100-event page: 19.5 s as an indexed equality vs 4.8 ms seeking the
                # frame_id range (the old envelope query was 538 ms), so without the hint
                # the per-span read is a 36x REGRESSION on the very path it speeds up.
                # `+` removes the term from index selection only — results are identical.
                subj_by_event = [
                    self._conn.execute(
                        "SELECT a.detail, f.motion FROM analysis a"
                        " JOIN frames f ON f.id = a.frame_id"
                        " WHERE +a.analyzer = 'yolo-serial' AND a.frame_id BETWEEN ? AND ?",
                        (int(e_lo), int(e_hi)),
                    ).fetchall()
                    for e_lo, e_hi in spans
                ]
                # Corruption presence: ANY frame in the visit's id span [start_id, end_id] with a
                # corruption verdict=1 — motion or not; a glitch anywhere in the visit's window is
                # enough. No-detection + this →
                # `corrupted`. Deliberately NOT motion-filtered: a corruption-adjacent missed cat
                # landing in `corrupted` is an accepted loss — YOLO misses on corruption-FREE
                # visits (plain `unrecognized`) are plentiful and cleaner to learn from, a miss
                # co-occurring with corruption is confounded anyway, and `corrupted` stays
                # reachable. Read-time — no such frames → can't fire, stays `unrecognized`.
                # Only PRESENCE is needed, so this stops at the span's first hit rather than
                # materialising every corrupt frame id in it.
                # `+analyzer` for the same reason as above. This one looks free TODAY only
                # because no corruption verdict=1 rows exist to walk: the (analyzer, verdict)
                # index seek lands on an empty range. Once a corruption sweep flags any real
                # fraction of the store, the indexed form walks every corrupt frame per span
                # while the frame_id seek stays proportional to the span.
                corrupt_by_event = [
                    self._conn.execute(
                        "SELECT 1 FROM analysis"
                        " WHERE +analyzer = ? AND verdict = 1 AND frame_id BETWEEN ? AND ?"
                        " LIMIT 1",
                        (_CORRUPTION_ANALYZER, int(e_lo), int(e_hi)),
                    ).fetchone() is not None
                    for e_lo, e_hi in spans
                ]
            # The detection classes the aggregates combine into one density signal.
            _det_classes = (_COCO_CAT_CLASS_ID, _COCO_PERSON_CLASS_ID)
            for i, event in enumerate(events):
                # Merge each frame's per-class max confidence into a span-wide max (subject
                # ladder), AND collect the per-MOTION-frame max detection confidence over
                # {cat, person} — RAW, no _ANNOTATE_MIN_CONF floor (record the full
                # distribution for the future eval feature; the ladder keeps its own floor).
                class_conf: "dict[int, float]" = {}
                det_frame_confs: "list[float]" = []  # per motion frame with >=1 detection
                n_swept_motion = 0  # the visit's motion frames that carry a yolo-serial row
                for detail, motion in subj_by_event[i]:
                    classes = self._subject_classes(detail)
                    for cls, conf in classes.items():
                        if conf > class_conf.get(cls, 0.0):
                            class_conf[cls] = conf
                    if motion:
                        n_swept_motion += 1
                        frame_confs = [classes[c] for c in _det_classes if c in classes]
                        if frame_confs:
                            det_frame_confs.append(max(frame_confs))
                # ratio DISTINGUISHES "not measured" from "measured miss": null (UI '-') when
                # NONE of the visit's motion frames were swept (coverage unknown), vs 0.0 (a
                # real YOLO miss) when swept but nothing detected — so a future recall stat can
                # tell the two apart. Denominator is the visit's motion-frame count (n_frames);
                # a PARTIALLY-swept visit therefore deflates ratio (accepted edge case — the
                # live-identify worker sweeps whole visits). conf_max/conf_mean are over the
                # per-motion-frame max detection confidences, null when there are none.
                n_motion = event["n_frames"]
                event["detection"] = {
                    "ratio": None if n_swept_motion == 0 else (len(det_frame_confs) / n_motion),
                    "conf_max": max(det_frame_confs) if det_frame_confs else None,
                    "conf_mean": (sum(det_frame_confs) / len(det_frame_confs)) if det_frame_confs else None,
                }
                # `swept` counts rows over the WHOLE span, not just its motion frames —
                # matching what a span-scoped sweep (the per-visit analyse job) actually
                # fills. It therefore differs from `ratio`'s denominator above: a span
                # swept only on its non-motion frames is swept=True with ratio=None. Rare,
                # and correct in both halves — narrowing this to `n_swept_motion > 0` would
                # call a span unanalyzed that a sweep cannot add a single verdict to.
                event["subject"] = self._classify_subject(
                    class_conf, peak_area_by_start[event["start_id"]], event["n_frames"], floor,
                    corrupt_by_event[i], swept=bool(subj_by_event[i]),
                )

        # --- Already-decided flag (skip-handled-visits spec).
        # Whether each returned event's span holds a `dataset_items` row, so the phone can
        # step past visits it has already dealt with. Per-span like every read above, and
        # EXISTS rather than a count: no consumer reads the magnitude, and this stops at a
        # span's first live row instead of walking every labelled frame in it.
        #
        # The JOIN is on the (src_frame_id, src_recv_ts) PAIR, the clear()-safe key every
        # sibling reader uses (`visit_label_state`, `_present_frames`, `_resolve_flag`):
        # `frames.id` has no AUTOINCREMENT and `clear()` deliberately spares
        # `dataset_items`, so on the id alone a stale pre-clear row would mark a brand-new
        # visit as decided and the nav would skip a visit nobody has ever looked at
        # (changelog 490). It also drops a label whose source frame has since EVICTED —
        # unlike `visit_label_state`, which keeps those — and that is the right failure
        # direction here: a decided visit re-appearing is a nuisance, one silently skipped
        # is work lost. An event exists only over live frames anyway, so the divergence is
        # a knife-edge at the eviction boundary.
        #
        # Plan, measured on this schema with no ANALYZE (changelog 266): SEARCH d USING
        # COVERING INDEX idx_dataset_src over the id range, then SEARCH f USING COVERING
        # INDEX idx_frames_recv_ts — both index-only, and the cost is the span's LABELLED
        # rows. That is already the right shape, so unlike the scoped scorecard (changelog
        # 391) this needs no CROSS JOIN pin; the pin was measured to give the identical
        # plan. Pinned by a TEST regardless (test_events_labelled.py): drive from `frames`
        # instead and the walk becomes every FRAME in the span probing dataset_items per
        # row — the visit's whole length rather than its few labels, per span, under the
        # write lock. Not a full scan, though: SQLite transfers the range through the
        # `f.id = d.src_frame_id` equality (measured — the overstated version of this
        # comment claimed a whole-table scan). Changelog 229/265/276/307/385's class, whose
        # numbers are identical either way, which is how it has recurred five times.
        if with_labels:
            with self._lock:
                labelled_by_event = [
                    self._conn.execute(
                        "SELECT 1 FROM dataset_items d JOIN frames f"
                        " ON f.id = d.src_frame_id AND f.recv_ts = d.src_recv_ts"
                        " WHERE d.src_frame_id BETWEEN ? AND ? LIMIT 1",
                        (int(e_lo), int(e_hi)),
                    ).fetchone() is not None
                    for e_lo, e_hi in spans
                ]
            for i, event in enumerate(events):
                event["labelled"] = labelled_by_event[i]

        # --- Alarm episodes (user-visit-alarm-mark spec).
        # Each foreign-cat alarm episode belongs to the ONE visit that set it off: the event
        # whose window [start_ts, end_ts + _VISIT_GAP_MS] holds the episode's DECIDING frame.
        # Those windows never overlap — `_gap_split` starts a new cluster only past a gap
        # strictly greater than _VISIT_GAP_MS, so a cluster's tail window ends before the
        # next cluster begins — which is what makes the attribution unique. The `+ gap` tail
        # covers Tuning, where the deciding frame can be a non-motion frame just after the
        # visit's last motion frame. Matched by TIME, never by `frame_id`: ids are reused
        # after a Clear (changelog 490/504), recv_ts is not.
        #
        # ONE envelope read per page, deliberately not per span (changelog 256's rule is
        # about the high-cardinality frame/verdict tables): `actions` holds one row per
        # episode, tens a day at most, so the unindexed read is a few rows whatever the
        # store's size. Placed before the no-model return below, because an alarm's record
        # outlives the gallery that decided it.
        if with_alarms:
            lo = min(e["start_ts"] for e in events)
            hi = max(e["end_ts"] for e in events) + _VISIT_GAP_MS
            with self._lock:
                alarm_rows = self._conn.execute(
                    "SELECT a.start_ts, a.end_ts, a.ended, a.verdict, a.cat_id, a.clips_played,"
                    " a.clips_failed, a.pi_disabled, a.frame_recv_ts, c.name,"
                    " a.n_votes, a.n_counted, a.trigger"
                    " FROM actions a LEFT JOIN cats c ON c.id = a.cat_id"
                    " WHERE a.mode = 'on' AND a.frame_recv_ts BETWEEN ? AND ?"
                    " ORDER BY a.start_ts, a.id",
                    (int(lo), int(hi)),
                ).fetchall()
            for event in events:
                event["alarms"] = []
            # The candidate is the event with the greatest start_ts <= the deciding frame's
            # recv_ts; it owns the episode only if the frame also falls inside its tail.
            by_start = events[::-1]   # `events` is newest-first by (start_ts, start_id)
            starts = [e["start_ts"] for e in by_start]
            for (a_start, a_end, ended, verdict, cat_id, played, failed, pi_disabled,
                 frame_ts, cat_name, n_votes, n_counted, trigger) in alarm_rows:
                k = bisect.bisect_right(starts, int(frame_ts)) - 1
                if k < 0 or int(frame_ts) > by_start[k]["end_ts"] + _VISIT_GAP_MS:
                    continue   # unattributed: its visit is not on this page (or anywhere)
                entry = {
                    "start_ts": int(a_start),
                    "end_ts": None if a_end is None else int(a_end),
                    "ended": ended,
                    "verdict": verdict,
                    "cat_id": cat_id,
                    "cat_name": cat_name,
                    "clips_played": int(played),
                    "clips_failed": int(failed),
                    "pi_disabled": bool(pi_disabled),
                }
                # Only an episode decided under the bridged-visit vote (on or after the
                # bridge start date) says how it decided: an older one voted over a presence
                # or window that could reach into EARLIER cards, so "decided N s into this
                # visit, on M frames" would be false about it, and its row reads as before.
                if bridge_since is not None and int(a_start) >= bridge_since:
                    entry.update({
                        "frame_recv_ts": int(frame_ts),
                        "n_votes": None if n_votes is None else int(n_votes),
                        "n_counted": None if n_counted is None else int(n_counted),
                        "trigger": trigger,
                    })
                by_start[k]["alarms"].append(entry)

        # --- Active-model identity join (identification-gallery-activity spec).
        # Annotate each RETURNED event with the active gallery's aggregated identity
        # (or None). Bounded by `limit` events (runs after the cap). With no active
        # model, every event's `identity` is None, so the feed renders exactly like
        # the oracle-free base feed did.
        if model is None:
            for event in events:
                event["identity"] = None
                if with_direction:
                    event["direction"] = None
            return {"events": events, "truncated": truncated}

        # One indexed read of the active model's identifications PER EVENT SPAN (see
        # `spans` above — never the events' overall envelope, whose between-visit
        # identifications match no event and would be materialised only to be
        # discarded), plus one cats lookup — then aggregate per event in pure Python
        # (no numpy).
        with self._lock:
            # `cat_id IS NOT NULL` drops the "processed but un-embeddable" marker rows
            # (see write_identifications_batch): they mark a frame done so the identify
            # pass doesn't re-attempt it, but they carry no identity to aggregate.
            ident_by_event = [
                self._conn.execute(
                    "SELECT cat_id, distance FROM identifications"
                    " WHERE model_version_id = ? AND frame_id BETWEEN ? AND ? AND cat_id IS NOT NULL",
                    (int(model["id"]), int(e_lo), int(e_hi)),
                ).fetchall()
                for e_lo, e_hi in spans
            ]
            # Name AND resident flag per cat: the activity feed distinguishes a
            # resident match (our cat — a "known" chip) from a named foreign/neighbour
            # match (a stranger — flagged distinctly) via `is_resident`.
            cat_rows = self._conn.execute("SELECT id, name, is_resident FROM cats").fetchall()
            cat_names = {cid: name for cid, name, _res in cat_rows}
            cat_residents = {cid: bool(res) for cid, _name, res in cat_rows}

        threshold = model["threshold"]
        for i, event in enumerate(events):
            span = [(int(cid), float(dist)) for cid, dist in ident_by_event[i]]
            event["identity"] = self._aggregate_identity(span, threshold, cat_names, cat_residents)
            # A confident NAMED gallery match (resident/neighbour, cat_id set) is a
            # stronger "is a cat" signal than the yolo-serial box confidence the subject
            # ladder floors at _ANNOTATE_MIN_CONF, so it PROMOTES the subject to 'cat'
            # even when the span's peak cat-box confidence sat in the recall-first
            # [0.15, 0.3) band. Without this, a real (often night / hard-angle) resident
            # whose only detections were low-confidence would carry a resident identity
            # yet a 'motion only'/'unrecognized' subject — hiding the resident chip and
            # diverging the two feeds' resident filters. Promotion upholds the spec's "a
            # positive cat detection always wins". An UNKNOWN-cat identity (cat_id None, a
            # far match) is NOT promoted: at low box confidence it may be an empty-scene
            # phantom, so it stays phantom-safe (unrecognized/motion_only).
            # No `subject` to promote when the caller skipped the classification.
            ident = event["identity"]
            if with_direction:
                ours = ident is not None and ident.get("is_resident")
                event["direction"] = self._visit_direction(event)[0] if ours else None
            if (
                with_subject
                and ident is not None
                and ident.get("cat_id") is not None
                and event["subject"]["kind"] != "cat"
            ):
                event["subject"] = {"kind": "cat"}
        return {"events": events, "truncated": truncated}

    @staticmethod
    def _aggregate_identity(
        span_idents: "list[tuple[int, float]]",
        threshold: "float | None",
        cat_names: dict,
        cat_residents: dict,
    ) -> "dict | None":
        """Aggregate one event span's ``(cat_id, distance)`` identifications into an identity.

        The pure-Python voter behind ``events()``'s identity join (no numpy, no DB).
        ``span_idents`` is every identification whose frame fell inside the event's
        id span; ``threshold`` is the active model's cutoff. A ``None`` threshold
        means the model is UNCALIBRATED, and the fail-safe rule applies: nothing is
        "below", so every event degrades to "unknown cat" rather than confidently
        naming a resident (see the ``threshold is None`` branch). ``cat_names`` maps
        ``cat_id`` → name; ``cat_residents`` maps ``cat_id`` → whether that cat is a
        resident (our cat) vs. a named foreign/neighbour cat. Returns::

            {cat_id, cat_name, is_resident, distance, n_identified, n_frames_voted} | None

        Outcomes (per the spec):

        - **no identifications in the span** → ``None`` (renders as today).
        - **some frame below threshold** → the cat with the most below-threshold
          frames wins (ties broken by that cat's MINIMUM distance); ``distance`` is
          the winner's min distance, ``n_frames_voted`` its below-threshold count,
          ``n_identified`` all identified frames in the span. ``is_resident`` is the
          winner's roster flag — the activity feed marks a non-resident match (a
          named stranger) distinctly from a resident coming home.
        - **identified but none below threshold** → ``{cat_id: None, cat_name:
          None, is_resident: None, ...}`` (an *unknown cat* was seen — nearest match
          too far); ``distance`` is the nearest (min) distance any frame reached,
          ``n_frames_voted`` 0.
        """
        if not span_idents:
            return None
        n_identified = len(span_idents)
        if threshold is None:
            # An uncomputable threshold means the gallery could not be calibrated
            # (e.g. one crop per cat → no same-cat pairs). Per CONCEPT/CLAUDE.md the
            # safe default is to DEGRADE TO UNKNOWN rather than confidently name — an
            # uncalibrated model must never label a foreign cat as a resident. So
            # nothing counts as "below": every event resolves to "unknown cat" until a
            # calibrated model is promoted (the UI flags such a model).
            below: "list[tuple[int, float]]" = []
        else:
            below = [(cid, dist) for cid, dist in span_idents if dist <= threshold]
        if not below:
            # Identified, but nothing near enough → an unknown cat; report the
            # nearest distance any frame reached.
            return {
                "cat_id": None,
                "cat_name": None,
                "is_resident": None,
                "distance": min(dist for _cid, dist in span_idents),
                "n_identified": n_identified,
                "n_frames_voted": 0,
            }
        # Vote among below-threshold frames: per-cat (count, min-distance).
        per_cat: "dict[int, list]" = {}
        for cid, dist in below:
            entry = per_cat.get(cid)
            if entry is None:
                per_cat[cid] = [1, dist]
            else:
                entry[0] += 1
                if dist < entry[1]:
                    entry[1] = dist
        # Winner: most below-threshold frames, tie-broken by that cat's min distance.
        winner_id = min(per_cat, key=lambda cid: (-per_cat[cid][0], per_cat[cid][1]))
        count, min_dist = per_cat[winner_id]
        return {
            "cat_id": winner_id,
            "cat_name": cat_names.get(winner_id),
            "is_resident": cat_residents.get(winner_id, False),
            "distance": min_dist,
            "n_identified": n_identified,
            "n_frames_voted": count,
        }

    @staticmethod
    def _frame_identity(agg: "dict | None") -> "dict | None":
        """Project an ``_aggregate_identity`` result into the per-frame identity overlay.

        The frame-level counterpart to the event-level identity ``events()``
        surfaces: it REUSES ``_aggregate_identity``'s threshold/fail-safe resolution
        (a NULL threshold — uncalibrated model — or a match beyond the cutoff both
        collapse to an "unknown cat", never a confident name) and reshapes it to the
        overlay contract ``{cat_id, cat_name, is_resident, distance, resolved}``.

        ``resolved`` names the outcome so a caller needn't re-derive it:
        ``"resident"`` (one of our cats, matched within threshold), ``"neighbour"``
        (a named foreign cat, matched within threshold), or ``"unknown"`` (no match
        within threshold, or an uncalibrated model). ``None`` passes through as
        ``None`` (no identity to show for the frame). ``distance`` is the matched (or,
        when unknown, the nearest) cosine distance; ``cat_id``/``cat_name`` are
        ``None`` for an unknown match.
        """
        if agg is None:
            return None
        if agg["cat_id"] is None:
            resolved = "unknown"
        else:
            resolved = "resident" if agg["is_resident"] else "neighbour"
        return {
            "cat_id": agg["cat_id"],
            "cat_name": agg["cat_name"],
            "is_resident": agg["is_resident"],
            "distance": agg["distance"],
            "resolved": resolved,
        }

    @staticmethod
    def _classify_subject(
        class_conf: "dict[int, float]",
        peak_area: float,
        n_frames: int,
        floor: dict,
        corruption_present: bool = False,
        swept: bool = True,
    ) -> dict:
        """Classify one event's SUBJECT — "what is it" — per the ladder (spec).

        ``class_conf`` maps a COCO class id → the span-wide max ``yolo-serial``
        confidence for it (merged over the event's frames via ``_subject_classes``);
        ``peak_area`` is the cluster's peak ``frames.area`` (downscaled-ROI fraction);
        ``n_frames`` its motion-frame count; ``floor`` the resolved motion floor
        (learned ``{min_area, min_frames, ...}`` or ``_SUBJECT_FLOOR_DEFAULT``);
        ``corruption_present`` is True when ANY frame in the visit carries a
        ``corruption`` verdict (see ``events()``). ``swept`` is False when the span
        carries NO ``yolo-serial`` row at all — the detector has never looked at this
        visit. A class counts as PRESENT only at conf ``>= _ANNOTATE_MIN_CONF`` — the
        same floor the annotation queue uses to reject the recall-first oracle's
        low-conf empty-scene phantoms, so a hallucinated box never earns a subject chip.

        This is the BOX/motion ladder, in strict precedence::

            1. cat         → {kind: 'cat'}                         # identity carries who
            2. person      → {kind: 'person', conf}
            3. not swept   → {kind: 'unanalyzed', peak_area, n_frames}
            4. corrupted   → {kind: 'corrupted'}                   # NO cat/person box AND corruption_present
            5. peak_area >= floor.min_area OR n_frames >= floor.min_frames
                           → {kind: 'unrecognized', peak_area, n_frames}
            6. else        → {kind: 'motion_only', peak_area, n_frames}

        ``unanalyzed`` exists because rungs 4-6 are all *measurements*, and an unswept
        span supports none of them: without it a never-looked-at visit fell through to
        ``unrecognized``, which claims YOLO looked and found nothing nameable — the
        opposite reading. It outranks ``corrupted`` for the same reason: that rung's
        contract is "YOLO detected NOTHING **and** a glitch explains the motion", and an
        unswept span cannot support the first clause (entry 226's rule — never claim the
        detector rejected frames it never saw). Rungs 1-2 are unreachable when unswept
        (no rows, so no ``class_conf``), so the guard's position between them and
        ``corrupted`` costs nothing. ``swept`` defaults True so a caller testing another
        rung keeps the pre-``unanalyzed`` ladder; ``events()`` passes it explicitly.

        There is deliberately no ``bird`` rung: the detector no longer detects the class
        (see ``compute/analysis/yolo.py``), so bird motion — and a legacy stored bird box
        — files as ``unrecognized``/``motion_only``, which is the honest label for it.

        A positive cat box (step 1) always wins over the size floor, so a cat is never
        second-guessed by geometry — and because ``corrupted`` (step 4) fires only when
        YOLO detected NOTHING, a cat that shares a frame with a glitch still resolves to
        ``cat`` (the corruption fail-safe). ``corrupted`` is deprioritised-not-hidden:
        it marks glitch-explained motion as low-interest so ``unrecognized`` sharpens to
        "cat-scale motion YOLO couldn't name and that isn't a glitch", but a corruption
        that masks a real cat stays reachable in the feed. One rung sits OUTSIDE this
        method: a confident NAMED gallery match can promote a non-cat verdict (including
        ``corrupted``) to ``cat`` — that needs the identity join, so ``events()`` applies
        it after calling this (see the promotion note there). It still outranks
        ``unanalyzed``, so a span holding identifications but no verdicts — what
        ``reanalyze`` leaves behind, since ``clear_analysis`` drops ``analysis`` rows and
        never ``identifications`` — shows its cat rather than a "not analysed" chip.
        Step 3 is the only reachable rung when the span has no ``yolo-serial`` rows; with
        rows but no class info, steps 4-6 divide the outcome, so a pre-model event still
        gets an honest label rather than a blank card.
        """
        if class_conf.get(_COCO_CAT_CLASS_ID, 0.0) >= _ANNOTATE_MIN_CONF:
            return {"kind": "cat"}
        if class_conf.get(_COCO_PERSON_CLASS_ID, 0.0) >= _ANNOTATE_MIN_CONF:
            return {"kind": "person", "conf": class_conf[_COCO_PERSON_CLASS_ID]}
        if not swept:
            return {"kind": "unanalyzed", "peak_area": peak_area, "n_frames": n_frames}
        if corruption_present:
            return {"kind": "corrupted"}
        if peak_area >= floor["min_area"] or n_frames >= floor["min_frames"]:
            return {"kind": "unrecognized", "peak_area": peak_area, "n_frames": n_frames}
        return {"kind": "motion_only", "peak_area": peak_area, "n_frames": n_frames}

    # --- Cat-identity annotation tool: roster + dataset items --------------
    #
    # The label surface (see the cat-identity annotation-tool spec). It reuses the
    # store's building blocks — the ``_gap_split``/``_VISIT_GAP_MS`` visit
    # primitive, the ``analysis`` verdicts, the id-range scope — over two NEW,
    # eviction- and ``clear``-surviving tables (`cats`, `dataset_items`). The store
    # stays cv2-free and stdlib-only: it reads the stored ``yolo-serial`` boxes out
    # of ``analysis.detail`` and records label rows, but NEVER crops or writes an
    # image (the dataset/crops module owns crop file I/O). The virtual annotation
    # queue is derived, not materialised: a ``dataset_items`` row exists only once
    # the owner has decided on a frame, and its absence is what keeps the frame in
    # the queue. All ops go through the single connection + single lock like the
    # rest of the store.

    @staticmethod
    def _detail_boxes(detail_text: "str | None") -> list:
        """The ``boxes`` list from an ``analysis.detail`` JSON, or ``[]``.

        The shared, tolerant parse behind ``_best_box`` and ``_subject_classes`` —
        factored so the two can never drift on how a stored detail is decoded.
        Missing text, invalid JSON, a non-dict payload, or a non-list ``boxes`` all
        collapse to ``[]``; the per-box shape/class is left to ``_box_class``.
        """
        if not detail_text:
            return []
        try:
            detail = json.loads(detail_text)
        except (ValueError, TypeError):
            return []
        boxes = detail.get("boxes") if isinstance(detail, dict) else None
        return boxes if isinstance(boxes, list) else []

    @staticmethod
    def _box_class(box) -> "int | None":
        """The COCO class id of one detail box, or ``None`` when it is unusable.

        The single home of the box-shape rule both readers share: a 6-element
        ``[x1,y1,x2,y2,conf,cls]`` box (since the serial persona was broadened past
        cat-only) yields ``int(cls)``; a legacy 5-element ``[x1,y1,x2,y2,conf]`` box
        predates the class tag and was cat-only, so it counts as ``_COCO_CAT_CLASS_ID``;
        a non-list or shorter entry is ``None``. Either usable shape carries the coords
        (0–3) and ``conf`` (4) the callers read.
        """
        if not isinstance(box, (list, tuple)):
            return None
        if len(box) >= 6:
            return int(box[5])
        if len(box) == 5:
            return _COCO_CAT_CLASS_ID
        return None

    @staticmethod
    def _best_box(detail_text: "str | None") -> "tuple[list[float], float] | None":
        """The highest-confidence CAT box in an ``analysis.detail`` JSON, or ``None``.

        ``detail`` is a YOLO analyzer's boxes in the STORED JPEG's own pixel space (so
        a crop of that JPEG is coordinate-consistent). A box counts here only when
        ``_box_class`` says it is a cat (a 6-element ``cls == 15`` box, or a legacy
        5-element cat-only box). Returns ``([x1,y1,x2,y2], conf)`` for the cat box with
        the max ``conf``, or ``None`` when the detail is missing, malformed, or holds
        no cat box — so identify + annotation stay behaviour-preserving (they only ever
        wanted the cat crop), and a person-only frame yields ``None`` here.
        """
        usable = [b for b in Store._detail_boxes(detail_text) if Store._box_class(b) == _COCO_CAT_CLASS_ID]
        if not usable:
            return None
        best = max(usable, key=lambda b: b[4])
        return [float(best[0]), float(best[1]), float(best[2]), float(best[3])], float(best[4])

    # --- The visit bridge (one-visit-for-feed-and-alarm spec; see `_BRIDGE_MIN_IOU`) -------

    @staticmethod
    def _iou(a, b) -> float:
        """Intersection over union of two ``[x1, y1, x2, y2, ...]`` boxes (0.0 when either is empty)."""
        ix = min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0]))
        iy = min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1]))
        if ix <= 0 or iy <= 0:
            return 0.0
        inter = ix * iy
        area_a = (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1]))
        area_b = (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1]))
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    @staticmethod
    def _bridges(
        before: "tuple[int, str | None]", after: "tuple[int, str | None]", since_ms: "int | None"
    ) -> bool:
        """Whether the gap between two CONSECUTIVE motion frames joins their clusters into one visit.

        ``before`` / ``after`` are ``(recv_ts, yolo-serial detail)`` of the last motion frame
        before the gap and the first after it; ``since_ms`` is the bridge start date
        (``None`` = bridge nothing). The single rule every reader of the household's visit
        goes through — the five conditions are at ``_BRIDGE_MIN_IOU``. Missing detection
        (no row, no box) only ever answers no: the visit then splits as before.
        """
        (b_ts, b_detail), (a_ts, a_detail) = before, after
        if since_ms is None or int(a_ts) < int(since_ms):
            return False
        if int(a_ts) - int(b_ts) > _BRIDGE_MAX_GAP_MS:
            return False
        b_best, a_best = Store._best_box(b_detail), Store._best_box(a_detail)
        if b_best is None or a_best is None:
            return False
        if b_best[1] < _ANNOTATE_MIN_CONF or a_best[1] < _ANNOTATE_MIN_CONF:
            return False
        if Store._iou(b_best[0], a_best[0]) < _BRIDGE_MIN_IOU:
            return False
        # No new cat: every cat box after the gap — at ANY confidence, so a faint entering
        # cat still blocks it — must overlap some cat box from before it.
        b_boxes = [b for b in Store._detail_boxes(b_detail) if Store._box_class(b) == _COCO_CAT_CLASS_ID]
        for a in Store._detail_boxes(a_detail):
            if Store._box_class(a) != _COCO_CAT_CLASS_ID:
                continue
            if not any(Store._iou(a, b) >= _BRIDGE_MIN_IOU for b in b_boxes):
                return False
        return True

    def _yolo_details(self, frame_ids) -> "dict[int, str | None]":
        """``frame_id`` → its ``yolo-serial`` ``analysis.detail``, for the frames that have a row.

        The bridge's boundary-box read: a primary-key probe per id (``(frame_id,
        analyzer)``), batched. Plan pinned by a test — on a store with no ANALYZE stats the
        planner could otherwise prefer ``idx_analysis_analyzer_verdict`` on the analyzer
        equality and walk the whole partition (entries 229/265/276/307/385/391).
        """
        ids = sorted({int(i) for i in frame_ids})
        out: "dict[int, str | None]" = {}
        for k in range(0, len(ids), _BRIDGE_IDS_PER_READ):
            chunk = ids[k:k + _BRIDGE_IDS_PER_READ]
            with self._lock:
                rows = self._conn.execute(
                    "SELECT frame_id, detail FROM analysis WHERE analyzer = 'yolo-serial'"
                    " AND frame_id IN (" + ",".join("?" * len(chunk)) + ")",
                    chunk,
                ).fetchall()
            out.update((int(fid), detail) for fid, detail in rows)
        return out

    def _bridge_clusters(self, clusters: "list[list]", since_ms: "int | None") -> "list[list[list]]":
        """Group ``_gap_split``'s recv_ts-ascending motion clusters into visits by the bridge rule.

        Each cluster is a list of rows whose ``[0]`` is the frame id and ``[1]`` its recv_ts.
        Returns the clusters in order, grouped: consecutive clusters land in one group
        exactly when ``_bridges`` joins the gap between them, so a long sit with several
        pauses is one group (the rule is transitive). Only gaps that could bridge — at most
        ``_BRIDGE_MAX_GAP_MS``, ending at or after ``since_ms`` — have their boundary boxes
        read, in one batched read.
        """
        if not clusters:
            return []
        candidates = []
        if since_ms is not None:
            for i in range(len(clusters) - 1):
                b_ts, a_ts = int(clusters[i][-1][1]), int(clusters[i + 1][0][1])
                if a_ts >= since_ms and a_ts - b_ts <= _BRIDGE_MAX_GAP_MS:
                    candidates.append(i)
        joined: "set[int]" = set()
        if candidates:
            details = self._yolo_details(
                [clusters[i][-1][0] for i in candidates] + [clusters[i + 1][0][0] for i in candidates]
            )
            for i in candidates:
                b, a = clusters[i][-1], clusters[i + 1][0]
                if self._bridges(
                    (int(b[1]), details.get(int(b[0]))), (int(a[1]), details.get(int(a[0]))), since_ms
                ):
                    joined.add(i)
        groups: "list[list[list]]" = [[clusters[0]]]
        for i in range(len(clusters) - 1):
            if i in joined:
                groups[-1].append(clusters[i + 1])
            else:
                groups.append([clusters[i + 1]])
        return groups

    @staticmethod
    def _best_detection_box(detail_text: "str | None") -> "tuple[list[float], float, int] | None":
        """Highest-confidence {cat, person} box in a ``detail`` JSON, or ``None``.

        Unlike cat-only ``_best_box``, this shows what the (broadened) serial YOLO
        persona actually detected in the frame — over the same class set the event
        detection aggregates use — so the played-back box is honest about the frame
        even when it differs from the visit's summary chip. Returns
        ``([x1,y1,x2,y2], conf, cls)`` for the max-``conf`` box over that class set,
        sharing ``_detail_boxes`` + ``_box_class`` so the parse and the legacy
        5-element rule stay single-sourced. ``None`` when the detail is missing,
        malformed, or holds no such box — which now includes a frame whose only box is
        a LEGACY bird one, swept before the class was dropped from the detector.
        """
        allowed = (_COCO_CAT_CLASS_ID, _COCO_PERSON_CLASS_ID)
        usable = [
            (b, Store._box_class(b)) for b in Store._detail_boxes(detail_text)
        ]
        usable = [(b, cls) for b, cls in usable if cls in allowed]
        if not usable:
            return None
        best, cls = max(usable, key=lambda bc: bc[0][4])
        return (
            [float(best[0]), float(best[1]), float(best[2]), float(best[3])],
            float(best[4]),
            int(cls),
        )

    @staticmethod
    def _subject_classes(detail_text: "str | None") -> "dict[int, float]":
        """Map each detected COCO class → its max confidence in an ``analysis.detail``.

        Over ALL classes (not just cat), sharing ``_detail_boxes`` + ``_box_class``
        with ``_best_box`` so the parse and the legacy-5-element rule live in one place.
        Each box contributes its class id → the running max ``conf`` for that class.
        This is the signal the event-subject classification ladder reads to decide
        whether a span holds a cat / person when no cat was detected. It stays
        class-agnostic on purpose (a legacy bird box still lands in the map); the
        ladder and the aggregates name the classes they act on.
        """
        by_class: "dict[int, float]" = {}
        for b in Store._detail_boxes(detail_text):
            cls = Store._box_class(b)
            if cls is None:
                continue
            conf = float(b[4])
            if conf > by_class.get(cls, float("-inf")):
                by_class[cls] = conf
        return by_class

    @staticmethod
    def _bbox_area(bbox: "list[float]") -> float:
        """Pixel area of an ``[x1,y1,x2,y2]`` box (clamped at 0 for a degenerate box)."""
        return max(0.0, (bbox[2] - bbox[0])) * max(0.0, (bbox[3] - bbox[1]))

    @staticmethod
    def _bbox_text(bbox) -> "str | None":
        """Serialize a bbox to the ``"x1,y1,x2,y2"`` text the column stores.

        Accepts an ``[x1,y1,x2,y2]`` list/tuple (joined, matching how ``frames``
        stores its motion bbox), an already-formatted string (passed through), or
        ``None`` (a not_cat row has no box) → ``None``.
        """
        if bbox is None:
            return None
        if isinstance(bbox, str):
            return bbox
        return ",".join(str(v) for v in bbox)

    def _present_frames(
        self, oracle: str, since_id: "int | None", until_id: "int | None"
    ) -> "list[dict]":
        """Live ``oracle``-present frames in the window, chronological, box-parsed.

        The shared universe BOTH ``annotation_visits`` (undecided subset →
        queue) and ``label_progress`` (whole set → progress) cluster, so the two
        can never disagree on which frames exist or how they group. One JOINed read
        (frames × ``analysis`` verdict-1 rows for ``oracle`` **at or above
        ``_ANNOTATE_MIN_CONF``**, scoped to the id window) plus an ``EXISTS`` probe
        of ``dataset_items`` keyed on BOTH (``src_frame_id``, ``src_recv_ts``) — the
        ``clear``-safe "already decided" predicate. Each surviving frame is
        ``{id, recv_ts, bbox, score, decided}``; a present frame whose ``detail``
        yields no box (see ``_best_box``) is dropped, so it never enters a visit nor
        the progress count. Ordered by ``recv_ts`` ASC (id ASC tie-break) so
        ``_gap_split`` can consume it directly.

        The confidence floor drops the low-conf phantom detections the recall-first
        oracle scatters on empty frames — otherwise the queue fills with empty-scene
        noise. ``analysis.score`` is the max-box confidence ``_best_box`` also
        surfaces (both from the analyzer's one reduce), so the SQL filter and the
        per-frame ``score`` agree. This floors the queue and the progress readout
        together; the labelled/undo mirror (``labeled_visits``) is deliberately NOT
        floored, so a decision made before the floor stays reviewable.
        """
        frags, params = _range_bounds("f.id", since_id, until_id)
        and_sql = "".join(" AND " + frag for frag in frags)
        with self._lock:
            rows = self._conn.execute(
                "SELECT f.id, f.recv_ts, o.detail,"
                " EXISTS (SELECT 1 FROM dataset_items d"
                "   WHERE d.src_frame_id = f.id AND d.src_recv_ts = f.recv_ts)"
                " FROM frames f"
                " JOIN analysis o ON o.frame_id = f.id AND o.analyzer = ?"
                " WHERE o.verdict = 1 AND o.score >= ?" + and_sql +
                " ORDER BY f.recv_ts ASC, f.id ASC",
                [oracle, _ANNOTATE_MIN_CONF] + params,
            ).fetchall()
        # Box-parse outside the lock (pure Python over the fetched rows).
        frames: "list[dict]" = []
        for row_id, recv_ts, detail, decided in rows:
            box = self._best_box(detail)
            if box is None:
                continue
            bbox, score = box
            frames.append(
                {
                    "id": int(row_id),
                    "recv_ts": recv_ts,
                    "bbox": bbox,
                    "score": score,
                    "decided": bool(decided),
                }
            )
        return frames

    def annotation_visits(
        self,
        oracle: str,
        since_id: "int | None" = None,
        until_id: "int | None" = None,
        *,
        _frames: "list[dict] | None" = None,
    ) -> "list[dict]":
        """The virtual annotation queue: undecided ``oracle``-present visits, chronological.

        Takes the live ``oracle`` (``yolo-serial``)-present frames in the window
        whose (``id``, ``recv_ts``) has NO ``dataset_items`` row, clusters them by
        ``recv_ts`` with the shared ``_gap_split``/``_VISIT_GAP_MS`` primitive (the
        same one ``visits``/``events`` use, so the grouping can't drift), and
        returns one record per visit in ``recv_ts`` order::

            {frames: [{id, recv_ts, bbox: [x1,y1,x2,y2], score, url}, ...],
             rep_frame_id, peak_area, peak_score, span: [lo_ts, hi_ts]}

        ``rep_frame_id`` is the peak box-AREA frame (the fullest dorsal view, best
        for the roster), tie-broken by id, independent of queue order; ``peak_area``
        is that area and ``peak_score`` the best detection confidence in the visit;
        ``span`` is the visit's first/last ``recv_ts``. ``since_id``/``until_id`` are
        the same inclusive id-range scope every windowed read shares (``None`` =
        unbounded), so a bucket scopes the queue exactly like every other tool.

        ``_frames`` is a private hook: pass an already-fetched ``_present_frames``
        result (see ``label_queue``) to skip a second identical JOIN+EXISTS read
        when the caller also needs ``label_progress`` over the same window; omit it
        (the default) to fetch fresh, as every direct/test caller does.

        NOTE: like the disagreement inbox this returns EVERY visit's EVERY frame
        inline, unpaginated — bounded by today's ``yolo-serial`` coverage but a
        known scaling limit as that coverage grows (see the spec's Open questions).
        """
        frames = self._present_frames(oracle, since_id, until_id) if _frames is None else _frames
        queue = [fr for fr in frames if not fr["decided"]]
        visits: "list[dict]" = []
        for cluster in self._gap_split(queue, _VISIT_GAP_MS, lambda fr: fr["recv_ts"]):
            out_frames = [
                {
                    "id": fr["id"],
                    "recv_ts": fr["recv_ts"],
                    "bbox": fr["bbox"],
                    "score": fr["score"],
                    "url": f"/media/{fr['id']}",
                }
                for fr in cluster
            ]
            rep = max(cluster, key=lambda fr: (self._bbox_area(fr["bbox"]), fr["id"]))
            peak_area = self._bbox_area(rep["bbox"])
            self._attach_seed_quality(out_frames, peak_area)
            visits.append(
                {
                    "frames": out_frames,
                    "rep_frame_id": rep["id"],
                    "peak_area": peak_area,
                    "peak_score": max(fr["score"] for fr in cluster),
                    "span": [cluster[0]["recv_ts"], cluster[-1]["recv_ts"]],
                }
            )
        return visits

    def label_progress(
        self,
        oracle: str,
        since_id: "int | None" = None,
        until_id: "int | None" = None,
        *,
        _frames: "list[dict] | None" = None,
    ) -> dict:
        """``{total_visits, decided_visits, crops_labeled}`` for the window.

        Clusters ALL ``oracle``-present frames in the window (the same universe and
        gap primitive as ``annotation_visits``, but INCLUDING already-decided ones)
        so the readout stays consistent with the queue. ``total_visits`` = clusters;
        ``decided_visits`` = clusters whose every frame already has a
        ``dataset_items`` row; ``crops_labeled`` = present frames in the window that
        carry a label row. Because the queue only ever labels present-with-box
        frames, ``crops_labeled`` counts exactly this window's durable label rows
        (label crops whose source frame later evicted fall out of scope, matching
        the queue's live-frame universe).

        ``_frames`` is the same private reuse hook ``annotation_visits`` takes (see
        ``label_queue``); omit it to fetch fresh, as every direct/test caller does.
        """
        frames = self._present_frames(oracle, since_id, until_id) if _frames is None else _frames
        total_visits = 0
        decided_visits = 0
        crops_labeled = 0
        for cluster in self._gap_split(frames, _VISIT_GAP_MS, lambda fr: fr["recv_ts"]):
            total_visits += 1
            decided_flags = [fr["decided"] for fr in cluster]
            crops_labeled += sum(1 for d in decided_flags if d)
            if all(decided_flags):
                decided_visits += 1
        return {
            "total_visits": total_visits,
            "decided_visits": decided_visits,
            "crops_labeled": crops_labeled,
        }

    def label_queue(
        self, oracle: str, since_id: "int | None" = None, until_id: "int | None" = None
    ) -> dict:
        """``{visits, total_visits, decided_visits, crops_labeled}`` in ONE scan.

        ``GET /api/label/visits`` needs both ``annotation_visits`` (the queue) and
        ``label_progress`` (the readout) for the SAME window every call; called
        independently they each run their own ``_present_frames`` — the full
        frames×analysis JOIN plus a per-row ``dataset_items`` EXISTS probe — so the
        route paid that cost twice. This runs ``_present_frames`` once and feeds the
        same list to both via their private ``_frames`` hook; the two return the
        exact values they always did (they still each derive their own subset/gap-
        split from it), just from a shared read.
        """
        frames = self._present_frames(oracle, since_id, until_id)
        return {
            "visits": self.annotation_visits(oracle, since_id, until_id, _frames=frames),
            **self.label_progress(oracle, since_id, until_id, _frames=frames),
        }

    def annotation_queue_page(
        self,
        oracle: str,
        since_id: "int | None" = None,
        until_id: "int | None" = None,
        *,
        limit: int = _ANNOTATE_PAGE_DEFAULT,
        scan_frames: int = _ANNOTATE_SCAN_FRAMES,
        uncertain_only: bool = False,
        min_frames: int = 1,
        require_gallery: bool = False,
    ) -> dict:
        """Bounded annotation queue: newest undecided visits, capped and optionally distance-sorted.

        The scan-bounded companion to ``annotation_visits`` (which materialises EVERY
        undecided visit's EVERY frame — changelog 57's known scaling limit). This reads
        only the newest ``scan_frames`` present-AND-undecided frames in the window, via
        the same DESC-recv_ts + LIMIT technique ``events()`` uses (``_EVENT_SCAN_FRAMES``:
        the queue's freshest visits live in the recv_ts tail), then clusters them — so
        neither the SQL result nor the Python work grows with the store (entries
        102–104). Returns::

            {visits: [...], truncated: bool, ordered_by: 'distance'|'recent', has_model: bool,
             hidden_confident: int, hidden_thin: int, hidden_no_gallery: int,
             hidden_total: int}

        ``require_gallery`` keeps only visits holding at least one crop that would grade
        ``gallery`` (each frame carries its ``seed_quality``) — what a quality-filtered
        build actually enrols, so it is the contribution that earns an operator's attention.
        Default ``False`` is the no-op; the admin page's default-ON lives in the client.

        It does NOT subsume ``min_frames``, and both are kept for that reason. The two
        overlap without either containing the other:

        ===========================  ==============  =================
        visit                        min_frames=2    require_gallery
        ===========================  ==============  =================
        1 frame, score < 0.6         hidden          hidden
        1 frame, score >= 0.6        HIDDEN          SHOWN
        2+ frames, no gallery crop   shown           HIDDEN
        2+ frames, >=1 gallery crop  shown           shown
        ===========================  ==============  =================

        Row 2 is ``seed_quality``'s known defect: a lone frame's ratio is 1.0 by
        construction, so it grades ``gallery`` on a comparison with itself — the least
        trustworthy gallery claim there is, and exactly what the frame floor exists to
        remove. Row 3 is what the frame floor could never express.

        ``min_frames`` drops visits with fewer than that many BOXED frames (this queue's
        universe — frames carrying a cat box at or above ``_ANNOTATE_MIN_CONF``, not every
        frame in the span). It exists because a single-frame visit yields ONE crop, that crop
        will not be gallery-grade, and a gallery-only build and a gallery-only validation run
        both ignore it entirely — so it costs operator attention and returns nothing. Floored
        at 1, which is the no-op default: absent the parameter this answers exactly as it did
        before, plus ``hidden_thin: 0``. Deliberately a frame COUNT rather than "has a
        gallery-grade frame" (the predicate a build actually enrols on): computing that here
        would need a second copy of the client's ``seedQuality`` formula in Python, and that
        formula has a known defect — a one-frame visit's area ratio is 1.0 by construction
        (the frame IS the visit's peak), so its area test cannot fail. Frame count is
        orthogonal to that bug; revisit the grade predicate once the seed is fixed. There is
        no upper clamp: any floor above the largest visit empties the queue legitimately, and
        what keeps that from being SILENT is ``hidden_thin``, not a bound.

        ``uncertain_only`` drops the visits the active model already matched CONFIDENTLY
        to a resident, leaving the ones it found hard — what ARCHITECTURE calls the
        active-learning set. This is the difference between "undecided" (the queue's
        membership rule: no ``dataset_items`` row) and "uncertain" (the model's own
        verdict): a good model does not shrink the queue at all, because every new visit
        is undecided until a human says otherwise, so without this filter weeks of
        correctly-identified visits bury the few that need attention. Filtered BEFORE the
        ``limit`` cap, which is the whole point — applied after, confident visits would
        still consume the page's slots. ``hidden_confident`` counts what it removed, so a
        short page never reads as an empty queue. A NO-OP without an active model (nothing
        has been identified, so nothing is confident) rather than an empty queue.

        All three filters are evaluated TOGETHER, and each hidden count is measured with the
        OTHERS still applied — so each answers "how many more would I see if I relaxed THIS
        control", and unticking any one reveals exactly the number reported. Counting each
        filter's full catch independently would make ``hidden_confident`` include
        confident-and-thin visits that unticking would NOT reveal. The consequence is that a
        visit failing TWO OR MORE predicates appears in NO per-control count, so they do not
        sum to the number hidden — callers must name each beside its own control and must not
        present a total.

        ``hidden_total`` is that number, MEASURED (pre-filter minus post-filter) rather than
        summed from the two. It exists because a caller testing only the per-control counts
        would call the queue CLEAR whenever every remaining visit fails BOTH predicates —
        reachable from the ordinary default-ON floor plus "hide confident matches" — which is
        the "filtered must never read as finished" trap. Gate any "nothing left" celebration
        on this; use the per-control counts only for the text that names what to relax.

        Each visit carries the same shape ``annotation_visits`` returns
        (``frames``/``rep_frame_id``/``peak_area``/``peak_score``/``span``) plus
        ``start_id``/``end_id`` (the frame-id span for playback + the identifications
        join) and ``distance``/``uncertain`` (both ``None`` when no model is active).

        Ordering:

        - **No active model** → newest-first (``span`` start ``recv_ts`` desc,
          ``start_id`` desc); ``ordered_by='recent'``.
        - **Active model** → the active-learning order (``ordered_by='distance'``):
          identified visits WORST-first by nearest distance (largest = least confident =
          most in need of a label), never-identified visits after them (newest-first).
          NOTE: the sort is over the recency-bounded scan (the newest ``scan_frames``),
          so "worst-first" means worst among RECENT undecided visits — a larger-distance
          visit older than that tail won't surface even below ``limit``. Acceptable
          because a visit whose frames have aged out of the store can't be labelled
          anyway; narrow the window to reach older visits that are still present.
          ``distance`` is the visit's MINIMUM identification distance over its span (the
          nearest gallery match any of its frames reached — the same ``distance``
          ``events()``/``_aggregate_identity`` report), or ``None`` if no frame in the
          span was identified against the active model. ``uncertain`` is True when the
          visit is NOT a confident resident match — never identified, an uncalibrated
          (``None``-threshold) model, or a nearest distance ABOVE the model's cutoff (the
          codebase convention: ``distance <= threshold`` = confident; see
          ``_aggregate_identity``) — i.e. exactly the "cases the model finds hard" set the
          active-learning loop feeds back to the queue (ARCHITECTURE).

        ``since_id``/``until_id`` are the same inclusive id-range scope every windowed
        read shares; ``limit`` is clamped to ``[1, _ANNOTATE_PAGE_MAX]``. ``truncated`` is
        True when the frame scan hit its cap (older undecided visits exist beyond the
        window — the oldest, possibly head-truncated, visit is dropped) OR the ``limit``
        cap dropped visits — a narrower window / more pages reach the rest. The active
        model is read OUTSIDE the store lock (``active_model`` re-acquires it, per the
        single-lock discipline).
        """
        limit = max(1, min(int(limit), _ANNOTATE_PAGE_MAX))
        scan_frames = max(1, int(scan_frames))
        # Floored only — a zero/negative value degrades to the no-op rather than raising.
        # Deliberately NOT clamped above the way `limit` is: no upper bound would stop an
        # absurd floor emptying the queue (any value above the largest visit does), and
        # `hidden_thin` is what keeps that from being silent.
        min_frames = max(1, int(min_frames))
        # Active model read OUTSIDE the lock (active_model() re-acquires it).
        model = self.active_model()

        frags, params = _range_bounds("f.id", since_id, until_id)
        and_sql = "".join(" AND " + frag for frag in frags)
        # Newest present-AND-undecided frames only: DESC + LIMIT bounds the scan like
        # events(); the NOT EXISTS is the same clear()-safe "undecided" predicate the
        # queue derives from (the ABSENCE of a dataset_items row keyed on BOTH
        # src_frame_id AND src_recv_ts). Fetch one extra to detect older frames beyond
        # the cap. Floored at _ANNOTATE_MIN_CONF so recall-first phantoms stay out (as
        # _present_frames does), keeping this queue and the unpaginated one the same universe.
        with self._lock:
            rows = self._conn.execute(
                "SELECT f.id, f.recv_ts, o.detail"
                " FROM frames f"
                " JOIN analysis o ON o.frame_id = f.id AND o.analyzer = ?"
                " WHERE o.verdict = 1 AND o.score >= ?"
                "   AND NOT EXISTS (SELECT 1 FROM dataset_items d"
                "       WHERE d.src_frame_id = f.id AND d.src_recv_ts = f.recv_ts)"
                + and_sql +
                " ORDER BY f.recv_ts DESC, f.id DESC LIMIT ?",
                [oracle, _ANNOTATE_MIN_CONF] + params + [scan_frames + 1],
            ).fetchall()
        scan_capped = len(rows) > scan_frames
        rows = rows[:scan_frames]
        rows.reverse()  # back to recv_ts ASC for gap-clustering

        # Box-parse (drop no-box frames) outside the lock.
        frames: "list[dict]" = []
        for row_id, recv_ts, detail in rows:
            box = self._best_box(detail)
            if box is None:
                continue
            bbox, score = box
            frames.append({"id": int(row_id), "recv_ts": recv_ts, "bbox": bbox, "score": score})

        visits: "list[dict]" = []
        for cluster in self._gap_split(frames, _VISIT_GAP_MS, lambda fr: fr["recv_ts"]):
            ids = [fr["id"] for fr in cluster]
            out_frames = [
                {"id": fr["id"], "recv_ts": fr["recv_ts"], "bbox": fr["bbox"],
                 "score": fr["score"], "url": f"/media/{fr['id']}"}
                for fr in cluster
            ]
            rep = max(cluster, key=lambda fr: (self._bbox_area(fr["bbox"]), fr["id"]))
            peak_area = self._bbox_area(rep["bbox"])
            self._attach_seed_quality(out_frames, peak_area)
            visits.append({
                "frames": out_frames,
                "rep_frame_id": rep["id"],
                "peak_area": peak_area,
                "peak_score": max(fr["score"] for fr in cluster),
                "span": [cluster[0]["recv_ts"], cluster[-1]["recv_ts"]],
                "start_id": min(ids),
                "end_id": max(ids),
                "distance": None,
                "uncertain": None,
            })

        truncated = False
        # When the scan hit its cap the OLDEST cluster (index 0, in recv_ts-ASC order)
        # may be missing its head (earlier frames fell just past the tail) → drop it.
        if scan_capped:
            truncated = True
            visits = visits[1:]

        ordered_by = "distance" if model is not None else "recent"
        if model is not None and visits:
            self._attach_queue_distances(visits, model)
            threshold = model["threshold"]
            for v in visits:
                d = v["distance"]
                v["uncertain"] = d is None or threshold is None or d > threshold
            # Identified worst-first (largest nearest distance), never-identified after;
            # both newest-first as the tie-break. Ascending sort: identified group (0)
            # before never-identified (1); within identified, -distance ascending =
            # distance descending; -recv_ts / -id put the newest first on ties.
            visits.sort(
                key=lambda v: (
                    0 if v["distance"] is not None else 1,
                    -v["distance"] if v["distance"] is not None else 0.0,
                    -v["span"][0],
                    -v["start_id"],
                )
            )
        else:
            visits.sort(key=lambda v: (v["span"][0], v["start_id"]), reverse=True)

        # Both filters applied BEFORE the limit cap (see the docstring): applied after, the
        # hidden visits would still eat the page's slots and a filter would appear to do
        # nothing on a busy store. Without a model every `uncertain` is None, so the
        # confidence filter is skipped entirely rather than emptying the queue.
        #
        # Evaluated TOGETHER, not as two sequential filters, because sequencing makes each
        # count depend on which ran first. Each count is measured with the OTHER predicate
        # still applied, so it answers "how many more would I see if I relaxed THIS control"
        # — exactly what the operator toggling one checkbox is asking, and what the status
        # line promises. Counting each filter's full catch independently would let
        # `hidden_confident` include confident-AND-thin visits that unticking would NOT
        # reveal: a promise the page cannot keep, in the readout that exists to stop a
        # filtered queue reading as a finished one.
        #   Consequence: a visit failing BOTH predicates is counted in NEITHER (relaxing
        # either control alone leaves it hidden), so the two counts do not sum to the number
        # hidden — which is why the UI names each beside its own control and shows no total.
        drop_confident = uncertain_only and model is not None

        def _keep_conf(v: dict) -> bool:
            return not drop_confident or bool(v["uncertain"])

        def _keep_thick(v: dict) -> bool:
            return len(v["frames"]) >= min_frames

        def _keep_gallery(v: dict) -> bool:
            if not require_gallery:
                return True
            return any(fr["seed_quality"] == "gallery" for fr in v["frames"])

        hidden_confident = sum(
            1 for v in visits if _keep_thick(v) and _keep_gallery(v) and not _keep_conf(v)
        )
        hidden_thin = sum(
            1 for v in visits if _keep_conf(v) and _keep_gallery(v) and not _keep_thick(v)
        )
        hidden_no_gallery = sum(
            1 for v in visits if _keep_conf(v) and _keep_thick(v) and not _keep_gallery(v)
        )
        kept = [v for v in visits if _keep_conf(v) and _keep_thick(v) and _keep_gallery(v)]
        # Measured, NOT summed from the two above — that is the whole point. A visit
        # failing BOTH predicates is in neither count, so a caller testing only those two
        # would call the queue CLEAR while such visits sit undecided and hidden: the
        # "filtered must never read as finished" trap (entries 97/126/167/304), reached by
        # the ordinary default-ON + "hide confident matches" pair.
        hidden_total = len(visits) - len(kept)
        visits = kept

        if len(visits) > limit:
            truncated = True
            visits = visits[:limit]

        return {
            "visits": visits,
            "truncated": truncated,
            "ordered_by": ordered_by,
            "has_model": model is not None,
            "hidden_confident": hidden_confident,
            "hidden_thin": hidden_thin,
            "hidden_no_gallery": hidden_no_gallery,
            "hidden_total": hidden_total,
        }

    def _attach_seed_quality(self, frames: "list[dict]", peak_area: "float | None") -> None:
        """Stamp each frame with the grade a label written now WOULD give its crop.

        Named apart from ``quality``, which on ``labeled_visits`` is the grade actually
        STORED on the ``dataset_items`` row: the two differ exactly where it matters (a
        ``not_cat`` correction stores NULL, and a re-label re-seeds), so collapsing them
        would make the Labelled tally and the re-label write disagree about one crop.

        Every visit builder calls this with its own ``peak_area``, so a frame's grade is
        always relative to the visit it is being shown in.
        """
        for fr in frames:
            fr["seed_quality"] = seed_quality(
                fr.get("score"), self._bbox_area(fr["bbox"]), peak_area
            )

    def _attach_queue_distances(self, visits: "list[dict]", model: dict) -> None:
        """Set each visit's ``distance`` to the nearest active-gallery match over its span, or ``None``.

        The identifications join for ``annotation_queue_page``'s active-model ordering,
        mirroring ``events()``: ONE indexed read of the active model's real matches
        (``cat_id``/``distance`` both non-NULL — skipping the un-embeddable MARKER rows)
        across the page's overall id span, then a per-visit ``bisect`` slice over the
        frame-id-ordered rows (visits are disjoint id ranges). A visit's ``distance`` is
        the MINIMUM distance in its ``[start_id, end_id]`` slice (its nearest match), or
        ``None`` when no frame in the span was identified. Mutates ``visits`` in place.
        """
        if not visits:
            return
        lo = min(v["start_id"] for v in visits)
        hi = max(v["end_id"] for v in visits)
        with self._lock:
            ident_rows = self._conn.execute(
                "SELECT frame_id, distance FROM identifications"
                " WHERE model_version_id = ? AND frame_id BETWEEN ? AND ?"
                "   AND cat_id IS NOT NULL AND distance IS NOT NULL"
                " ORDER BY frame_id ASC",
                (int(model["id"]), int(lo), int(hi)),
            ).fetchall()
        ident_fids = [r[0] for r in ident_rows]
        for v in visits:
            lo_i = bisect.bisect_left(ident_fids, v["start_id"])
            hi_i = bisect.bisect_right(ident_fids, v["end_id"])
            v["distance"] = min((float(r[1]) for r in ident_rows[lo_i:hi_i]), default=None)

    def visit_label_state(self, oracle: str, start_id: int, end_id: int) -> dict:
        """Can the user app confirm this span's identity in one tap, and what does it hold?

        The single rule behind BOTH ``GET`` and ``POST /api/label/visit`` (see the
        user-app-visit-labelling spec). Living here rather than in each route is the
        point: the probe that decides whether to draw the button and the write that
        refuses must test the same conditions, or the phone offers a tap the server
        then rejects. Returns::

            {can_confirm, reason, identity, has_model,
             n_present, n_undecided, existing: [{label_kind, cat_id, cat_name, n_frames}]}

        ``identity`` is ``_aggregate_identity``'s result over the span — the SAME voter
        ``events()`` uses for the chip the phone is looking at, so the button can never
        confirm a name the feed did not show. ``existing`` is the span's already-written
        ``dataset_items`` rows grouped by decision, biggest group first; more than one
        entry is the "mixed" case (two labelling gestures merged into one event span).
        It is read by ``src_frame_id`` so it survives the frames themselves being
        evicted, which is what the labels outliving the ring buffer means.

        ``reason`` (and ``can_confirm``, which is ``reason == 'ok'``), tested in order:

        - ``no_crop`` — no frame in the span carries a cat box at or above
          ``_ANNOTATE_MIN_CONF``, so there is nothing a label could cut a crop from.
          Named for what is MISSING rather than "no_detection": the floor means a span
          CAN hold faint sub-floor verdicts and still land here, and telling the
          operator nothing was detected would send them to Analyse — which re-runs the
          detector and finds the same faint boxes, a dead end.
        - ``all_labelled`` — every present frame already has a row. Note the converse
          is NOT required: a span holding labels AND undecided frames is confirmable
          for the remainder, because an event's cluster GROWS as later motion lands
          (changelog 224), so a cat that lingers past a confirmation routinely leaves
          an undecided tail. Gating on ``existing`` being empty would strand exactly
          the longest visits, which carry the most crops.
        - ``unnamed`` — no active model, no identification in the span, or the
          aggregate resolved to *unknown cat* (a NULL threshold, or every match too
          far). There is no name on screen to say yes to.
        - ``retired`` — the span resolves to a RETIRED cat. The feed still shows such a
          name (a promoted gallery can predate the retirement), but the desk's own
          picker offers only ``active`` cats, and a retired cat's crops are omitted from
          enrolment (changelog 335) — so confirming one would write a label the operator
          could not have written by hand and no build will ever read.

        Every one of those is "the tap has nothing to write": no crop to cut, nothing left
        undecided, no name on the card, or a name no build will read. NONE of them second-
        guesses what the person is looking at. That line is deliberate, and it is why a
        two-cats-in-the-visit check was removed rather than tuned: the human tapping is
        looking at the frames with the box drawn on them, so they judge how many cats are
        there better than a recall-first detector does — which in practice reported two
        boxes on one cat's head and blocked ordinary visits. If two cats are in shot the
        answer is the ⚑, and the desk's Labelled review is the backstop.
        """
        # Both outside the lock: `active_model` re-acquires it (the single-lock
        # discipline `annotation_queue_page` follows), and `_present_frames` takes it
        # itself. `_present_frames` is the queue's own universe, so `n_undecided` counts
        # exactly the frames a label would write rows for — floor included.
        model = self.active_model()
        present = self._present_frames(oracle, start_id, end_id)
        n_present = len(present)
        n_undecided = sum(1 for fr in present if not fr["decided"])

        with self._lock:
            # Read off idx_dataset_src's leading column, with NO join to `frames`, so a
            # label whose source frame has been evicted still counts — the labels outliving
            # the ring buffer is the point of the table.
            #
            # But keyed on (src_frame_id, src_recv_ts), the `clear()`-safe PAIR every
            # sibling reader uses (`_present_frames`, `_resolve_flag`, `labeled_visits`):
            # `frames.id` has no AUTOINCREMENT, so a `clear()` — which deliberately spares
            # `dataset_items` — restarts ids at 1, and a new visit landing on a reused id
            # range would otherwise match a stale pre-clear row and report "Labelled:
            # OldCat" over a visit nobody ever labelled. The recv_ts comes from
            # `dataset_items` itself; the live pairs come from the frames still present, and
            # a row whose frame is simply GONE is kept, since eviction never reuses an id.
            existing_rows = self._conn.execute(
                "SELECT d.label_kind, d.cat_id, c.name, d.src_frame_id, d.src_recv_ts"
                " FROM dataset_items d LEFT JOIN cats c ON c.id = d.cat_id"
                " WHERE d.src_frame_id BETWEEN ? AND ?",
                (int(start_id), int(end_id)),
            ).fetchall()
            live_ts = {
                int(fid): recv_ts
                for fid, recv_ts in self._conn.execute(
                    "SELECT id, recv_ts FROM frames WHERE id BETWEEN ? AND ?",
                    (int(start_id), int(end_id)),
                ).fetchall()
            }
            ident_rows: "list" = []
            cat_names: dict = {}
            cat_residents: dict = {}
            cat_active: dict = {}
            if model is not None:
                # Byte-for-byte `events()`' identity read, scoped to this one span.
                ident_rows = self._conn.execute(
                    "SELECT cat_id, distance FROM identifications"
                    " WHERE model_version_id = ? AND frame_id BETWEEN ? AND ? AND cat_id IS NOT NULL",
                    (int(model["id"]), int(start_id), int(end_id)),
                ).fetchall()
                cat_rows = self._conn.execute(
                    "SELECT id, name, is_resident, active FROM cats"
                ).fetchall()
                cat_names = {cid: name for cid, name, _res, _act in cat_rows}
                cat_residents = {cid: bool(res) for cid, _name, res, _act in cat_rows}
                cat_active = {cid: bool(act) for cid, _name, _res, act in cat_rows}

        # Group in Python now that the rows carry their key: a row whose frame is LIVE must
        # agree with it on recv_ts (else it is a pre-`clear()` ghost on a reused id); a row
        # whose frame is absent is kept, its label having outlived the frame.
        counts: "dict[tuple, list]" = {}
        for kind, cat_id, name, src_fid, src_ts in existing_rows:
            live = live_ts.get(int(src_fid))
            if live is not None and live != src_ts:
                continue
            key = (kind, cat_id)
            if key in counts:
                counts[key][1] += 1
            else:
                counts[key] = [name, 1]
        existing = [
            {"label_kind": kind, "cat_id": cat_id, "cat_name": name, "n_frames": n}
            for (kind, cat_id), (name, n) in sorted(
                counts.items(), key=lambda kv: (-kv[1][1], kv[0][0] or "")
            )
        ]

        identity = None
        if model is not None:
            span_idents = [(int(cid), float(dist)) for cid, dist in ident_rows]
            identity = self._aggregate_identity(
                span_idents, model["threshold"], cat_names, cat_residents
            )

        if n_present == 0:
            reason = "no_crop"
        elif n_undecided == 0:
            reason = "all_labelled"
        elif identity is None or identity.get("cat_id") is None:
            reason = "unnamed"
        elif not cat_active.get(identity["cat_id"], False):
            # `.get(..., False)` also covers a cat_id with no `cats` row at all — an
            # identification whose cat was DELETED. Same answer as retired: there is
            # nothing a label could legitimately name.
            reason = "retired"
        else:
            reason = "ok"

        return {
            "can_confirm": reason == "ok",
            "reason": reason,
            "identity": identity,
            "has_model": model is not None,
            "n_present": n_present,
            "n_undecided": n_undecided,
            "existing": existing,
        }

    def labeled_visits(
        self, oracle: str, since_id: "int | None" = None, until_id: "int | None" = None
    ) -> "list[dict]":
        """Already-decided ``oracle``-present visits, newest-labelled first — the undo/re-label feed.

        The mirror of ``annotation_visits`` over the DECIDED subset: live ``oracle``
        (``yolo-serial``)-present frames in the window that HAVE a ``dataset_items``
        row, INNER-JOINed to that row for the current identity (``cat_id`` /
        ``label_kind`` / ``quality`` / ``crop_path``) and the cat name, clustered by
        the shared ``_gap_split`` / ``_VISIT_GAP_MS`` primitive so the grouping
        matches the queue's exactly. Each cluster is one past labelling gesture and
        its rows share a decision, so the visit identity is taken from them;
        ``mixed`` flags the rare case where two adjacent-in-time gestures merged into
        one recv_ts cluster. The display ``bbox`` per frame comes from
        ``analysis.detail`` (the same box the queue showed), so a crop renders via
        the same ``/api/label/crop`` path even for a ``not_cat`` row (whose stored
        bbox is NULL). Returned newest-labelled first (max ``labeled_ts`` per
        cluster, DESC) so the most recent mistake is on top. Per visit::

            {frames: [{id, recv_ts, bbox, score, quality, crop_path, url}, ...],
             rep_frame_id, peak_area, peak_score, span: [lo_ts, hi_ts],
             label_kind, cat_id, cat_name, mixed, labeled_ts}

        ``score`` / ``peak_area`` / ``peak_score`` mirror ``annotation_visits`` so a
        re-label can re-seed each crop's quality grade with the SAME formula the queue
        used. Without them a re-label could only pass the STORED ``quality`` through —
        which is NULL on a ``not_cat``/``ignored`` row, so correcting one of those to a
        cat would mint ungraded crops that every quality-filtered gallery build then
        silently skips.

        ``since_id`` / ``until_id`` are the same inclusive id-range scope every
        windowed read shares. Like ``annotation_visits`` it is unpaginated (a known
        scaling limit); the labelled set is bounded by how much has been labelled.
        """
        frags, params = _range_bounds("f.id", since_id, until_id)
        and_sql = "".join(" AND " + frag for frag in frags)
        # Its OWN short-lived WAL read connection, NOT the shared write-locked one — the
        # move ``tuning_calendar`` / ``lighting_histogram`` make, for the same reason.
        # Unbounded by default, the query walks every positive ``oracle`` verdict in the
        # store probing ``dataset_items`` per row, and it is now reachable from the live
        # admin's Annotation page; holding the write lock for that is the collector
        # starvation entries 102-105 removed.
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.execute("PRAGMA busy_timeout = 5000")
        try:
            rows = conn.execute(
                "SELECT f.id, f.recv_ts, o.detail, d.cat_id, d.label_kind, d.quality,"
                " d.crop_path, d.labeled_ts, c.name"
                " FROM frames f"
                " JOIN analysis o ON o.frame_id = f.id AND o.analyzer = ?"
                " JOIN dataset_items d ON d.src_frame_id = f.id AND d.src_recv_ts = f.recv_ts"
                " LEFT JOIN cats c ON c.id = d.cat_id"
                " WHERE o.verdict = 1" + and_sql +
                " ORDER BY f.recv_ts ASC, f.id ASC",
                [oracle] + params,
            ).fetchall()
        finally:
            conn.close()
        # Box-parse + assemble outside the lock (pure Python over fetched rows).
        decided: "list[dict]" = []
        for row_id, recv_ts, detail, cat_id, label_kind, quality, crop_path, labeled_ts, cat_name in rows:
            box = self._best_box(detail)
            if box is None:
                continue  # defensive: a decided frame should still parse a box
            bbox, score = box
            decided.append(
                {
                    "id": int(row_id),
                    "recv_ts": recv_ts,
                    "bbox": bbox,
                    "score": score,
                    "quality": quality,
                    "crop_path": crop_path,
                    "cat_id": cat_id,
                    "label_kind": label_kind,
                    "cat_name": cat_name,
                    "labeled_ts": labeled_ts,
                }
            )
        visits: "list[dict]" = []
        for cluster in self._gap_split(decided, _VISIT_GAP_MS, lambda fr: fr["recv_ts"]):
            out_frames = [
                {
                    "id": fr["id"],
                    "recv_ts": fr["recv_ts"],
                    "bbox": fr["bbox"],
                    "score": fr["score"],
                    "quality": fr["quality"],
                    "crop_path": fr["crop_path"],
                    "url": f"/media/{fr['id']}",
                }
                for fr in cluster
            ]
            rep = max(cluster, key=lambda fr: (self._bbox_area(fr["bbox"]), fr["id"]))
            peak_area = self._bbox_area(rep["bbox"])
            # Both grades ride along here: `quality` is what the row STORES, `seed_quality`
            # what a re-label would write. Labelled review shows the first and writes the
            # second, which is the whole reason they are separate fields.
            self._attach_seed_quality(out_frames, peak_area)
            mixed = len({(fr["label_kind"], fr["cat_id"]) for fr in cluster}) > 1
            visits.append(
                {
                    "frames": out_frames,
                    "rep_frame_id": rep["id"],
                    "peak_area": peak_area,
                    "peak_score": max(fr["score"] for fr in cluster),
                    "span": [cluster[0]["recv_ts"], cluster[-1]["recv_ts"]],
                    "label_kind": rep["label_kind"],
                    "cat_id": rep["cat_id"],
                    "cat_name": rep["cat_name"],
                    "mixed": mixed,
                    "labeled_ts": max(fr["labeled_ts"] for fr in cluster),
                }
            )
        visits.sort(key=lambda v: v["labeled_ts"], reverse=True)
        return visits

    # --- "Mark for labelling" flags (the user dashboard's gesture) ----------
    #
    # A flag is ONE activity-event frame span the household user tapped on their
    # phone, worked later in the admin Annotation page's Flagged mode. Identity is
    # span OVERLAP on BOTH sides — the client draws the ⚑ for any flag overlapping an
    # event, and `add_label_flag` dedups the same way — so the read and write rules
    # can never disagree about which visit is flagged. See the user-flag-for-labelling
    # spec, and the table comment in the schema for why it is span-keyed.

    def add_label_flag(self, start_id: int, end_id: int) -> "dict | None":
        """Flag an event's frame span for labelling; return the flag row, or ``None``.

        Idempotent by span OVERLAP, not by an exact ``(start_id, end_id)`` pair: an
        event's motion cluster GROWS as later frames land within ``_VISIT_GAP_MS``, so
        the span a flag was made against is routinely a subset of the same event's span
        an hour later. Probing for an overlapping flag and returning it UNCHANGED is
        what makes a re-tap a no-op rather than a second row — and it leaves un-mark
        with a single well-defined target.

        Returns ``None`` when the span holds no live frame; the caller maps that to a
        409. That doubles as the span-exists check (ids that never existed, or whose
        frames have already evicted): with no frames there is no crop to ever cut, so
        a flag there could only rot.

        ``start_ts`` is captured now from the span's first live frame — first BY ID,
        which is also the minimum ``recv_ts`` because frames are inserted in receive
        order (the equivalence ``resolve_ts_range`` relies on, entry 103) — so the
        admin list can still say WHEN a flag was for after its frames age out.
        """
        lo, hi = int(start_id), int(end_id)
        if lo < 1 or hi < lo:
            raise ValueError(f"bad span: start_id={lo}, end_id={hi}")
        if hi - lo + 1 > _MAX_FLAG_SPAN:
            raise ValueError(
                f"span too wide: {hi - lo + 1} frames (max {_MAX_FLAG_SPAN}) — a flag "
                "covers ONE visit"
            )
        now = int(time.time() * 1000)
        with self._lock:
            try:
                row = self._conn.execute(
                    "SELECT recv_ts FROM frames WHERE id BETWEEN ? AND ? ORDER BY id ASC LIMIT 1",
                    (lo, hi),
                ).fetchone()
                if row is None:
                    return None
                # Overlap, not equality: two spans overlap iff each starts at or before
                # the other ends. Oldest match wins, so a re-tap keeps the flag's
                # original created_ts rather than appearing to be new work.
                existing = self._conn.execute(
                    "SELECT id, start_id, end_id, start_ts, created_ts FROM label_flags"
                    " WHERE end_id >= ? AND start_id <= ? ORDER BY id ASC LIMIT 1",
                    (lo, hi),
                ).fetchone()
                if existing is not None:
                    return {
                        "id": int(existing[0]), "start_id": int(existing[1]),
                        "end_id": int(existing[2]), "start_ts": existing[3],
                        "created_ts": existing[4], "created": False,
                    }
                cur = self._conn.execute(
                    "INSERT INTO label_flags (start_id, end_id, start_ts, created_ts)"
                    " VALUES (?, ?, ?, ?)",
                    (lo, hi, int(row[0]), now),
                )
                self._conn.commit()
                # Built INSIDE the lock, like every other write here (`add`, `create_cat`,
                # `create_group`): the returned id is read on the same cursor under the
                # same lock as its insert, so it cannot be read against another writer.
                created = {
                    "id": int(cur.lastrowid), "start_id": lo, "end_id": hi,
                    "start_ts": int(row[0]), "created_ts": now, "created": True,
                }
            except Exception:
                self._conn.rollback()
                raise
        return created

    def list_label_flags(self) -> "list[dict]":
        """Every flag, newest first — ``[{id, start_id, end_id, start_ts, created_ts}, ...]``.

        The cheap read: the phone fetches it beside the activity feed to decide which
        cards carry the ⚑, and the admin mode button takes its count from here rather
        than from ``flagged_visits`` — so mounting Annotation in Queue mode never pays
        for a resolve nobody is looking at. The table holds one row per flagged visit,
        so this stays a tiny scan.

        ``LIMIT``ed all the same: this runs on the SHARED write connection and the phone
        now fetches it on every feed load (the 60 s poll, every SSE nudge, every
        foreground), while flags are never auto-pruned — so the one read that could grow
        without bound gets a ceiling rather than relying on the operator to work the list.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, start_id, end_id, start_ts, created_ts FROM label_flags"
                " ORDER BY created_ts DESC, id DESC LIMIT ?",
                (_MAX_FLAGS_READ,),
            ).fetchall()
        return [
            {"id": int(r[0]), "start_id": int(r[1]), "end_id": int(r[2]),
             "start_ts": r[3], "created_ts": r[4]}
            for r in rows
        ]

    def delete_label_flag(self, flag_id: int) -> bool:
        """Delete one flag by id; return whether a row was removed (the admin's dismiss)."""
        with self._lock:
            try:
                cur = self._conn.execute("DELETE FROM label_flags WHERE id = ?", (int(flag_id),))
                self._conn.commit()
                removed = cur.rowcount > 0   # read under the same lock as its DELETE
            except Exception:
                self._conn.rollback()
                raise
        return removed

    def delete_label_flags_overlapping(self, start_id: int, end_id: int) -> int:
        """Delete every flag overlapping ``[start_id, end_id]``; return the count.

        The phone's un-mark. It takes the EVENT SPAN, not a flag id, because the
        gesture means "this visit is not marked" — and two flags can overlap one event
        (two separately-flagged events later merged into one cluster), where deleting
        the one id the client happened to hold would leave the ⚑ lit with no way to
        turn it off.

        Width-bounded exactly like ``add_label_flag``: not for the memory reason (this one
        materialises nothing) but because an id beyond SQLite's 64-bit INTEGER raises
        ``OverflowError``, which is not a ``ValueError`` and so escapes the route's mapping
        as a 500. Both span routes must reject the same inputs.
        """
        lo, hi = int(start_id), int(end_id)
        if lo < 1 or hi < lo:
            raise ValueError(f"bad span: start_id={lo}, end_id={hi}")
        if hi - lo + 1 > _MAX_FLAG_SPAN:
            raise ValueError(
                f"span too wide: {hi - lo + 1} frames (max {_MAX_FLAG_SPAN}) — a flag "
                "covers ONE visit"
            )
        with self._lock:
            try:
                cur = self._conn.execute(
                    "DELETE FROM label_flags WHERE end_id >= ? AND start_id <= ?", (lo, hi)
                )
                self._conn.commit()
                removed = cur.rowcount    # read under the same lock as its DELETE
            except Exception:
                self._conn.rollback()
                raise
        return removed

    def flagged_visits(self, oracle: str = "yolo-serial") -> "list[dict]":
        """Every flag resolved to a labellable visit record, newest-flagged first.

        The admin Flagged mode's feed. Per flag::

            {flag_id, created_ts,
             frames: [{id, recv_ts, bbox, score, url}, ...],
             rep_frame_id, peak_area, peak_score, span: [lo_ts, hi_ts],
             start_id, end_id,
             state: 'labellable'|'partial'|'no_detection'|'unswept'|'gone',
             coverage: {n_live, n_swept, n_boxed},
             current_label: {label_kind, cat_id, cat_name, n_frames, mixed} | None}

        ``frames``/``rep_frame_id``/``peak_area``/``peak_score``/``span`` mirror
        ``annotation_queue_page`` exactly, so the Annotation stage and the quality
        re-seed formula render a flagged visit with no special case.

        Two deliberate differences from the queue:

        - **UNFLOORED.** The queue admits cat boxes only at or above
          ``_ANNOTATE_MIN_CONF`` (0.3) while YOLO runs recall-first at 0.15, so a faint
          0.2 cat box — a real crop — is invisible to it. Here every ``verdict = 1``
          frame counts (``verdict`` IS "has a cat box"; see ``yolo.py``'s invariant).
          The floor exists to keep phantom empty-scene detections out of the BULK
          queue (entry 73); a human pointing at one visit is not that case, and a faint
          crop still grades ``poor`` and so stays out of a quality-filtered build.
        - **No re-clustering.** The flagged span IS the unit, so what the operator
          labels is what the user tapped — even if the surrounding motion has since
          grown into a wider cluster, and even where a detection hole would have split
          it into two ``_gap_split`` visits.

        ``state`` is derived from COVERAGE, never from the mere existence of an
        ``analysis`` row: the live-identify worker writes verdicts only inside visit
        spans (entry 76) and the oracle worker is forward-only (entries 142, 149), so a
        partly-swept span is the normal case. Calling one ``no_detection`` would claim
        the detector had rejected frames it never looked at.

        Runs on its OWN short-lived WAL read connection, and resolves each flag with
        three small id-range reads rather than one ``min..max`` pass over all spans:
        flags are never auto-pruned, so a single old ``gone`` flag would otherwise pin
        the range to the whole store and make every pass O(store).
        """
        flags = self.list_label_flags()
        if not flags:
            return []
        # A fresh reader, deliberately OFF the shared write lock — the collector must
        # not stall behind an operator-triggered resolve (entries 102-105).
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.execute("PRAGMA busy_timeout = 5000")
        try:
            return [self._resolve_flag(conn, flag, oracle) for flag in flags]
        finally:
            conn.close()

    def _resolve_flag(self, conn, flag: dict, oracle: str) -> dict:
        """One flag → its Flagged-mode record. See ``flagged_visits`` for the contract."""
        lo, hi = flag["start_id"], flag["end_id"]
        live = conn.execute(
            "SELECT id, recv_ts FROM frames WHERE id BETWEEN ? AND ? ORDER BY id ASC", (lo, hi)
        ).fetchall()
        live_ts = {int(r[0]): r[1] for r in live}
        # Every verdict for this oracle in the span. `analysis` is cascade-deleted with
        # its frame, so these should all be live; intersect anyway so a stale row can
        # never inflate coverage above the frames that actually exist.
        #   `+analyzer` de-indexes that term ON PURPOSE. The table carries both
        # PRIMARY KEY (frame_id, analyzer) and idx_analysis_analyzer_verdict, and with no
        # ANALYZE stats SQLite costs a two-sided range above an equality — so it picks the
        # analyzer index and scans EVERY row for this oracle, making the read O(analysis)
        # per flag instead of O(span). Measured at 1.5M verdicts: 65 ms → 0.4 ms, and flat
        # in store size rather than growing with it.
        verdicts = conn.execute(
            "SELECT frame_id, verdict, detail FROM analysis"
            " WHERE +analyzer = ? AND frame_id BETWEEN ? AND ?",
            (oracle, lo, hi),
        ).fetchall()
        n_swept = 0
        boxed: "list[dict]" = []
        for frame_id, verdict, detail in verdicts:
            fid = int(frame_id)
            if fid not in live_ts:
                continue
            n_swept += 1
            if not verdict:
                continue
            box = self._best_box(detail)  # unfloored — see the docstring
            if box is None:
                continue
            bbox, score = box
            boxed.append({
                "id": fid, "recv_ts": live_ts[fid], "bbox": bbox,
                "score": score, "url": f"/media/{fid}",
            })
        boxed.sort(key=lambda fr: (fr["recv_ts"], fr["id"]))
        # Labels already on this span, keyed on BOTH columns (the clear()-safe pair), so
        # a stale pre-clear row for a reused id can't be read as this visit's label.
        label_rows = conn.execute(
            "SELECT d.src_frame_id, d.src_recv_ts, d.label_kind, d.cat_id, c.name"
            " FROM dataset_items d LEFT JOIN cats c ON c.id = d.cat_id"
            " WHERE d.src_frame_id BETWEEN ? AND ?",
            (lo, hi),
        ).fetchall()
        decided = [
            r for r in label_rows
            if int(r[0]) in live_ts and r[1] == live_ts[int(r[0])]
        ]

        n_live = len(live_ts)
        if n_live == 0:
            state = "gone"
        elif n_swept == 0:
            state = "unswept"
        elif n_swept < n_live:
            state = "partial"
        elif boxed:
            state = "labellable"
        else:
            state = "no_detection"

        if boxed:
            rep = max(boxed, key=lambda fr: (self._bbox_area(fr["bbox"]), fr["id"]))
            span = [boxed[0]["recv_ts"], boxed[-1]["recv_ts"]]
            rep_id, peak_area = rep["id"], self._bbox_area(rep["bbox"])
            peak_score = max(fr["score"] for fr in boxed)
            self._attach_seed_quality(boxed, peak_area)
        else:
            # Nothing to label: keep the record renderable anyway. The span falls back
            # to the live frames, and to the flag's captured start_ts once they are gone
            # — a `gone` row must still be able to say when it was for.
            rep_id, peak_area, peak_score = None, 0.0, None
            span = ([live[0][1], live[-1][1]] if live
                    else [flag["start_ts"], flag["start_ts"]])
        return {
            "flag_id": flag["id"],
            "created_ts": flag["created_ts"],
            "frames": boxed,
            "rep_frame_id": rep_id,
            "peak_area": peak_area,
            "peak_score": peak_score,
            "span": span,
            "start_id": lo,
            "end_id": hi,
            "state": state,
            "coverage": {"n_live": n_live, "n_swept": n_swept, "n_boxed": len(boxed)},
            "current_label": self._aggregate_flag_label(decided),
        }

    @staticmethod
    def _aggregate_flag_label(decided: "list[tuple]") -> "dict | None":
        """The span's existing label, or ``None`` — with ``mixed`` when it holds several.

        An event span is a MOTION cluster, so ``_gap_split`` over detected frames can
        have split it into two annotation visits carrying different labels (a detection
        hole inside one motion run; or two cats at the door). One keypress in Flagged
        mode rewrites them all as one identity, so the operator has to be told: the
        reported identity is the MAJORITY ``(label_kind, cat_id)`` pair and ``mixed``
        is the same test ``labeled_visits`` applies (see its ``mixed``), which the
        Labelled stage already renders as a tag.
        """
        if not decided:
            return None
        counts: "dict[tuple, dict]" = {}
        for _fid, _ts, label_kind, cat_id, cat_name in decided:
            key = (label_kind, cat_id)
            entry = counts.setdefault(
                key, {"label_kind": label_kind, "cat_id": cat_id, "cat_name": cat_name, "n": 0}
            )
            entry["n"] += 1
        # Majority wins; ties broken deterministically by kind then cat id, so the same
        # rows always report the same identity.
        best = max(counts.values(), key=lambda e: (e["n"], e["label_kind"], -1 if e["cat_id"] is None else e["cat_id"]))
        return {
            "label_kind": best["label_kind"],
            "cat_id": best["cat_id"],
            "cat_name": best["cat_name"],
            "n_frames": len(decided),
            "mixed": len(counts) > 1,
        }

    def add_dataset_items(self, rows: "list[dict]") -> int:
        """Bulk-insert one ``dataset_items`` row per labelled crop; return the count.

        ``rows`` is a list of dicts — the wire contract the label route builds — one
        per visit frame, each with keys::

            frame_id     (int, required)  the source frames.id
            label_kind   (str, required)  'identified' | 'unknown_cat' | 'not_cat' | 'ignored'
            cat_id       (int|None)       set iff label_kind == 'identified'
            quality      (str|None)       'gallery'|'ok'|'poor' (None for not_cat/ignored)
            bbox         (list|str|None)  [x1,y1,x2,y2] or "x1,y1,x2,y2" (None for not_cat/ignored)
            crop_path    (str|None)       dataset-root-relative jpg (None for not_cat/ignored)
            source       (str, optional)  defaults to 'detector'
            geometry     (str|None)       crop convention; None = legacy (squash, margin 0)

        ``src_recv_ts`` is resolved from ``frames`` by ``frame_id`` AT INSERT, so it
        snapshots the frame the label was made against; a ``frame_id`` no longer
        live (evicted / cleared) is SKIPPED, not inserted (its frame is gone, so a
        (frame_id, recv_ts) dedup key would be meaningless). A (``src_frame_id``,
        ``src_recv_ts``) pair that ALREADY has a row is also SKIPPED — ``idx_dataset_src``
        is a UNIQUE index and the insert is ``INSERT OR IGNORE``, so a double-submit,
        a stale duplicate request, or a second labeller can never create a second,
        possibly-conflicting ``dataset_items`` row for the same crop; the first write
        wins and the return count reflects only rows genuinely inserted (a caller
        that needs to know about a rejected duplicate would see a lower count than
        ``len(rows)``). ``label_kind`` and ``quality`` are validated for the WHOLE
        batch BEFORE any write, so a bad row raises ``ValueError`` without touching
        the DB. Runs under one lock hold, one commit; any exception during the
        write loop rolls back the transaction (mirroring ``add``'s discipline) so a
        mid-batch failure (disk-full, a lock beyond ``busy_timeout``) can't leave
        partial rows sitting uncommitted on the shared connection to be silently
        flushed by the next unrelated commit elsewhere.

        CONTRACT for the caller: materialise each crop FILE first, then call this to
        record its row, so a crash orphans a (harmless) crop file rather than a
        ``dataset_items`` row pointing at a missing crop.
        """
        if not rows:
            return 0
        # Validate + coerce the whole batch up front (no DB touched yet), so a bad
        # enum can't abort mid-loop and strand uncommitted inserts on the connection.
        prepared: "list[tuple]" = []
        for row in rows:
            label_kind = row["label_kind"]
            if label_kind not in _LABEL_KINDS:
                raise ValueError(f"label_kind must be one of {_LABEL_KINDS}, got {label_kind!r}")
            quality = row.get("quality")
            if quality is not None and quality not in _QUALITIES:
                raise ValueError(f"quality must be one of {_QUALITIES} or None, got {quality!r}")
            cat_id = row.get("cat_id")
            prepared.append(
                (
                    int(row["frame_id"]),
                    int(cat_id) if cat_id is not None else None,
                    label_kind,
                    quality,
                    self._bbox_text(row.get("bbox")),
                    row.get("crop_path"),
                    row.get("source") or "detector",
                    # NULL = legacy (squash resize, no context margin) — what every row
                    # written before the geometry column means, and what an omitting
                    # caller still means. A gallery is built from ONE convention, so
                    # this is what lets a mixed store be filtered rather than blended.
                    row.get("geometry"),
                )
            )
        labeled_ts = int(time.time() * 1000)
        inserted = 0
        with self._lock:
            try:
                for (frame_id, cat_id, label_kind, quality, bbox_text, crop_path, source,
                     geometry) in prepared:
                    r = self._conn.execute(
                        "SELECT recv_ts FROM frames WHERE id = ?", (frame_id,)
                    ).fetchone()
                    if r is None:
                        continue  # frame no longer live — nothing to anchor the label to
                    cur = self._conn.execute(
                        "INSERT OR IGNORE INTO dataset_items (cat_id, label_kind, quality, bbox, crop_path,"
                        " src_frame_id, src_recv_ts, source, labeled_ts, geometry)"
                        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (cat_id, label_kind, quality, bbox_text, crop_path,
                         frame_id, int(r[0]), source, labeled_ts, geometry),
                    )
                    inserted += cur.rowcount  # 0 when (frame_id, recv_ts) already has a row
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return inserted

    def delete_dataset_items(self, frame_ids: "list[int]") -> "list[dict]":
        """Delete label rows for these source frames; return their crop paths.

        The undo / re-label primitive: drops the ``dataset_items`` rows for
        ``frame_ids`` (matched on ``src_frame_id``) so those frames fall back into
        the annotation queue (the queue's "undecided" predicate is the ABSENCE of a
        row), and returns ``[{frame_id, crop_path}, ...]`` for the rows removed so
        the caller — the API, which owns crop file I/O — can delete the now-orphaned
        crop files. Matching on ``src_frame_id`` alone also sweeps any stale
        pre-``clear`` orphan row for a reused id, which is harmless cleanup since
        such a row's frame is long gone. Empty input is a no-op. One lock hold, one
        commit, rollback on error (``add``'s discipline)."""
        if not frame_ids:
            return []
        ids = [int(f) for f in frame_ids]
        placeholders = ",".join("?" for _ in ids)
        with self._lock:
            try:
                rows = self._conn.execute(
                    f"SELECT src_frame_id, crop_path FROM dataset_items"
                    f" WHERE src_frame_id IN ({placeholders})",
                    ids,
                ).fetchall()
                self._conn.execute(
                    f"DELETE FROM dataset_items WHERE src_frame_id IN ({placeholders})", ids
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return [{"frame_id": int(r[0]), "crop_path": r[1]} for r in rows]

    def labeled_crops(
        self,
        label_kinds: "tuple[str, ...]" = ("identified",),
        qualities: "tuple[str, ...] | None" = None,
        active_only: bool = False,
        exclude_cat_ids: "tuple[int, ...] | None" = None,
    ) -> "list[dict]":
        """Durable labelled crops for the feasibility / gallery experiments.

        Returns one dict per ``dataset_items`` row whose ``label_kind`` is in
        ``label_kinds`` AND which has a materialised crop file (``crop_path`` not
        NULL), joined to ``cats`` for the display name::

            {cat_id, cat_name, is_resident, label_kind, quality, geometry,
             crop_path (ABSOLUTE), src_frame_id, src_recv_ts, labeled_ts}

        ``is_resident`` is the roster flag (``None`` for a catless kind). The open-set
        probe needs it to split an impersonation by whether the impersonated cat is one
        of ours — "stranger named as a resident" is the outcome the door cares about and
        "stranger named as another neighbour" is not — and it is read here rather than
        by a second query so it cannot disagree with the crop it describes.

        ``geometry`` is the crop's preprocessing convention (``None`` = legacy: squash
        resize, no context margin). A gallery must be built from ONE convention, so
        ``build_gallery`` filters on it; mixing two would blend feature spaces silently.

        ``labeled_ts`` is stamped ONCE per ``add_dataset_items`` call, so every crop a
        single label keypress committed shares it exactly — which makes distinct
        ``labeled_ts`` values a free cross-check on any re-derived visit grouping.

        ``src_recv_ts`` is the frame's receive clock snapshotted at label time. It comes
        off ``dataset_items``, NOT ``frames``, so it survives frame eviction — which is
        what lets the visit-held-out probe group and day/night-bucket every label,
        including those whose frames have long since aged out of the rolling buffer.

        ``crop_path`` is joined to ``dataset_root`` so an OFFLINE reader (the
        embedding/feasibility tool, which the lean collector never imports) opens
        it directly without knowing the store layout. Ordered by ``cat_id`` then
        ``id`` so same-cat crops are contiguous. Defaults to the ``identified``
        crops (the ones with a known individual — what a separability probe or a
        gallery is built from); pass more kinds (e.g. ``"unknown_cat"``) to include
        the ambiguous set for threshold tuning.

        ``qualities`` optionally restricts to crops whose ``quality`` is in the
        given set — e.g. ``("gallery",)`` for a gallery-only separability run, or
        ``("gallery", "ok")`` to drop only the poor crops. ``None`` (default)
        applies NO quality filter, matching the prior behaviour (every crop of the
        requested kinds). A quality filter excludes NULL-``quality`` rows — a crop
        with no grade can't satisfy ``IN (...)``, which is correct: an un-graded
        crop is not gallery-grade. An explicitly empty tuple selects nothing
        (``[]``), symmetric with an empty ``label_kinds``.

        ``active_only`` drops crops belonging to a RETIRED (``cats.active = 0``)
        roster cat — what makes "retire" mean "stop enrolling this cat" for the
        gallery build and the feasibility probe, which pass ``True``. It defaults
        ``False`` so every other caller's result set is unchanged by omission, and
        the two opt-ins stay explicit and greppable. The test is NULL-safe
        (``d.cat_id IS NULL OR c.active = 1``) because the join is a LEFT JOIN and
        a non-``identified`` kind (e.g. ``unknown_cat``) has no ``cat_id``: a bare
        ``c.active = 1`` would silently drop every catless crop, which is not a
        retired cat's crop and has no business being filtered here.

        ``exclude_cat_ids`` drops crops belonging to the named roster cats — the
        per-build "not enrolled *yet*" selection (see the gallery-build cat-exclusion
        spec), distinct from ``active_only``'s "no longer tracked". ``None`` / an empty
        tuple exclude nothing, so the field fails toward enrolling everyone: a cat added
        to the roster later is enrolled by default. Duplicates are harmless. Filtered
        HERE rather than in ``build_gallery`` so the endpoint's ``count_identified_crops``
        pre-check can apply the identical filter and count exactly what the build embeds.
        NULL-safe for the same reason ``active_only`` is: a catless kind
        (``unknown_cat``) has a NULL ``d.cat_id``, and a bare ``NOT IN`` would drop every
        such crop, which is not an excluded cat's crop.

        The store stays cv2-free: it hands back paths, never pixels."""
        kinds = tuple(label_kinds)
        if not kinds:
            return []
        quals = tuple(qualities) if qualities is not None else None
        if quals is not None:
            for q in quals:
                if q not in _QUALITIES:
                    raise ValueError(f"quality must be one of {_QUALITIES}, got {q!r}")
            if not quals:
                return []
        where = "d.label_kind IN (%s) AND d.crop_path IS NOT NULL" % ",".join("?" for _ in kinds)
        params: "list" = list(kinds)
        if quals is not None:
            where += " AND d.quality IN (%s)" % ",".join("?" for _ in quals)
            params += list(quals)
        if active_only:
            where += " AND (d.cat_id IS NULL OR c.active = 1)"
        excluded = tuple({int(c) for c in exclude_cat_ids}) if exclude_cat_ids else ()
        if excluded:
            where += " AND (d.cat_id IS NULL OR d.cat_id NOT IN (%s))" % ",".join(
                "?" for _ in excluded
            )
            params += list(excluded)
        with self._lock:
            rows = self._conn.execute(
                "SELECT d.cat_id, c.name, d.label_kind, d.quality, d.crop_path, d.src_frame_id,"
                " d.src_recv_ts, d.labeled_ts, c.is_resident, d.geometry"
                " FROM dataset_items d LEFT JOIN cats c ON c.id = d.cat_id"
                f" WHERE {where}"
                " ORDER BY d.cat_id, d.id",
                params,
            ).fetchall()
        return [
            {
                "cat_id": r[0],
                "cat_name": r[1],
                "label_kind": r[2],
                "quality": r[3],
                "crop_path": os.path.join(self._dataset_root, native_relpath(r[4])),
                "src_frame_id": r[5],
                "src_recv_ts": r[6],
                "labeled_ts": r[7],
                # NULL-safe by construction: the LEFT JOIN leaves both NULL for a
                # catless kind, which is "no roster cat", not "not a resident".
                "is_resident": None if r[8] is None else bool(r[8]),
                "geometry": r[9],
            }
            for r in rows
        ]

    def labeled_cat_motion_floor(self) -> "dict | None":
        """Learn the event-subject motion floor from labelled CAT visits, or ``None``.

        The gallery-build stamp behind ``events()``'s subject floor (see
        ``build_gallery`` and ``_SUBJECT_FLOOR_DEFAULT``). Over every
        ``dataset_items`` row a human labelled as a real cat — ``label_kind IN
        ('identified', 'unknown_cat')`` — INNER-JOINed to ``frames`` on the
        ``(src_frame_id, src_recv_ts)`` pair (the same ``clear``-safe linkage
        ``labeled_visits`` uses, so a reused rowid can't cross-match), it reads each
        frame's ``(recv_ts, area, motion)``. EVICTED frames simply drop out of the
        join — the label survives eviction, but its motion profile only counts while
        the frame is still in the rolling buffer.

        Those frames are clustered into visits by the shared
        ``_gap_split``/``_VISIT_GAP_MS`` primitive (the SAME clustering
        ``events()``/``visits`` use, so "a visit" means one thing everywhere). Per
        visit it takes the PEAK ``frames.area`` and the motion-frame count, then
        returns a LOW percentile (~10th) of each across visits::

            {min_area, min_frames, n_visits, source: 'labeled'}

        The 10th percentile sits "below essentially every real cat visit", so a
        no-detection event ABOVE it is cat-scale motion YOLO couldn't name (worth a
        look → ``unrecognized``) and one BELOW it is less motion than any real cat
        (noise → ``motion_only``). ``min_area`` is the interpolated percentile
        (a fraction, same axis as the default); ``min_frames`` is the percentile
        floored to an int (``>= 1``) since it counts frames. Returns ``None`` when
        fewer than 3 visits survive the join, so a reader falls back to
        ``_SUBJECT_FLOOR_DEFAULT`` rather than trusting a percentile of near-nothing.
        Single connection + single lock, percentiles in plain Python.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT f.recv_ts, f.area, f.motion"
                " FROM dataset_items d"
                " JOIN frames f ON f.id = d.src_frame_id AND f.recv_ts = d.src_recv_ts"
                " WHERE d.label_kind IN ('identified', 'unknown_cat')"
                " ORDER BY f.recv_ts ASC",
            ).fetchall()
        # Cluster + reduce outside the lock (pure Python over fetched rows, already
        # recv_ts-ordered by the query's ORDER BY).
        peak_areas: "list[float]" = []
        motion_counts: "list[int]" = []
        for cluster in self._gap_split(rows, _VISIT_GAP_MS, lambda r: r[0]):
            peak_areas.append(max(float(r[1]) for r in cluster))
            motion_counts.append(sum(1 for r in cluster if r[2]))
        n_visits = len(peak_areas)
        if n_visits < 3:
            return None
        peak_areas.sort()
        motion_counts.sort()
        return {
            "min_area": _percentile(peak_areas, 10.0),
            "min_frames": max(1, int(math.floor(_percentile(motion_counts, 10.0)))),
            "n_visits": n_visits,
            "source": "labeled",
        }

    def update_dataset_geometry(
        self, moves: "list[tuple[int, str, str | None, str, str | None]]"
    ) -> "list[int]":
        """Re-point label rows at re-cut crop files; return the ids actually updated.

        The re-cut tool's write path (``compute/tools/recut_crops.py``): each move is
        ``(dataset_item_id, new_crop_path, geometry, expected_old_crop_path,
        expected_bbox)``, where the paths are dataset-root-RELATIVE (matching what
        ``add_dataset_items`` stores) and ``geometry`` is the crop convention its pixels
        now follow (``None`` = legacy).

        The write is a COMPARE-AND-SWAP on ``(crop_path, bbox)``, not a bare id match,
        because ``dataset_items.id`` is ``INTEGER PRIMARY KEY`` with no ``AUTOINCREMENT``:
        SQLite hands a deleted rowid straight back to the next insert, and
        ``/api/label/relabel`` deletes a visit's rows and re-commits the same frames — so
        the id the tool read can belong to a DIFFERENT, freshly-labelled row by the time
        it writes.

        ``bbox`` is in the swap because ``crop_path`` alone does not separate them: a
        relabel to the SAME cat re-commits at the identical legacy path, so the id and the
        path both match a row this run never read, and the move would stamp it with pixels
        cut from the PREVIOUS box — a row whose stamp, ``bbox`` column and actual pixels
        disagree, which nothing downstream can detect. The box is the exact predicate: it
        is what must be unchanged for the cut pixels to still belong to this row. Compared
        with ``IS`` rather than ``=`` so a NULL box compares null-safely instead of
        matching nothing.

        This exists because the alternative through the existing public API —
        ``delete_dataset_items`` then ``add_dataset_items`` — is not equivalent for a
        re-cut: it destroys the label for the duration of the gap, resets ``labeled_ts``
        (which is stamped once per keypress and is relied on as a cross-check on
        re-derived visit grouping), and drops ``source``. A re-cut changes only which
        PIXELS a label points at; nothing about the label itself moves, so it is an
        UPDATE, not a delete-and-reinsert.

        Returns the ids the UPDATE actually MATCHED — not a count, because the caller
        deletes the superseded crop file only for rows that moved. A row that vanished or
        was replaced mid-run no longer owns the path the caller is about to delete, so
        unlinking it would leave the operator's fresh row pointing at nothing. A count
        cannot express which rows those were. One lock hold, one commit, rollback on error
        (``add``'s discipline), so a failed batch cannot leave half its rows committed on
        the shared connection.
        """
        if not moves:
            return []
        prepared = [
            (str(path), geom, int(item_id), str(old_path), bbox)
            for item_id, path, geom, old_path, bbox in moves
        ]
        updated: "list[int]" = []
        with self._lock:
            try:
                for path, geom, item_id, old_path, bbox in prepared:
                    cur = self._conn.execute(
                        "UPDATE dataset_items SET crop_path = ?, geometry = ?"
                        " WHERE id = ? AND crop_path = ? AND bbox IS ?",
                        (path, geom, item_id, old_path, bbox),
                    )
                    if cur.rowcount:
                        updated.append(item_id)
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return updated

    def recut_plan(self, target: "str | None", with_rows: bool = False) -> dict:
        """What a crop-geometry move to ``target`` would do — the Tools page's plan.

        Returns ``{target, census, at_target, at_target_missing, movable{recut,copy,relink},
        blocked{frame_gone,no_box}}``, plus ``rows`` when ``with_rows`` — the annotated row
        dicts ``recut`` consumes. The endpoint drops that key; the cleanup job is its only
        consumer, and carrying it here is what stops the run path needing its own
        connection and its own copy of the read.

        ``census`` is target-INDEPENDENT (every stored stamp, commonest first), so it
        answers "what conventions does the labelled set hold" before a target is chosen —
        which is the question behind a Build refusing.

        Runs on its OWN short-lived connection, like ``lighting_histogram`` /
        ``tuning_calendar`` / ``count_unidentified``: it walks every ``dataset_items`` row
        and stats up to three files per row, and the collector writes continuously through
        the shared write-locked connection (the starvation entries 102-105 removed).

        ``recut_crops`` is imported INSIDE the method: that module imports ``Store``
        lazily to keep the dependency one-way, so a module-scope import here would invert
        it into a cycle.
        """
        from compute.tools import recut_crops

        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.execute("PRAGMA busy_timeout = 5000")
        try:
            rows = recut_crops.read_rows(
                conn, self._media_root, target, self._dataset_root
            )
        finally:
            conn.close()
        out = {
            "target": target,
            "census": [
                {"geometry": geom, "count": count}
                for geom, count in recut_crops.census(rows)
            ],
            "at_target": sum(1 for r in rows if r["at_target"]),
            "at_target_missing": sum(1 for r in rows if r["at_target_missing"]),
            "movable": {
                m: sum(1 for r in rows if r["move"] == m)
                for m in ("recut", "copy", "relink")
            },
            "blocked": {
                b: sum(1 for r in rows if r["blocked"] == b)
                for b in ("frame_gone", "no_box")
            },
        }
        if with_rows:
            out["rows"] = rows
        return out

    def count_identified_crops(
        self,
        qualities: "tuple[str, ...] | None",
        active_only: bool = False,
        exclude_cat_ids: "tuple[int, ...] | None" = None,
        geometry: "str | None" = None,
        geometry_filter: bool = False,
    ) -> "tuple[int, int]":
        """The (crop count, distinct-cat count) of ``identified`` crops for a quality filter.

        The cheap pre-check the Training page runs BEFORE enqueuing a feasibility
        run: it answers "is there enough labelled data yet?" (at least 2 crops
        across at least 2 distinct cats) with two aggregate COUNTs, loading no rows
        or paths — unlike ``labeled_crops``, which materialises every row for the
        embedder. Counts ``dataset_items`` rows whose ``label_kind = 'identified'``
        AND which have a materialised crop file (``crop_path`` not NULL), applying
        the SAME ``qualities`` semantics as ``labeled_crops``: ``None`` applies NO
        quality filter; a tuple restricts to ``quality IN (...)`` (excluding
        NULL-``quality`` rows, which can't be gallery-grade); an explicitly empty
        tuple selects nothing (``(0, 0)``). A grade outside ``_QUALITIES`` raises
        ``ValueError``, exactly as ``labeled_crops`` does, so a bad request is a 400,
        not a silent empty result. Returns ``(n_crops, n_cats)``.

        ``active_only`` mirrors ``labeled_crops``' flag and MUST match whatever the
        guarded job passes, or the pre-check and the work disagree: the build/probe
        filter out retired cats, so a guard that counted them would wave through a
        build that then returns ``insufficient_labels``. No NULL-safety clause is
        needed here (unlike ``labeled_crops``) because ``label_kind = 'identified'``
        already implies a non-NULL ``cat_id``.

        ``exclude_cat_ids`` mirrors ``labeled_crops``' per-build exclusion and MUST
        match what the guarded job passes, for a sharper reason than ``active_only``'s:
        an exclusion is the first build parameter that can reduce the CAT count, so a
        guard that ignored it would wave through a build whose surviving set falls under
        the two-cat floor. Same ``None``/empty = exclude nothing collapse.

        ``geometry`` mirrors ``build_gallery``'s crop-convention filter and, like the
        exclusion, can reduce the CAT count — so the pre-check must apply it or it counts
        crops the build will then discard. It needs the separate ``geometry_filter`` flag
        because ``None`` is a MEANINGFUL value here (legacy: squash resize, margin 0), not
        "no filter" — the same collapse ``build_gallery`` refuses, since there is
        deliberately no way to ask for a mixed-convention build. Every existing caller
        omits both and is unfiltered, exactly as before.
        """
        quals = tuple(qualities) if qualities is not None else None
        if quals is not None:
            for q in quals:
                if q not in _QUALITIES:
                    raise ValueError(f"quality must be one of {_QUALITIES}, got {q!r}")
            if not quals:
                return (0, 0)
        where = "label_kind = 'identified' AND crop_path IS NOT NULL"
        params: "list" = []
        if quals is not None:
            where += " AND quality IN (%s)" % ",".join("?" for _ in quals)
            params += list(quals)
        if active_only:
            where += " AND cat_id IN (SELECT id FROM cats WHERE active = 1)"
        excluded = tuple({int(c) for c in exclude_cat_ids}) if exclude_cat_ids else ()
        if excluded:
            where += " AND cat_id NOT IN (%s)" % ",".join("?" for _ in excluded)
            params += list(excluded)
        if geometry_filter:
            if geometry is None:
                where += " AND geometry IS NULL"
            else:
                where += " AND geometry = ?"
                params.append(geometry)
        with self._lock:
            n_crops, n_cats = self._conn.execute(
                f"SELECT COUNT(*), COUNT(DISTINCT cat_id) FROM dataset_items WHERE {where}",
                params,
            ).fetchone()
        return (int(n_crops), int(n_cats))

    def enrollable_cats(
        self,
        qualities: "tuple[str, ...] | None" = None,
        geometry: "str | None" = None,
        geometry_filter: bool = False,
    ) -> "list[dict]":
        """Per ACTIVE roster cat, what a gallery build at ``qualities`` would enrol.

        Feeds the Model-building page's exclude-a-cat checkbox list (see the
        gallery-build cat-exclusion spec)::

            {cat_id, cat_name, is_resident, crops, label_commits}

        ``crops`` is that cat's ``identified`` crops with a materialised crop file at the
        requested grades — the SAME universe ``labeled_crops`` enrols and
        ``count_identified_crops`` counts, i.e. what a build STARTS from, BEFORE
        ``cap_per_cat`` applies a per-cat cap (so it is also the number a cap is chosen
        against). ``qualities`` follows their shared semantics: ``None``
        applies NO grade filter, a tuple restricts to ``quality IN (...)`` (a NULL grade
        can't satisfy it), an explicitly empty tuple selects nothing (every count 0), and
        a grade outside ``_QUALITIES`` raises ``ValueError`` so a bad request is a 400.

        ``label_commits`` counts DISTINCT ``labeled_ts`` values — ``add_dataset_items``
        stamps it once per commit and one label keypress commits one visit, so it stands
        in for a VISIT count, which is what recall actually tracks (a cat can hold the
        most crops and the worst recall). It is an APPROXIMATION and named for what it
        counts rather than what it proxies: measured against gap-clustered visits it read
        ~12% high, and a field called ``visits`` would invite exactly that over-trust.

        RETIRED cats are omitted entirely — ``active_only`` already excludes them from
        every build, so showing one as unchecked-but-present would imply that ticking it
        enrols it. A cat with zero matching crops IS included (LEFT JOIN), so a resident
        that has nothing at these grades surfaces rather than silently missing. Ordered
        by cat id (creation order, matching ``list_cats``). One lock hold, one query.
        """
        quals = tuple(qualities) if qualities is not None else None
        if quals is not None:
            for q in quals:
                if q not in _QUALITIES:
                    raise ValueError(f"quality must be one of {_QUALITIES}, got {q!r}")
        # The grade filter rides in the JOIN's ON clause, not a WHERE: in a WHERE it would
        # drop the zero-crop cats the LEFT JOIN exists to keep. An empty `quals` tuple
        # selects nothing, spelled as a never-true predicate so every cat still lists at 0.
        on = "d.cat_id = c.id AND d.label_kind = 'identified' AND d.crop_path IS NOT NULL"
        params: "list" = []
        if quals is not None:
            if quals:
                on += " AND d.quality IN (%s)" % ",".join("?" for _ in quals)
                params += list(quals)
            else:
                on += " AND 0"
        # Geometry rides the ON clause for the same reason the grade filter does — in a
        # WHERE it would drop the zero-crop cats the LEFT JOIN exists to keep. It takes the
        # separate flag because `None` MEANS legacy here, exactly as in
        # `count_identified_crops`. Without it this returns crops a geometry-scoped build
        # will discard, and the Model page subtracts a scoped run's `n_crops` from an
        # unscoped total — reporting crops as newly labelled that were merely never re-cut.
        if geometry_filter:
            if geometry is None:
                on += " AND d.geometry IS NULL"
            else:
                on += " AND d.geometry = ?"
                params.append(geometry)
        with self._lock:
            rows = self._conn.execute(
                "SELECT c.id, c.name, c.is_resident, COUNT(d.id),"
                " COUNT(DISTINCT d.labeled_ts)"
                f" FROM cats c LEFT JOIN dataset_items d ON {on}"
                " WHERE c.active = 1"
                " GROUP BY c.id, c.name, c.is_resident"
                " ORDER BY c.id",
                params,
            ).fetchall()
        return [
            {
                "cat_id": int(r[0]),
                "cat_name": r[1],
                "is_resident": bool(r[2]),
                "crops": int(r[3]),
                "label_commits": int(r[4]),
            }
            for r in rows
        ]

    def cat_regime_coverage(
        self, is_night: "Callable[[int], bool] | None" = None
    ) -> "list[dict]":
        """Per-cat ``identified``-crop counts, optionally split day vs night (admin-next P4).

        Answers "which cat needs more data in which lighting regime" so the IR-night
        gallery gets populated (a resident with ``night 0`` is unrecognizable after
        dark). Returns ONE record per ROSTER cat — INCLUDING cats with zero crops, so a
        never-captured-at-night resident surfaces rather than silently missing::

            {cat_id, cat_name, is_resident, active, total, day, night}

        ``total`` is the cat's ``identified`` crops that have a materialised crop file
        (``crop_path`` not NULL) — the SAME universe ``labeled_crops`` /
        ``count_identified_crops`` count, so the gallery-eligible crops are what's
        reported. Each crop is classified by its ``src_recv_ts`` (the frame's recv_ts
        snapshotted at label time — clear()-safe, and it survives frame eviction, unlike
        the frame itself). ``is_night(recv_ts_ms) -> bool`` is the injected classifier
        (the astral-backed ``compute.analysis.suntimes.night_classifier``); the store
        stays astral-free by taking it as a callable, the same dependency-injection seam
        the tuning day/night split uses. When ``is_night`` is ``None`` (no location
        configured, or astral unavailable) the split cannot be computed: ``day`` and
        ``night`` are ``None`` and only ``total`` is populated, so the caller reports the
        totals with the split marked unavailable rather than guessing a boundary.
        Ordered by cat id (creation order, matching ``list_cats`` — the digit-key binding
        stays stable). Single connection, single lock; classification in plain Python.
        """
        with self._lock:
            cats = self._conn.execute(
                "SELECT id, name, is_resident, active FROM cats ORDER BY id"
            ).fetchall()
            rows = self._conn.execute(
                "SELECT cat_id, src_recv_ts FROM dataset_items"
                " WHERE label_kind = 'identified' AND cat_id IS NOT NULL"
                "   AND crop_path IS NOT NULL"
            ).fetchall()
        # Tally per cat outside the lock (pure Python; classifier may be astral-backed).
        totals: "dict[int, list]" = {int(c[0]): [0, 0, 0] for c in cats}  # [total, day, night]
        for cat_id, src_recv_ts in rows:
            entry = totals.get(int(cat_id))
            if entry is None:
                continue  # a crop for a deleted roster cat (defensive; cats are never deleted)
            entry[0] += 1
            if is_night is not None and is_night(int(src_recv_ts)):
                entry[2] += 1
            else:
                entry[1] += 1
        out: "list[dict]" = []
        for cid, name, is_resident, active in cats:
            total, day, night = totals[int(cid)]
            out.append(
                {
                    "cat_id": int(cid),
                    "cat_name": name,
                    "is_resident": bool(is_resident),
                    "active": bool(active),
                    "total": total,
                    "day": day if is_night is not None else None,
                    "night": night if is_night is not None else None,
                }
            )
        return out

    # --- Feasibility (validation) run history ------------------------------
    #
    # One row per Training-page validation run (see the training-page spec). The
    # store persists the metrics + the report-dir basename; it never runs the probe
    # (that is the identification orchestrator's job, kept heavy-dep-free of the
    # store) and never touches the report FILES except to prune old dirs. Same
    # single connection + single lock as every other op.

    @property
    def training_root(self) -> str:
        """Root dir for Training-page artifacts (feasibility reports), under the collection root.

        ``os.path.join(os.path.dirname(self._db_path), 'training')`` — a SIBLING of
        ``media/`` and the dataset root, so validation reports persist alongside the
        labels they measure and outlive the rolling frame buffer. Unlike ``media/``
        and the dataset root, the store does NOT create this eagerly in ``__init__``:
        reports are rare, so the dir is made lazily where a report is written (the
        orchestrator ``os.makedirs`` its per-run subdir). This only hands out the
        path.
        """
        return os.path.join(os.path.dirname(self._db_path) or ".", "training")

    def add_feasibility_run(
        self,
        quality: str,
        n_crops: int,
        n_cats: int,
        knn_accuracy: "float | None",
        auc: "float | None",
        threshold: "float | None",
        report_dir: str,
        notes: "str | None" = None,
        metrics: "dict | None" = None,
    ) -> int:
        """Record one completed validation run; return its new row id.

        ``metrics`` is the JSON-serialisable extra block — today the visit-held-out
        scoring — stored in the ``metrics`` column (see ``_migrate_schema``), mirroring
        ``model_versions.metrics``. ``None`` writes NULL, which reads back as "not
        measured": that is what every run recorded before visit scoring existed.

        ``report_dir`` is the ``training_root``-relative BASENAME of the run's
        report directory (e.g. ``'1721136000000-gallery'``), NOT an absolute path —
        so a store whose collection root moves keeps resolving its reports. ``ts`` is
        stamped here as the compute wall clock in epoch ms (``int(time.time() *
        1000)``), the same axis ``recv_ts`` / ``ran_at`` use. Any of ``knn_accuracy``
        / ``auc`` / ``threshold`` may be ``None`` (a metric the probe couldn't
        compute — e.g. a single-cat degenerate case the caller still chose to
        record). One lock hold, one commit.
        """
        ts = int(time.time() * 1000)
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO feasibility_runs (ts, quality, n_crops, n_cats, knn_accuracy, auc,"
                " threshold, report_dir, notes, metrics) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    ts,
                    quality,
                    int(n_crops),
                    int(n_cats),
                    float(knn_accuracy) if knn_accuracy is not None else None,
                    float(auc) if auc is not None else None,
                    float(threshold) if threshold is not None else None,
                    report_dir,
                    notes,
                    json.dumps(metrics) if metrics is not None else None,
                ),
            )
            run_id = int(cur.lastrowid)
            self._conn.commit()
        return run_id

    def feasibility_runs(self, limit: "int | None" = None) -> "list[dict]":
        """Validation runs, most-recent-first (``id DESC``), each with a report-availability flag.

        One dict per ``feasibility_runs`` row::

            {run_id, ts, quality, n_crops, n_cats, knn_accuracy, auc, threshold,
             report_available, notes, metrics}

        ``metrics`` is the parsed JSON block (the visit-held-out scoring) or ``None`` for
        a run recorded before it existed — a consumer must render that as "not measured",
        never as a zero. Unparseable JSON also degrades to ``None`` rather than raising:
        the list must keep rendering every other run.

        ``report_available`` is computed at read time — whether
        ``<training_root>/<report_dir>/feasibility.html`` still exists on disk — so a
        run whose report dir has been pruned (see ``prune_feasibility_reports``) still
        lists its metrics but is flagged ``False`` (the UI shows a "report pruned"
        placeholder instead of loading a 404 into the iframe). ``limit`` optionally
        caps the number of rows returned (``None`` = all).
        """
        sql = "SELECT id, ts, quality, n_crops, n_cats, knn_accuracy, auc, threshold, report_dir," \
              " notes, metrics FROM feasibility_runs ORDER BY id DESC"
        params: "list" = []
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        root = self.training_root
        return [
            {
                "run_id": r[0],
                "ts": r[1],
                "quality": r[2],
                "n_crops": r[3],
                "n_cats": r[4],
                "knn_accuracy": r[5],
                "auc": r[6],
                "threshold": r[7],
                "report_available": os.path.isfile(os.path.join(root, r[8], "feasibility.html")),
                "notes": r[9],
                "metrics": self._parse_metrics(r[10]),
            }
            for r in rows
        ]

    @staticmethod
    def _parse_metrics(raw: "str | None") -> "dict | None":
        """Parse a stored metrics JSON blob, degrading to ``None`` on anything unusable."""
        if not raw:
            return None
        try:
            parsed = json.loads(raw)
        except (ValueError, TypeError):
            return None
        return parsed if isinstance(parsed, dict) else None

    def feasibility_run_report_path(self, run_id: int) -> "str | None":
        """Absolute path to a run's ``feasibility.html``, or ``None`` if it isn't on disk.

        Resolves the run's ``report_dir`` basename against ``training_root`` and
        returns the report path only when the file actually exists — so a pruned (or
        never-written) report resolves to ``None``, which the report endpoint maps to
        a 404 while the run's metrics row keeps listing. An unknown ``run_id`` also
        returns ``None``.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT report_dir FROM feasibility_runs WHERE id = ?", (int(run_id),)
            ).fetchone()
        if row is None:
            return None
        path = os.path.join(self.training_root, row[0], "feasibility.html")
        return path if os.path.isfile(path) else None

    def delete_feasibility_run(self, run_id: int) -> dict:
        """Delete ONE validation run: its ``feasibility_runs`` row and its report dir.

        The per-run counterpart to ``prune_feasibility_reports`` (which frees disk while
        KEEPING every metrics row): this discards the run entirely, for clearing out a
        measurement that is no longer interesting. Nothing depends on a run — no model
        version references one (validation scores the labelled data, not a gallery) — so
        there is no in-use case to refuse, unlike ``delete_model_version``.

        Raises ``ValueError("no such feasibility run: ...")`` for an unknown id. Row first
        in one locked txn, then the dir AFTER the commit and outside the lock (filesystem
        work must not hold the shared write lock), and the resolved dir is confirmed to sit
        under ``training_root`` before the rmtree — ``report_dir`` is a bare basename
        written by us, but this recursively deletes a directory NAMED BY A DB COLUMN.

        Returns ``{run_id, report_removed}``.
        """
        run_id = int(run_id)
        with self._lock:
            row = self._conn.execute(
                "SELECT report_dir FROM feasibility_runs WHERE id = ?", (run_id,)
            ).fetchone()
            if row is None:
                raise ValueError(f"no such feasibility run: {run_id}")
            report_dir = row[0]
            self._conn.execute("DELETE FROM feasibility_runs WHERE id = ?", (run_id,))
            self._conn.commit()
        root = os.path.realpath(self.training_root)
        path = os.path.realpath(os.path.join(self.training_root, report_dir))
        inside = path != root and path.startswith(root + os.sep)
        removed = False
        if inside and os.path.isdir(path):
            try:
                shutil.rmtree(path)
                removed = True
            except OSError:
                # Swallowed like prune_feasibility_reports: on the Windows compute PC a
                # report file open in a served FileResponse raises a sharing violation,
                # and the row is already gone — the leftover dir is inert.
                pass
        return {"run_id": run_id, "report_removed": removed}

    def prune_feasibility_reports(self, keep: int) -> int:
        """Delete all but the newest ``keep`` runs' report DIRS from disk; return dirs removed.

        Bounds the on-disk report footprint while leaving ALL ``feasibility_runs``
        rows intact — an aged-out run keeps its (tiny) metrics row and simply reports
        ``report_available = False``. Keeps the report dirs of the newest ``keep``
        runs by ``id DESC`` and ``shutil.rmtree``s each older run's dir under
        ``training_root``. Each per-dir delete swallows ``OSError`` (mirroring
        ``_unlink``): on the Windows compute PC, removing a report file currently open
        in a served ``FileResponse`` raises a sharing violation that must not crash the
        run that triggered the prune. Only dirs that actually existed and were removed
        are counted. ``keep <= 0`` prunes every run's dir; a store with ``keep`` or
        fewer runs removes nothing.
        """
        keep = max(0, int(keep))
        with self._lock:
            rows = self._conn.execute(
                "SELECT report_dir FROM feasibility_runs ORDER BY id DESC"
            ).fetchall()
        root = self.training_root
        removed = 0
        for (report_dir,) in rows[keep:]:
            path = os.path.join(root, report_dir)
            if not os.path.isdir(path):
                continue
            try:
                shutil.rmtree(path)
                removed += 1
            except OSError:
                pass
        return removed

    # --- Identification: model versions + identifications ------------------
    #
    # The runtime side of the learning loop's Train → Run (see the
    # identification-gallery-activity spec). `model_versions` is a precious,
    # eviction-/clear-surviving registry of built galleries (vectors themselves
    # live on disk as `<models_root>/<gallery_dir>/gallery.npz`); `identifications`
    # is a frame-keyed, cascade-evicting record of the nearest gallery cat per
    # frame per model. The store stays numpy-/torch-free: `add_model_version`
    # records what the gallery builder computed, and the identify pass hands
    # `write_identifications_batch` raw (frame, model, cat, distance, bbox) tuples —
    # the store never embeds or matches. The iterator mirrors `iter_unanalyzed`'s
    # keyset-batch-yield-outside-the-lock discipline so a long identify pass never
    # starves the collector. Every op goes through the single connection + lock.

    @property
    def models_root(self) -> str:
        """Root dir for versioned gallery artifacts (``gallery.npz`` per version).

        ``os.path.join(os.path.dirname(self._db_path), 'models')`` — a SIBLING of
        ``media/``, the dataset root, and ``training/``, so promoted galleries persist
        alongside the labels they were built from and outlive the rolling frame
        buffer. Like ``training_root`` the store does NOT create this eagerly in
        ``__init__``; the gallery builder ``os.makedirs`` its per-version subdir where
        it writes. This only hands out the path.
        """
        return os.path.join(os.path.dirname(self._db_path) or ".", "models")

    @staticmethod
    def _model_row_to_dict(row) -> dict:
        """Map a ``model_versions`` row to the API dict, ``metrics`` JSON-parsed.

        ``row`` is the fixed column order every model-versions SELECT below builds —
        ``(id, status, kind, backbone, imgsz, n_cats, n_vectors, threshold, quality,
        metrics, gallery_dir, created_ts, notes)`` — so the returned key set can't
        drift across ``list_model_versions`` / ``active_model`` / ``promote_model``
        (the discipline ``_group_to_dict`` / ``_cat_to_dict`` give). ``metrics`` is
        decoded back from its stored JSON (``None`` when NULL or unparsable, mirroring
        ``latest_analysis_detail``'s defensive decode). Callers add their own extra
        keys (``gallery_available`` / ``gallery_path``).
        """
        (mid, status, kind, backbone, imgsz, n_cats, n_vectors, threshold,
         quality, metrics, gallery_dir, created_ts, notes) = row
        parsed_metrics = None
        if metrics is not None:
            try:
                parsed_metrics = json.loads(metrics)
            except (ValueError, TypeError):
                parsed_metrics = None
        return {
            "id": mid,
            "status": status,
            "kind": kind,
            "backbone": backbone,
            "imgsz": imgsz,
            "n_cats": n_cats,
            "n_vectors": n_vectors,
            "threshold": threshold,
            "quality": quality,
            "metrics": parsed_metrics,
            "gallery_dir": gallery_dir,
            "created_ts": created_ts,
            "notes": notes,
        }

    # The fixed column order _model_row_to_dict unpacks; kept next to it so the
    # SELECT list and the unpack can never drift (as _ROW_COLUMNS does for frames).
    _MODEL_COLUMNS = (
        "id, status, kind, backbone, imgsz, n_cats, n_vectors, threshold,"
        " quality, metrics, gallery_dir, created_ts, notes"
    )

    def add_model_version(
        self,
        status: str,
        kind: str,
        backbone: str,
        imgsz: int,
        n_cats: int,
        n_vectors: int,
        threshold: "float | None",
        quality: str,
        metrics: "dict | None",
        gallery_dir: str,
        notes: "str | None" = None,
    ) -> int:
        """Insert one ``model_versions`` row and return its new id (the version number).

        ``metrics`` is JSON-serialized (NULL when ``None``); ``threshold`` may be
        ``None`` (uncomputable — e.g. one crop per cat, so no same-cat pair);
        ``created_ts`` is stamped here as the compute wall clock in epoch ms (the same
        axis ``recv_ts`` / ``ran_at`` use). ``gallery_dir`` is the ``models_root``-
        relative basename holding the version's ``gallery.npz`` (written by the caller
        BEFORE this insert, so a failed insert orphans a harmless artifact dir rather
        than a row without its file). One lock hold, one commit.
        """
        metrics_text = json.dumps(metrics) if metrics is not None else None
        created_ts = int(time.time() * 1000)
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO model_versions (status, kind, backbone, imgsz, n_cats, n_vectors,"
                " threshold, quality, metrics, gallery_dir, created_ts, notes)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    status,
                    kind,
                    backbone,
                    int(imgsz),
                    int(n_cats),
                    int(n_vectors),
                    float(threshold) if threshold is not None else None,
                    quality,
                    metrics_text,
                    gallery_dir,
                    created_ts,
                    notes,
                ),
            )
            version_id = int(cur.lastrowid)
            self._conn.commit()
        return version_id

    def list_model_versions(self) -> "list[dict]":
        """All model versions, newest-first (``id DESC``), each with a ``gallery_available`` flag.

        One dict per ``model_versions`` row (see ``_model_row_to_dict``) plus
        ``gallery_available`` — whether ``<models_root>/<gallery_dir>/gallery.npz``
        still exists on disk, computed at read time (like ``feasibility_runs``'s
        ``report_available``) so a version whose artifact was lost still lists but
        flags its missing file. Backs the Promote panel and the Activity "active
        model" readout.
        """
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {self._MODEL_COLUMNS} FROM model_versions ORDER BY id DESC"
            ).fetchall()
        root = self.models_root
        result: "list[dict]" = []
        for row in rows:
            model = self._model_row_to_dict(row)
            model["gallery_available"] = os.path.isfile(
                os.path.join(root, model["gallery_dir"], "gallery.npz")
            )
            result.append(model)
        return result

    def active_model(self) -> "dict | None":
        """The single ``status='active'`` version + its ``gallery_path``, or ``None``.

        Returns the active row (see ``_model_row_to_dict``) with an added
        ``gallery_path`` = the ABSOLUTE path to its ``gallery.npz``. Returns ``None``
        when there is no active version OR its ``gallery.npz`` is missing on disk — so
        the identify pass and ``events()`` treat a lost artifact exactly like "no
        model promoted yet" rather than failing later on a missing file.
        """
        with self._lock:
            row = self._conn.execute(
                f"SELECT {self._MODEL_COLUMNS} FROM model_versions WHERE status = 'active' LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        model = self._model_row_to_dict(row)
        gallery_path = os.path.join(self.models_root, model["gallery_dir"], "gallery.npz")
        if not os.path.isfile(gallery_path):
            return None
        model["gallery_path"] = gallery_path
        return model

    def promote_model(self, version_id: int) -> dict:
        """Make ``version_id`` the sole active version; return its row dict.

        One locked transaction flips any current ``active`` → ``retired`` and the
        target → ``active``, so EXACTLY ONE active version exists. Accepts any
        existing version — promoting a ``retired`` one back is how a bad model is
        rolled back (``ARCHITECTURE.md``). Promoting the already-active version is a
        no-op success. Raises ``ValueError("no such model version: ...")`` for an
        unknown id and ``ValueError("gallery artifact missing: ...")`` when the
        target's ``gallery.npz`` is gone (checked in-txn, so a lost artifact can never
        be promoted live). Returns the promoted row dict (``status='active'``).
        """
        version_id = int(version_id)
        with self._lock:
            row = self._conn.execute(
                f"SELECT {self._MODEL_COLUMNS} FROM model_versions WHERE id = ?", (version_id,)
            ).fetchone()
            if row is None:
                raise ValueError(f"no such model version: {version_id}")
            model = self._model_row_to_dict(row)
            gallery_path = os.path.join(self.models_root, model["gallery_dir"], "gallery.npz")
            if not os.path.isfile(gallery_path):
                raise ValueError(f"gallery artifact missing: {gallery_path}")
            if model["status"] != "active":
                # Retire the incumbent, then activate the target — one txn so there is
                # never a moment with zero or two active versions.
                self._conn.execute(
                    "UPDATE model_versions SET status = 'retired' WHERE status = 'active'"
                )
                self._conn.execute(
                    "UPDATE model_versions SET status = 'active' WHERE id = ?", (version_id,)
                )
                self._conn.commit()
                model["status"] = "active"
        return model

    def set_model_threshold(
        self,
        version_id: int,
        threshold: "float | None",
        source_run_id: "int | None" = None,
    ) -> dict:
        """Set a version's identification ``threshold``; return its updated row dict.

        The operating point is applied at READ (``events()`` passes it to
        ``_aggregate_identity``), so this takes effect on the next read with no
        re-identify pass and is instantly reversible — which is exactly why it is a
        setting rather than a rule inside ``build_gallery``. It also means a change
        RESTATES history: every visit already recorded is re-named on the next page
        load, so the caller's UI must say so.

        ``threshold`` of ``None`` restores the uncalibrated fail-safe, under which
        ``_aggregate_identity`` names nobody. A number is validated ``0 <= t <= 2``
        (cosine distance's full range) — unbounded, a mistyped ``4.36`` for ``0.436``
        would put every cat AND every stranger below the cutoff, silently, across all
        history.

        Two provenance stamps ride the same transaction, because both outlive the run
        that justified them:

        - ``metrics.threshold_built`` — the build's own value, copied from the current
          ``threshold`` column **only when absent**. No row written before this method
          existed has it, so the first override would otherwise destroy the built value
          with nothing recording it. Copied once and never overwritten, so repeated
          edits keep pointing at what the build actually computed.
        - ``metrics.threshold_source_run_id`` — the feasibility run the point was read
          off, when the caller names one. Without it a threshold outlives its
          justification with no way to see which run's grades and exclusions produced
          it. Unlike ``threshold_built`` this is rewritten on every call and set to
          ``None`` when no run is named, because it describes the value being written:
          keeping an earlier run's id on a hand-set number asserts a justification that
          is false rather than absent.

        Raises ``ValueError`` for an unknown id or an out-of-range threshold.
        """
        version_id = int(version_id)
        if threshold is not None:
            threshold = float(threshold)
            if not (0.0 <= threshold <= 2.0):
                raise ValueError(
                    f"threshold must be within [0, 2] (cosine distance), got {threshold!r}"
                )
        with self._lock:
            row = self._conn.execute(
                f"SELECT {self._MODEL_COLUMNS} FROM model_versions WHERE id = ?", (version_id,)
            ).fetchone()
            if row is None:
                raise ValueError(f"no such model version: {version_id}")
            model = self._model_row_to_dict(row)
            metrics = dict(model.get("metrics") or {})
            if "threshold_built" not in metrics:
                metrics["threshold_built"] = model.get("threshold")
            # Written on EVERY call, cleared when no run is named: the stamp describes the
            # value being written, so carrying a previous run's id onto a hand-set number
            # would attribute this operating point to grades and exclusions that produced a
            # different one. A stale justification is worse than an absent one.
            metrics["threshold_source_run_id"] = (
                int(source_run_id) if source_run_id is not None else None
            )
            self._conn.execute(
                "UPDATE model_versions SET threshold = ?, metrics = ? WHERE id = ?",
                (threshold, json.dumps(metrics), version_id),
            )
            self._conn.commit()
            model["threshold"] = threshold
            model["metrics"] = metrics
        return model

    def delete_model_version(self, version_id: int) -> dict:
        """Delete a NON-ACTIVE version: its row, its ``identifications``, and its gallery dir.

        The only removal path for ``model_versions``, which otherwise accumulates a row
        AND a ``gallery.npz`` per build forever (it survives eviction and ``clear`` by
        design). Raises ``ValueError("no such model version: ...")`` for an unknown id
        and ``ValueError("cannot delete the active model version: ...")`` for the active
        one — identification reads it every tick, so it is never deletable; retire it by
        promoting another version first.

        Its ``identifications`` rows go too. They are unreachable once the row is gone —
        every read is scoped to a specific ``model_version_id`` and ``id`` is
        ``AUTOINCREMENT`` (never reused, so no future model can inherit them) — so
        keeping them would only hold space. The named visits that version produced are
        therefore discarded, which is the real cost of a delete: the version cannot be
        rolled back to and its naming work is gone. Row + rows are one locked txn;
        the dir is removed AFTER the commit and outside the lock (filesystem work must
        not hold the shared write lock), so a failed removal leaves an inert orphan dir
        rather than a row promising a file that isn't there.

        Returns ``{version_id, n_identifications, gallery_removed}``.
        """
        version_id = int(version_id)
        with self._lock:
            row = self._conn.execute(
                f"SELECT {self._MODEL_COLUMNS} FROM model_versions WHERE id = ?", (version_id,)
            ).fetchone()
            if row is None:
                raise ValueError(f"no such model version: {version_id}")
            model = self._model_row_to_dict(row)
            if model["status"] == "active":
                raise ValueError(f"cannot delete the active model version: {version_id}")
            cur = self._conn.execute(
                "DELETE FROM identifications WHERE model_version_id = ?", (version_id,)
            )
            n_ident = cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
            self._conn.execute("DELETE FROM model_versions WHERE id = ?", (version_id,))
            self._conn.commit()
        removed = False
        # `gallery_dir` is written by our own builder as a bare basename, but this is an
        # rmtree: confirm the resolved path really sits under models_root before removing,
        # so a hand-edited row can never turn a delete into "remove any directory".
        root = os.path.realpath(self.models_root)
        path = os.path.realpath(os.path.join(self.models_root, model["gallery_dir"]))
        inside = path != root and path.startswith(root + os.sep)
        if inside and os.path.isdir(path):
            try:
                shutil.rmtree(path)
                removed = True
            except OSError:
                # Swallowed like prune_feasibility_reports: on the Windows compute PC a
                # file still open in a served response raises a sharing violation, and the
                # row is already gone — the leftover dir is inert.
                pass
        return {"version_id": version_id, "n_identifications": n_ident, "gallery_removed": removed}

    def iter_unidentified(
        self,
        model_version_id: int,
        since_id: "int | None" = None,
        until_id: "int | None" = None,
        batch: int = 512,
    ):
        """Yield ``(frame_id, abs_path, bbox)`` for detected frames not yet identified for a model.

        The identify pass's driver, mirroring ``iter_unanalyzed``: a frame qualifies
        when it has a ``yolo-serial`` present verdict (``verdict = 1``, its
        ``detail`` carrying the detection box) AND has NO ``identifications`` row for
        ``model_version_id`` (the LEFT JOIN ... IS NULL resume shape) — so a re-run
        resumes cheaply and promoting a new model makes its rows a fresh un-identified
        set. ``bbox`` is the highest-confidence box (``[x1,y1,x2,y2]``) parsed from
        ``analysis.detail`` via ``_best_box``, in the STORED JPEG's pixel space, OR
        ``None`` when the detail yields no usable box (defensive — yolo-serial always
        writes one when present). A no-box frame is still YIELDED (with ``bbox =
        None``) rather than skipped, so it matches ``count_unidentified`` exactly (the
        SQL count can't parse boxes) — the caller writes it a "processed" marker row
        so the pass reaches 100% and never re-attempts it, instead of it lingering
        un-identified forever. Oldest-first (id ASC), fetched in keyset batches
        (``f.id > last`` under the lock, rows box-parsed + yielded OUTSIDE it) so slow
        embedding between rows never blocks the collector. ``until_id`` caps the pass
        to frames present at start and ``since_id`` is the symmetric floor scoping it
        to a window; both ``None`` sweeps the whole store.
        """
        last_id = 0
        range_frags, range_params = _range_bounds("f.id", since_id, until_id)
        range_sql = "".join(" AND " + frag for frag in range_frags)
        while True:
            params: list = ["yolo-serial", int(model_version_id), last_id] + range_params + [int(batch)]
            with self._lock:
                rows = self._conn.execute(
                    "SELECT f.id, f.path, a.detail FROM frames f"
                    " JOIN analysis a ON a.frame_id = f.id AND a.analyzer = ? AND a.verdict = 1"
                    " LEFT JOIN identifications i ON i.frame_id = f.id AND i.model_version_id = ?"
                    " WHERE i.frame_id IS NULL AND f.id > ?" + range_sql +
                    " ORDER BY f.id ASC LIMIT ?",
                    params,
                ).fetchall()
            if not rows:
                return
            for row_id, rel_path, detail in rows:
                box = self._best_box(detail)
                bbox = box[0] if box is not None else None  # None → caller markers it done
                yield int(row_id), os.path.join(self._media_root, native_relpath(rel_path)), bbox
            last_id = rows[-1][0]

    def count_unidentified(
        self,
        model_version_id: int,
        since_id: "int | None" = None,
        until_id: "int | None" = None,
    ) -> int:
        """Count of ``yolo-serial``-detected frames not yet identified for ``model_version_id``.

        The identify pass's progress denominator, with the SAME predicate as
        ``iter_unidentified`` (a present ``yolo-serial`` verdict, no
        ``identifications`` row for this model), ``until_id``-capped to frames present
        at start and ``since_id``-floored for a scoped window. It does not parse
        boxes, and neither does the iterator's yield-set: ``iter_unidentified`` now
        yields no-box frames too (with ``bbox = None``), so this count matches the
        iterator's yield exactly — the progress bar reaches 100%. Both bounds ``None``
        counts the whole store.

        Runs on its OWN short-lived WAL read connection, NOT the shared write-locked
        one — the move ``tuning_calendar`` / ``lighting_histogram`` / ``labeled_visits``
        make, for the same reason. UNBOUNDED it is the identify pass's whole-store
        denominator, and the plan is already the good one: it drives from
        ``idx_analysis_analyzer_verdict`` straight to the detected minority (1 ms for
        that partition) and the cost is the per-row ``frames`` rowid probe across the
        whole table. Measured on a 4.7M-frame / 47.6k-detection replica with no
        ``ANALYZE`` (the state the real store is in — changelog 266): 4.9 s. Holding
        the write lock for that once per job start is the collector starvation entries
        102-105 removed, and the Activity page's whole-store "Identify all" makes the
        unbounded call routine rather than a curl-only path.

        The move applies to EVERY caller, not just the unbounded one: ``run_identify``
        takes this count once per job, so a live-naming tick pays it per visit span (up
        to ``_MAX_SPANS_PER_TICK``), as does the per-visit route. Measured on the same
        replica, a connect + pragma + close is 0.044 ms — ~0.4 ms/s at the tick's worst
        case, against the seconds the bounded query itself used to be able to hold the
        shared lock for. A bounded count is cheap either way; it is the whole-store one
        that made the move necessary.

        Either way ``total`` is a START-OF-JOB SNAPSHOT, and reading it off a second
        connection only sees COMMITTED rows. Neither is new: the always-on detection
        worker keeps writing verdicts DURING a pass, so frames can enter the pass's
        universe after the denominator was taken and ``done`` can pass ``total``
        regardless of which connection counted. Progress is a display value; nothing
        branches on it.

        The ``frames`` join is what costs, and it is NOT removable: ``iter_unidentified``
        selects ``f.path`` and joins the same way, and this count is documented to match
        that yield exactly. Eviction deletes a frame's ``analysis`` rows with it
        (app-level, not an FK cascade), so dropping the join would *usually* agree — but
        any orphan verdict would inflate the denominator and the progress bar would never
        reach 100%.
        """
        range_frags, range_params = _range_bounds("f.id", since_id, until_id)
        range_sql = "".join(" AND " + frag for frag in range_frags)
        params: list = ["yolo-serial", int(model_version_id)] + range_params
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.execute("PRAGMA busy_timeout = 5000")
        try:
            (count,) = conn.execute(
                "SELECT COUNT(*) FROM frames f"
                " JOIN analysis a ON a.frame_id = f.id AND a.analyzer = ? AND a.verdict = 1"
                " LEFT JOIN identifications i ON i.frame_id = f.id AND i.model_version_id = ?"
                " WHERE i.frame_id IS NULL" + range_sql,
                params,
            ).fetchone()
        finally:
            conn.close()
        return int(count)

    def write_identifications_batch(
        self, rows: "list[tuple[int, int, int | None, float | None, object]]"
    ) -> int:
        """Record many identifications at once; one lock hold, one commit. Returns rows inserted.

        The identify pass's batched writer, the ``write_analysis_batch`` sibling.
        ``rows`` is a list of ``(frame_id, model_version_id, cat_id, distance, bbox)``
        tuples — a CONTRACT the identify orchestrator builds to. A MATCH row carries a
        ``cat_id`` + ``distance``; a MARKER row (a present frame whose crop could not
        be embedded — no box, or an undecodable/degenerate crop) carries ``cat_id =
        None`` and ``distance = None`` so the pass records it as processed and never
        re-attempts it, without inventing an identity. ``bbox`` is serialized via
        ``_bbox_text``; ``ran_at`` is the compute wall clock in epoch ms. Under a
        SINGLE lock hold it runs ONE ``executemany`` of an ``INSERT OR REPLACE``
        guarded by ``WHERE EXISTS (frames row)`` then ONE commit — so it preserves
        both idempotency (INSERT OR REPLACE on the ``(frame_id, model_version_id)``
        key) and the eviction guard (a slow pass can't resurrect an evicted frame).

        RETURNS the number of rows actually inserted — the ``total_changes`` delta
        across the ``executemany`` — so a frame evicted between the iterator listing it
        and this write (dropped by ``WHERE EXISTS``) is NOT counted, letting the caller
        report a truthful identified-count instead of over-counting by the evicted
        rows. Empty ``rows`` is a no-op returning 0.
        """
        if not rows:
            return 0
        ran_at = int(time.time() * 1000)
        params = [
            (
                int(frame_id),
                int(model_version_id),
                int(cat_id) if cat_id is not None else None,
                float(distance) if distance is not None else None,
                self._bbox_text(bbox),
                ran_at,
                int(frame_id),
            )
            for frame_id, model_version_id, cat_id, distance, bbox in rows
        ]
        with self._lock:
            before = self._conn.total_changes
            self._conn.executemany(
                "INSERT OR REPLACE INTO identifications"
                " (frame_id, model_version_id, cat_id, distance, bbox, ran_at)"
                " SELECT ?, ?, ?, ?, ?, ? WHERE EXISTS (SELECT 1 FROM frames WHERE id = ?)",
                params,
            )
            self._conn.commit()
            return self._conn.total_changes - before

    # --- Roster (cats) CRUD ------------------------------------------------

    @staticmethod
    def _cat_to_dict(row) -> dict:
        """Map a ``cats`` row ``(id, name, is_resident, active, notes, created_ts)`` to the API shape.

        ``is_resident``/``active`` surface as bools. Both ``create_cat`` and
        ``list_cats``/``update_cat`` build the same column order, so the returned
        key set can't drift (the discipline ``_group_to_dict`` gives groups).
        """
        cat_id, name, is_resident, active, notes, created_ts = row
        return {
            "id": cat_id,
            "name": name,
            "is_resident": bool(is_resident),
            "active": bool(active),
            "notes": notes,
            "created_ts": created_ts,
        }

    def list_cats(self) -> "list[dict]":
        """The whole roster, ordered by ``id`` ASC (creation order).

        The order is stable and append-only, so the digit-key binding a caller
        derives from it (``1``–``9`` → the first nine cats) never shifts under a
        mid-session add — a rename changes a name in place, an add lands at the end.
        Includes retired (``active = 0``) cats so the roster panel can show and
        un-retire them; a caller that only wants pickable cats filters on ``active``.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, name, is_resident, active, notes, created_ts FROM cats ORDER BY id ASC"
            ).fetchall()
        return [self._cat_to_dict(r) for r in rows]

    def create_cat(self, name: str, is_resident: bool = False) -> dict:
        """Add a roster cat and return it. Duplicate name → ``ValueError``.

        ``name`` is stripped and must be non-empty; ``is_resident`` is coerced to
        0/1 (``active`` starts 1, ``notes`` NULL). The UNIQUE constraint on ``name``
        surfaces as ``ValueError`` (the API maps it to a 400), rolling back the
        failed insert so the shared connection is left clean.
        """
        name = (name or "").strip()
        if not name:
            raise ValueError("cat name must be non-empty")
        resident = 1 if is_resident else 0
        created_ts = int(time.time() * 1000)
        with self._lock:
            try:
                cur = self._conn.execute(
                    "INSERT INTO cats (name, is_resident, active, notes, created_ts)"
                    " VALUES (?, ?, 1, NULL, ?)",
                    (name, resident, created_ts),
                )
            except sqlite3.IntegrityError:
                self._conn.rollback()
                raise ValueError(f"cat name already exists: {name!r}")
            cat_id = int(cur.lastrowid)
            self._conn.commit()
        return self._cat_to_dict((cat_id, name, resident, 1, None, created_ts))

    def update_cat(self, cat_id: int, fields: dict) -> dict:
        """Update a roster cat's ``name`` / ``is_resident`` / ``active`` / ``notes``; return the row.

        ``fields`` is a partial dict — only the keys present are changed (retire by
        setting ``active`` False without deleting the cat's labels; ``cat_id`` on
        ``dataset_items`` keeps pointing at it). An empty/unknown-only ``fields``, an
        empty ``name``, or an unknown ``cat_id`` → ``ValueError``; a duplicate
        ``name`` → ``ValueError`` (UNIQUE), each rolling back so the connection stays
        clean. ``is_resident``/``active`` are coerced to 0/1.

        ``notes`` is free text with no other consumer — the slot for per-cat detail
        that isn't worth a schema column. It is stripped, and blank stores as NULL so
        "cleared" has ONE representation rather than ``''`` and ``NULL`` both meaning
        empty. Unlike ``name`` an empty value is legal here: clearing a note is a
        normal edit, where clearing a name would leave the cat unnameable.
        """
        cat_id = int(cat_id)
        sets: "list[str]" = []
        params: list = []
        if "name" in fields:
            name = (fields["name"] or "").strip()
            if not name:
                raise ValueError("cat name must be non-empty")
            sets.append("name = ?")
            params.append(name)
        if "is_resident" in fields:
            sets.append("is_resident = ?")
            params.append(1 if fields["is_resident"] else 0)
        if "active" in fields:
            sets.append("active = ?")
            params.append(1 if fields["active"] else 0)
        if "notes" in fields:
            notes = (fields["notes"] or "").strip()
            sets.append("notes = ?")
            params.append(notes or None)
        if not sets:
            raise ValueError(
                "no updatable fields provided (name / is_resident / active / notes)"
            )
        with self._lock:
            try:
                cur = self._conn.execute(
                    "UPDATE cats SET " + ", ".join(sets) + " WHERE id = ?", params + [cat_id]
                )
            except sqlite3.IntegrityError:
                self._conn.rollback()
                raise ValueError(f"cat name already exists: {fields.get('name')!r}")
            if cur.rowcount == 0:
                self._conn.rollback()
                raise ValueError(f"no such cat: {cat_id}")
            row = self._conn.execute(
                "SELECT id, name, is_resident, active, notes, created_ts FROM cats WHERE id = ?",
                (cat_id,),
            ).fetchone()
            self._conn.commit()
        return self._cat_to_dict(row)

    # --- User-dashboard "Cats" view (user-activity-cats spec) --------------

    def cats_overview(self) -> "list[dict]":
        """The roster plus per-cat live last-seen and whether a labelled crop exists.

        Backs the user dashboard's Cats view. Starts from ``list_cats``/``_cat_to_dict``
        (id-ASC roster order) and augments each cat dict with:

        - ``last_seen_ts`` / ``last_seen_frame_id``: derived by REUSING ``events()``
          — the same newest-first activity feed, each event already carrying its
          aggregated ``identity``. Per cat we keep the FIRST (newest) event whose
          ``identity`` is not ``None`` and names that cat, taking that event's
          ``start_ts`` and ``rep_frame_id``. Deriving from the feed (rather than a
          direct ``identifications`` query) means the Cats and Activity views can
          never name a moment differently, and the uncalibrated fail-safe carries
          over for free: an uncalibrated model resolves every event to "unknown", so
          no cat matches and every last-seen is ``None``. A cat absent from the feed
          (never positively matched in the retained window) → both ``None``. This is
          "last matched in the recent feed", not the cat's whole history — the feed
          clusters only retained motion frames and sees only identifications an
          identify pass / the live worker wrote.
        - ``has_crop``: from ONE grouped ``SELECT DISTINCT cat_id`` over the durable
          ``identified`` crops (not a per-cat query), so the UI can show a photo the
          moment a cat is annotated, before any gallery is promoted.
        """
        roster = self.list_cats()

        # One grouped read: which cats have at least one durable labelled crop.
        with self._lock:
            crop_rows = self._conn.execute(
                "SELECT DISTINCT cat_id FROM dataset_items"
                " WHERE label_kind = 'identified' AND crop_path IS NOT NULL"
            ).fetchall()
        with_crop = {int(r[0]) for r in crop_rows if r[0] is not None}

        # Reuse the whole activity feed (newest-first, identity-joined). Walk it once
        # and record the newest matching event per cat — the first hit wins because
        # events() is already sorted newest-first.
        # `with_subject=False`: only `identity` is read here, and computing the subject
        # (what the thing IS) is the feed's most expensive annotation. The invariant
        # this reuse exists for is untouched — identity still comes from the same code
        # path Activity renders, so the two views can't name a moment differently.
        last_seen: "dict[int, dict]" = {}
        for event in self.events(None, None, with_subject=False)["events"]:
            identity = event.get("identity")
            if identity is None:
                continue
            cid = identity.get("cat_id")
            if cid is None or cid in last_seen:
                continue
            last_seen[int(cid)] = {
                "last_seen_ts": event["start_ts"],
                "last_seen_frame_id": event["rep_frame_id"],
            }

        for cat in roster:
            seen = last_seen.get(cat["id"])
            cat["last_seen_ts"] = seen["last_seen_ts"] if seen else None
            cat["last_seen_frame_id"] = seen["last_seen_frame_id"] if seen else None
            cat["has_crop"] = cat["id"] in with_crop
        return roster

    # Which totals bucket each event falls in, in the order the ladder tests them.
    # Exclusive and exhaustive: every event lands in exactly one, so the buckets sum to
    # `door_events` and the UI can derive every figure it shows from the published
    # totals (rather than from a quantity only the server ever saw).
    _STATS_BUCKETS = (
        "resident",       # named gallery match, roster is_resident
        "neighbour",      # named gallery match, not a resident
        "unknown_cat",    # identified, nothing near enough (nearest match too far)
        "unanalyzed",     # no identity, the detector has never looked at the span
        "unidentified",   # no identity, YOLO says cat — a cat nothing has named
        "other",          # no identity, YOLO says person, or the span is corrupt
        "noise",          # no identity, below the subject floor (wind, shadows)
    )

    def door_stats(
        self,
        *,
        now_ms: "int | None" = None,
        hours: "tuple[int, ...]" = (6, 24),
        is_night: "Callable[[int], bool] | None" = None,
    ) -> dict:
        """Per-cat and household visit counts over trailing windows — the Visits page.

        Backs the user dashboard's Visits view (see the Visits-page spec). Answers *how
        much* rather than *what happened*: how many visits each roster cat made in the
        last ``hours`` (default 6 h and 24 h), each cat's day/night split and share of
        the door's named traffic, and the household totals — including how much of the
        window nothing has named.

        Counts the events ``events()`` produces rather than querying ``identifications``
        directly, exactly as ``cats_overview`` does and for the same reason: every visit
        tallied here was clustered by ``_gap_split``/``_VISIT_GAP_MS`` and named by
        ``_aggregate_identity``, so Visits, Cats and Activity can never name the same
        moment differently — and the uncalibrated-model fail-safe (an uncalibrated
        gallery resolves every visit to "unknown") carries over for free.

        **One read serves every window.** The widest window is read once and each event
        is folded into whichever windows its ``start_ts`` falls inside, so the windows
        cannot disagree at their shared boundary. ``events`` is walked in KEYSET pages
        (``until_id`` = oldest loaded ``start_id`` − 1, as the frontend feed pages) under
        the ``_MAX_STATS_PAGES`` budget, because one call clamps at ``_MAX_EVENTS`` and a
        busy day exceeds it. No visit is lost to the partial-oldest-cluster drop
        ``events`` performs when its frame scan caps: the next page's ``until_id``
        excludes only the *kept* oldest event, so a dropped cluster is re-read.

        ``is_night(recv_ts_ms) -> bool`` is the injected day/night classifier (the
        astral-backed ``compute.analysis.suntimes.night_classifier``), the same
        dependency-injection seam ``cat_regime_coverage`` and the tuning split use — the
        store stays astral-free. A visit is bucketed **whole** by its ``start_ts``, the
        first-frame rule ``gate_scorecard``'s split uses. ``None`` (no location, or no
        astral) leaves every ``day``/``night`` ``None`` rather than guessing a boundary.

        ``now_ms`` overrides the clock (tests); default is the wall clock. Returns::

            {generated_ts, store_oldest_ts, truncated,
             model: {id, calibrated} | None,
             windows: {"<h>h": {hours, since_ts, covered}},
             totals:  {"<h>h": {door_events, cat_visits, <bucket>: int, ...}},
             cats: [{cat_id, name, is_resident,
                     "<h>h": {visits, day, night, share}}]}

        ``covered`` is False when the store does not reach back that far — on a ring
        buffer a "last 24 h" count over 9 h of retained frames is a partial, and a
        partial that does not say so reads as a quiet night. ``cat_visits`` = resident +
        neighbour + unknown_cat + unidentified (a person or a wind trigger is not a
        visit). ``share`` is the cat's visits over the window's NAMED visits (resident +
        neighbour), ``None`` when that denominator is 0. ``cats`` holds one record per
        ACTIVE roster cat in ``list_cats`` order, including cats with zero visits — "none
        in 24 h" is an answer. A RETIRED cat's visits still count toward the totals (the
        active gallery may predate its retirement, so it can still be matched), so the
        listed shares need not sum to 1. ``truncated`` is True when the page budget was
        spent, i.e. older visits in the window went uncounted.
        """
        now = int(now_ms) if now_ms is not None else int(time.time() * 1000)
        # Ascending + deduped, so "the widest window" is unambiguous and two callers
        # asking for the same set get the same keys.
        spans = sorted({max(1, int(h)) for h in hours})
        keys = [f"{h}h" for h in spans]
        since_by_key = {f"{h}h": now - h * 3_600_000 for h in spans}

        oldest_ts = self.stats()["oldest_ts"]
        model = self.active_model()
        result: dict = {
            "generated_ts": now,
            "store_oldest_ts": oldest_ts,
            "model": (
                None if model is None
                else {"id": model["id"], "calibrated": model["threshold"] is not None}
            ),
            "windows": {
                k: {
                    "hours": h,
                    "since_ts": since_by_key[k],
                    # The store reaches back far enough only if its oldest retained
                    # frame is at or before the window's start.
                    "covered": oldest_ts is not None and oldest_ts <= since_by_key[k],
                }
                for k, h in zip(keys, spans)
            },
            "totals": {
                k: {"door_events": 0, "cat_visits": 0, **{b: 0 for b in self._STATS_BUCKETS}}
                for k in keys
            },
        }

        roster = [c for c in self.list_cats() if c["active"]]
        # cat_id → key → counters. Built for every active cat up front so a cat with no
        # visits still gets a full record (zeroes, not a missing row).
        per_cat: "dict[int, dict]" = {
            c["id"]: {k: {"visits": 0, "day": 0, "night": 0} for k in keys} for c in roster
        }

        widest_since_ts = since_by_key[keys[-1]]
        since_id, _ = self.resolve_ts_range(widest_since_ts, None)
        if since_id is None:
            # No frame at or after the window's start: the window holds nothing. Return
            # the zeroed shape — NOT an unbounded events() read, which would count the
            # newest events in the whole store as though they fell inside the window.
            result["truncated"] = False
            result["cats"] = self._stats_cat_records(roster, per_cat, keys, result["totals"], is_night)
            return result

        events, truncated = self._walk_events(
            since_id, max_pages=_MAX_STATS_PAGES, with_subject=True
        )
        result["truncated"] = truncated

        for event in events:
            bucket, cat_id = self._classify_stats_event(event)
            start_ts = event["start_ts"]
            night = is_night(start_ts) if is_night is not None else None
            for k in keys:
                if start_ts < since_by_key[k]:
                    continue  # older than this window (but inside a wider one)
                totals = result["totals"][k]
                totals["door_events"] += 1
                totals[bucket] += 1
                if bucket in ("resident", "neighbour", "unknown_cat", "unidentified"):
                    totals["cat_visits"] += 1
                counters = per_cat.get(cat_id) if cat_id is not None else None
                if counters is not None:
                    counters[k]["visits"] += 1
                    if night is not None:
                        counters[k]["night" if night else "day"] += 1

        result["cats"] = self._stats_cat_records(roster, per_cat, keys, result["totals"], is_night)
        return result

    def _walk_events(
        self, since_id: int, *, max_pages: int, with_subject: bool, bridge_since_ms=_BRIDGE_SAVED,
        until_id: "int | None" = None,
    ) -> "tuple[list[dict], bool]":
        """Every ``events`` record from ``since_id`` to now, newest first → ``(events, truncated)``.

        ``until_id`` starts the walk there instead of at the newest frame, so reading an old
        day does not cost every day since. A visit still under way at that frame is cut.

        The keyset walk ``door_stats`` and ``daily_visits`` share: each page asks for
        ``until_id`` = oldest loaded ``start_id`` − 1, as the frontend feed pages, so no
        visit is lost to the partial-oldest-cluster drop ``events`` performs when its
        frame scan caps (the next page's bound excludes only the KEPT oldest event, so a
        dropped cluster is re-read). ``truncated`` is True when older visits at or after
        ``since_id`` went unread — the ``max_pages`` budget was spent, or a page claimed
        truncation with nothing to key the next one off.

        ``with_subject`` is passed straight to ``events``: ``door_stats``' totals ladder
        reads the subject, a per-cat count reads only ``identity`` and skips the feed's
        most expensive annotation (the ``cats_overview`` precedent, CHANGELOG 257).
        ``bridge_since_ms`` is ``events``' bridge-date override, for the replay tool only.

        Pages split only at visit boundaries, so a bridged visit is never cut across two:
        a page's oldest KEPT visit is whole (its first cluster was in the read window), and
        the bridge between it and the next page's newest is a pure function of the two
        boundary frames, which that page already answered "no" to.
        """
        events: "list[dict]" = []
        truncated = False
        pages = 0
        while pages < max_pages:
            page = self.events(
                since_id, until_id, limit=_MAX_EVENTS, with_subject=with_subject,
                bridge_since_ms=bridge_since_ms,
            )
            rows = page["events"]
            events.extend(rows)
            pages += 1
            if not page["truncated"]:
                break
            if not rows:
                # Truncated with nothing to key the next page off (reachable when a
                # scan-capped window's only cluster is popped — CHANGELOG 271). Paging
                # cannot continue, so say so rather than re-requesting the same bound.
                truncated = True
                break
            until_id = min(e["start_id"] for e in rows) - 1
            if until_id < since_id:
                # The page reached the window's own floor, so nothing is left to count
                # and `truncated` must stay False — the flag means "older visits in this
                # window went uncounted", and over-claiming it would put a "figures are
                # incomplete" warning on a complete reading. (Without this the next call
                # would ask for an inverted range, get nothing, and take the branch
                # above.)
                break
        else:
            truncated = True
        return events, truncated

    # --- Who's home (docs/specs/2026-12-22-whos-home.md) ------------------------

    def _visit_direction(self, event: dict) -> "tuple[str, float | None, float | None]":
        """``(entered|left|none|unsure, first, last)`` for one feed event."""
        frames = self.direction_frames(event["start_id"], event["end_id"])
        if not frames:
            return "unsure", None, None
        size = direction.jpeg_size(os.path.join(self._media_root, native_relpath(frames[0][2])))
        what, first, last = direction.guess_visit(frames, size)
        return ("unsure", None, None) if what in direction.UNSURE else (what, first, last)

    def home_status(self, now_ms: "int | None" = None) -> dict:
        """Home or out for every active resident → ``{"incomplete", "cats": [...]}``.

        A fold over the feed's own visits, so it cannot disagree with Activity. Reads the
        last ``_HOME_DAYS[0]`` days, and the wider window only when some cat has too few
        crossings there for the answer to be settled (``occupancy.fold``). A walk that could
        not read its whole range reports nothing rather than a status from part of it.
        A visit marked for labelling (a ``label_flags`` row overlapping its span) is left out.
        """
        now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        ours = [c["id"] for c in self.list_cats() if c["is_resident"] and c["active"]]
        visits: "dict[tuple[int, int], tuple]" = {}     # guesses already made by the narrow pass
        for days in _HOME_DAYS:
            start = now_ms - days * 86_400_000
            steps: "dict[int, list[tuple]]" = {cid: [] for cid in ours}
            # Walk from a little earlier and drop what began before `start`, so the visit
            # the window's edge cuts through is not judged on its tail alone.
            lo, hi = self.resolve_ts_range(start - _HOME_EDGE_MS, now_ms)
            if lo is not None and hi is not None and lo <= hi:
                events, truncated = self._walk_events(
                    lo, max_pages=_HOME_PAGES_PER_DAY * days, with_subject=False
                )
                if truncated:
                    return {"incomplete": True,
                            "cats": [{"cat_id": c, **occupancy.UNKNOWN} for c in ours]}
                # Visits the household marked for labelling (the ⚑) are being checked, so they
                # move no one. Same overlap rule as the ⚑ itself; bounded by the walked ids, not
                # `list_label_flags`, whose newest-created cap is the wrong cut for a window.
                top = max([hi, *(e["end_id"] for e in events)])
                with self._lock:
                    flags = self._conn.execute(
                        "SELECT start_id, end_id FROM label_flags WHERE end_id >= ? AND start_id <= ?",
                        (lo, top),
                    ).fetchall()
                for e in events:
                    cid = (e["identity"] or {}).get("cat_id")
                    if cid not in steps or e["start_ts"] < start:
                        continue
                    if any(f_end >= e["start_id"] and f_start <= e["end_id"] for f_start, f_end in flags):
                        continue
                    key = (e["start_id"], e["end_id"])
                    if key not in visits:
                        visits[key] = self._visit_direction(e)
                    # A crossing takes its place when the visit ended, so one that finishes after
                    # a correction made mid-visit still counts. Any other visit keeps its start:
                    # one already under way must not undo what a person just said.
                    what = visits[key][0]
                    at = e["end_ts"] if what in (direction.ENTERED, direction.LEFT) else e["start_ts"]
                    steps[cid].append((at, (e["start_ts"], *visits[key])))
            with self._lock:
                fixes = self._conn.execute(
                    "SELECT cat_id, ts, state FROM home_corrections WHERE ts >= ? AND ts <= ? ORDER BY id",
                    (start, now_ms),
                ).fetchall()
            for cid, ts, state in fixes:
                if cid in steps:
                    steps[cid].append((ts, (ts, occupancy.CORRECTION, state, None)))
            # Stable on time alone: at a tie the correction, appended last, wins.
            folded = {c: occupancy.fold([s for _at, s in sorted(steps[c], key=lambda x: x[0])]) for c in ours}
            if all(n >= 2 for _st, n in folded.values()):
                break
        return {"incomplete": False, "cats": [{"cat_id": c, **folded[c][0]} for c in ours]}

    def set_home(self, cat_id: int, state: str, now_ms: "int | None" = None) -> None:
        """Record a person's word that a resident is ``home`` or ``out`` as of now."""
        if state not in occupancy.STATES:
            raise ValueError(f"state must be one of {list(occupancy.STATES)}")
        cat = next((c for c in self.list_cats() if c["id"] == int(cat_id)), None)
        if cat is None:
            raise KeyError(f"no such cat: {cat_id}")
        if not (cat["is_resident"] and cat["active"]):
            raise ValueError("only our own active cats have a home status")
        ts = int(time.time() * 1000) if now_ms is None else int(now_ms)
        with self._lock:
            try:
                self._conn.execute(
                    "INSERT INTO home_corrections (cat_id, ts, state) VALUES (?, ?, ?)",
                    (int(cat_id), ts, state),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    # --- Direction labels (admin Direction page) ---------------------------------

    def set_direction_label(
        self, start_ts: int, end_ts: int, label: str, note: "str | None" = None
    ) -> dict:
        """Record what the visit ``[start_ts, end_ts]`` did, replacing every label it overlaps."""
        start_ts, end_ts = int(start_ts), int(end_ts)
        if label not in DIRECTION_LABELS:
            raise ValueError(f"label must be one of {list(DIRECTION_LABELS)}")
        if start_ts > end_ts:
            raise ValueError("start_ts must be <= end_ts")
        with self._lock:
            try:
                self._conn.execute(
                    "DELETE FROM direction_labels WHERE start_ts <= ? AND end_ts >= ?", (end_ts, start_ts)
                )
                self._conn.execute(
                    "INSERT INTO direction_labels (start_ts, end_ts, label, note, created_ts)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (start_ts, end_ts, label, note or None, int(time.time() * 1000)),
                )
                self._conn.commit()
            except Exception:
                # Else the next commit on this shared connection would keep the DELETE alone.
                self._conn.rollback()
                raise
        return {"start_ts": start_ts, "end_ts": end_ts, "label": label, "note": note or None}

    def delete_direction_labels(self, start_ts: int, end_ts: int) -> int:
        """Remove every label overlapping ``[start_ts, end_ts]``. Returns how many."""
        with self._lock:
            n = self._conn.execute(
                "DELETE FROM direction_labels WHERE start_ts <= ? AND end_ts >= ?",
                (int(end_ts), int(start_ts)),
            ).rowcount
            self._conn.commit()
        return int(n)

    def direction_labels(
        self, since_ts: "int | None" = None, until_ts: "int | None" = None
    ) -> "list[dict]":
        """Labels overlapping ``[since_ts, until_ts]`` (``None`` = open), oldest first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT start_ts, end_ts, label, note FROM direction_labels"
                " WHERE (? IS NULL OR end_ts >= ?) AND (? IS NULL OR start_ts <= ?)"
                " ORDER BY start_ts, id",
                (since_ts, since_ts, until_ts, until_ts),
            ).fetchall()
        return [{"start_ts": r[0], "end_ts": r[1], "label": r[2], "note": r[3]} for r in rows]

    # --- User-dashboard per-cat daily chart (user-cat-daily-visits-chart spec) ----

    @staticmethod
    def local_date(ts_ms: int) -> str:
        """The compute PC's own calendar date of ``ts_ms`` (``"YYYY-MM-DD"``).

        THE day rule for the per-cat daily chart: ``_local_days`` buckets by it and the
        API's count cache is keyed on it, so the two cannot drift apart around midnight.
        """
        return datetime.fromtimestamp(ts_ms / 1000.0).date().isoformat()

    @staticmethod
    def _local_days(now_ms: int, days: int) -> "list[dict]":
        """The ``days`` local calendar days ending today, oldest first.

        Each is ``{date, start_ts, end_ts, today}``: local midnight to the next local
        midnight, except today, which ends at ``now_ms``. Days are the compute PC's OWN
        calendar days — naive ``datetime.timestamp()`` reads the OS zone, which works on
        Windows without the ``tzdata`` package — so a DST switch inside the window makes
        that day 23 or 25 hours long instead of shifting every earlier day by an hour,
        which is what one fixed offset would do.
        """
        today = date.fromisoformat(Store.local_date(now_ms))
        out: "list[dict]" = []
        for back in range(days - 1, -1, -1):
            d = date.fromordinal(today.toordinal() - back)
            nxt = date.fromordinal(d.toordinal() + 1)
            start = int(datetime(d.year, d.month, d.day).timestamp() * 1000)
            end = int(datetime(nxt.year, nxt.month, nxt.day).timestamp() * 1000)
            out.append({
                "date": d.isoformat(),
                "start_ts": start,
                "end_ts": now_ms if back == 0 else end,
                "today": back == 0,
            })
        return out

    def daily_visit_counts(
        self,
        *,
        days: int = 90,
        is_night: "Callable[[int], bool] | None" = None,
        now_ms: "int | None" = None,
    ) -> dict:
        """The COUNTING half of ``daily_visits``: one walk of the feed, every cat, per day.

        This is the slow half (one keyset walk of ``events`` over the window, an
        estimated ~8 s for 90 days on the real store) and the half the API caches; the
        recording half (``daily_recording``) is cheap and recomputed per request. The
        two are joined by ``merge_daily``. Returns::

            {generated_ts, window_days, threshold,
             model: {id, calibrated, enrolled_cat_ids} | None,
             truncated, stopped_date: "YYYY-MM-DD" | None,
             days: {"YYYY-MM-DD": {cats: {"<cat_id>": {visits, day, night}},
                                   totals: {resident, neighbour, unknown_cat},
                                   events: int, identified: bool}}}

        ``days`` holds only days with at least one event. ``threshold`` is the active
        model's — part of what the API cache is keyed on, never sent to the client.

        **The household lines** (the Visits card's per-line charts; see the
        user-door-totals-daily-chart spec) come out of the SAME walk: ``totals`` folds the
        identity half of ``_classify_stats_event`` per day, so Our cats / Neighbours /
        Unknown cats are counted by the card's own definitions, and ``events`` — every
        event the feed produces that day, named or not — is All movement. Cat visits is
        deliberately NOT a field here: the card's ``cat_visits`` also counts
        unidentified visits, which needs the subject (roughly doubling the walk), so the
        client draws resident + neighbour + unknown_cat and no field of the card's name
        is sent meaning something else (CHANGELOG 348's rule).

        **Naming** is ``door_stats``'s: a visit counts for a cat when its aggregated
        ``identity`` names that cat, read off the same ``events`` feed, so the chart,
        Visits, Cats and Activity can never name a visit differently (CHANGELOG 341).
        Retired cats are included — the active gallery can still name one.

        **Which day.** A visit belongs to the local day of its ``start_ts`` (the
        ``door_stats`` rule), so one straddling midnight counts once. The walk's floor is
        resolved from the window's start minus one hour and visits starting before the
        window are discarded: a visit already under way at the floor would otherwise be
        clipped by ``since_id`` and land, wrongly, on the window's first day.

        ``identified`` records whether ANY of the day's events carried an ``identity``
        (named or unknown). It costs nothing, and it is what ``unnamed`` reads: names are
        per model and the live worker never names past visits, so after a promotion every
        day not yet reached by an Identify all pass would otherwise read as zero.

        **Truncation.** When the ``_MAX_DAILY_PAGES`` budget runs out, ``stopped_date``
        is the day of the oldest visit counted — partly counted, so it and every older
        day become ``uncounted`` rather than drawn as recorded.

        **No usable gallery** (none active, or uncalibrated): the walk STILL runs, so All
        movement never waits on a model — ``events`` is counted regardless, while
        ``merge_daily`` keeps ``cats`` and ``totals`` off every such day (an uncalibrated
        gallery names nobody, so they would only assert zeros nobody measured).
        """
        now = int(now_ms) if now_ms is not None else int(time.time() * 1000)
        days = max(1, int(days))
        model = self.active_model()
        threshold = model["threshold"] if model is not None else None
        model_out = None
        if model is not None:
            per_cat = (model.get("metrics") or {}).get("per_cat")
            enrolled = (
                sorted({int(r["cat_id"]) for r in per_cat if r.get("cat_id") is not None})
                if isinstance(per_cat, list) else None
            )
            model_out = {
                "id": model["id"],
                "calibrated": threshold is not None,
                "enrolled_cat_ids": enrolled,
            }
        result: dict = {
            "generated_ts": now,
            "window_days": days,
            "threshold": threshold,
            "model": model_out,
            "truncated": False,
            "stopped_date": None,
            "days": {},
        }

        local_days = self._local_days(now, days)
        window_start = local_days[0]["start_ts"]
        since_id, _ = self.resolve_ts_range(window_start - 3_600_000, None)
        if since_id is None:
            # Nothing stored at or after the floor: nothing to count. NOT an unbounded
            # events() read, which would count the newest visits in the whole store.
            return result

        events, truncated = self._walk_events(
            since_id, max_pages=_MAX_DAILY_PAGES, with_subject=False
        )
        starts = [d["start_ts"] for d in local_days]
        per_day: "dict[str, dict]" = {}
        oldest_ts: "int | None" = None
        for event in events:
            start_ts = event["start_ts"]
            if oldest_ts is None or start_ts < oldest_ts:
                oldest_ts = start_ts
            if start_ts < window_start or start_ts > now:
                continue
            day = local_days[bisect.bisect_right(starts, start_ts) - 1]["date"]
            rec = per_day.setdefault(day, {
                "cats": {},
                "totals": {b: 0 for b in _DAILY_TOTALS},
                "events": 0,
                "identified": False,
            })
            rec["events"] += 1
            identity = event.get("identity")
            if identity is None:
                continue
            rec["identified"] = True
            # The card's own ladder, so a line's day can never be counted by a different
            # rule from the card's 6 h / 24 h figure. With an identity present it can only
            # land on one of the three named-total buckets.
            bucket, cat_id = self._classify_stats_event(event)
            if bucket in rec["totals"]:
                rec["totals"][bucket] += 1
            if cat_id is None:
                continue
            counters = rec["cats"].setdefault(
                str(int(cat_id)),
                {
                    "visits": 0,
                    "day": 0 if is_night is not None else None,
                    "night": 0 if is_night is not None else None,
                },
            )
            counters["visits"] += 1
            if is_night is not None:
                counters["night" if is_night(start_ts) else "day"] += 1

        result["days"] = per_day
        if truncated:
            result["truncated"] = True
            if oldest_ts is None:
                # Nothing read at all (a first page that claimed truncation with no
                # rows): every day is uncounted, which "stopped at today" says.
                result["stopped_date"] = local_days[-1]["date"]
            elif oldest_ts >= window_start:
                # Where counting stopped: the day of the oldest visit read. It was only
                # partly counted, so it and everything older read `uncounted`.
                result["stopped_date"] = local_days[
                    bisect.bisect_right(starts, min(oldest_ts, now)) - 1
                ]["date"]
            # else: the walk got below the window's start (into the floor's spare hour)
            # before the budget ran out, so every visit IN the window was read: the walk
            # was cut short, but no day is uncounted (and the page banners only on those).
        return result

    def daily_recording(self, *, days: int = 90, now_ms: "int | None" = None) -> dict:
        """The RECORDING half of ``daily_visits``: which days the store actually holds.

        Cheap and never cached, so a Clear or an eviction shows at once. Hour-granular —
        one indexed existence probe per hour off ``idx_frames_recv_ts``, never a walk of
        every frame, since a Tuning day can hold 750k of them. The probes cover the window
        plus the ``_DAILY_GAP_HOURS`` before it, so a gap that began before the window is
        measured whole. Runs on its OWN short-lived WAL read connection, off the shared
        write lock (the ``lighting_histogram`` move), since ~2,200 probes are a lot of
        lock round-trips against the collector.

        Returns ``{generated_ts, store_oldest_ts, days: [{date, start_ts, end_ts, today,
        expired, none, partial}]}``, oldest first:

        - ``expired`` — the whole day is older than the oldest retained frame;
        - ``none`` — no stored frame in the day;
        - ``partial`` — a run of ``_DAILY_GAP_HOURS`` or more consecutive empty hours
          touches the day. Runs are measured continuously, NOT cut at midnight (cutting
          missed two real overnight outages), and a run still open at now counts, so an
          outage happening right now marks today.

        A heuristic biased toward claiming less: an outage under the threshold still
        reads complete, and a very quiet night that reaches it reads ``partial``.
        """
        now = int(now_ms) if now_ms is not None else int(time.time() * 1000)
        days = max(1, int(days))
        local_days = self._local_days(now, days)
        hour = 3_600_000
        first = local_days[0]["start_ts"] - _DAILY_GAP_HOURS * hour
        bounds: "list[tuple[int, int]]" = []
        h = first
        while h < now:
            bounds.append((h, min(h + hour, now)))
            h += hour

        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.execute("PRAGMA busy_timeout = 5000")
        try:
            oldest_ts = conn.execute("SELECT MIN(recv_ts) FROM frames").fetchone()[0]
            empty = [
                conn.execute(_HOUR_PROBE_SQL, (lo, hi)).fetchone() is None
                for lo, hi in bounds
            ]
        finally:
            conn.close()

        # Hours inside any run of >= _DAILY_GAP_HOURS consecutive empty hours.
        in_gap = [False] * len(bounds)
        i = 0
        while i < len(bounds):
            if not empty[i]:
                i += 1
                continue
            j = i
            while j < len(bounds) and empty[j]:
                j += 1
            if j - i >= _DAILY_GAP_HOURS:
                for k in range(i, j):
                    in_gap[k] = True
            i = j

        out: "list[dict]" = []
        for d in local_days:
            lo, hi = d["start_ts"], d["end_ts"]
            # The probe hours overlapping [lo, hi). Day bounds are local midnights, so in a
            # half-hour-offset zone they need not sit on a probe boundary — hence floor /
            # ceil rather than assuming each day is exactly 24 (or 23/25) whole probes.
            k0 = (lo - first) // hour
            k1 = min(len(bounds), -(-(hi - first) // hour))
            hours = range(max(0, k0), k1)
            out.append({
                **d,
                "expired": oldest_ts is not None and hi <= int(oldest_ts),
                "none": all(empty[k] for k in hours),
                "partial": any(in_gap[k] for k in hours),
            })
        return {
            "generated_ts": now,
            "store_oldest_ts": int(oldest_ts) if oldest_ts is not None else None,
            "days": out,
        }

    @staticmethod
    def merge_daily(counts: dict, recording: dict) -> dict:
        """Join a (possibly cached) ``daily_visit_counts`` with a fresh ``daily_recording``.

        The day list and ``store_oldest_ts`` come from the recording half (always
        current); the counts are looked up by date, so a count from earlier the same day
        lines up exactly. Each day gets ONE state, first matching rule wins::

            expired > none > uncounted > unnamed > partial > full

        A missing cat in ``cats`` reads as zero ONLY when the state is ``full`` or
        ``partial``; every other state is drawn as "no figure", never as a quiet day.
        With no usable gallery every recorded day is ``unnamed``: nothing names it, and
        ``full`` with empty ``cats`` would assert a zero nobody measured.

        Each day also carries ``movement_state`` — the same ladder WITHOUT ``unnamed``
        (``expired > none > uncounted > partial > full``) — because All movement counts
        every event, named or not, so a day the model hasn't named still has a movement
        figure. ``totals`` (``{resident, neighbour, unknown_cat}``) is null unless
        ``state`` has a figure, ``door_events`` null unless ``movement_state`` does; on a
        counted day each is a number, 0 included, never missing. Only ``cats`` and
        ``totals`` are gated on a usable gallery — gating ``door_events`` too would
        leave no count on any no-gallery day, the exact case All movement is for.
        """
        model = counts.get("model")
        usable = model is not None and model.get("calibrated")
        stopped = counts.get("stopped_date")
        figured = ("full", "partial")
        out_days: "list[dict]" = []
        for d in recording["days"]:
            rec = counts["days"].get(d["date"])
            if d["expired"]:
                movement_state = "expired"
            elif d["none"]:
                movement_state = "none"
            elif stopped is not None and d["date"] <= stopped:
                movement_state = "uncounted"
            elif d["partial"]:
                movement_state = "partial"
            else:
                movement_state = "full"
            if movement_state in ("expired", "none", "uncounted"):
                state = movement_state
            elif not usable:
                state = "unnamed"
            elif rec is not None and rec["events"] > 0 and not rec["identified"]:
                state = "unnamed"
            else:
                state = movement_state
            named = usable and state in figured
            out_days.append({
                "date": d["date"],
                "start_ts": d["start_ts"],
                "end_ts": d["end_ts"],
                "today": d["today"],
                "state": state,
                "movement_state": movement_state,
                "cats": dict(rec["cats"]) if rec is not None and named else {},
                "totals": (
                    {b: (rec["totals"][b] if rec is not None else 0) for b in _DAILY_TOTALS}
                    if named else None
                ),
                "door_events": (
                    (rec["events"] if rec is not None else 0)
                    if movement_state in figured else None
                ),
            })
        return {
            "generated_ts": counts["generated_ts"],
            "window_days": len(out_days),
            "store_oldest_ts": recording["store_oldest_ts"],
            "model": model,
            "truncated": bool(counts.get("truncated")),
            "days": out_days,
        }

    def daily_visits(
        self,
        *,
        days: int = 90,
        is_night: "Callable[[int], bool] | None" = None,
        now_ms: "int | None" = None,
    ) -> dict:
        """Per-cat visits per local day over the last ``days`` days — the per-cat chart.

        Backs the user dashboard's per-cat daily chart (``#visits/<cat_id>``; see the
        user-cat-daily-visits-chart spec). The counting half is ``daily_visit_counts``,
        the recording half ``daily_recording``, joined by ``merge_daily`` — split so the
        API can cache the slow count while recomputing recording on every request.
        Returns::

            {generated_ts, window_days, store_oldest_ts,
             model: {id, calibrated, enrolled_cat_ids: [..] | None} | None,
             truncated,
             days: [{date, start_ts, end_ts, today,
                     state: full|partial|none|expired|unnamed|uncounted,
                     movement_state: full|partial|none|expired|uncounted,
                     cats: {"<cat_id>": {visits, day, night}},
                     totals: {resident, neighbour, unknown_cat} | None,
                     door_events: int | None}]}

        ``days`` holds exactly ``days`` entries, oldest first, today last. ``cats`` is
        sparse — a cat with no visit that day is absent, which reads as 0 only on a
        ``full`` or ``partial`` day. ``totals`` / ``door_events`` back the Visits card's
        per-line charts (see ``merge_daily``). ``day``/``night`` come from the injected
        ``is_night`` exactly as in ``door_stats``, ``None`` without one. The route adds
        ``split``.
        """
        now = int(now_ms) if now_ms is not None else int(time.time() * 1000)
        return self.merge_daily(
            self.daily_visit_counts(days=days, is_night=is_night, now_ms=now),
            self.daily_recording(days=days, now_ms=now),
        )

    @staticmethod
    def _classify_stats_event(event: dict) -> "tuple[str, int | None]":
        """One event → ``(totals bucket, cat_id | None)`` for ``door_stats``.

        The ladder is exclusive and ordered: a named gallery match wins over any subject
        reading (identity is the stronger signal, and ``events`` already promotes a
        confident match's subject to ``cat``), then "identified but too far", then the
        subject rungs. ``cat_id`` is set only for a named match, so it is the only
        outcome that credits a cat's own count.
        """
        identity = event.get("identity")
        if identity is not None:
            cat_id = identity.get("cat_id")
            if cat_id is not None:
                return ("resident" if identity.get("is_resident") else "neighbour", int(cat_id))
            # Identified, nothing near enough → an unknown cat was at the door.
            return ("unknown_cat", None)
        kind = (event.get("subject") or {}).get("kind")
        if kind == "unanalyzed":
            return ("unanalyzed", None)
        if kind == "cat":
            return ("unidentified", None)
        if kind in ("person", "corrupted"):
            return ("other", None)
        # unrecognized / motion_only, and the with_subject=False case (no subject at all).
        return ("noise", None)

    @staticmethod
    def _stats_cat_records(
        roster: "list[dict]",
        per_cat: "dict[int, dict]",
        keys: "list[str]",
        totals: dict,
        is_night: "Callable[[int], bool] | None",
    ) -> "list[dict]":
        """Project ``door_stats``'s per-cat counters into the response records.

        ``share`` divides by the window's NAMED visits (resident + neighbour) — the
        traffic that could be attributed to a cat at all — not by ``door_events``, which
        is mostly wind. ``None`` when that denominator is 0, never 0.0: no named traffic
        means the share is unmeasured, not zero. ``day``/``night`` stay ``None`` when no
        classifier was injected, so an absent split never reads as "all day".
        """
        records: "list[dict]" = []
        named = {k: totals[k]["resident"] + totals[k]["neighbour"] for k in keys}
        for cat in roster:
            counters = per_cat[cat["id"]]
            record = {
                "cat_id": cat["id"],
                "name": cat["name"],
                "is_resident": cat["is_resident"],
            }
            for k in keys:
                visits = counters[k]["visits"]
                record[k] = {
                    "visits": visits,
                    "day": counters[k]["day"] if is_night is not None else None,
                    "night": counters[k]["night"] if is_night is not None else None,
                    "share": (visits / named[k]) if named[k] else None,
                }
            records.append(record)
        return records

    def cat_avatar_crop_path(self, cat_id: int) -> "str | None":
        """Absolute path of the representative durable labelled crop for ``cat_id``, or ``None``.

        The auto-avatar fallback when the household hasn't uploaded a photo (see the
        user-activity-cats spec). Among the cat's ``identified`` crops with a
        materialised file, prefers ``quality='gallery'`` → ``'ok'`` → any other
        grade, and within a grade the most recent by (``labeled_ts`` DESC, ``id``
        DESC) — one indexed pick, no row materialised for the losers. The
        ``crop_path`` is joined to ``dataset_root`` (absolute) exactly like
        ``labeled_crops`` so the API opens it without knowing the store layout.
        Returns ``None`` when the cat has no durable labelled crop.

        Returns only the single top-ranked crop — no secondary-crop scan. If that
        one row's file is gone the avatar route's ``isfile`` guard falls through to
        404 (never a 500); it does NOT try the cat's next crop. That row-kept /
        file-gone state is rare because relabel/undo deletes a crop's row and file
        together (see the annotation-tool undo path), so a single pick is enough.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT crop_path FROM dataset_items"
                " WHERE cat_id = ? AND label_kind = 'identified' AND crop_path IS NOT NULL"
                " ORDER BY CASE quality WHEN 'gallery' THEN 0 WHEN 'ok' THEN 1 ELSE 2 END,"
                " labeled_ts DESC, id DESC"
                " LIMIT 1",
                (int(cat_id),),
            ).fetchone()
        if row is None:
            return None
        return os.path.join(self._dataset_root, native_relpath(row[0]))

    def avatar_path(self, cat_id: int) -> str:
        """The convention path for a cat's UPLOADED avatar: ``<dataset_root>/avatars/cat_<id>.jpg``.

        One place owns the avatar file layout; the file's PRESENCE is the "manual
        avatar set" flag (no ``cats``-table column). Existence is NOT guaranteed —
        the caller checks ``os.path.isfile``. Under ``dataset_root`` it survives
        eviction and ``clear()`` like the other durable labelled output.
        """
        return os.path.join(self._dataset_root, "avatars", f"cat_{int(cat_id)}.jpg")

    # --- Actions: the actuator log (foreign-cat alarm spec) ---------------------------
    #
    # One row per alarm episode or test play. Written when an episode starts, its counters
    # updated as clips land, completed when it stops. Survives clear() and eviction; the
    # deciding frame is resolved on the (frame_id, frame_recv_ts) PAIR at read time.

    # Columns a caller may set on insert / update. `id` is assigned; the rest is policy-free
    # storage — what each means is the alarm step's (compute/learning/deterrent.py) to decide.
    _ACTION_COLUMNS = (
        "kind", "mode", "start_ts", "end_ts", "verdict", "cat_id", "n_counted", "n_votes",
        "distance", "model_version_id", "threshold", "frame_id", "frame_recv_ts",
        "visit_start_ts", "sound", "clips_played", "clips_failed", "ended", "pi_disabled",
        "last_error", "trigger",
    )
    _ACTION_LOG_MAX = 100

    def add_action(self, fields: dict) -> int:
        """Insert one ``actions`` row from ``fields`` (known columns only) and return its id."""
        cols = [c for c in self._ACTION_COLUMNS if c in fields]
        unknown = set(fields) - set(self._ACTION_COLUMNS)
        if unknown:
            raise ValueError(f"unknown action column(s): {sorted(unknown)}")
        with self._lock:
            cur = self._conn.execute(
                f"INSERT INTO actions ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
                [fields[c] for c in cols],
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def update_action(self, action_id: int, fields: dict) -> bool:
        """Set ``fields`` (known columns only) on one ``actions`` row; False if it is gone."""
        unknown = set(fields) - set(self._ACTION_COLUMNS)
        if unknown:
            raise ValueError(f"unknown action column(s): {sorted(unknown)}")
        if not fields:
            return True
        cols = list(fields)
        with self._lock:
            cur = self._conn.execute(
                f"UPDATE actions SET {', '.join(c + ' = ?' for c in cols)} WHERE id = ?",
                [fields[c] for c in cols] + [int(action_id)],
            )
            self._conn.commit()
            return cur.rowcount > 0

    def close_open_actions(self, ended: str, end_ts: int) -> int:
        """Complete every row still open (``end_ts`` NULL) as ``ended`` at ``end_ts``.

        The launch-time sweep: an episode's state lives in the worker's memory, so a row
        left open by a restart can never be completed by the run that opened it. Returns
        how many rows it closed. Called only by a LIVE app — the CLI tools open the same
        store, and one of them must never close an episode the running server still owns.
        """
        with self._lock:
            cur = self._conn.execute(
                "UPDATE actions SET end_ts = ?, ended = ? WHERE end_ts IS NULL",
                (int(end_ts), ended),
            )
            self._conn.commit()
            return cur.rowcount

    def last_alarm_end(self) -> "tuple[int, str | None] | None":
        """``(end_ts, ended)`` of the newest alarm episode (``mode='on'``), or ``None``.

        Seeds the alarm's previous-episode floor at start-up. ``None`` too while that row
        is still open — on a live app the launch sweep (``close_open_actions``) runs first.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT end_ts, ended FROM actions WHERE mode = 'on' ORDER BY id DESC LIMIT 1"
            ).fetchone()
        return None if row is None or row[0] is None else (int(row[0]), row[1])

    def alarm_actions_between(self, since_ts: int, until_ts: int) -> "list[dict]":
        """Every alarm episode (``mode='on'``) that STARTED in ``[since_ts, until_ts]``, oldest first.

        The replay tool's read (``compute.tools.alarm_replay``): the real alarms it lays
        beside the replayed ones. Raw rows — none of ``list_actions``' display resolution,
        and no 100-row cap, since a replay range can hold more than the log shows.
        """
        cols = ("id",) + self._ACTION_COLUMNS
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {', '.join(cols)} FROM actions"
                " WHERE mode = 'on' AND start_ts >= ? AND start_ts <= ? ORDER BY start_ts, id",
                (int(since_ts), int(until_ts)),
            ).fetchall()
        return [dict(zip(cols, row)) for row in rows]

    def list_actions(self, limit: int = 20) -> "list[dict]":
        """The newest ``limit`` rows (capped), newest first, each resolved for display.

        Adds ``cat_name`` (NULL when the row names no cat, or the cat is gone) and
        ``frame_live``: whether the deciding frame still exists AS THAT FRAME — both
        halves of the (``frame_id``, ``frame_recv_ts``) pair must match a ``frames`` row.
        On the id alone a reused rowid would show someone else's frame in the very log
        meant to answer whether a resident was ever hit.
        """
        limit = max(1, min(int(limit), self._ACTION_LOG_MAX))
        cols = ", ".join("a." + c for c in ("id",) + self._ACTION_COLUMNS)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {cols}, c.name,"
                " EXISTS (SELECT 1 FROM frames f WHERE f.id = a.frame_id AND f.recv_ts = a.frame_recv_ts)"
                " FROM actions a LEFT JOIN cats c ON c.id = a.cat_id"
                " ORDER BY a.id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        names = ("id",) + self._ACTION_COLUMNS + ("cat_name", "frame_live")
        out: "list[dict]" = []
        for row in rows:
            d = dict(zip(names, row))
            d["pi_disabled"] = bool(d["pi_disabled"])
            d["frame_live"] = bool(d["frame_live"])
            out.append(d)
        return out
