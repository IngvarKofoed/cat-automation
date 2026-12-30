"""FastAPI app for the compute tier: browse collected frames, serve media, clear.

The integration hub for the frame-collection browser (the compute analogue of
the edge's Flask app + background grabber). It wires three things together behind
one HTTP server: the bounded ``Store``, the background collector that fills it off
the edge stream, and a small JSON+media API a vanilla-JS page browses with. See
``docs/specs/2026-07-09-frame-collection-browser.md``.

Two runtime controls sit on top of that base (the motion-gate-oracles spec):

- **Collector start/stop.** The collector is owned by a ``CollectorManager`` (not
  a bare thread), so the browse UI can *freeze* the store — stop ingest — for a
  clean offline pass, then resume it. ``app.state.collector_manager`` is that
  handle; ``/api/collector/{start,stop}`` toggle it and ``/api/stats`` reports it.
  Collection is OFF at launch by default — the operator clicks Start in the UI;
  ``CAT_COLLECT_AUTOSTART=1`` opts into begin-immediately for an unattended run.
- **Offline analysis.** A stronger, slower oracle (YOLO / BSUV) is swept over the
  *stored* frames on demand to validate the edge's cheap MOG2 gate, its verdicts
  landing in the store's ``analysis`` table. ``AnalysisManager`` drains an in-memory
  FIFO of such jobs one at a time — a second request *enqueues* rather than being
  refused, so several buckets × oracles can be queued and left to run unattended
  (``/api/analysis/{run,cancel,queue/clear,queue/stop-all,status}``) — and
  ``/api/frames`` grows a disagreement view (``analyzer`` + ``disagree=missed|false``)
  that surfaces the frames where MOG2 and a chosen oracle disagree. On top of that,
  ``/api/timeline`` and ``/api/visits`` summarize a bucket's disagreements as a density
  strip and a worst-first visit inbox for review at 24-hour scale.

``create_app`` is the injection seam, mirroring the edge's
``create_app(source_factory, start_grabber)``: tests pass an explicit ``store``
and ``start_collector=False`` to exercise the routes with no edge and no thread,
and can inject an ``analysis_manager`` whose resolver returns a fake analyzer so
the analysis routes run with no real model (and none of its heavy deps). There is
deliberately NO module-level app instance that would start a collector thread on
import — ``compute.sh`` launches ``uvicorn --factory ...:create_app``.
"""
from __future__ import annotations

import asyncio
import datetime
import glob
import logging
import math
import os
import threading
import time
from pathlib import Path

import anyio
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from compute.analysis import ANALYZER_NAMES, get_analyzer
from compute.analysis.corruption import CorruptionAnalyzer
from compute.analysis.lighting import LIGHTING_ANALYZER, LightingAnalyzer
from compute.analysis.mog2 import MogAnalyzer
from compute.analysis.runner import AnalysisManager
from compute.analysis.suntimes import astral_available, night_classifier
from compute.api import clip
from compute.collection import audio_files
from compute.collection.cleanup import CleanupManager
from compute.collection.collector import CollectorManager
from compute.collection.store import (
    _ANNOTATE_PAGE_DEFAULT,
    _QUALITIES,
    STAGES,
    Store,
    native_relpath,
    stage_keeps_all_frames,
)
from compute.dataset import crops
from compute.learning import deterrent
from compute.learning.runner import TrainingManager
from shared.motion import MotionParams, lighting_version

logger = logging.getLogger(__name__)

_WEB_DIR = Path(__file__).resolve().parent / "web"
# Independently-styled front doors sharing only the /api + /media backend: the
# user dashboard at `/`, the admin console at `/admin`. Separate files (each its
# own inline <style>) are what keep their CSS isolated — see
# docs/specs/2026-07-22-admin-user-area-split.md.
_USER_HTML = _WEB_DIR / "user" / "index.html"
# The admin-next rebuild is THE admin (NEW_ADMIN_PLAN.md P8 — the flip), and the
# workbench it replaced is now DELETED: no `/admin-old`, no `web/admin/`. The
# directory keeps its build-time name — renaming it would churn the dev proxy and
# every spec reference for no gain.
_ADMIN_HTML = _WEB_DIR / "admin-next" / "index.html"
# Home-screen icon for the pinned user app (served at the root paths iOS probes).
_APPLE_TOUCH_ICON = _WEB_DIR / "user" / "apple-touch-icon.png"

# /api/events/stream (SSE) cadence: how often the server samples the feed's change
# signal, and how many quiet ticks between keepalive comments (~21 s at 3 s/tick).
_SSE_POLL_SECONDS = 3.0
_SSE_HEARTBEAT_TICKS = 7

# One page of the activity feed. Deliberately far below the store's `_MAX_EVENTS`
# (500) hard cap: cost scales with the page, so a page of 100 measured ~18 ms vs
# ~49 ms for 500 at 1.5M frames, and both dashboards page older on demand rather
# than paying for visits nobody scrolled to. Below ~50 the gain flattens against
# the feed's fixed floor (the motion-frame scan + clustering), so 100 is the knee.
# NOT used by `Store.events`'s own default, which `cats_overview` relies on staying
# wide — it walks the feed for the newest event naming each cat, so a 100-event
# window would shorten every "last seen" it can report.
_EVENTS_PAGE = 100

# The trailing windows the Visits page reports, in hours. Server-side rather than a query
# param: the page is a fixed household glance, and a caller-chosen window would let the
# widest one grow without bound (the store reads the widest once — see Store.door_stats).
_DOOR_STATS_HOURS = (6, 24)

# The per-cat daily chart (user-cat-daily-visits-chart spec): how many local days the
# server counts, and how long one count is served before it is redone. Always the widest
# window the page offers (90) — 30/60/90 is a client-side slice, so switching window is a
# re-render that never waits and a day reads the same in every window. Ten minutes is the
# chosen trade between a cold count (~8 s on the real store, a walk on the shared write
# connection) and how stale "today so far" may get.
_DAILY_VISITS_DAYS = 90
_DAILY_CACHE_TTL_S = 600

# Config via environment variables (the edge's style; the compute tier has no
# config store yet). CAT_PI_URL is read by EdgeClient itself, not here.
_ENV_DIR = "CAT_COLLECT_DIR"
_ENV_MAX_BYTES = "CAT_COLLECT_MAX_BYTES"
_ENV_AUTOSTART = "CAT_COLLECT_AUTOSTART"
_DEFAULT_DIR = "./data/collection"
_DEFAULT_MAX_BYTES = 5368709120  # 5 GiB — ~2 h at 10 fps, a testing window

# Browse-page limit: default 200 rows, hard-capped so one request can't ask the
# server to marshal an unbounded page. The cap is generous because the browse
# grid lazy-loads images off-screen — the per-row JSON is tiny and only visible
# thumbnails actually fetch, so a big page is cheap to serve.
_DEFAULT_LIMIT = 200
_MAX_LIMIT = 1000

# Density-timeline binning: the default bin count when the caller omits ``bins``, and a
# hard cap so a direct API caller can't ask ``/api/timeline`` to shard an 864k-frame
# window into a bin-per-frame result. ``timeline_bins`` returns only NON-empty bins, so
# the real result is bounded by the window's frame count regardless; the cap bounds the
# JSON size and keeps the strip's cell count in the "few hundred" the spec intends.
_DEFAULT_TIMELINE_BINS = 200
_MAX_TIMELINE_BINS = 2000

class AnalysisRunRequest(BaseModel):
    """Body of ``POST /api/analysis/run``: which oracle to sweep, and whether to redo.

    ``reanalyze`` clears the analyzer's prior verdicts first, so the next sweep
    re-verdicts the whole store (e.g. after swapping the model or its threshold)
    rather than the stateless default of skipping already-analyzed frames.

    ``since_id`` / ``until_id`` optionally scope the sweep to a group's inclusive id
    window (``None`` on either side = unbounded, so an absent scope sweeps the whole
    store exactly as before — see the frame-range-groups spec).

    ``motion_only`` (opt-in, default off) restricts the sweep to ``frames.motion = 1``
    — the tight/fast path the Activity "Analyze" button uses to re-detect just a visit
    window's motion frames without paying for the non-motion majority. Off, every frame
    in scope is a candidate exactly as before.
    """

    analyzer: str
    reanalyze: bool = False
    since_id: "int | None" = None
    until_id: "int | None" = None
    motion_only: bool = False


# The six motion-gate params, in the edge's own vocabulary — the exact keys the Pi
# persists and that ``EdgeClient.get_config`` returns (``max_area_fraction`` /
# ``motion_downscale``, not the ``MotionParams`` field names). Every /api/edge/config
# and /api/tuning/* body speaks THIS vocabulary so the UI round-trips a config
# straight from the Pi into a re-run without renaming; only ``_motion_params_from``
# translates ``motion_downscale`` -> ``MotionParams.downscale`` at the boundary.
_MOTION_PARAM_KEYS = (
    "var_threshold",
    "learning_rate",
    "min_area",
    "max_area_fraction",
    "persistence",
    "motion_downscale",
)

# Fallback params when the edge is unreachable (or the collector holds no client).
# Mirrors edge/config/settings.py's motion-gate DEFAULTS BY HAND — the compute tier
# must NOT import from edge/ (that would invert the thin-edge/smart-core layering),
# so these are copied and kept in sync manually. Tagged source="defaults" so the UI
# shows the user they are not the Pi's live settings.
_EDGE_MOTION_DEFAULTS = {
    "var_threshold": 16.0,
    "learning_rate": 0.001,
    "min_area": 0.01,
    "max_area_fraction": 0.6,
    "persistence": 2,
    "motion_downscale": 320,
}

# The two re-run slots a tuning compare diffs; also the valid ``slot`` values a
# rerun request may name. ``MogAnalyzer`` re-validates on construction (its
# ValueError -> 400), so this is only the analysis-table analyzer names.
_BASELINE_SLOT = "mog2:baseline"
_CANDIDATE_SLOT = "mog2:candidate"
_MOG2_SLOTS = (_BASELINE_SLOT, _CANDIDATE_SLOT)

# The analyzers the Motion-tuning calendar reports sweep-coverage for, per day:
# the YOLO oracle, the two MOG2 re-run slots, and the lighting statistic — the four
# the cell shows as YOLO / BASE / CAND / LIGHT.
_CALENDAR_ANALYZERS = ("yolo-serial", _BASELINE_SLOT, _CANDIDATE_SLOT, LIGHTING_ANALYZER)
# Guardrails on the calendar request: a client can't ask for an unbounded span, the tz
# offset must be a real one (±14 h covers every real zone incl. DST), and the absolute
# instants must be sane epoch-ms (else an out-of-int64 value binds to a 500, not a 422).
_CALENDAR_MAX_SPAN_MS = 60 * 86_400_000
_MAX_TZ_OFFSET_MS = 14 * 60 * 60 * 1000
_MAX_EPOCH_MS = 4_102_444_800_000  # 2100-01-01; comfortably past any real recv_ts

# The oracles whose sweep is WINDOWED/stateful — BSUV replays temporally-contiguous
# frames to build its background — so a motion-only span's multi-minute gaps make their
# verdicts (and any scorecard built from them) unreliable across it. A run over a bucket
# overlapping such a span therefore returns a ``motion_only_overlap`` warning at enqueue
# so the UI can flag "verdicts unreliable across the motion-only span" rather than
# presenting a clean scorecard. YOLO is per-frame and unaffected, so it is NOT here; a
# MOG2 re-run is windowed too and ``/api/tuning/rerun`` flags it directly.
_WINDOWED_ORACLES = {"bsuv"}

# The warm-up prefix length the tuning compare drops from a scorecard. Mirrors
# ``MogAnalyzer._WARMUP`` (the number of recent frames a windowed re-run primes its
# background over) BY HAND — same discipline as ``_EDGE_MOTION_DEFAULTS`` mirrors the
# edge defaults — rather than importing a private from mog2. See ``api_tuning_compare``
# for how a scoped compare derives its warmup from this and the pre-window frame count.
_WARMUP_FRAMES = 500


class TuningRerunRequest(BaseModel):
    """Body of ``POST /api/tuning/rerun``: which slot to (re)run and its params.

    ``params`` is a plain dict validated by ``_motion_params_from`` rather than a
    typed model, so a missing/ill-typed field surfaces as a 400 with a clear
    message (not FastAPI's 422 field-error blob) and the param vocabulary lives in
    one place (``_MOTION_PARAM_KEYS``).

    ``since_id`` / ``until_id`` optionally scope the re-run to a group's inclusive id
    window (``None`` = unbounded on that side); absent, the re-run covers the whole
    store as before. The intended workflow scopes baseline/candidate re-runs *and* the
    compare to the same window so the scorecards score exactly it.
    """

    slot: str
    params: dict
    since_id: "int | None" = None
    until_id: "int | None" = None


class CorruptionRunRequest(BaseModel):
    """Body of ``POST /api/corruption/run``: enqueue a corruption sweep over a range.

    Mirrors ``AnalysisRunRequest`` minus ``analyzer`` — corruption is a single
    NON-registered analyzer built directly (never named through ``ANALYZER_NAMES``),
    so the route hands ``CorruptionAnalyzer()`` to ``enqueue_analyzer`` exactly as
    the Activity backfill / MOG2 tuning paths hand over their instances.

    ``reanalyze`` clears the window's ``corruption`` verdicts first (the re-sweep
    after a ``_CORRUPT_*`` constant change). ``since_id`` / ``until_id`` scope the
    sweep to a range (``None`` = unbounded on that side). ``motion_only`` (opt-in)
    restricts it to ``frames.motion = 1`` — corruption is stateless, so the flag
    applies exactly as for the YOLO sweep.
    """

    reanalyze: bool = False
    since_id: "int | None" = None
    until_id: "int | None" = None
    motion_only: bool = False


class LightingRunRequest(BaseModel):
    """Body of ``POST /api/lighting/run``: enqueue a lighting sweep over a range.

    Identical in shape to ``CorruptionRunRequest`` and for the same reason: lighting
    is a single NON-registered analyzer built directly, never named through
    ``ANALYZER_NAMES``. ``reanalyze`` clears the window's rows first — the re-sweep
    after a ``lighting_version()`` bump. ``motion_only`` is offered for symmetry but
    is rarely what you want here: calibration needs the whole day's distribution, and
    motion frames are a biased ~5% sample of it.
    """

    reanalyze: bool = False
    since_id: "int | None" = None
    until_id: "int | None" = None
    motion_only: bool = False


class LightingThresholdRequest(BaseModel):
    """Body of ``POST /api/lighting``: set (or clear) the day/night cutoff.

    ``threshold`` is the colourfulness below which a frame reads ``night``.
    Explicitly nullable: ``null`` CLEARS it back to uncalibrated, which is a real
    operation — a cutoff picked from a pre-NoIR distribution is wrong for the new
    sensor, and clearing says "I no longer trust where the line sits" rather than
    leaving a stale label in place.

    The field is REQUIRED (``Field(...)``) even though its value may be ``null``, so
    clearing is always an explicit act. With a ``None`` default an empty body — a
    retried request whose body was stripped, or a caller that meant only to read the
    state back — would wipe a calibrated cutoff with a cheerful 200.

    ``allow_inf_nan=False``, the ``ge`` bound and ``_reject_bool`` mirror
    ``LocationRequest`` (which this docstring previously only claimed to): NaN slips
    past a bare bound because every NaN comparison is False, then crashes the error
    encoder as a 500; and pydantic treats ``bool`` as an int subtype, so without the
    validator ``true`` would coerce to a 1.0 cutoff — above every real colourfulness
    value, i.e. every frame in the store silently reclassified ``night``.
    No upper bound: the statistic is a relative spread with no fixed ceiling, so
    capping it would be a guess.
    """

    model_config = ConfigDict(allow_inf_nan=False)

    threshold: "float | None" = Field(ge=0.0)

    @field_validator("threshold", mode="before")
    @classmethod
    def _reject_bool(cls, v):
        if isinstance(v, bool):
            raise ValueError("must be a number or null, not a boolean")
        return v


class CropGeometryRequest(BaseModel):
    """Body of ``POST /api/crop-geometry``: the crop shape NEW labels are cut at
    (crop-geometry-for-new-labels spec).

    ``geometry`` is REQUIRED-but-nullable, the same shape as
    ``LightingThresholdRequest``/``ModelThresholdRequest``: explicit ``null`` means
    LEGACY (squash resize, no context margin), which is a real choice an operator makes
    — so it must be distinguishable from an empty or stripped body, which should be a
    422 rather than silently returning every future crop to legacy.

    The VALUE is validated in the route by the same ``_resolve_geometry`` a build and a
    validation run use, so a descriptor accepted here is one a build can ask for. A
    non-string is rejected here: pydantic would coerce ``13`` to ``"13"``, which
    ``parse_geometry`` then reads as an unknown token — a 400 that names the wrong
    problem.
    """

    model_config = ConfigDict(allow_inf_nan=False)

    geometry: "str | None" = Field()

    @field_validator("geometry", mode="before")
    @classmethod
    def _reject_non_string(cls, v):
        if v is not None and not isinstance(v, str):
            raise ValueError("must be a geometry string or null")
        return v


class ModelThresholdRequest(BaseModel):
    """Body of ``POST /api/training/models/{id}/threshold``: set (or clear) a
    model version's identification threshold (open-set-scoring-and-calibration spec).

    Mirrors ``LightingThresholdRequest`` deliberately: ``threshold`` is
    REQUIRED-but-nullable (no default on the ``Field``), so an empty/stripped body
    can never silently clear a calibrated value, and explicit ``null`` is the real
    "restore the uncalibrated fail-safe" operation ``Store.set_model_threshold``
    documents — under which identification names nobody — not a no-op default.
    Bounded ``[0, 2]`` (cosine distance's full range): the store re-validates the
    same bound, but rejecting here too means a mistyped ``4.36`` for ``0.436`` never
    reaches the store as valid input — that exact slip would put every cat AND every
    stranger below the cutoff, silently, across all history. The ``bool`` guard
    mirrors ``LocationRequest``/``LightingThresholdRequest``: pydantic treats
    ``bool`` as an int subtype, so without it ``true`` would coerce to a 1.0
    threshold instead of being rejected.

    ``source_run_id`` names the feasibility run the operating point was read off,
    for the ``metrics.threshold_source_run_id`` provenance stamp (see the store
    method) — optional, since a threshold may also be set by hand with no run
    behind it. A boolean here is rejected for the same int-subtype reason.
    """

    model_config = ConfigDict(allow_inf_nan=False)

    threshold: "float | None" = Field(ge=0.0, le=2.0)
    source_run_id: "int | None" = None

    @field_validator("threshold", mode="before")
    @classmethod
    def _reject_bool(cls, v):
        if isinstance(v, bool):
            raise ValueError("must be a number or null, not a boolean")
        return v

    @field_validator("source_run_id", mode="before")
    @classmethod
    def _reject_bool_run_id(cls, v):
        if isinstance(v, bool):
            raise ValueError("must be a run id or null, not a boolean")
        return v


class LocationRequest(BaseModel):
    """Body of ``POST /api/location``: manually set the compute-side lat/lon.

    Gates the P2 day/night split (admin-next). ``Field`` bounds mean an
    out-of-range or non-numeric value is rejected by pydantic BEFORE the route
    body runs, surfacing as FastAPI's standard 422 — the range-validation status
    the location API contract calls for, with no hand-rolled check needed.

    Two corner cases the bare ``Field`` bounds miss: ``allow_inf_nan=False``
    rejects NaN/Infinity (which Python's JSON parser accepts) as a clean 422 —
    otherwise NaN slips past the bounds (every NaN comparison is False) and then
    crashes the error encoder as a 500. The ``bool`` guard mirrors the edge-seed
    path: pydantic treats ``bool`` as an int subtype, so without it ``true``/
    ``false`` would coerce to 1.0/0.0 instead of being rejected.
    """

    model_config = ConfigDict(allow_inf_nan=False)

    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)

    @field_validator("latitude", "longitude", mode="before")
    @classmethod
    def _reject_bool(cls, v):
        if isinstance(v, bool):
            raise ValueError("must be a number, not a boolean")
        return v


class GroupCreateRequest(BaseModel):
    """Body of ``POST /api/groups``: name a contiguous frame window ``[start_id, end_id]``.

    The two endpoint ids may arrive in either click order — ``Store.create_group``
    normalizes them to ``min``/``max`` — and both must be current frame rows, else the
    range can't be anchored (a client-input error the route maps to 400).
    """

    name: str
    start_id: int
    end_id: int


class CleanupRunRequest(BaseModel):
    """Body of ``POST /api/cleanup/run``: which maintenance job to start (admin-next P7).

    ``kind`` is ``"nonmotion"`` (drop motion=0 frames), ``"orphan"`` (sweep JPEGs with no
    frames row), or ``"recut"`` (move labelled crops to one geometry). ``before_ts`` (ms
    epoch, non-motion only) scopes the purge to frames at-or-before that instant — the
    endpoint resolves it to an ``until_id`` and snapshots the store's id bounds so a
    whole-store purge (``before_ts`` omitted) can't chase the live collector. Ignored for
    the other kinds.

    ``geometry`` is recut-only and REQUIRED there, unlike everywhere else it appears:
    Build and Validate read an absent value as legacy, which is right for a READ, but here
    it would turn a body that merely forgot the field into an unrequested move of the whole
    labelled set. Legacy is spelled with the CLI's own word (``"legacy"``) rather than
    ``""``, so it stays reachable without ever being the accidental default.
    """

    kind: str
    before_ts: "int | None" = None
    geometry: "str | None" = None


class CollectorMotionOnlyRequest(BaseModel):
    """Body of ``POST /api/collector/motion-only``: the desired motion-only capture flag.

    ``motion_only`` True switches the collector to persist only frames the edge saw
    motion in — a compact false-triggers-only / cat-crop capture mode; False (the
    default) stores every frame. ``CollectorManager.set_motion_only`` records the
    mode-change boundary (only on a real flip) and persists the setting. The
    load-bearing caveat: a *miss* is a non-motion frame that held a cat, so dropping
    non-motion frames makes recall/misses unmeasurable in that store — which the UI
    labels and which every overlapping window is flagged for (see *Motion-only spans*).
    """

    motion_only: bool


class StageRequest(BaseModel):
    """Body of ``POST /api/stage``: the desired operating stage.

    One of ``tuning`` | ``collecting`` | ``running`` (validated in the route against
    ``STAGES``, so an unknown value is a 400 rather than a silent coercion — the
    stage decides what eviction may delete first). Typed as ``str`` rather than an
    Enum to keep the 422 handler's shape and the error text consistent with every
    other route here.

    Setting the stage is the ONLY control for capture mode and the always-on
    workers; ``POST /api/collector/motion-only`` survives it for debugging but the
    UI no longer offers it (see docs/specs/2026-08-02-operating-stages.md).
    """

    stage: str


class DeterrentModeRequest(BaseModel):
    """Body of ``POST /api/deterrent``: the foreign-cat alarm switch, ``off`` | ``on``.

    Validated in the route (400 on anything else), like ``StageRequest``. The switch is
    the compute's ONLY gate on the alarm, in every stage; it is persisted, Off by default.
    """

    mode: str


class DeterrentTestRequest(BaseModel):
    """Body of ``POST /api/deterrent/test``: the clip to play now (one of ``deterrent.CLIPS``)."""

    sound: str


# The TrainingManager kinds that EMBED labelled crops, and so must not overlap a crop
# re-cut. `identify`/`visit-identify` are deliberately absent: they read frames and write
# identities, never touching `dataset_items` crop files, so a whole-store Identify pass
# has no reason to block a re-cut (nor a re-cut to block it).
_CROP_EMBED_KINDS = ("feasibility", "gallery-build")

# The annotation tool labels the trustworthy serial-YOLO detections (see the memory
# note that the batched ``yolo`` oracle over-detects), so the queue defaults to it.
_LABEL_DEFAULT_ORACLE = "yolo-serial"
# The three label decisions, which are ALSO the ``dataset_items.label_kind`` values —
# the wire and the storage enum are the same set, so a decision maps to a label_kind
# 1:1. Validated in the route (400) before any crop work; the store re-validates the
# resulting ``label_kind`` as its own safety net.
_LABEL_DECISIONS = ("identified", "unknown_cat", "not_cat")

# ``dataset_items.source`` values this API writes — the row's PROVENANCE, which the
# column has carried since day one while nothing ever read it (it defaults to
# 'detector'). The phone's one-tap confirm gets its own value because it is a genuinely
# different act: a desk label is made against the full-size crop-beside-frame stage,
# a confirmation is made against a phone-sized top-down frame with the model's own name
# already on it. Keeping them separable is what allows an audit in admin, an exclusion
# from a gallery build, and an A/B of whether this channel helped or hurt.
_LABEL_SOURCE_DETECTOR = "detector"
_LABEL_SOURCE_USER_CONFIRM = "user-confirm"

_VISIT_LABEL_SPAN_HINT = "a label applies to one visit, not a range this wide"
# Why a one-tap confirmation was refused, in the words the phone puts on screen. Keyed by
# ``Store.visit_label_state``'s own ``reason``, so a rung added there without a sentence
# here fails loudly (KeyError, and a test pins the two sets equal) instead of reaching a
# reader as a bare 409. Sentences rather than codes because the client renders `detail`
# straight onto its failure line, and by then the reader has been advanced past the visit.
_VISIT_LABEL_REFUSALS = {
    "no_crop": "no frame in this visit carries a cat crop to label",
    "all_labelled": "every frame in this visit is already labelled",
    "unnamed": "this visit no longer resolves to a named cat",
    "retired": "that cat has been retired, so a label cannot name it",
}

# Settings key for the crop shape NEW crops are cut at (crop-geometry-for-new-labels
# spec). Absent = legacy, which is byte-for-byte what every label did before this existed,
# so an untouched install changes nothing. Deliberately NOT reset by `clear()`, unlike the
# id-relative `nonmotion_evicted_through` (entry 305): this is a shape preference, not a
# statement about frame ids that restart at 1 — and the labelled crops it governs survive a
# wipe too, so resetting it would silently return new labels to legacy.
_CROP_GEOMETRY_KEY = "crop_geometry"


class CatCreateRequest(BaseModel):
    """Body of ``POST /api/cats``: add a roster cat.

    ``name`` is required and must be non-empty after stripping; a duplicate name is
    a client error (``Store.create_cat`` raises ``ValueError`` → 400).
    ``is_resident`` defaults False (a named neighbour/foreign cat).
    """

    name: str
    is_resident: bool = False


class CatUpdateRequest(BaseModel):
    """Body of ``PATCH /api/cats/{id}``: a partial roster edit.

    All four fields default ``None`` and only the ones the client actually SENT are
    forwarded (via ``model_dump(exclude_unset=True)``), so PATCHing just ``active``
    can't blank the name. An empty body, an empty ``name``, an unknown id, or a
    duplicate ``name`` → ``ValueError`` → 400 (``Store.update_cat``). Retire a cat by
    setting ``active`` False rather than deleting it, so its labels keep resolving.

    ``notes`` is nullable ON PURPOSE, and ``exclude_unset`` is what makes the two
    cases distinguishable: omitting the key leaves the note alone, while sending
    ``null`` (or ``""``) clears it.
    """

    name: "str | None" = None
    is_resident: "bool | None" = None
    notes: "str | None" = None
    active: "bool | None" = None


class HomeRequest(BaseModel):
    """Body of ``POST /api/cats/{id}/home``: ``home`` or ``out``, as of now."""

    state: str


class LabelFrame(BaseModel):
    """One visit frame in a ``POST /api/label`` body: which frame, its box, its quality.

    ``bbox`` is ``[x1,y1,x2,y2]`` in the stored JPEG's pixel space (what the crop is
    cut to; ``None``/absent for a ``not_cat`` frame, which stores no crop).
    ``quality`` is the per-crop signal (``gallery``/``ok``/``poor``, or ``None``);
    the store validates it, so a bad value surfaces as a 400.
    """

    frame_id: int
    bbox: "list[float] | None" = None
    quality: "str | None" = None


class LabelRequest(BaseModel):
    """Body of ``POST /api/label``: assign ONE identity to a whole visit's frames.

    ``decision`` ∈ ``identified`` | ``unknown_cat`` | ``not_cat``. ``cat_id`` is
    required for ``identified`` (and must name a current roster cat) and ignored
    otherwise. Each frame in ``frames`` becomes one durable ``dataset_items`` row;
    for ``identified``/``unknown_cat`` its crop is materialised FIRST, then the row
    written — so a crash orphans a harmless crop file, never a row without its crop.
    """

    decision: str
    cat_id: "int | None" = None
    frames: "list[LabelFrame]" = []


class DeleteRequest(BaseModel):
    """Body of ``POST /api/label/delete``: send labelled frames back to the queue.

    ``frame_ids`` are source frame ids whose ``dataset_items`` rows (and materialised
    crop files) are removed, so the frames re-enter the annotation queue (undecided).
    """

    frame_ids: "list[int]" = []


class IgnoreRequest(BaseModel):
    """Body of ``POST /api/label/ignore``: mark a visit's frames as ``ignored`` (admin-next P4).

    ``frame_ids`` are source frame ids that each get a crop-less ``ignored``
    ``dataset_items`` row — "reviewed, skip" — so the queue's "already decided" test
    drops the event. No crop, cat, quality, or box is stored. Reversible via the
    existing ``POST /api/label/delete`` (requeue) or ``/api/label/relabel`` (relabel),
    like any other label — never a permanent one-keystroke loss.
    """

    frame_ids: "list[int]" = []


class FlagSpanRequest(BaseModel):
    """Body of ``POST /api/label/flags`` and ``/api/label/flags/unmark``: an event span.

    ``start_id``/``end_id`` are the inclusive frame-id bounds of one activity event —
    exactly what ``GET /api/events`` returns for it, which the client round-trips. The
    span, not a flag id, is the unit on BOTH calls: flag identity is span overlap (an
    event's motion cluster grows as later frames arrive), so "unmark this visit" must
    clear every flag overlapping it rather than one id the client happens to hold.

    ``ge=1`` rejects a zero/negative id at the pydantic boundary, and the ``bool`` guard
    mirrors ``LocationRequest``: pydantic treats ``bool`` as an int subtype, so without
    it ``true`` would coerce to frame id 1 and silently flag whatever visit sits at the
    start of the store. The store still range-checks ``start_id <= end_id``.
    """

    start_id: int = Field(ge=1)
    end_id: int = Field(ge=1)

    @field_validator("start_id", "end_id", mode="before")
    @classmethod
    def _reject_bool(cls, v):
        if isinstance(v, bool):
            raise ValueError("must be a frame id, not a boolean")
        return v


class DirectionLabelRequest(BaseModel):
    """Body of ``POST /api/direction/label``: one visit's times and what it did (null = clear)."""

    start_ts: int = Field(ge=1)
    end_ts: int = Field(ge=1)
    label: "str | None"


def _reject_bool_cat_ids(v):
    """Reject a boolean inside an ``exclude_cat_ids`` list at the pydantic boundary.

    Shared by both training request models (mirroring ``LocationRequest``'s guard):
    pydantic treats ``bool`` as an int subtype, so without this ``[true]`` would coerce
    to cat id 1 and silently drop whichever cat happens to be first on the roster from a
    build. ``mode="before"`` so it sees the raw JSON value.
    """
    if isinstance(v, list):
        for item in v:
            if isinstance(item, bool):
                raise ValueError("must be a cat id, not a boolean")
    return v


class FeasibilityRunRequest(BaseModel):
    """Body of ``POST /api/training/feasibility/run``: which crop grades to embed.

    ``qualities`` is ``null`` (or ``[]``) for "all grades", or a subset of
    ``_QUALITIES`` (``gallery``/``ok``/``poor``) to A/B whether crop quality is the
    separability bottleneck. A grade outside ``_QUALITIES`` is a client mistake (400).
    Both ``null`` and ``[]`` collapse to ``None`` (no filter) at the store/manager
    boundary, so the two spell the same "all crops" request.

    ``exclude_cat_ids`` is the cats to leave OUT of the scored set — the same list Build
    takes, because a validation run forecasts the gallery you would build at those
    grades, so an exclusion applied only to the build would be invisible to the number.
    ``null``/``[]`` both mean "exclude nothing"; see ``GalleryBuildRequest``.

    ``geometry`` is the crop convention to score — ``null`` = legacy (squash resize, no
    context margin), which is what every crop labelled before geometry existed is. It is
    what makes an A/B of two crop conventions possible at all: each arm scores only the
    crops cut at its own geometry, so a run can never report a convention it did not
    actually embed.
    """

    qualities: "list[str] | None" = None
    exclude_cat_ids: "list[int] | None" = None
    geometry: "str | None" = None

    @field_validator("exclude_cat_ids", mode="before")
    @classmethod
    def _reject_bool_ids(cls, v):
        return _reject_bool_cat_ids(v)


class GalleryBuildRequest(BaseModel):
    """Body of ``POST /api/training/gallery/build``: which crop grades to enroll.

    ``qualities`` is ``null`` (or ``[]``) for "all grades", or a subset of
    ``_QUALITIES`` (``gallery``/``ok``/``poor``) — the UI defaults the checkboxes to
    ``gallery`` only (protect-the-gallery: enroll clean, representative crops and
    keep hard ones for threshold-tuning; see ``compute/CLAUDE.md``), but a build may
    widen the selection per run. A grade outside ``_QUALITIES`` is a client mistake
    (400). Both ``null`` and ``[]`` collapse to ``None`` (no filter) at the
    store/manager boundary, mirroring ``FeasibilityRunRequest``.

    ``max_per_cat`` (``null`` = uncapped) enrols at most that many crops per cat, best
    grades first and spread over time — see ``cap_per_cat``. It exists because the door
    produces wildly unequal crop counts per cat, which biases a 1-NN gallery toward the
    cats that visit most and calibrates the threshold mostly on their pairs. ``ge=1``, and
    booleans are rejected (pydantic treats ``bool`` as an int subtype, so ``true`` would
    otherwise mean "one crop per cat").

    ``exclude_cat_ids`` names roster cats to leave OUT of this build — a cat that is not
    worth enrolling *yet*, held back without RETIRING it (which would also drop it from
    the annotation picker and so stop the labelling we are waiting for). It is an
    EXCLUDE-list, not an include-list, so ``null``/``[]`` mean "enrol everyone" and a cat
    added to the roster later is enrolled by default; duplicates are harmless. An id
    naming no roster cat at all is a client mistake (400) — a stale UI holding a deleted
    cat's id should be told, not silently ignored — while an id naming a RETIRED cat is
    accepted as a no-op, since ``active_only`` already excludes it. Booleans are rejected
    for the same reason ``max_per_cat`` rejects them.

    ``geometry`` is the crop convention to enrol from — ``null`` = legacy. A gallery is
    built from ONE convention (mixing two blends feature spaces with no symptom to
    notice), so this is a selection, never a filter that can be widened to "any".
    """

    qualities: "list[str] | None" = None
    max_per_cat: "int | None" = Field(default=None, ge=1)
    exclude_cat_ids: "list[int] | None" = None
    geometry: "str | None" = None

    @field_validator("max_per_cat", mode="before")
    @classmethod
    def _reject_bool(cls, v):
        if isinstance(v, bool):
            raise ValueError("must be a crop count, not a boolean")
        return v

    @field_validator("exclude_cat_ids", mode="before")
    @classmethod
    def _reject_bool_ids(cls, v):
        return _reject_bool_cat_ids(v)


class IdentifyRunRequest(BaseModel):
    """Body of ``POST /api/identify/run``: the id-window to identify over.

    ``since_id``/``until_id`` are the same optional inclusive bounds every windowed
    read/run takes (``None`` on a side = unbounded); the pass runs against whatever
    model is currently ``active`` — there is no model selector in the body.
    """

    since_id: "int | None" = None
    until_id: "int | None" = None


# Widest span ``POST /api/identify/visit`` accepts, in frame ids. One visit is seconds
# to minutes; at the ~10 fps this door actually runs (changelog 275) this clears any
# real visit by a wide margin (~16 min of continuous capture) while refusing a
# store-wide span. The cap exists because the endpoint is called by the household's
# phone on a no-auth LAN: a stray or malformed span must not become a full sweep.
_MAX_VISIT_SPAN = 10_000


class VisitIdentifyRequest(BaseModel):
    """Body of ``POST /api/identify/visit``: the ONE visit span to analyse + identify.

    Both bounds are REQUIRED, unlike every other windowed run in this API where a
    ``None`` side means "unbounded" — here an omitted bound would silently widen a
    per-visit action into a whole-store sweep. Pydantic enforces presence; the endpoint
    enforces the ordering and the width cap.

    ``ge=1`` and the ``bool`` guard mirror ``FlagSpanRequest``, the other span-keyed body
    on this API: pydantic treats ``bool`` as an int subtype, so without the guard ``true``
    coerces to frame id 1 and enqueues a job over whatever sits at the start of the store.
    """

    start_id: int = Field(ge=1)
    end_id: int = Field(ge=1)

    @field_validator("start_id", "end_id", mode="before")
    @classmethod
    def _reject_bool(cls, v):
        if isinstance(v, bool):
            raise ValueError("must be a frame id, not a boolean")
        return v


class VisitLabelRequest(BaseModel):
    """Body of ``POST /api/label/visit``: confirm ONE visit span's shown identity.

    ``start_id``/``end_id`` are the event's inclusive frame-id bounds, required and
    width-capped for the same reason ``VisitIdentifyRequest`` requires them.

    ``cat_id`` is the identity the phone was DISPLAYING, not an instruction. The route
    re-resolves the span's identity and refuses if the two disagree, because the active
    model's threshold is applied at READ time and restates all history when changed
    (changelog 425) — so the name on a phone can genuinely differ from the name the server
    would give the same span a moment later, and "yes" has to mean yes to what was on
    screen. Which is also why there is no ``decision`` field: this route only ever writes
    ``identified``, and every case a confirmation cannot express is what the flag is for.

    ``ge=1`` and the ``bool`` guard mirror ``VisitIdentifyRequest`` / ``FlagSpanRequest``:
    pydantic treats ``bool`` as an int subtype, so without the guard ``true`` coerces to 1.
    """

    start_id: int = Field(ge=1)
    end_id: int = Field(ge=1)
    cat_id: int = Field(ge=1)

    @field_validator("start_id", "end_id", "cat_id", mode="before")
    @classmethod
    def _reject_bool(cls, v):
        if isinstance(v, bool):
            raise ValueError("must be an id, not a boolean")
        return v


def _parse_box(box: str) -> "list[float]":
    """Parse a ``"x1,y1,x2,y2"`` query string to four floats; raise on bad input.

    The crop endpoint's box comes from a stored detection the client round-trips, so
    a malformed value is a client mistake — raised as ``ValueError`` for the route to
    map to a 400 rather than a 500.
    """
    parts = str(box).split(",")
    if len(parts) != 4:
        raise ValueError(f"box must be 'x1,y1,x2,y2', got {box!r}")
    try:
        return [float(p) for p in parts]
    except ValueError:
        raise ValueError(f"box coordinates must be numeric, got {box!r}")


def _motion_params_from(params: dict) -> MotionParams:
    """Build a ``MotionParams`` from an edge-vocabulary param dict; raise on bad input.

    Translates the edge key ``motion_downscale`` to ``MotionParams.downscale`` (the
    only name that differs). A missing key or a non-numeric value raises
    ``ValueError`` so the route maps it to a 400.
    """
    missing = [k for k in _MOTION_PARAM_KEYS if k not in params]
    if missing:
        raise ValueError(f"missing motion params: {missing}")
    try:
        return MotionParams(
            var_threshold=float(params["var_threshold"]),
            learning_rate=float(params["learning_rate"]),
            min_area=float(params["min_area"]),
            max_area_fraction=float(params["max_area_fraction"]),
            persistence=int(params["persistence"]),
            downscale=int(params["motion_downscale"]),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid motion params: {exc}") from exc


def _edge_config_params(client) -> "tuple[str, dict]":
    """Fetch the Pi's six motion params, or fall back to the hardcoded defaults.

    Returns ``(source, params)`` where ``source`` is ``"edge"`` when
    ``client.get_config()`` succeeded and ``"defaults"`` on ANY failure or a
    ``None`` client. A partial/older Pi config (a key absent) keeps ``source ==
    "edge"`` but fills the missing key from the defaults, so the proxy never
    crashes on a thin config. ``params`` is always the full six-key edge-vocabulary
    dict.
    """
    if client is not None:
        try:
            cfg = client.get_config()
            if not isinstance(cfg, dict):
                raise ValueError("edge config is not a JSON object")
            return "edge", {k: cfg.get(k, _EDGE_MOTION_DEFAULTS[k]) for k in _MOTION_PARAM_KEYS}
        except Exception:
            # Edge unreachable / bad body / a client with no get_config — degrade to
            # the defaults rather than 500. The user still gets a usable, labelled seed.
            pass
    return "defaults", dict(_EDGE_MOTION_DEFAULTS)


def _location_from_edge_night_light(client) -> "tuple[float, float] | None":
    """Best-effort read of the Pi's configured lat/lon, for the one-time seed.

    Reuses the exact same client + ``GET /api/config`` fetch as
    ``_edge_config_params`` — the Pi's whole-config snapshot (see
    ``edge/server/app.py``'s ``_config_snapshot_locked``) already nests
    ``night_light.{latitude,longitude}``, so no separate ``/api/night-light``
    call or new ``EdgeClient`` method is needed.

    Returns ``None`` on ANY failure — unreachable edge, a client with no
    ``get_config``, a malformed body, or a non-numeric/out-of-range value —
    never a guess. This is what keeps ``GET /api/location`` honest: an
    unreachable/unset edge leaves the compute-side location UNSET rather than
    silently seeding ``(0, 0)`` or the edge's own Copenhagen default as if it
    were a deliberate choice.
    """
    if client is None:
        return None
    try:
        cfg = client.get_config()
    except Exception:
        return None
    if not isinstance(cfg, dict):
        return None
    night_light = cfg.get("night_light")
    if not isinstance(night_light, dict):
        return None
    lat = night_light.get("latitude")
    lon = night_light.get("longitude")
    # bool is an int subclass; exclude it explicitly so True/False can't pass an
    # isinstance(..., (int, float)) check as 1.0/0.0.
    if isinstance(lat, bool) or isinstance(lon, bool):
        return None
    if not (isinstance(lat, (int, float)) and isinstance(lon, (int, float))):
        return None
    lat, lon = float(lat), float(lon)
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    return lat, lon


def _read_slot_params(store: Store, slot: str) -> "dict | None":
    """Best-effort read of the ``MotionParams`` a slot's re-run recorded.

    Each ``MogAnalyzer`` verdict stores ``detail = {"bbox": ..., "params":
    params._asdict()}`` (see ``compute/analysis/mog2.py``), so the slot's latest
    detail recovers the params it ran with. Returns that params sub-dict, or ``None``
    when the slot has no row, no detail, or an unparseable one.
    """
    detail = store.latest_analysis_detail(slot)
    if not detail:
        return None
    params = detail.get("params")
    return params if isinstance(params, dict) else None


def _slot_params_edge_vocab(store: Store, slot: str) -> "dict | None":
    """A slot's recorded params, renamed into the EDGE vocabulary, or ``None``.

    ``MogAnalyzer`` stores ``MotionParams._asdict()``, whose one divergent field name is
    ``downscale``; every ``/api/tuning/*`` body speaks the edge's ``motion_downscale``
    instead (see ``_MOTION_PARAM_KEYS``). Without this rename a caller comparing a slot's
    params against the edge config would silently find no ``motion_downscale`` on the slot
    side and quietly drop that knob from the comparison. Only the keys actually present
    are returned — a partial detail stays partial rather than being filled with guesses.
    """
    params = _read_slot_params(store, slot)
    if params is None:
        return None
    out = {k: v for k, v in params.items() if k != "downscale"}
    if "downscale" in params:
        out["motion_downscale"] = params["downscale"]
    return out


def _slot_thresholds(store: Store, slot: str, fallback: dict) -> "tuple[float, float, int]":
    """The ``(min_area, max_area, persistence)`` a slot's re-run used, for area bucketing.

    Reads the slot's stored params (``_read_slot_params``); any that are missing
    fall back to ``fallback`` (the edge config), so a slot that hasn't run yet — or
    a detail row missing a key — still yields usable bucket thresholds. These only
    label the missed-frame area buckets; they don't change recall/false counts.
    """
    params = _read_slot_params(store, slot) or {}

    def pick(key: str):
        val = params.get(key)
        return val if val is not None else fallback[key]

    return float(pick("min_area")), float(pick("max_area_fraction")), int(pick("persistence"))


def _compare_deltas(baseline: dict, candidate: dict) -> "dict | None":
    """Baseline→candidate change in the two headline metrics, or ``None``.

    ``None`` when either scorecard is ``{needs_rerun: True}`` (a slot not yet run —
    nothing to diff). Otherwise negative ``missed``/``false`` mean the candidate
    improved (fewer misses / fewer false triggers).
    """
    if baseline.get("needs_rerun") or candidate.get("needs_rerun"):
        return None
    return {
        "missed": candidate["recall"]["missed"] - baseline["recall"]["missed"],
        "false": candidate["false_triggers"]["count"] - baseline["false_triggers"]["count"],
    }


def _validate_bounds(since_id: "int | None", until_id: "int | None") -> None:
    """Reject an inverted explicit range (both bounds set, ``since_id > until_id``).

    Such a window selects no frames, so a scoped run would silently no-op (0 total,
    0 verdicts, "completed") rather than fail — a confusing outcome for what is an
    impossible window. The UI never sends one (it normalizes to min/max), so this is
    a guard for a direct API caller. Either bound ``None`` is fine (unbounded side).
    Raises ``HTTPException`` 400.
    """
    if since_id is not None and until_id is not None and since_id > until_id:
        raise HTTPException(
            status_code=400,
            detail=f"since_id ({since_id}) must be <= until_id ({until_id})",
        )


def _validate_oracle(oracle: str) -> None:
    """Reject an ``oracle`` that names no registered analyzer, with the same 400 the
    other oracle-taking routes raise.

    Load-bearing rather than cosmetic: an unknown name reaches ``_present_frames`` as a
    predicate that simply matches no rows, so the span reads as having no crop to label
    and the answer is an honest-looking "nothing here" for a typo. Factored out because
    two routes need it; the older call sites inline the same check.
    """
    if oracle not in ANALYZER_NAMES:
        raise HTTPException(
            status_code=400,
            detail=f"unknown oracle {oracle!r}; known: {ANALYZER_NAMES}",
        )


def _validate_visit_span(start_id: int, end_id: int, hint: str) -> None:
    """Ordering + width guard for a PER-VISIT span, where both bounds are required.

    Shared by the two routes the household's phone calls with a span it read off
    ``GET /api/events`` — ``/api/identify/visit`` and ``/api/label/visit``. Elsewhere in
    this API an omitted bound means "unbounded"; here presence is enforced by the request
    model and the width is capped, because a stray or malformed span arriving on a no-auth
    LAN must not silently widen a per-visit action into a whole-store one. ``hint`` names
    the caller's own way out of the cap, since a sweep and a label want different advice.
    """
    _validate_bounds(start_id, end_id)
    if end_id - start_id > _MAX_VISIT_SPAN:
        raise HTTPException(
            status_code=400,
            detail=(
                f"span of {end_id - start_id} ids exceeds the per-visit cap "
                f"({_MAX_VISIT_SPAN}); {hint}"
            ),
        )


# ``GET /api/clip``'s refusals. The phone prints `detail` as-is, so each is a household
# sentence, not engineering text (docs/specs/2026-11-02-user-visit-clip-download.md). The
# 503 names the missing piece — the "older build / missing package" state of changelog
# 164/173/183/365 — so a compute PC that hasn't run its venv install doesn't read as
# "clips don't work".
_CLIP_TOO_LONG = "This visit is too long to save as one clip."
_CLIP_AGED_OUT = "This visit's frames have aged out."
_CLIP_BUSY = "Another clip is still being made — try again in a moment."
_CLIP_NO_ENCODER = (
    "The compute PC can't make videos yet — run its pip install of compute/requirements.txt."
)
_CLIP_FAILED = "Couldn't make the clip"


# Truthy spellings for the autostart env flag. Collection is OFF at launch by
# default — the operator clicks Start in the browse UI — so a fresh compute run
# never begins writing to the store until asked. Set CAT_COLLECT_AUTOSTART to one
# of these to restore begin-immediately (e.g. an unattended long run).
_AUTOSTART_TRUTHY = {"1", "true", "yes", "on"}


def _autostart_from_env() -> bool:
    """Whether the collector should begin at launch, read from ``CAT_COLLECT_AUTOSTART``.

    Absent/empty/anything not in ``_AUTOSTART_TRUTHY`` → ``False`` (the default:
    start stopped, let the UI start it).
    """
    return os.environ.get(_ENV_AUTOSTART, "").strip().lower() in _AUTOSTART_TRUTHY


def _store_from_env() -> Store:
    """Build a ``Store`` under ``CAT_COLLECT_DIR`` with the ``index.db`` + media/ split.

    The DB lives beside the media dir but NOT inside it, so ``Store.clear`` (which
    only touches media files) can never race the DB file.
    """
    root = os.environ.get(_ENV_DIR, _DEFAULT_DIR)
    try:
        max_bytes = int(os.environ.get(_ENV_MAX_BYTES, _DEFAULT_MAX_BYTES))
    except ValueError:
        max_bytes = _DEFAULT_MAX_BYTES
    return Store(
        db_path=os.path.join(root, "index.db"),
        media_root=os.path.join(root, "media"),
        max_bytes=max_bytes,
        # Durable annotation crops live in a sibling dir of media/ so they survive
        # frame eviction/clear (see the annotation-tool spec). Passed explicitly
        # rather than relying on Store's derived default, to document the layout.
        dataset_root=os.path.join(root, "dataset"),
    )


def create_app(
    *,
    store=None,
    client=None,
    start_collector: bool = True,
    autostart: "bool | None" = None,
    analysis_manager=None,
    training_manager=None,
    live_identify_manager=None,
    yolo_oracle_manager=None,
    cleanup_manager=None,
) -> FastAPI:
    """Build the FastAPI app.

    ``store`` defaults to a ``Store`` built from the environment. The collector is
    always wrapped in a ``CollectorManager`` (on ``app.state.collector_manager``)
    so the UI can start/stop it at runtime. ``start_collector`` *wires* the live
    collector — builds the default ``EdgeClient()`` from ``CAT_PI_URL`` and registers
    the shutdown hook — but does NOT begin collecting on its own: a fresh launch
    starts stopped and the operator clicks Start in the browse UI. ``autostart``
    (default from ``CAT_COLLECT_AUTOSTART``, off) restores begin-immediately for an
    unattended run. Tests pass an explicit ``store`` and ``start_collector=False``
    so no edge connection and no thread are created — the manager then holds a
    ``None`` client and simply stays stopped.

    ``analysis_manager`` defaults to a fresh ``AnalysisManager()`` (whose resolver
    is the package registry ``get_analyzer``); a test injects one whose resolver
    returns a fake analyzer, exercising the analysis routes with no real model.

    ``training_manager`` defaults to a fresh ``TrainingManager()`` (whose probe
    runner is the real feasibility orchestrator); a test injects one with a fake
    probe runner, exercising the ``/api/training/*`` routes with no torch. It is a
    SEPARATE instance from ``analysis_manager`` on purpose — training and oracle
    sweeps are unrelated workflows and may run concurrently, so they must not share
    a dedup namespace or contend for one queue slot.

    ``live_identify_manager`` defaults to a fresh ``LiveIdentifyManager`` (the
    always-on worker that names new Activity visits — see the live-identify-worker
    spec), built AFTER the analysis/training managers because it yields the shared
    GPU to either while a manual job runs (its ``is_busy`` reads both managers'
    ``running``). Built here — not at module scope — so a test that injects a fake
    (with no thread and no torch) never imports the worker's ML deps, exactly as the
    injected ``training_manager`` keeps the training routes torch-free. Its persisted
    on/off intent is restored ONLY on a live app (``start_collector``): a test app
    must never auto-start a GPU worker.

    ``yolo_oracle_manager`` defaults to a fresh ``YoloOracleManager`` (the always-on
    worker that keeps FULL-coverage ``yolo-serial`` verdicts pre-computed so motion-gate
    scorecards need no per-day manual sweep). Same construction rules as
    ``live_identify_manager`` — built after the FIFO managers whose ``running`` it yields
    to, lazily imported, and restored only on a live app — but restored from its persisted
    intent ALONE (no promoted-model clause: it is a tuning tool, not a naming one).
    """
    store = store if store is not None else _store_from_env()
    autostart = _autostart_from_env() if autostart is None else autostart
    app = FastAPI()
    app.state.store = store

    @app.exception_handler(RequestValidationError)
    def _validation_error_handler(request: Request, exc: RequestValidationError):
        # Default FastAPI 422, but sanitize non-finite floats (NaN/Infinity) that the
        # JSON body parser accepts: left raw in the error detail they crash Starlette's
        # allow_nan=False response encoder as a 500. Rendering them as strings turns a
        # bad value into a clean 422 on ANY float endpoint (e.g. POST /api/location).
        def _san(o):
            if isinstance(o, float):
                return o if math.isfinite(o) else str(o)
            if isinstance(o, dict):
                return {k: _san(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return [_san(x) for x in o]
            return o

        return JSONResponse(status_code=422, content=_san(jsonable_encoder(exc.errors())))

    # Build the EdgeClient only for a live collector: importing it lazily keeps the
    # module (and tests) loadable without the ingest client's transitive deps
    # (requests) when the collector is off. A test app (start_collector=False,
    # client=None) leaves the manager with a None client — it never runs, so that
    # is fine, and a test that does exercise /api/collector/start injects a client.
    if start_collector and client is None:
        from compute.ingest import EdgeClient

        client = EdgeClient()

    collector_manager = CollectorManager(client, store)
    app.state.collector_manager = collector_manager

    # The door-mic keeper (mic-sound-in-visit-videos spec): its own reader of the Pi's
    # /audio, independent of the collector's start/stop — with ingest stopped no motion
    # frames arrive, so it keeps nothing anyway. Live app only, like the collector wiring:
    # a test app never opens a connection or walks the audio dir.
    audio_keeper = None
    if start_collector and hasattr(client, "iter_audio_reconnecting"):
        from compute.collection.audio_keeper import AudioKeeper

        audio_keeper = AudioKeeper(client, store)
        audio_keeper.start()
    app.state.audio_keeper = audio_keeper

    # Restore the persisted motion-only capture flag into memory WITHOUT starting the
    # collector or writing the store: a bare launch must never silently write (changelog
    # 28), and the collector still starts stopped unless ``autostart``. The operator's
    # last motion-only choice thus survives a restart; the separate collector-running
    # intent is read (not restored here) only to drive the Start-page Resume prompt (see
    # /api/stats.resume_available).
    collector_manager.restore_motion_only(store.get_setting("motion_only") == "1")

    # Seed the operating stage once, for an install predating it (derived from the
    # `motion_only` flag those installs did have — see `derive_stage_if_unset`). Gated
    # on `start_collector` for the same reason `restore_motion_only` above is not: THIS
    # one writes to the store, and a bare launch must never silently write (changelog
    # 28). A test app therefore reads whatever the store already holds, defaulting to
    # `tuning` in memory without persisting it.
    if start_collector:
        store.derive_stage_if_unset()
        # Fix the visit-bridge start date the first time this build runs (and keep it on every
        # later launch): from it on, a cat sitting still stays one visit in the feed and for the
        # alarm; before it nothing is regrouped. Live app only, for the same reason — this
        # writes — and so a CLI tool opening the store never sets it.
        store.ensure_visit_bridge_since(int(time.time() * 1000))

    if start_collector:
        # The collector is now WIRED (live client above, shutdown hook below) but
        # begins only if autostart is set — otherwise a fresh launch stays stopped
        # and the operator starts it from the browse UI (POST /api/collector/start).
        # This keeps a bare `compute.sh` run from silently writing to the store;
        # CAT_COLLECT_AUTOSTART=1 restores begin-immediately for an unattended run.
        if autostart:
            collector_manager.start()

    analysis_manager = analysis_manager if analysis_manager is not None else AnalysisManager()
    app.state.analysis_manager = analysis_manager

    training_manager = training_manager if training_manager is not None else TrainingManager()
    app.state.training_manager = training_manager

    # The cleanup-purge manager (admin-next P7). A fresh instance by default — it drives
    # pure Store methods (no torch/ML deps), so no lazy import is needed and a test can
    # inject its own or use the default against a temp store. SEPARATE from the analysis/
    # training queues: a purge is unrelated maintenance work and must not share a slot.
    cleanup_manager = cleanup_manager if cleanup_manager is not None else CleanupManager()
    app.state.cleanup_manager = cleanup_manager

    # Complete any alarm row a restart left open (its episode lived in the old process's
    # memory, so nothing else ever can). LIVE app only: the CLI tools open the same store,
    # and one of them must never close an episode the running server still owns. Runs
    # BEFORE the live-identify worker is built: its alarm seeds the previous-episode floor
    # from the newest row's end, which an open row would leave unset.
    if start_collector:
        closed = store.close_open_actions(deterrent.ENDED_INTERRUPTED, int(time.time() * 1000))
        if closed:
            logger.info("closed %d alarm row(s) left open by a restart as interrupted", closed)

    # The always-on live-identify worker. Built AFTER the analysis + training managers
    # because it must yield the shared GPU/DB-connection to either while a manual job
    # runs — ``is_busy`` reads both managers' ``running`` (a @property on each, so no
    # call parens). Imported LAZILY (like ``EdgeClient`` above and ``Embedder`` in the
    # training routes) so an injected fake manager keeps this module — and its tests —
    # loadable without the worker's ML deps.
    if live_identify_manager is None:
        from compute.learning.live_identify import LiveIdentifyManager

        live_identify_manager = LiveIdentifyManager(
            store,
            is_busy=(lambda: analysis_manager.running or training_manager.running),
            # The foreign-cat alarm requests its clips through the collector's edge
            # client (None on a test app, where every clip request then fails, counted).
            sound=client,
        )
    app.state.live_identify_manager = live_identify_manager

    # Restore live-naming at launch — but ONLY on a live app. ``restore`` start()s a GPU
    # worker thread (the compute PC is the dedicated always-on box), which a test app
    # (start_collector=False) must never do; so, unlike the collector's in-memory
    # ``restore_motion_only``, this is gated on start_collector.
    #
    # EVERY stage runs live-identify, so the restore is UNCONDITIONAL — no longer gated on
    # the persisted "live_identify" intent or on a model being promoted. The stage is the
    # single intent; that key is left in place but unread, which is cheaper than a KV
    # migration. Without an active model the worker just idles each tick, so this is a
    # no-op before the first promotion. First-ever enable still seeds the watermark to the
    # frame horizon, so it names only NEW visits — back-identifying history stays the
    # manual Identify pass's job.
    if start_collector:
        live_identify_manager.restore(True)

    # The always-on DETECTION worker (operator-facing name; the identifiers stay "oracle" —
    # see its module docstring): sweeps the tail with yolo-serial so motion-gate scorecards
    # need no per-day manual sweep, AND so event subjects, per-visit aggregates, the
    # annotation queue and the identify pass always have verdicts to read. Built here for
    # the same reason as live-identify — it must yield the shared GPU/DB-connection to a
    # manual job — and given the SAME ``is_busy`` predicate. The two always-on YOLO loops
    # deliberately do NOT yield to each other: a same-frame detect is idempotent (analysis is
    # INSERT OR REPLACE on (frame_id, analyzer), all writes serialized on the store lock), and
    # feeding this worker's INTENT flag into live-identify's ``is_busy`` would suppress naming
    # for as long as the oracle was enabled. ``motion_only`` is the collector's live getter,
    # read fresh per tick: it selects the sweep's COVERAGE (motion frames only vs every
    # frame), and is no longer a reason to idle — idling there is what left the collecting
    # stage with no automatic detection before a gallery was promoted.
    # Imported LAZILY, like LiveIdentifyManager, so an injected fake keeps this module (and
    # its tests) loadable without the worker's ML deps.
    if yolo_oracle_manager is None:
        from compute.learning.yolo_oracle import YoloOracleManager

        yolo_oracle_manager = YoloOracleManager(
            store,
            is_busy=(lambda: analysis_manager.running or training_manager.running),
            motion_only=(lambda: collector_manager.current_motion_only),
        )
    app.state.yolo_oracle_manager = yolo_oracle_manager

    # Restore the detection worker at launch — ONLY on a live app (it start()s a GPU worker
    # thread, which a test app must never do), and now UNCONDITIONALLY: every stage runs it,
    # with its coverage following the capture mode, so there is no per-worker intent left to
    # consult. The `yolo_oracle` key is left in place but unread.
    #
    # Operator-visible consequence, worth expecting on the first restart after this change:
    # anyone who had "YOLO all" switched OFF now finds it running. In `tuning` that is the
    # coverage scorecards want anyway — the point is that it stops being a switch one can
    # forget — but it IS a GPU-load change, not a silent no-op.
    if start_collector:
        yolo_oracle_manager.restore(True)

    # Collect orphaned JPEGs once, in the background. An orphan is a file with no `frames`
    # row (the changelog-42 WAL leak): unreachable by construction, so removing it loses
    # nothing and needs no marker, confirmation, or stage awareness. Launch is exactly when
    # new ones exist — the leak is created by a hard power loss, so the next start is when
    # there is something to collect. Gated on `start_collector` like the workers (a test app
    # must not walk the media tree), and best-effort: the manager refuses if a job is somehow
    # already running, and a failure here must never block startup.
    if start_collector:
        try:
            cleanup_manager.start_orphan(store)
        except Exception:
            logger.exception("launch orphan sweep failed to start")

    @app.on_event("shutdown")
    def _shutdown() -> None:
        # Wind everything down between frames/batches on process exit, THEN close the
        # store. Order is load-bearing: the collector, the analysis worker, AND the
        # training worker all write through the store's single shared connection, so all
        # three must be stopped AND joined before close() checkpoints+closes it —
        # otherwise an in-flight write (a collector add, a sweep's write_analysis_batch /
        # iter_unanalyzed fetch, or a training run's add_feasibility_run) races a closed
        # DB. stop() only signals; the bounded join() waits for the thread to actually
        # leave its write path. Threads are daemons, so the timeouts just bound how long
        # exit blocks — a still-running sweep's verdicts are resumable via iter_unanalyzed,
        # and its write is itself log-and-skip, so the residual race is a no-op, not a
        # lost/failed job. Registered UNCONDITIONALLY (not gated on start_collector) so the
        # WAL checkpoint-on-close always runs — otherwise an analysis-only / test app would
        # never checkpoint.
        collector_manager.stop()
        collector_manager.join(timeout=5.0)
        if audio_keeper is not None:
            audio_keeper.stop()
            audio_keeper.join(timeout=5.0)
        analysis_manager.stop_all()
        analysis_manager.join(timeout=10.0)
        training_manager.stop_all()
        training_manager.join(timeout=10.0)
        # The live-identify worker is a fourth writer of the shared connection (its
        # detect/identify passes write the store), so it too is stopped AND joined
        # before close() — same load-bearing ordering as the three above.
        # ``persist=False``: this is a PROCESS exit, not an operator "off". Persisting the off
        # intent here would clear what the operator left on, so the launch-time ``restore``
        # could never bring the worker back — the same reason the collector's shutdown path
        # deliberately bypasses its intent-persisting route.
        live_identify_manager.stop(persist=False)
        live_identify_manager.join(timeout=10.0)
        # The YOLO-oracle worker is likewise a writer of the shared connection (its detect
        # pass writes verdicts + the watermark), so it too is stopped AND joined before
        # close() — same load-bearing ordering as the writers above.
        yolo_oracle_manager.stop(persist=False)
        yolo_oracle_manager.join(timeout=10.0)
        # The cleanup purge is another writer of the shared connection (its batched
        # deletes commit through the store), so it too is canceled AND joined before
        # close() — same load-bearing ordering as the workers above.
        cleanup_manager.stop_all()
        cleanup_manager.join(timeout=10.0)
        store.close()

    # The SPA shells are single self-contained files (inline CSS+JS), so a stale
    # cached shell means stale CODE after a redeploy — worst on a pinned home-screen
    # app that rarely cold-loads. `no-cache` forces revalidation against the ETag /
    # Last-Modified that FileResponse already sets: an unchanged shell still 304s
    # (fast), a redeployed one is picked up on the next launch. (This is the shell;
    # the running page keeps its data fresh via the foreground-refresh + SSE below.)
    _SHELL_HEADERS = {"Cache-Control": "no-cache"}

    @app.get("/")
    def index():
        # The user-facing dashboard (the "Threshold" Activity + Cats SPA). 404 until
        # the file exists so a missing frontend is an obvious not-found, not a crash.
        if not _USER_HTML.is_file():
            raise HTTPException(status_code=404, detail="user UI not built")
        return FileResponse(_USER_HTML, media_type="text/html", headers=_SHELL_HEADERS)

    @app.get("/admin")
    @app.get("/admin-next")
    def admin():
        # The admin console (Start/Motion tuning/Frame review/Annotation/Model
        # building/Activity). Its own document, own CSS; hash routing → /admin#start.
        # `/admin-next` stays an alias so the route the rebuild was developed under
        # keeps resolving — the same page either way, so a stale bookmark is harmless.
        if not _ADMIN_HTML.is_file():
            raise HTTPException(status_code=404, detail="admin UI not built")
        return FileResponse(_ADMIN_HTML, media_type="text/html", headers=_SHELL_HEADERS)

    @app.get("/apple-touch-icon.png")
    @app.get("/apple-touch-icon-precomposed.png")
    def apple_touch_icon():
        # iOS auto-probes these root paths for a pinned app's home-screen icon (and the
        # user page's <link rel="apple-touch-icon"> points here). One PNG backs both the
        # plain and -precomposed names. Cache hard — it changes only on a rebuild, and
        # iOS grabs it once at add-to-home-screen time.
        if not _APPLE_TOUCH_ICON.is_file():
            raise HTTPException(status_code=404, detail="icon not built")
        return FileResponse(
            _APPLE_TOUCH_ICON,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=604800"},
        )

    @app.get("/api/frames")
    def api_frames(
        cursor: "str | None" = Query(default=None),
        limit: int = Query(default=_DEFAULT_LIMIT),
        motion: str = Query(default="all"),
        order: str = Query(default="time"),
        analyzer: "str | None" = Query(default=None),
        disagree: "str | None" = Query(default=None),
        since_id: "int | None" = Query(default=None),
        until_id: "int | None" = Query(default=None),
    ):
        # cursor is an OPAQUE keyset token from a prior page's next_cursor (the
        # store parses it per order/mode; a malformed one → 400 via the ValueError
        # path below). Clamp the limit rather than reject it — a client asking
        # for more just gets the cap. since_id/until_id are the optional inclusive
        # id-range scope a selected group expands to (absent = whole store); both the
        # disagreement view and the plain feed thread them straight to the store,
        # which ANDs them with the keyset predicate so paging is unaffected.
        limit = max(1, min(limit, _MAX_LIMIT))
        if disagree is not None:
            # Disagreement view: MOG2 vs. a chosen oracle. An analyzer is required
            # here (the store can't default it). The disagree MODE is validated by
            # the store alone — query_disagreements raises ValueError for a bad mode,
            # mapped to 400 below — so the set of valid modes has a single source
            # (the store) rather than being re-listed here. Same keyset/token
            # contract as the plain feed.
            if analyzer is None or analyzer not in ANALYZER_NAMES:
                raise HTTPException(
                    status_code=400,
                    detail=f"disagree requires analyzer in {ANALYZER_NAMES}, got {analyzer!r}",
                )
            try:
                rows, next_cursor = store.query_disagreements(
                    analyzer, disagree, cursor, limit, since_id, until_id
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            return {"frames": rows, "next_cursor": next_cursor}

        # Plain browse feed: motion filter + order, keyset-paginated, optionally scoped.
        try:
            rows, next_cursor = store.query(cursor, limit, motion, order, since_id, until_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"frames": rows, "next_cursor": next_cursor}

    @app.get("/api/stats")
    def api_stats():
        # Fold the collector's live run state into the store summary so the UI can render
        # its start/stop badge from the same poll it already makes. Also expose the
        # motion-only capture flag (a READOUT — the stage owns it now, there is no toggle
        # for it) and ``resume_available`` — the persisted collector-running intent was on
        # yet the collector is currently stopped, i.e. the process restarted mid-run —
        # which drives the Start-page one-click Resume prompt.
        return {
            **store.stats(),
            # The operating stage — the single control the Start page renders. The
            # `motion_only` / worker snapshots below stay in the payload as READOUTS
            # (they are derived from the stage now, not independently settable), so
            # the UI can still show what each worker is actually doing and surface a
            # `last_error` without offering a toggle for it.
            "stage": store.get_stage(),
            "collector_running": collector_manager.running,
            "motion_only": collector_manager.current_motion_only,
            "resume_available": (
                store.get_setting("collector_running") == "1" and not collector_manager.running
            ),
            # The live-identify worker's snapshot (running/watermark/last_tick_ts/
            # last_error), so the Activity page's live-naming toggle renders from the
            # same poll the rest of the UI already makes.
            "live_identify": live_identify_manager.status(),
            # The YOLO-oracle worker's snapshot (running/watermark/last_tick_ts/last_error),
            # so the Start page's "YOLO all" toggle renders from this same poll. Note
            # ``running`` is INTENT: with motion-only capture on it stays true while the tick
            # idles, which is why the UI reads it alongside ``motion_only``.
            "yolo_oracle": yolo_oracle_manager.status(),
        }

    @app.get("/media/{frame_id}")
    def media(frame_id: int):
        path = store.path_for(frame_id)
        # Unknown row OR an evicted/missing file → 404. path_for resolves a stale
        # row to where its file would be, so existence is checked here.
        if path is None or not os.path.isfile(path):
            raise HTTPException(status_code=404, detail="frame not found")
        return FileResponse(path, media_type="image/jpeg")

    @app.post("/api/clear")
    def api_clear():
        # clear() drops mode_changes (keyed to frame ids → the same rowid-reuse hazard as
        # groups) but KEEPS the settings KV (config). If collection is LIVE across the
        # clear, the current motion-only mode would then sit in an EMPTY mode_changes log
        # — reading later as reliable full capture even mid motion-only run — so re-seed
        # one boundary row with the current mode (stamped at the store's post-wipe latest
        # id). clear() can't do this itself: it doesn't know whether collection is running.
        deleted = store.clear()
        # Kept sound goes with the frames: with every visit gone, no chunk has a visit
        # left to claim it. The keeper also drops its RAM ring; with none running the
        # dir is emptied directly.
        if audio_keeper is not None:
            audio_keeper.clear()
        else:
            from compute.collection.audio_keeper import clear_audio_dir

            clear_audio_dir(audio_files.audio_root(store.media_root))
        if collector_manager.running:
            store.record_mode_change(collector_manager.current_motion_only)
        # The always-on workers' frame watermarks live in that PRESERVED settings KV while
        # frame rowids restart from 1, so a pre-wipe watermark would sit far AHEAD of every
        # new frame — each worker's "beyond the watermark" window would then never include
        # them and it would look enabled while covering nothing, until the store re-grew past
        # the old id. Re-point both at the post-wipe horizon (0 for an emptied store) to
        # restore the normal "handle what arrives from now on" contract.
        horizon = store.latest_id()
        live_identify_manager.reset_watermark(horizon)
        yolo_oracle_manager.reset_watermark(horizon)
        return JSONResponse({"ok": True, "deleted": deleted})

    # --- Cleanup purges (admin-next P7) ---------------------------------------------
    #
    # Two DATA-DESTRUCTIVE purges the CleanupManager runs as batched background jobs
    # (progress + cancel, lock released between batches). Both go through the store's
    # eviction accounting path and never touch durable crops/labels/models. The
    # estimate endpoint shows the reclaim BEFORE the operator commits; run starts a
    # single job (409 if one is already running); status/cancel drive it.

    def _nonmotion_window(before_ts: "int | None") -> "tuple[int | None, int | None]":
        # Resolve+snapshot the id window for a non-motion purge. Snapshotting the
        # bounds here (not inside the running job) fixes a whole-store purge's upper
        # bound at request time so it can't chase the live collector's newer frames,
        # and gives the recorded purge span a stable lower bound. Empty store →
        # (None, None). A ``before_ts`` matching no frame at-or-before it → until_id
        # None, i.e. nothing to purge.
        lo, hi = store.frame_id_bounds()
        if hi is None:
            return (None, None)
        if before_ts is not None:
            _, until_id = store.resolve_ts_range(None, int(before_ts))
            if until_id is None:
                # ``before_ts`` precedes EVERY frame → nothing qualifies. A None bound
                # would wrongly mean "whole store" to the estimate/purge (`id <= ?`),
                # so clamp to below the store min so zero rows match — a before-date
                # that excludes all frames must purge nothing, not everything.
                until_id = lo - 1
        else:
            until_id = hi
        return (lo, until_id)

    @app.get("/api/cleanup/estimate")
    def api_cleanup_estimate(
        kind: str = Query(...),
        before_ts: "int | None" = Query(default=None),
    ):
        if kind == "nonmotion":
            _, until_id = _nonmotion_window(before_ts)
            est = store.purge_nonmotion_estimate(until_id)
            return {"kind": "nonmotion", "until_id": until_id, **est}
        if kind == "orphan":
            return {"kind": "orphan", **store.orphan_estimate()}
        # Deliberately two kinds where /api/cleanup/run takes three: a re-cut's forecast is
        # a census plus a per-branch breakdown, nothing like this endpoint's
        # {count, bytes}, so it has its own reader in GET /api/recut/plan.
        raise HTTPException(
            status_code=400,
            detail=f"kind must be 'nonmotion' or 'orphan', got {kind!r} "
                   "(a re-cut's forecast is GET /api/recut/plan)",
        )

    def _refuse_during_recut() -> None:
        # The other half of the recut/training lockout (see POST /api/cleanup/run). A
        # re-cut re-points every labelled crop, so a run that embedded them mid-move would
        # score a set that no longer exists as read — and `_embed_items` skips a missing
        # file silently, so the damage is a quietly-smaller gallery rather than an error.
        status = cleanup_manager.status()
        if status.get("running") and status.get("kind") == "recut":
            raise HTTPException(
                status_code=409,
                detail="a crop re-cut is running; it is moving the crops this would embed",
            )

    def _resolve_recut_geometry(value: "str | None") -> "str | None":
        # The recut target. REQUIRED, unlike `_resolve_geometry`'s "absent means legacy":
        # that reading is right for a read (Build/Validate) and wrong for a write, where a
        # forgotten field would move the whole labelled set. Legacy is therefore spelled
        # with the CLI's own sentinel — `parse_geometry` cannot carry it (the token is
        # unknown to it by design), so it is translated BEFORE `_resolve_geometry` sees it,
        # keeping one spelling across the command and the button.
        from compute.tools.recut_crops import _LEGACY_WORD

        if value is None or not str(value).strip():
            raise HTTPException(
                status_code=400,
                detail=f"geometry is required for kind 'recut' (use {_LEGACY_WORD!r} "
                       "for the squash/margin-0 convention)",
            )
        if str(value).strip().lower() == _LEGACY_WORD:
            return None
        return _resolve_geometry(value)

    @app.get("/api/recut/plan")
    def api_recut_plan(geometry: "str | None" = Query(default=None)):
        # What a crop-geometry move would do. `geometry` is OPTIONAL here and absent means
        # CENSUS ONLY — the opposite of the run endpoint's reading of the same missing
        # parameter, deliberately: a read with no target is a useful question ("what
        # conventions does the labelled set hold?", the one behind a Build refusing),
        # while an irreversible write with no target is a mistake.
        if geometry is None:
            plan = store.recut_plan(None)
            return {
                "target": None, "census": plan["census"],
                "at_target": None, "at_target_missing": None,
                "movable": None, "blocked": None,
            }
        return store.recut_plan(_resolve_recut_geometry(geometry))

    @app.post("/api/cleanup/run")
    def api_cleanup_run(req: CleanupRunRequest):
        if req.kind == "nonmotion":
            since_id, until_id = _nonmotion_window(req.before_ts)
            result = cleanup_manager.start_nonmotion(store, until_id, since_id)
        elif req.kind == "orphan":
            result = cleanup_manager.start_orphan(store)
        elif req.kind == "recut":
            # Locked against the TRAINING queue, which is a separate slot: a build
            # embedding the labelled set while a re-cut moves it reads a partial set, and
            # `_embed_items` skips a missing file in SILENCE — a gallery quietly enrolled
            # from fewer crops than it selected. Advisory, not airtight (the two managers
            # share no lock, and the CLI bypasses it entirely); the residual harm is
            # bounded by superseded crops being kept, so a mid-move build reads pixels
            # that are at least correct for the rows it got.
            # Narrowed to the kinds that actually EMBED labelled crops, mirroring
            # `_refuse_during_recut`'s `kind == "recut"` narrowing on the other side.
            # `identify` / `visit-identify` read frames and write identities; they never
            # touch `dataset_items` crop files, so blocking a re-cut on a whole-store
            # Identify pass (which can run for a long time) refuses work for no reason.
            status = training_manager.status()
            # The RUNNING kind counts only while it is running (`kind` is sticky after a
            # job ends), but every QUEUED kind counts unconditionally — it has not started
            # yet, which is exactly why it must not start into a moving crop set.
            kinds = ([status.get("kind")] if status.get("running") else [])
            kinds += [j.get("kind") for j in (status.get("queue") or [])]
            if any(k in _CROP_EMBED_KINDS for k in kinds):
                raise HTTPException(
                    status_code=409,
                    detail="a training job is running or queued; a re-cut would move the "
                           "crops it is embedding",
                )
            result = cleanup_manager.start_recut(store, _resolve_recut_geometry(req.geometry))
        else:
            raise HTTPException(
                status_code=400,
                detail=f"kind must be 'nonmotion', 'orphan' or 'recut', got {req.kind!r}",
            )
        # A single job at a time; a concurrent request is refused rather than enqueued.
        if not result.get("started"):
            raise HTTPException(status_code=409, detail="a cleanup job is already running")
        return result

    @app.get("/api/cleanup/status")
    def api_cleanup_status():
        return cleanup_manager.status()

    @app.post("/api/cleanup/cancel")
    def api_cleanup_cancel():
        # Idempotent: cancel signals the running job to stop at the next batch boundary
        # (a no-op when idle) and returns the current status.
        cleanup_manager.cancel()
        return cleanup_manager.status()

    # --- Frame-range groups (the name->bounds bookmark layer) -----------------------
    #
    # A group is a saved (name, [start_id, end_id]) window; the frontend expands the
    # selected one into since_id/until_id before calling the scoped feeds/runs, so the
    # backend stays group-agnostic (see the frame-range-groups spec). Only this CRUD is
    # new surface; scoping rides the existing endpoints as optional bounds.

    @app.get("/api/groups")
    def api_groups_list():
        # Saved groups newest-first, each with a LIVE count of the frames still in its
        # window (a group whose endpoints aged out reads a smaller/zero count — the
        # bounds stay valid, the window just holds fewer live frames).
        return {"groups": store.list_groups()}

    @app.post("/api/groups")
    def api_groups_create(req: GroupCreateRequest):
        # Resolve the endpoints' timestamps and save the window; a start/end id that
        # isn't a live frame row can't anchor the range (ValueError -> 400, the same
        # client-input mapping the rest of the app uses). Returns the created group.
        try:
            return store.create_group(req.name, req.start_id, req.end_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.delete("/api/groups/{group_id}")
    def api_groups_delete(group_id: int):
        # Removes only the bookmark row — never touches frames (a group is id bounds,
        # not a membership set). ``deleted`` is 0 for an unknown id (idempotent).
        return {"ok": True, "deleted": store.delete_group(group_id)}

    @app.get("/api/range/count")
    def api_range_count(
        since_id: "int | None" = Query(default=None),
        until_id: "int | None" = Query(default=None),
    ):
        # The live "N frames in range" readout the UI shows while picking a pending
        # range, before it is saved as a group. Both bounds optional (absent = whole
        # store), matching the scope params the feeds and re-runs take.
        return {"count": store.count_in_range(since_id, until_id)}

    # --- Windowed reads for the Buckets + Motion-Detection views --------------------
    #
    # The clock→id resolution, the density-viewer sample, and the density timeline +
    # visit inbox that back the motion-detection workflow (see the
    # motion-detection-workflow spec). All scope by the same optional since_id/until_id
    # id bounds a bucket (group) expands to; timeline/visits additionally attach the
    # window's motion_only_spans so the UI can flag stretches where a miss is
    # unmeasurable (a non-motion frame that held a cat was never stored — see the
    # only-save-motion mode) rather than reading the empty missed set as perfect recall.

    @app.get("/api/frames/resolve")
    def api_frames_resolve(
        start_ts: "int | None" = Query(default=None),
        end_ts: "int | None" = Query(default=None),
    ):
        # Clock-picker → id bounds: the ONLY time-domain input in the app resolves ONCE
        # here (nearest frame at-or-after start_ts, at-or-before end_ts) to the id window
        # every scoped read then shares. A None bound — or a bound matching no frame —
        # stays null on that side, which the UI reads as "no frames in that window".
        since_id, until_id = store.resolve_ts_range(start_ts, end_ts)
        # Also report each bound's actual frame recv_ts so the Buckets viewer can
        # label a whole-window "Select all" selection with real frame times.
        return {
            "since_id": since_id,
            "until_id": until_id,
            "since_ts": store.frame_recv_ts(since_id),
            "until_ts": store.frame_recv_ts(until_id),
        }

    @app.get("/api/frames/sample")
    def api_frames_sample(
        count: int = Query(default=_DEFAULT_LIMIT),
        per_ms: "int | None" = Query(default=None),
        since_id: "int | None" = Query(default=None),
        until_id: "int | None" = Query(default=None),
        detections: "str | None" = Query(default=None),
        identify: bool = Query(default=False),
        flags: bool = Query(default=False),
    ):
        # The density viewer's decimated preview, so a wide bucket is never dumped as tens
        # of thousands of thumbs. Two strategies:
        #  - per_ms set → one frame per that many ms of recv_ts (a TRUE per-minute/hour
        #    time rate that holds regardless of capture fps, clock-window width, or gaps);
        #  - else → ~count frames evenly spread by frame INDEX.
        # Both clamp their density server-side (interval raised / count capped) so the
        # result can't exceed _MAX_SAMPLE thumbnails.
        #
        # `detections` (the count branch only) attaches each sampled frame's stored
        # per-frame detection for that analyzer (the playback filmstrip/box overlay);
        # gated against ANALYZER_NAMES like /api/frames. `identify=1` (also count-branch
        # only) attaches each frame's active-gallery identity match, resolved with the
        # same fail-safe events() uses (Frame-review's model-evaluation overlay).
        # `flags=1` attaches the per-frame `motion` + tri-state `corrupt` review markers
        # a review grid outlines its tiles by. All three are additive: absent them the
        # payload is byte-identical. None applies to the per_ms density path, so they're
        # ignored there.
        if per_ms is not None:
            frames = store.sample_frames_by_interval(since_id, until_id, per_ms)
        else:
            if detections is not None and detections not in ANALYZER_NAMES:
                raise HTTPException(
                    status_code=400,
                    detail=f"unknown analyzer {detections!r}; known: {ANALYZER_NAMES}",
                )
            frames = store.sample_frames(
                since_id, until_id, count,
                detections=detections, identify=identify, flags=flags,
            )
        return {"frames": frames}

    @app.get("/api/clip")
    async def api_clip(
        request: Request,
        start_id: int = Query(ge=1),
        end_id: int = Query(ge=1),
    ):
        """One visit as an H.264 MP4 download, encoded on request and never stored.

        The user app's ⬇ (docs/specs/2026-11-02-user-visit-clip-download.md). Every stored
        frame of ``[start_id, end_id]`` — the span the player samples — timed from its own
        ``recv_ts``, so the clip runs as long as the visit did; see ``compute.api.clip``.

        ``async`` so it can watch for the phone leaving: the store read, the file checks,
        the encoder start and every wait run off the event loop, and while ffmpeg runs the
        route polls ``request.is_disconnected()``. A phone that hops to another visit
        aborts its fetch, and the encode is killed and the lock freed at once — so the next
        tap never meets "another clip is still being made" about a clip nobody wants.

        One encode at a time (``clip.ENCODE_LOCK``), held from the read to the end of the
        encode and released on every exit path — NOT while the file is sent. A request
        finding it held waits up to ``clip._LOCK_GRACE_S`` for an abandoned encode to tear
        down before answering 409.
        """
        # The per-visit span rule `_validate_visit_span` applies (same `_MAX_VISIT_SPAN`),
        # with the width refusal in the phone's words rather than its engineering text.
        _validate_bounds(start_id, end_id)
        if end_id - start_id > _MAX_VISIT_SPAN:
            raise HTTPException(status_code=400, detail=_CLIP_TOO_LONG)
        try:
            exe, modern = await run_in_threadpool(clip.ffmpeg_tool)
        except clip.EncoderUnavailable:
            raise HTTPException(status_code=503, detail=_CLIP_NO_ENCODER)
        if not await clip.acquire_encode_lock():
            raise HTTPException(status_code=409, detail=_CLIP_BUSY)
        proc = None
        workdir = None
        try:
            started = time.monotonic()
            rows = await run_in_threadpool(store.span_frame_paths, start_id, end_id)
            # Stat OFF the store lock — the read above has released it. Rows whose file is
            # gone (evicted) are dropped; a file that evicts after this check fails the
            # encode with a 502, which is rare: eviction takes the oldest frames first.
            present = await run_in_threadpool(clip.present_frames, rows)
            if not present:
                raise HTTPException(status_code=404, detail=_CLIP_AGED_OUT)
            plan = clip.plan_clip(present)
            # The read and the stats can take a while on a wide span. A phone that left
            # meanwhile gets no encode started at all.
            if await request.is_disconnected():
                return Response(status_code=499)
            workdir = await run_in_threadpool(clip.make_workdir)
            try:
                # The visit's kept sound: the chunk files the video's window overlaps
                # (none → today's silent encode). A directory listing, so off the loop.
                audio = await run_in_threadpool(
                    audio_files.chunks_overlapping,
                    audio_files.audio_root(store.media_root),
                    *plan.window_ms,
                )
                proc = await clip.start_encode_supervised(exe, modern, plan, workdir, audio=audio)
            except clip.ClipError as exc:
                raise HTTPException(status_code=502, detail=f"{_CLIP_FAILED}: {exc}.")
            # Counted from the REQUEST's start, not ffmpeg's: the timeout exists to answer
            # before the phone gives up, and the phone has been waiting since it asked.
            deadline = started + clip._CLIP_TIMEOUT_S
            while proc.poll() is None:
                if await request.is_disconnected():
                    # Nobody will receive this clip: stop spending CPU on it. The status
                    # reaches nobody (uvicorn drops a response to a gone client, access-log
                    # line and all); 499, nginx's "client closed request", says why here.
                    await run_in_threadpool(clip.discard, proc, workdir)
                    proc = workdir = None
                    return Response(status_code=499)
                if time.monotonic() >= deadline:
                    await run_in_threadpool(clip.discard, proc, workdir)
                    proc = workdir = None
                    raise HTTPException(
                        status_code=502,
                        detail=f"{_CLIP_FAILED}: it took longer than "
                        f"{clip._CLIP_TIMEOUT_S:.0f} s.",
                    )
                await asyncio.sleep(clip._POLL_S)
            if proc.returncode != 0:
                tail = await run_in_threadpool(clip.stderr_tail, workdir)
                raise HTTPException(
                    status_code=502,
                    detail=f"{_CLIP_FAILED}: {tail}" if tail
                    else f"{_CLIP_FAILED} (ffmpeg exited with code {proc.returncode}).",
                )
            out = clip.output_path(workdir)
            size = await run_in_threadpool(
                lambda: os.path.getsize(out) if os.path.isfile(out) else 0
            )
            if not size:
                raise HTTPException(
                    status_code=502, detail=f"{_CLIP_FAILED} (ffmpeg wrote no video)."
                )
            logger.info(
                "clip %d-%d: %d of %d stored frames (step %d), %.1f MB in %.1f s",
                start_id, end_id, len(plan.frames), len(present), plan.step,
                size / 1e6, time.monotonic() - started,
            )
            response = FileResponse(
                out,
                media_type="video/mp4",
                filename=clip.clip_filename(plan.frames[0][1]),
                headers={"Cache-Control": "no-store"},
                background=BackgroundTask(clip.discard, None, workdir),
            )
            workdir = None  # the response's background task deletes it once sent
            return response
        finally:
            # Whatever is left — an error path, or this task cancelled mid-encode — is
            # killed and deleted here, and the lock is freed on every exit. Off the loop
            # (the kill waits up to 5 s for ffmpeg to exit) and shielded, so a cancelled
            # request still finishes its own cleanup.
            try:
                if workdir is not None or (proc is not None and proc.poll() is None):
                    with anyio.CancelScope(shield=True):
                        await run_in_threadpool(clip.discard, proc, workdir)
            finally:
                clip.ENCODE_LOCK.release()

    @app.get("/api/timeline")
    def api_timeline(
        oracle: str = Query(default="yolo"),
        bins: int = Query(default=_DEFAULT_TIMELINE_BINS),
        since_id: "int | None" = Query(default=None),
        until_id: "int | None" = Query(default=None),
    ):
        # The density overview: per-bin disagreement counts across the bucket, plus the
        # window's motion_only_spans so the strip can shade stretches where misses aren't
        # measurable. The oracle is the fixed ground truth (400 if unknown — the same gate
        # /api/frames uses); bins are clamped so a caller can't shard bin-per-frame.
        if oracle not in ANALYZER_NAMES:
            raise HTTPException(
                status_code=400,
                detail=f"unknown oracle {oracle!r}; known: {ANALYZER_NAMES}",
            )
        _validate_bounds(since_id, until_id)
        bins = max(1, min(int(bins), _MAX_TIMELINE_BINS))
        return {
            "bins": store.timeline_bins(since_id, until_id, oracle, bins),
            "motion_only_spans": store.motion_only_spans(since_id, until_id),
        }

    @app.get("/api/visits")
    def api_visits(
        oracle: str = Query(default="yolo"),
        mode: str = Query(default="missed"),
        since_id: "int | None" = Query(default=None),
        until_id: "int | None" = Query(default=None),
    ):
        # The ranked visit inbox for one error mode over the bucket, worst-first, plus the
        # window's motion_only_spans (so the missed tab is marked unreliable rather than
        # reassuringly empty across a motion-only span). The oracle is validated here
        # (400); the MODE is validated by the store alone (ValueError → 400), so the set
        # of valid modes has a single source — mirroring /api/frames' disagree handling.
        # ``conflict`` mode ignores the oracle, but it is still validated for a uniform
        # contract (the default "yolo" is valid, so conflict works without naming one).
        if oracle not in ANALYZER_NAMES:
            raise HTTPException(
                status_code=400,
                detail=f"unknown oracle {oracle!r}; known: {ANALYZER_NAMES}",
            )
        _validate_bounds(since_id, until_id)
        try:
            visits = store.visits(since_id, until_id, oracle, mode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {
            "visits": visits,
            "motion_only_spans": store.motion_only_spans(since_id, until_id),
        }

    @app.get("/api/events")
    def api_events(
        since_id: "int | None" = Query(default=None),
        until_id: "int | None" = Query(default=None),
        min_frames: int = Query(default=1),
        limit: int = Query(default=_EVENTS_PAGE),
    ):
        # The user-facing, oracle-free activity feed: motion frames clustered into
        # "what happened at the door" events, newest-first (see the activity-page
        # spec). Contrast /api/visits, which is oracle-driven and tuning-focused
        # (missed/false/conflict against a YOLO/BSUV sweep) — this needs no sweep
        # and is populated the moment any frames are collected. No motion_only_spans
        # caveat: this page WANTS motion frames, so motion-only capture doesn't
        # degrade it. The date filter is resolved to since_id/until_id client-side
        # via /api/frames/resolve, the same scope every windowed read takes.
        #
        # `limit` is ONE PAGE of the feed. Paging is keyset, not offset: a client walks
        # older by re-requesting with `until_id` = (oldest loaded event's start_id - 1),
        # so page N costs the same as page 1 — measured equal at 1.5M frames — and pages
        # can never overlap or skip an event. `truncated` says whether older events exist
        # beyond the page, which is what tells a client there is another page to fetch.
        _validate_bounds(since_id, until_id)
        # min_frames and limit are both clamped inside Store.events (the single source of
        # truth for those clamps), so the route passes them straight through.
        #
        # `with_labels=True` is this route ONLY (see Store.events): it adds the per-event
        # `labelled` flag the user app's "Skip done" nav reads, and `cats_overview` /
        # `door_stats` reuse the same feed without paying a per-span read for it. Not a query
        # param: the field is small, the admin SPA ignores an unread key, and a client that
        # asked for the feed WITHOUT it could not tell the missing key from an older
        # backend's — which is exactly how the user page detects that gap.
        #
        # `with_alarms=True` likewise (user-visit-alarm-mark spec): each event's `alarms`,
        # the foreign-cat alarm episodes that visit set off. The user page marks the card
        # and adds an Alarm line to the player; admin's feed ignores the key (its Start card
        # is the alarm view). `with_direction=True`: the arrow on one of our cats' visits.
        return store.events(
            since_id, until_id, min_frames=min_frames, limit=limit,
            with_labels=True, with_alarms=True, with_direction=True,
        )

    @app.get("/api/events/stream")
    async def api_events_stream(request: Request):
        # Server-Sent Events: push a lightweight "the feed changed" nudge so a pinned
        # dashboard updates in near-real-time without every client polling. We send only
        # a signal, not payloads — the client re-fetches /api/events on it, reusing its
        # existing render path. The signal is Store.activity_signal() (motion-scoped, so
        # continuous frame capture doesn't fire it every tick). Sampling and store reads
        # run in the threadpool so the sync SQLite store never blocks the event loop;
        # heartbeat comments keep the connection alive and a dropped client detectable
        # through quiet periods.
        async def gen():
            # An initial comment flushes headers so EventSource fires `open` promptly.
            yield ": connected\n\n"
            last = None
            ticks = 0
            while True:
                if await request.is_disconnected():
                    break
                try:
                    sig = await run_in_threadpool(store.activity_signal)
                except Exception:
                    # Store closing / transient read error — end the stream; the
                    # browser's EventSource reconnects on its own.
                    break
                # Every signal field must be IN this tuple — a field returned in the dict
                # but left out here nudges nothing. `alarm_rev` moves when an alarm episode
                # opens or closes, so the feed's alarm mark appears and its "Sounding now"
                # goes stale-free without a manual reload.
                key = (sig["motion_id"], sig["ident_rev"], sig["model_id"], sig["alarm_rev"])
                if last is not None and key != last:
                    # Only push on a CHANGE after connect — the client already fetched
                    # on load, so the first sample just establishes the baseline.
                    yield "event: activity\ndata: 1\n\n"
                    ticks = 0
                else:
                    ticks += 1
                    if ticks % _SSE_HEARTBEAT_TICKS == 0:
                        yield ": ping\n\n"
                last = key
                await asyncio.sleep(_SSE_POLL_SECONDS)

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",  # tell any reverse proxy not to buffer the stream
            },
        )

    @app.get("/api/door-stats")
    def api_door_stats():
        # The user dashboard's Visits page: per-cat and household visit counts over the
        # trailing 6 h and 24 h (see the Visits-page spec). Named `door-stats` rather than
        # `/api/stats` (taken — the store summary) or something under `/api/visits` (taken
        # — the oracle-driven TUNING read, which this is not): "visits" already means two
        # things here, so the route avoids the word.
        #
        # The day/night split takes the same gate as the tuning split and
        # /api/label/regime-coverage: with no location or no astral it reports
        # `available: False` + a reason and the store leaves every day/night None, rather
        # than guessing a boundary and returning confidently-wrong columns.
        is_night, split = _door_stats_split()
        result = store.door_stats(hours=_DOOR_STATS_HOURS, is_night=is_night)
        result["split"] = split
        return result

    def _door_stats_split():
        # `(is_night | None, split)` for the Visits page and its per-cat daily chart, so
        # the two can never gate the day/night split differently: with no location or no
        # astral, `available: False` + a reason and no classifier (every day/night None).
        coords = store.get_location()
        if coords is None:
            return None, {"available": False, "reason": "location_unset"}
        if not astral_available():
            return None, {"available": False, "reason": "astral_unavailable"}
        lat, lon = coords
        return night_classifier(lat, lon), {
            "available": True, "location": {"latitude": lat, "longitude": lon},
        }

    # The per-cat daily chart's count cache: ONE entry, the newest count, keyed on what it
    # was counted under — (local date, active model id, threshold). The lock makes it
    # single-flight: a request arriving while a count runs waits for that count and is
    # then served from it, rather than starting a second walk.
    daily_cache: "dict" = {"key": None, "at": 0.0, "counts": None, "split": None}
    daily_lock = threading.Lock()

    @app.get("/api/door-stats/daily")
    def api_door_stats_daily():
        # The user app's per-cat daily chart (`#visits/<cat_id>`; see the
        # user-cat-daily-visits-chart spec): every cat's visits per local day over the
        # last 90 days. No parameters — the client asks for one cat and one window by
        # slicing this, so every cat and every window is served by one count.
        #
        # What is cached is the COUNTS plus the `split` they were counted with, together:
        # a location set inside the ten minutes must never pair `available: true` with
        # day/night columns counted without it. The RECORDING half (which days the store
        # holds) is recomputed on every request — it is cheap, and a Clear or an eviction
        # must show at once — and merged by date.
        #
        # Deliberately NOT refreshed by the SSE nudge (the page ignores it): a nudge lands
        # every few seconds while a cat lingers, and an expired cache would make each one a
        # 90-day walk on the shared write connection (the CHANGELOG 354 concern, multiplied).
        now_ms = int(time.time() * 1000)
        with daily_lock:
            model = store.active_model()
            key = (
                Store.local_date(now_ms),
                model["id"] if model else None,
                model["threshold"] if model else None,
            )
            fresh = (
                daily_cache["counts"] is not None
                and daily_cache["key"] == key
                and time.monotonic() - daily_cache["at"] < _DAILY_CACHE_TTL_S
            )
            if not fresh:
                is_night, split = _door_stats_split()
                counts = store.daily_visit_counts(
                    days=_DAILY_VISITS_DAYS, is_night=is_night, now_ms=now_ms
                )
                model_out = counts["model"]
                # Keyed on what the count ACTUALLY read (its own model + threshold), not
                # on the pre-read above: a promotion landing mid-walk then files the
                # entry under the new model rather than mislabelling it as the old one's.
                daily_cache.update(
                    key=(
                        Store.local_date(counts["generated_ts"]),
                        model_out["id"] if model_out else None,
                        counts["threshold"],
                    ),
                    at=time.monotonic(),
                    counts=counts,
                    split=split,
                )
            counts = daily_cache["counts"]
            split = daily_cache["split"]
        recording = store.daily_recording(days=_DAILY_VISITS_DAYS, now_ms=now_ms)
        result = store.merge_daily(counts, recording)
        result["split"] = split
        return result

    @app.post("/api/collector/start")
    def api_collector_start():
        # The manager owns idempotency/thread-replacement; the route just toggles and
        # reports the resulting state so the UI badge follows the truth. Persist the
        # collector-running INTENT here (not in the manager) so it is written only on an
        # operator-initiated start — never by the process-exit shutdown hook, which calls
        # the bare stop() — letting the Start-page Resume prompt distinguish "was
        # collecting when the process died" from "operator stopped it" (see the spec's
        # Persistence section).
        collector_manager.start()
        store.set_setting("collector_running", "1")
        return {"running": collector_manager.running}

    @app.post("/api/collector/stop")
    def api_collector_stop():
        # Symmetric to start: clear the persisted intent on an operator stop so a later
        # launch does NOT offer Resume. The shutdown hook deliberately does not come
        # through here — it calls collector_manager.stop() directly, leaving the intent
        # untouched so a mid-run restart still surfaces Resume.
        collector_manager.stop()
        store.set_setting("collector_running", "0")
        return {"running": collector_manager.running}

    @app.post("/api/collector/motion-only")
    def api_collector_motion_only(req: CollectorMotionOnlyRequest):
        # Flip motion-only capture at runtime. The manager records the mode-change
        # boundary (only on a real flip) and persists the setting; the route just reports
        # the resulting flag. Missed cats become unmeasurable while this is on — the UI
        # labels that caveat and shades any overlapping window (see Motion-only spans).
        collector_manager.set_motion_only(bool(req.motion_only))
        return {"motion_only": collector_manager.current_motion_only}

    @app.post("/api/stage")
    def api_stage(req: StageRequest):
        # Set the operating stage — the single intent that replaced the hand-assembled
        # motion_only / yolo_oracle / live_identify switch trio (see
        # docs/specs/2026-08-02-operating-stages.md).
        #
        # ORDER IS LOAD-BEARING. Capture mode goes through the collector manager, NOT a
        # direct set_setting: that method is what records the `mode_changes` boundary row
        # (and only on a real flip), which is what `motion_only_spans` later reconstructs
        # the "misses unmeasurable" windows from. Persisting the stage without it would
        # silently lose that boundary and make a motion-only window read as measurable.
        #
        # The detection worker needs NO call here: it reads its coverage from a live
        # per-tick getter, so this flip is picked up on its next tick with its watermark
        # intact. Driving it by stop/start would re-seed that watermark to the horizon and
        # discard whatever tail it had not yet drained.
        if req.stage not in STAGES:
            raise HTTPException(status_code=400, detail=f"stage must be one of {list(STAGES)}")
        collector_manager.set_motion_only(not stage_keeps_all_frames(req.stage))
        store.set_stage(req.stage)
        return {
            "stage": store.get_stage(),
            "motion_only": collector_manager.current_motion_only,
        }

    # --- Foreign-cat alarm (docs/specs/2026-11-01-foreign-cat-alarm.md) ----------------
    #
    # The compute's Off/On switch, its readiness (the Pi's speaker through the same edge
    # client the collector uses, the calibrated gallery, whether it is sounding now), test
    # plays, and the alarm log. The decision itself runs in the live-naming worker.

    def _deterrent_pi() -> dict:
        # The Pi's speaker readiness via GET /api/sound, with the short sound timeout so an
        # unreachable Pi costs this poll ~1 s, not 10. Never raises: what failed is the
        # answer, because the card must never read On over a Pi that will refuse every play.
        if client is None or not hasattr(client, "get_sound"):
            return {"reachable": False, "error": "no Pi connection configured (CAT_PI_URL)"}
        try:
            snap = client.get_sound()
        except Exception as exc:  # noqa: BLE001 - EdgeUnavailable and anything transport-shaped
            return {"reachable": False, "error": str(exc) or exc.__class__.__name__}
        return {
            "reachable": True,
            "available": bool(snap.get("available")),
            "enabled": bool(snap.get("enabled")),
            "sounds": snap.get("sounds") or [],
            "playing": snap.get("playing"),
            "last_error": snap.get("last_error"),
            "lock": _deterrent_lock(),
        }

    def _deterrent_lock() -> dict:
        # Whether the alarm can release the drop mechanism. Asked only of a Pi that just answered, so an
        # unreachable one still costs a single timeout. A Pi older than the lock answers 404.
        try:
            snap = client.get_lock()
        except Exception as exc:  # noqa: BLE001 - EdgeUnavailable, or a client without a lock
            return {"available": False, "error": str(exc) or exc.__class__.__name__}
        return {k: snap.get(k) for k in ("available", "locked", "lock_in_s", "pc_allowed", "error")}

    @app.get("/api/deterrent")
    def api_deterrent():
        # Everything the admin card's readiness line needs, in one poll.
        model = store.active_model()
        alarm_status = getattr(live_identify_manager, "alarm_status", None)
        return {
            "mode": deterrent.get_mode(store),
            "calibrated": deterrent.is_calibrated(model),
            "model": (
                None if model is None else {"id": model["id"], "threshold": model["threshold"]}
            ),
            "worker_running": live_identify_manager.running,
            "pi": _deterrent_pi(),
            "alarm": alarm_status() if callable(alarm_status) else None,
        }

    @app.post("/api/deterrent")
    def api_deterrent_set(req: DeterrentModeRequest):
        # The switch. Persisted; the worker reads it each tick, so an Off ends a sounding
        # episode (switched_off) within about a second, and an On is picked up within one
        # plain interval.
        if req.mode not in deterrent.MODES:
            raise HTTPException(status_code=400, detail=f"mode must be one of {list(deterrent.MODES)}")
        deterrent.set_mode(store, req.mode)
        return {"mode": deterrent.get_mode(store)}

    @app.post("/api/deterrent/test")
    def api_deterrent_test(req: DeterrentTestRequest):
        # Play one clip now, in either mode — a test is deliberate. It still honours the
        # Pi's refusals, and writes a `test` row either way, so the log proves the whole
        # compute -> Pi path (or says where it broke).
        if req.sound not in deterrent.CLIPS:
            raise HTTPException(status_code=400, detail=f"sound must be one of {list(deterrent.CLIPS)}")
        return deterrent.play_test_clip(store, client, req.sound, int(time.time() * 1000))

    @app.post("/api/deterrent/test-alarm")
    def api_deterrent_test_alarm():
        # One clip AND the drop mechanism, as a real alarm would, in either mode. Refused
        # while a real alarm sounds: the two would both be commanding the mechanism.
        alarm_status = getattr(live_identify_manager, "alarm_status", None)
        if callable(alarm_status) and alarm_status()["sounding"]:
            raise HTTPException(status_code=409, detail="a real alarm is sounding")
        return deterrent.play_test_alarm(store, client, int(time.time() * 1000))

    @app.get("/api/deterrent/log")
    def api_deterrent_log(limit: int = Query(20, ge=1, le=100)):
        # The newest alarm rows, each with its deciding frame resolved on the
        # (frame_id, recv_ts) pair — `frame_live` false means gone, never someone else's.
        return {"actions": store.list_actions(limit)}

    @app.post("/api/live-identify/start")
    def api_live_identify_start():
        # Turn on live naming of new Activity visits. The manager owns
        # idempotency/thread-replacement and persists the on/off intent itself (unlike
        # the collector, whose intent the route persists), so the route just toggles and
        # reports the resulting state for the Activity page's badge to follow.
        live_identify_manager.start()
        return {"running": live_identify_manager.running}

    @app.post("/api/live-identify/stop")
    def api_live_identify_stop():
        # Symmetric to start: stop the worker and report the resulting (stopped) state.
        live_identify_manager.stop()
        return {"running": live_identify_manager.running}

    @app.post("/api/yolo-oracle/start")
    def api_yolo_oracle_start():
        # Turn on continuous full-coverage yolo-serial sweeping of the tail, so motion-gate
        # scorecards find their oracle coverage already computed. Like live-identify, the
        # manager owns idempotency/thread-replacement and persists its own intent, so the
        # route just toggles and reports. Not rejected in motion-only capture mode: the intent
        # is legitimate and the tick simply idles until capture returns to keep-all.
        yolo_oracle_manager.start()
        return {"running": yolo_oracle_manager.running}

    @app.post("/api/yolo-oracle/stop")
    def api_yolo_oracle_stop():
        # Symmetric to start: stop the worker and report the resulting (stopped) state.
        yolo_oracle_manager.stop()
        return {"running": yolo_oracle_manager.running}

    @app.post("/api/analysis/run")
    def api_analysis_run(req: AnalysisRunRequest):
        # Validate the name before touching anything: an unknown analyzer is a
        # client mistake (400), not a 500 out of the store/registry.
        if req.analyzer not in ANALYZER_NAMES:
            raise HTTPException(
                status_code=400,
                detail=f"unknown analyzer {req.analyzer!r}; known: {ANALYZER_NAMES}",
            )
        _validate_bounds(req.since_id, req.until_id)
        try:
            # enqueue_named resolves the backend AND calls ensure_available()
            # synchronously (both while the HTTP handler is still on the stack), so a bad
            # name surfaces as ValueError (→ 400) and a backend with missing optional
            # deps/hardware as ImportError (→ 503 with the install hint) — instead of
            # vanishing into the worker as a delayed status().error. There is no
            # busy-refusal anymore: a second request ENQUEUES (position ≥ 1) rather than
            # 409ing — the queue drains serially. reanalyze rides into the worker, where
            # the verdict clear happens only after a successful prepare() (see
            # run_analysis), so a deps-missing run can't wipe verdicts with no
            # replacement. since_id/until_id scope the sweep to a group's window (None =
            # whole store).
            result = analysis_manager.enqueue_named(
                store,
                req.analyzer,
                reanalyze=req.reanalyze,
                since_id=req.since_id,
                until_id=req.until_id,
                motion_only=req.motion_only,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except ImportError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        # BSUV (windowed) verdicts are unreliable across a motion-only span's multi-minute
        # gaps; warn at enqueue over an overlapping bucket so the UI can flag the resulting
        # scorecard rather than present it as clean. YOLO is per-frame → never flagged.
        overlap = (
            bool(store.motion_only_spans(req.since_id, req.until_id))
            if req.analyzer in _WINDOWED_ORACLES
            else False
        )
        return {**result, "motion_only_overlap": overlap}

    @app.post("/api/analysis/cancel")
    def api_analysis_cancel():
        # Cancel the RUNNING job → the worker's finally records it "canceled" and promotes
        # the next pending job. Idempotent: a no-op when idle (cancel() only sets
        # stop_event under the lock while running — it does NOT arm a future job).
        analysis_manager.cancel()
        return analysis_manager.status()

    @app.post("/api/analysis/cancel/{job_id}")
    def api_analysis_cancel_job(job_id: int):
        # Per-row Cancel (the queue-view column's rightmost button): cancel by the job's
        # stable id — the RUNNING job (stop_event, then the next pending promotes) or a
        # specific PENDING job (dropped from the deque). A stale/unknown id is a no-op, so a
        # double-click or a click on a row that just finished is harmless.
        analysis_manager.cancel_job(job_id)
        return analysis_manager.status()

    @app.post("/api/analysis/queue/clear")
    def api_analysis_queue_clear():
        # Drop every PENDING job; the running job finishes normally then, finding an empty
        # deque, promotes nothing and the manager goes idle. "Clear the queue."
        analysis_manager.clear_pending()
        return analysis_manager.status()

    @app.post("/api/analysis/queue/stop-all")
    def api_analysis_queue_stop_all():
        # Clear pending AND cancel the running job, atomically under the manager lock so
        # no pending job is promoted between the two — the unsurprising "stop everything".
        analysis_manager.stop_all()
        return analysis_manager.status()

    @app.get("/api/analysis/status")
    def api_analysis_status():
        # Job state + per-oracle coverage (analyzed/present). The coverage
        # DENOMINATOR (the store's frame count) is deliberately NOT recomputed here:
        # the UI already polls it via /api/stats, so duplicating the frames COUNT(*)
        # on this hot 4 s poll would only contend with ingest for information the UI
        # already has.
        return {
            **analysis_manager.status(),
            "summaries": {name: store.analysis_summary(name) for name in ANALYZER_NAMES},
        }

    @app.get("/api/analysis/coverage")
    def api_analysis_coverage(
        since_id: "int | None" = Query(default=None),
        until_id: "int | None" = Query(default=None),
    ):
        # Per-oracle verdict coverage scoped to the SELECTED bucket's window, so the Motion
        # view shows what a scoped sweep will actually cover ("0/356 analyzed in this
        # bucket") instead of the whole-store counts /api/analysis/status carries. ``total``
        # is the window's frame count (shared across oracles — an enqueue sweeps the same
        # frames whichever oracle); analyzed/present are per oracle. Both bounds absent =
        # whole store.
        #
        # ``slots`` additionally reports the two MOG2 re-run slots (baseline /
        # candidate). They are NOT oracles, so they stay out of ``oracles`` /
        # ANALYZER_NAMES — a tuning UI reads them to show how much of the window each
        # re-run has covered without them leaking into oracle-selection paths.
        _validate_bounds(since_id, until_id)
        cov = {name: store.analysis_coverage(name, since_id, until_id) for name in ANALYZER_NAMES}
        total = next(iter(cov.values()))["total"] if cov else store.count_in_range(since_id, until_id)
        # LIGHTING_ANALYZER rides in `slots` for the same reason the MOG2 slots do:
        # it is a non-registered analyzer whose window coverage the tuning UI shows,
        # and putting it in `oracles` would imply it is ground truth about cats.
        slots = {
            name: store.analysis_coverage(name, since_id, until_id)
            for name in (*_MOG2_SLOTS, LIGHTING_ANALYZER)
        }
        return {
            "total": total,
            "oracles": {name: {"analyzed": c["analyzed"], "present": c["present"]} for name, c in cov.items()},
            "slots": {name: {"analyzed": c["analyzed"], "present": c["present"]} for name, c in slots.items()},
        }

    @app.get("/api/tuning/calendar")
    def api_tuning_calendar(
        since_ts: int = Query(...),
        until_ts: int = Query(...),
        tz_offset_ms: int = Query(default=0),
    ):
        # Per-local-day aggregates for the Motion-tuning calendar/day-picker (the last
        # 4 weeks): frame count, motion-event count, and per-analyzer sweep coverage,
        # bucketed by the BROWSER-supplied tz offset (a fixed offset, so a DST switch
        # inside the window can misplace frames within ~1 h of a midnight — fine for an
        # overview). One `days` row per day that has frames; the UI lays them into a
        # Monday-first grid and empty days are simply absent. On-demand (calendar load +
        # post-sweep refresh), never polled — the coverage pass is bounded by how much
        # of the window has actually been swept.
        if not (0 <= since_ts < until_ts <= _MAX_EPOCH_MS):
            raise HTTPException(status_code=422, detail="since_ts/until_ts out of range")
        if until_ts - since_ts > _CALENDAR_MAX_SPAN_MS:
            raise HTTPException(status_code=422, detail="requested span too large")
        if abs(tz_offset_ms) > _MAX_TZ_OFFSET_MS:
            raise HTTPException(status_code=422, detail="tz_offset_ms out of range")
        rows = store.tuning_calendar(since_ts, until_ts, tz_offset_ms, _CALENDAR_ANALYZERS)

        def shape(r):
            a = r["analyzed"]
            return {
                "day_ms": r["day_ms"],
                "since_id": r["since_id"],
                "until_id": r["until_id"],
                "frames": r["frames"],
                "events": r["events"],
                "yolo": a.get("yolo-serial", 0),
                "baseline": a.get(_BASELINE_SLOT, 0),
                "candidate": a.get(_CANDIDATE_SLOT, 0),
                "lighting": a.get(LIGHTING_ANALYZER, 0),
            }

        return {"days": [shape(r) for r in rows]}

    # --- Corruption review (the corrupt-frame guard's calibration page) -------------
    #
    # A SIBLING surface to /api/analysis, NOT gated by ANALYZER_NAMES: corruption is a
    # non-registered analyzer (it isn't gate ground-truth about cats/motion), so it must
    # never be selectable in the scorecard/disagreement/oracle-coverage paths. Its own
    # routes below own the sweep enqueue and the range feed. See the corruption-review
    # spec and compute/analysis/corruption.py.

    @app.post("/api/corruption/run")
    def api_corruption_run(req: CorruptionRunRequest):
        # Enqueue a corruption sweep over the resolved range, mirroring the Activity
        # "Analyze" backfill (reanalyze + motion_only + scope) but on a directly-built
        # CorruptionAnalyzer() instead of a registry name — so no ANALYZER_NAMES gate.
        # enqueue_analyzer runs ensure_available() synchronously (a no-op here: numpy is
        # a base dep), and reanalyze's verdict clear happens in the worker only after a
        # successful prepare (see run_analysis). A second run ENQUEUES behind any active
        # sweep on the shared queue (no busy-refusal); progress shows on the Sweeps page.
        _validate_bounds(req.since_id, req.until_id)
        try:
            result = analysis_manager.enqueue_analyzer(
                store,
                CorruptionAnalyzer(),
                reanalyze=req.reanalyze,
                since_id=req.since_id,
                until_id=req.until_id,
                motion_only=req.motion_only,
            )
        except ImportError as exc:  # defensive: the guard needs no optional deps
            raise HTTPException(status_code=503, detail=str(exc))
        return result

    @app.get("/api/corruption")
    def api_corruption(
        filter: str = Query(default="all"),
        cursor: "str | None" = Query(default=None),
        limit: int = Query(default=_DEFAULT_LIMIT),
        since_id: "int | None" = Query(default=None),
        until_id: "int | None" = Query(default=None),
    ):
        # The range feed + header readout. The feed is keyset-paged (opaque cursor, like
        # /api/frames) and joins each frame to its corruption verdict + cat-oracle verdict,
        # filtered by all / corrupt / corrupt-and-cat (a bad filter → 400 from the store).
        # The readout carries: corruption coverage (total/analyzed/present in the window —
        # the count + rate), the staleness count (verdicts whose stamped thresholds predate
        # a constant change → "re-sweep"), and cat coverage so the UI can flag an un-swept
        # range rather than read an empty danger set as "safe".
        limit = max(1, min(limit, _MAX_LIMIT))
        _validate_bounds(since_id, until_id)
        try:
            rows, next_cursor = store.corruption_feed(filter, cursor, limit, since_id, until_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {
            "frames": rows,
            "next_cursor": next_cursor,
            "coverage": store.analysis_coverage("corruption", since_id, until_id),
            "stale": store.corruption_staleness(since_id, until_id),
            "cat_coverage": store.cat_coverage(since_id, until_id),
        }

    # --- Day/night lighting flag (docs/specs/2026-07-27-lighting-flag.md) -----------
    #
    # A NON-registered sweep (like corruption) recording a continuous COLOURFULNESS
    # statistic per frame, plus the read-time threshold that turns it into a day/night
    # label. The split lets the sweep run before the NoIR camera is fitted and be
    # calibrated afterwards from the recorded distribution — no re-sweep.

    @app.post("/api/lighting/run")
    def api_lighting_run(req: LightingRunRequest):
        # Same shape as the corruption sweep: a directly-built analyzer, so no
        # ANALYZER_NAMES gate; enqueues behind any active sweep on the shared serial
        # queue. ensure_available() is a no-op (cv2/numpy are base deps), so the 503
        # arm below is defensive only.
        _validate_bounds(req.since_id, req.until_id)
        try:
            result = analysis_manager.enqueue_analyzer(
                store,
                LightingAnalyzer(),
                reanalyze=req.reanalyze,
                since_id=req.since_id,
                until_id=req.until_id,
                motion_only=req.motion_only,
            )
        except ImportError as exc:  # defensive: the measure needs no optional deps
            raise HTTPException(status_code=503, detail=str(exc))
        return result

    @app.get("/api/lighting")
    def api_lighting(
        since_id: "int | None" = Query(default=None),
        until_id: "int | None" = Query(default=None),
    ):
        # The card's whole readout in one call: the current cutoff, how much of the
        # window has been swept, and the distribution to pick a cutoff FROM. The
        # histogram is what makes "calibrate later" actionable — two separated modes
        # means IR-night is distinguishable, and where they part is the threshold.
        _validate_bounds(since_id, until_id)
        threshold = store.get_lighting_threshold()
        return {
            "threshold": threshold,
            "calibrated": threshold is not None,
            "version": lighting_version(),
            "coverage": store.analysis_coverage(LIGHTING_ANALYZER, since_id, until_id),
            "histogram": store.lighting_histogram(since_id, until_id),
            # Rows measured under an older formula. Without this the version stamp is
            # write-only, and a post-bump histogram silently mixes two distributions —
            # so the operator would calibrate against humps that are a version
            # artefact. Mirrors the corruption page's stale count.
            "stale": store.lighting_staleness(since_id, until_id),
        }

    @app.post("/api/lighting")
    def api_lighting_set(req: LightingThresholdRequest):
        # `threshold: null` CLEARS the cutoff back to uncalibrated — a real operation,
        # not a no-op (a pre-NoIR cutoff is wrong for the new sensor). Range/NaN
        # validation is pydantic's, surfacing as a 422 before this body runs.
        store.set_lighting_threshold(req.threshold)
        return {"threshold": req.threshold, "calibrated": req.threshold is not None}

    # --- Edge-config proxy + offline MOG2 tuning (motion-gate-diagnostic spec) ------
    #
    # Kept SIBLING to /api/analysis/* on purpose: the /api/analysis oracles are fixed
    # ground-truth references, while these run the Pi's own (parameterized, slotted)
    # MOG2 gate offline for tuning. A separate surface keeps the oracle machinery clean
    # (see the spec's "The tuning flow & endpoints"). ``client`` here is the collector's
    # edge client (the same handle the collector streams from); a None client — a test
    # app with no edge — degrades to the hardcoded defaults.

    @app.get("/api/edge/config")
    def api_edge_config():
        # Read-only proxy of the Pi's six motion params, so the UI can seed a baseline
        # re-run from the live settings. Never writes to the Pi. Unreachable edge /
        # no client -> the defaults, tagged so the UI shows they aren't the Pi's.
        source, params = _edge_config_params(client)
        return {"source": source, "params": params}

    # --- Location setting (admin-next P1; gates the P2 day/night split) -------------
    #
    # Compute-side lat/lon, persisted in the same settings KV as every other flag
    # (Store.get_location/set_location). Read contract: {latitude, longitude, source}
    # where source is "manual" (operator POST), "edge" (seeded once from the Pi's
    # night-light config on a prior GET), or null (never configured AND the edge is
    # unreachable/unset) — NEVER a silent (0, 0) default. The day/night split (P2)
    # is expected to treat a null location as "unavailable, prompt to set it".

    @app.get("/api/location")
    def api_location():
        loc = store.get_location_with_source()
        if loc is not None:
            lat, lon, source = loc
            # Coords + source come from ONE locked read, so a concurrent set_location
            # can't pair a stale coordinate with a fresh source label. "manual" is a
            # defensive fallback for an old/hand-edited store missing the source key.
            return {"latitude": lat, "longitude": lon, "source": source or "manual"}
        # Unset: try the one-time seed from the edge's night-light config. Only
        # persisted on success, so an unreachable edge is retried on the next GET
        # rather than latching an empty result — and a genuine "not configured on
        # the Pi either" (see _location_from_edge_night_light) leaves it unset.
        seeded = _location_from_edge_night_light(client)
        if seeded is None:
            return {"latitude": None, "longitude": None, "source": None}
        lat, lon = seeded
        store.set_location(lat, lon, source="edge")
        return {"latitude": lat, "longitude": lon, "source": "edge"}

    @app.post("/api/location")
    def api_location_set(req: LocationRequest):
        # Range validation already happened in LocationRequest (Field bounds -> 422);
        # a manual set always wins over — and overwrites — a prior edge-seeded value.
        store.set_location(req.latitude, req.longitude)
        return {"latitude": req.latitude, "longitude": req.longitude, "source": "manual"}

    @app.post("/api/tuning/rerun")
    def api_tuning_rerun(req: TuningRerunRequest):
        # Validate slot + params FIRST (400) — a client mistake, before touching the
        # manager — mirroring /api/analysis/run's name-before-enqueue ordering. Bad params
        # (missing/ill-typed) and a bad slot both surface as ValueError -> 400.
        try:
            params = _motion_params_from(req.params)
            analyzer = MogAnalyzer(params, req.slot)
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        _validate_bounds(req.since_id, req.until_id)
        try:
            # reanalyze=True: a re-run always re-verdicts its whole slot with the new
            # params (the clear happens in the worker only after a successful prepare, so
            # a cv2-missing run can't wipe a prior slot). enqueue_analyzer runs
            # ensure_available() synchronously, so a missing/broken OpenCV surfaces HERE
            # as ImportError (→ 503) instead of a delayed status().error. No busy-refusal:
            # a re-run ENQUEUES behind any running sweep (position ≥ 1) rather than
            # 409ing, so interactive tuning re-runs queue on the one GPU. A re-run with
            # DIFFERENT params over the same window is NOT a dedup (that is the tune
            # loop); an identical same-params re-run is dropped. since_id/until_id scope
            # the re-run to a group's window (None = whole store).
            result = analysis_manager.enqueue_analyzer(
                store, analyzer, reanalyze=True, since_id=req.since_id, until_id=req.until_id
            )
        except ImportError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        # A MOG2 re-run is windowed/stateful like BSUV, so it too is unreliable across a
        # motion-only span — flag an overlapping window at enqueue (mog2 is always
        # windowed, so unlike /api/analysis/run there is no per-oracle guard here).
        overlap = bool(store.motion_only_spans(req.since_id, req.until_id))
        return {**result, "motion_only_overlap": overlap}

    @app.get("/api/tuning/compare")
    def api_tuning_compare(
        oracle: str = Query(default="yolo"),
        oracle_floor: float = Query(default=0.30),
        since_id: "int | None" = Query(default=None),
        until_id: "int | None" = Query(default=None),
        split: bool = Query(default=False),
        missed: bool = Query(default=False),
        regime: "str | None" = Query(default=None),
    ):
        # The oracle is the fixed ground truth both scorecards score against; only a
        # registered one is valid (400 otherwise — the same gate /api/frames uses).
        if oracle not in ANALYZER_NAMES:
            raise HTTPException(
                status_code=400,
                detail=f"unknown oracle {oracle!r}; known: {ANALYZER_NAMES}",
            )
        # `regime` SCOPES all three cards to one lighting state (the All/Day/Night
        # selector) instead of reporting both side by side, so the headline visit
        # recall reflects the regime being tuned. It needs the same day/night
        # classifier the split does, so it implies `split` — asking to score only
        # night without a way to tell night from day is incoherent, and the 400 below
        # covers the case where that classifier turns out to be unavailable.
        if regime is not None and regime not in ("day", "night"):
            raise HTTPException(
                status_code=400,
                detail=f"regime must be 'day' or 'night', got {regime!r}",
            )
        split = split or regime is not None
        # oracle_floor re-slices "present" to verdicts at or above this confidence,
        # dropping the low-conf phantom detections that inflate visit/miss counts.
        # Both oracle scores (YOLO confidence, BSUV foreground fraction) live in
        # [0, 1]; default 0.30 excludes the phantoms out of the box, 0 disables it.
        if not (0.0 <= oracle_floor <= 1.0):
            raise HTTPException(
                status_code=400,
                detail=f"oracle_floor must be in [0, 1], got {oracle_floor}",
            )
        _validate_bounds(since_id, until_id)
        # Area-bucket thresholds are per-source: each scorecard buckets its misses by
        # the params THAT source ran with. Live -> the Pi's current config; a slot ->
        # the params stored in its analysis.detail, falling back to the edge config.
        _source, edge_params = _edge_config_params(client)

        # Scope: when a group's bounds are present, all four columns (live / baseline /
        # candidate / oracle) score the SAME window so the denominators match. The
        # warm-up prefix drop then depends on how well the window was primed. A scoped
        # windowed re-run warm-starts from up to _WARMUP_FRAMES frames immediately BEFORE
        # the window (recent_before(since_id, N)):
        #  - If at least that many precede it, the model enters fully warm → drop NOTHING
        #    (warmup=0); dropping would discard the very frames you selected to study.
        #  - If FEWER precede it (a window at/near the store's oldest frame — the extreme
        #    being since_id absent, i.e. the window starts at the very beginning), the
        #    model entered under-primed, so drop only the still-adapting shortfall
        #    (_WARMUP_FRAMES - available), matching what an unscoped cold-start drops.
        # Unscoped (both None): the full _WARMUP_FRAMES, exactly as today.
        scoped = since_id is not None or until_id is not None
        if not scoped or since_id is None:
            warmup = _WARMUP_FRAMES
        else:
            # Frames strictly before the window are what a scoped re-run primed from
            # (capped at _WARMUP_FRAMES by recent_before's LIMIT); drop only the shortfall.
            # Counted no further than that cap: the shortfall saturates at _WARMUP_FRAMES,
            # so an exact count would scan from id 1 to a recent window for nothing.
            pre_window = store.count_before_capped(since_id - 1, _WARMUP_FRAMES)
            warmup = max(0, _WARMUP_FRAMES - pre_window)

        # Optional day/night split (admin-next P2). It is per-visit visit-recall, so
        # the classifier rides into every gate_scorecard call (each buckets its OWN
        # visits by their first present frame's recv_ts). ``is_night`` stays None —
        # and the output byte-identical — unless split was asked for AND a location
        # is configured AND astral can compute sun times. We never guess a boundary:
        # an unset location or an unavailable astral reports the split unavailable
        # with a reason rather than a confidently-wrong Day/Night column.
        is_night = None
        split_available = False
        split_reason = None
        split_location = None
        if split:
            coords = store.get_location()
            if coords is None:
                split_reason = "location_unset"
            elif not astral_available():
                split_reason = "astral_unavailable"
            else:
                lat, lon = coords
                is_night = night_classifier(lat, lon)
                split_available = True
                split_location = {"latitude": lat, "longitude": lon}

        # A regime ask that can't be honored is a 400, NOT a silent fall-back to the
        # unscoped card: the caller asked for night's numbers, and quietly answering
        # with everything's numbers under a "Night" heading is the worst outcome
        # available. `split_reason` names which half is missing so the UI can fix it.
        if regime is not None and not split_available:
            raise HTTPException(
                status_code=400,
                detail=f"cannot scope to {regime!r}: day/night split unavailable ({split_reason})",
            )

        live = store.gate_scorecard(
            "live",
            oracle,
            warmup=warmup,
            min_area=float(edge_params["min_area"]),
            max_area=float(edge_params["max_area_fraction"]),
            persistence=int(edge_params["persistence"]),
            oracle_floor=oracle_floor,
            since_id=since_id,
            until_id=until_id,
            is_night=is_night,
            missed_visits=missed,
            regime=regime,
        )
        b_min, b_max, b_pers = _slot_thresholds(store, _BASELINE_SLOT, edge_params)
        baseline = store.gate_scorecard(
            _BASELINE_SLOT,
            oracle,
            warmup=warmup,
            min_area=b_min,
            max_area=b_max,
            persistence=b_pers,
            oracle_floor=oracle_floor,
            since_id=since_id,
            until_id=until_id,
            is_night=is_night,
            missed_visits=missed,
            regime=regime,
        )
        c_min, c_max, c_pers = _slot_thresholds(store, _CANDIDATE_SLOT, edge_params)
        candidate = store.gate_scorecard(
            _CANDIDATE_SLOT,
            oracle,
            warmup=warmup,
            min_area=c_min,
            max_area=c_max,
            persistence=c_pers,
            oracle_floor=oracle_floor,
            since_id=since_id,
            until_id=until_id,
            is_night=is_night,
            missed_visits=missed,
            regime=regime,
        )

        # Fidelity is the baseline re-run vs. stored frames.motion — only meaningful
        # once baseline has run; null until then, and scoped to the same window. Deltas
        # need both slots (null if either is unrun).
        fidelity = (
            None if baseline.get("needs_rerun") else store.gate_fidelity(_BASELINE_SLOT, since_id, until_id)
        )
        result = {
            "oracle": oracle,
            "live": live,
            "baseline": baseline,
            "candidate": candidate,
            "fidelity": fidelity,
            "deltas": _compare_deltas(baseline, candidate),
            # The params behind each column, so a UI can show what a scorecard was
            # actually PRODUCED by rather than whatever is currently typed in its param
            # fields — those diverge the moment the operator edits after a re-run.
            # `live` is the Pi's current config (the same dict the buckets above use);
            # a slot is its last re-run's recorded params, or None when it never ran
            # (its scorecard is then `needs_rerun` anyway). All three are in the EDGE
            # vocabulary, so a caller can diff them key-for-key. Additive.
            "params": {
                "live": edge_params,
                "baseline": _slot_params_edge_vocab(store, _BASELINE_SLOT),
                "candidate": _slot_params_edge_vocab(store, _CANDIDATE_SLOT),
            },
        }
        # Split metadata is added ONLY when split was requested, so an unasked call
        # is byte-identical. When asked, ``split_available`` tells the UI whether the
        # per-scorecard ``split`` keys are present; when not, ``split_reason`` says why
        # (``location_unset`` / ``astral_unavailable``) so it can prompt for a fix.
        if split:
            result["split_available"] = split_available
            if split_available:
                result["location"] = split_location
            else:
                result["split_reason"] = split_reason
        # The misses' unmeasurability caveat, attached only alongside the misses
        # themselves (so an unasked call stays byte-identical). Under motion-only
        # capture — or across a cleanup purge span — the non-motion frames a miss
        # LIVES IN were never stored, so a short or empty missed list there is an
        # absence of evidence, not good recall. The same signal /api/visits and
        # /api/timeline already carry, for the same reason.
        if missed:
            result["motion_only_spans"] = store.motion_only_spans(since_id, until_id)
        return result

    # --- Cat-identity annotation tool (roster CRUD + label queue + crops) -----------
    #
    # Label WHO each detected cat is, per visit, over the trustworthy yolo-serial
    # detections already in the store (see the cat-identity annotation-tool spec).
    # The roster (cats) is editable mid-annotation; the queue is virtual (live
    # oracle-present visits minus already-decided ones); a label commit materialises
    # a durable crop per frame THEN records its dataset_items row. Both cats and
    # dataset_items survive eviction/clear — they are the precious hand-made output.

    @app.get("/api/cats")
    def api_cats_list():
        # The whole roster, id-ASC (creation order) so the UI's 1-9 digit binding is
        # stable across a mid-session add; includes retired (active=0) cats.
        return {"cats": store.list_cats()}

    @app.post("/api/cats")
    def api_cats_create(req: CatCreateRequest):
        # A duplicate name is a client-input error (UNIQUE) → 400, the same mapping
        # the rest of the app uses. Returns the created cat.
        try:
            return store.create_cat(req.name, req.is_resident)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.patch("/api/cats/{cat_id}")
    def api_cats_update(cat_id: int, req: CatUpdateRequest):
        # Only the fields the client actually sent are applied (exclude_unset), so a
        # partial PATCH can't blank an omitted column. Empty body / empty name /
        # unknown id / duplicate name all → ValueError → 400.
        try:
            return store.update_cat(cat_id, req.model_dump(exclude_unset=True))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # --- User-dashboard "Cats" view (user-activity-cats spec) -----------------------
    # The roster + live last-seen + an uploadable per-cat avatar. Display-only here
    # (add/rename/retire stays on the admin Annotate page); the one write is setting a
    # cat's photo. Avatars are a file convention (<dataset_root>/avatars/cat_<id>.jpg),
    # not a schema column — the file's presence IS the "manual avatar set" flag.

    _AVATAR_MAX_BYTES = 10 * 1024 * 1024

    @app.get("/api/cats/overview")
    def api_cats_overview():
        # Roster + per-cat last-seen (derived from the same events() feed the Activity
        # view renders). Per cat, avatar_version = the mtime (ms) of the file GET
        # .../avatar would serve (uploaded → labelled crop → none), and has_avatar = one
        # exists. The client stamps the avatar URL with avatar_version, so an unchanged
        # avatar keeps ONE cacheable URL while a replaced one gets a fresh URL that
        # auto-busts — caching (avatars are big) without a stale photo. has_avatar is now
        # derived from real file existence, so a crop row whose file is gone reads false
        # (matching what GET .../avatar would actually 404 on). active_model() read ONCE:
        # has_model = a gallery is promoted; uncalibrated = its threshold is None.
        rows = store.cats_overview()
        for row in rows:
            ver = None
            uploaded = store.avatar_path(row["id"])
            is_uploaded = os.path.isfile(uploaded)
            if is_uploaded:
                ver = int(os.path.getmtime(uploaded) * 1000)
            elif row["has_crop"]:
                crop = store.cat_avatar_crop_path(row["id"])
                if crop and os.path.isfile(crop):
                    ver = int(os.path.getmtime(crop) * 1000)
            row["avatar_version"] = ver
            row["has_avatar"] = ver is not None
            # Distinct from has_avatar, which is also true for the AUTO labelled-crop
            # fallback. Only an uploaded override can be removed, so a UI needs to know
            # which of the two it is showing before offering a delete.
            row["avatar_uploaded"] = is_uploaded
        model = store.active_model()
        return {
            "cats": rows,
            "has_model": model is not None,
            "uncalibrated": model is not None and model["threshold"] is None,
        }

    @app.get("/api/cats/home")
    def api_cats_home():
        # Not part of the overview: Activity and Visits fetch that for photos and should
        # not pay for this walk.
        return store.home_status()

    @app.post("/api/cats/{cat_id}/home")
    def api_cats_home_set(cat_id: int, req: HomeRequest):
        try:
            store.set_home(cat_id, req.state)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc.args[0]))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return next(c for c in store.home_status()["cats"] if c["cat_id"] == cat_id)

    @app.get("/api/cats/{cat_id}/avatar")
    def api_cats_avatar(cat_id: int):
        # Precedence: uploaded file → representative labelled crop → 404 (the client
        # then draws an initial-letter placeholder). Each candidate is isfile-guarded
        # exactly like /media, so a labelled-crop row whose file was removed
        # (relabel/undo) falls through to the next candidate rather than 500ing.
        for candidate in (store.avatar_path(cat_id), store.cat_avatar_crop_path(cat_id)):
            if candidate and os.path.isfile(candidate):
                return FileResponse(candidate, media_type="image/jpeg")
        raise HTTPException(status_code=404, detail="no avatar for this cat")

    @app.post("/api/cats/{cat_id}/avatar")
    async def api_cats_avatar_set(cat_id: int, request: Request):
        # The image is the raw request body (no multipart dependency). Reject an
        # oversized body (413) before decoding; 404 an unknown cat; normalize_avatar_bytes
        # validates + downscales + re-encodes, returning None for an undecodable image
        # (400). The file's presence at avatar_path is the "manual avatar set" flag.
        data = await request.body()
        if len(data) > _AVATAR_MAX_BYTES:
            raise HTTPException(status_code=413, detail="avatar image too large (max 10 MB)")
        if cat_id not in {c["id"] for c in store.list_cats()}:
            raise HTTPException(status_code=404, detail=f"no such cat: {cat_id}")
        out = crops.normalize_avatar_bytes(data)
        if out is None:
            raise HTTPException(status_code=400, detail="not a decodable image")
        dest = store.avatar_path(cat_id)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "wb") as fh:
            fh.write(out)
        return {"ok": True}

    @app.delete("/api/cats/{cat_id}/avatar")
    def api_cats_avatar_delete(cat_id: int):
        # Remove the uploaded override so the cat reverts to its auto crop (or the
        # placeholder). Idempotent: a missing file is not an error.
        path = store.avatar_path(cat_id)
        deleted = False
        try:
            os.remove(path)
            deleted = True
        except OSError:
            pass
        return {"ok": True, "deleted": deleted}

    @app.get("/api/label/visits")
    def api_label_visits(
        oracle: str = Query(default=_LABEL_DEFAULT_ORACLE),
        since_id: "int | None" = Query(default=None),
        until_id: "int | None" = Query(default=None),
    ):
        # The virtual annotation queue: undecided oracle-present visits, chronological,
        # plus a progress readout — all scoped to the same since_id/until_id bucket
        # window every windowed read shares. Default oracle is yolo-serial (the
        # trustworthy detector); an unknown oracle is a client mistake (400), the same
        # gate the other oracle-taking endpoints use.
        if oracle not in ANALYZER_NAMES:
            raise HTTPException(
                status_code=400,
                detail=f"unknown oracle {oracle!r}; known: {ANALYZER_NAMES}",
            )
        _validate_bounds(since_id, until_id)
        # One combined store call: the queue and the progress readout share the
        # same present-frames scan instead of each re-running the JOIN+EXISTS read.
        return store.label_queue(oracle, since_id, until_id)

    @app.get("/api/label/queue")
    def api_label_queue(
        oracle: str = Query(default=_LABEL_DEFAULT_ORACLE),
        since_id: "int | None" = Query(default=None),
        until_id: "int | None" = Query(default=None),
        limit: int = Query(default=_ANNOTATE_PAGE_DEFAULT),
        uncertain_only: bool = Query(default=False),
        min_frames: int = Query(default=1),
        require_gallery: bool = Query(default=False),
    ):
        # The BOUNDED annotation queue (admin-next P4): the newest undecided visits,
        # capped and — once a model is active — distance-sorted worst-first (the
        # active-learning order). Same oracle gate + bucket scope as /api/label/visits,
        # but scan-bounded (never a whole-store scan) and paginated via `limit`, so it
        # stays cheap as the store grows (the unpaginated /api/label/visits is kept for
        # the progress readout + existing callers).
        if oracle not in ANALYZER_NAMES:
            raise HTTPException(
                status_code=400,
                detail=f"unknown oracle {oracle!r}; known: {ANALYZER_NAMES}",
            )
        # `uncertain_only` hides the visits the active model matched confidently, leaving
        # the active-learning set. Additive: default off answers exactly as before, plus a
        # `hidden_confident: 0`.
        #   `min_frames` hides visits with fewer than N boxed frames — a single-frame visit
        # yields one crop that will not be gallery-grade, so a gallery-only build and
        # validation run both ignore it. Also additive: the default of 1 is the no-op, and
        # the admin page's default-ON behaviour lives in the client (it sends 2), so no
        # other caller of this endpoint changes. Floored, never upper-clamped, by the store.
        #   `require_gallery` keeps only visits holding a crop that would grade `gallery` —
        # what a quality-filtered build enrols. It does NOT subsume `min_frames` (a lone
        # frame's area ratio is 1.0 by construction, so it grades `gallery` on a comparison
        # with itself); see the store docstring's table. Both default off here and ON in the
        # admin client, the same split `min_frames` uses.
        _validate_bounds(since_id, until_id)
        return store.annotation_queue_page(
            oracle, since_id, until_id, limit=limit, uncertain_only=uncertain_only,
            min_frames=min_frames, require_gallery=require_gallery,
        )

    @app.get("/api/label/enrollable")
    def api_label_enrollable(
        qualities: "list[str] | None" = Query(default=None),
        geometry: "str | None" = Query(default=None),
    ):
        # What a gallery build at these grades would enrol, per ACTIVE roster cat — the
        # Model-building page's exclude-a-cat list (see the gallery-build cat-exclusion
        # spec). `qualities` is a REPEATED query param (?qualities=gallery&qualities=ok),
        # matching how the grade selection is spelled elsewhere; absent means ALL grades,
        # the same `None`-is-no-filter convention `labeled_crops` uses.
        #
        # Deliberately NOT folded into /api/label/regime-coverage: that one answers "which
        # cat needs NIGHT data" and is consumed by the Cats page for exactly that, so
        # adding a grade filter to it would leave one endpoint with two contracts and
        # silently change what the Cats page reports.
        if qualities is not None:
            bad = [q for q in qualities if q not in _QUALITIES]
            if bad:
                raise HTTPException(
                    status_code=400,
                    detail=f"quality must be a subset of {_QUALITIES}, got {bad!r}",
                )
        # `geometry` scopes the counts to one crop convention, matching what a build at
        # that convention would actually enrol. ABSENT means unscoped (every convention),
        # so every existing caller is unchanged; present — including the empty string,
        # which means legacy — filters. That distinction is why the flag is `is not None`
        # rather than truthiness: "" and "letterbox" are both real selections.
        resolved_geometry = _resolve_geometry(geometry) if geometry is not None else None
        return {
            "qualities": qualities,
            "geometry": resolved_geometry,
            "cats": store.enrollable_cats(
                tuple(qualities) if qualities is not None else None,
                geometry=resolved_geometry,
                geometry_filter=geometry is not None,
            ),
        }

    @app.get("/api/label/regime-coverage")
    def api_label_regime_coverage():
        # Per-cat day/night labelled-crop coverage (admin-next P4) so the operator sees
        # which resident needs night data. The day/night split needs a location + astral
        # (same gate as the tuning split): when either is missing we report the totals
        # with `available: False` + a reason (the UI prompts to set location) rather than
        # guessing a boundary — a wrong location gives confidently-wrong Day/Night counts.
        coords = store.get_location()
        available = False
        reason = None
        is_night = None
        location = None
        if coords is None:
            reason = "location_unset"
        elif not astral_available():
            reason = "astral_unavailable"
        else:
            lat, lon = coords
            is_night = night_classifier(lat, lon)
            available = True
            location = {"latitude": lat, "longitude": lon}
        result = {
            "available": available,
            "cats": store.cat_regime_coverage(is_night),
        }
        if available:
            result["location"] = location
        else:
            result["reason"] = reason
        return result

    def _validate_label(req: LabelRequest) -> "int | None":
        # Validate a label / re-label request and resolve cat_id — ALL before any crop
        # I/O, so a bad request never leaves half-written crops. Decision must be one of
        # the three; an 'identified' decision needs a cat_id naming a current roster cat
        # (the fat-fingered-digit guard); every frame's quality must be a valid enum
        # (add_dataset_items re-checks it, but only AFTER the materialise loop). Returns
        # the resolved cat_id (None for unknown_cat/not_cat).
        if req.decision not in _LABEL_DECISIONS:
            raise HTTPException(
                status_code=400,
                detail=f"decision must be one of {_LABEL_DECISIONS}, got {req.decision!r}",
            )
        cat_id = None
        if req.decision == "identified":
            if req.cat_id is None:
                raise HTTPException(status_code=400, detail="cat_id is required for an 'identified' label")
            if req.cat_id not in {c["id"] for c in store.list_cats()}:
                raise HTTPException(status_code=400, detail=f"no such cat: {req.cat_id}")
            cat_id = int(req.cat_id)
        for fr in req.frames:
            if fr.quality is not None and fr.quality not in _QUALITIES:
                raise HTTPException(
                    status_code=400,
                    detail=f"quality must be one of {_QUALITIES} or None, got {fr.quality!r}",
                )
        return cat_id

    def _stored_crop_geometry() -> "tuple[str | None, float, str | None]":
        # The crop shape NEW crops are cut at → (geometry, margin, unreadable_raw).
        # `geometry` is the canonical stamp (None = legacy) and `margin` its pixel half;
        # `unreadable_raw` is None normally, or the stored string when it could not be
        # parsed (see the crop-geometry-for-new-labels spec).
        #
        # An UNREADABLE value falls back to legacy and is cut + stamped honestly as legacy
        # — it never guesses at a convention it cannot reproduce, which is the reading
        # `canonical_geometry` takes for a stored stamp. Labelling deliberately keeps
        # working rather than failing the request: a labelling session is the operator's
        # attention, while a legacy-cut crop is recoverable with a re-cut. What must not
        # happen is silence, so the raw value is returned for every surface to render as
        # an error instead of as "legacy". Near-unreachable in practice — POST validates
        # on write — and exists for a value some other build or a hand-edit put there.
        raw = store.get_setting(_CROP_GEOMETRY_KEY)
        if not raw:
            return None, 0.0, None
        # Lazy like every other `compute.identification.embed` import here (see
        # `_resolve_geometry`): that module keeps torch out of its module scope, so this is
        # cheap — inline to match the surrounding discipline.
        from compute.identification.embed import geometry_descriptor, parse_geometry

        try:
            letterbox, margin = parse_geometry(raw)
            # CANONICALISE rather than stamping `raw`: a build compares its target with
            # `geometry = ?`, so stamping `m10.0` where the build asks `m10` would make
            # every new crop invisible to it — the exact divergence this setting closes.
            return geometry_descriptor(letterbox, margin), margin, None
        except ValueError:
            return None, 0.0, str(raw)

    def _commit_label(
        decision: str,
        cat_id: "int | None",
        frames: "list[LabelFrame]",
        *,
        source: str = _LABEL_SOURCE_DETECTOR,
    ) -> "tuple[int, int]":
        # Materialise each cat crop FIRST then record its row (the store's ordering
        # contract: a crash orphans a harmless crop file, never a row without its crop),
        # and write the dataset_items batch. Assumes the request was already validated
        # by _validate_label. Returns (inserted_rows, crops_written).
        #
        # `source` is the row's PROVENANCE, and every caller but the phone's one-tap
        # confirm leaves it at the default: a desk label made against the full-size
        # crop-beside-frame stage is the baseline this channel is measured against, so
        # the two must stay separable in `dataset_items` forever.
        dataset_root = store.dataset_root
        # ONE read per request, not per frame: a visit is tens of frames and this is the
        # store's shared write-locked connection. Reading it per frame would also let a
        # mid-visit setting change split one visit across two conventions.
        geometry, margin, _unreadable = _stored_crop_geometry()
        rows: "list[dict]" = []
        crops_written = 0
        # One batched frames read for the whole visit (recv_ts + path per frame) instead
        # of two locked single-id reads each: a visit is tens of frames, and every
        # acquisition queues behind the collector's inserts. Skipped entirely for
        # 'not_cat', which writes no crops and so needs neither field.
        sources = (
            {} if decision == "not_cat"
            else store.frame_sources([fr.frame_id for fr in frames])
        )
        for fr in frames:
            row: dict = {
                "frame_id": fr.frame_id,
                "label_kind": decision,
                "cat_id": cat_id,
                "quality": fr.quality,
                "bbox": fr.bbox,
                "source": source,
            }
            if decision == "not_cat":
                # A detector false positive: a row, but no crop/box/quality to keep.
                row["quality"] = None
                row["bbox"] = None
                row["crop_path"] = None
                rows.append(row)
                continue
            src = sources.get(fr.frame_id)
            if src is None:
                continue  # frame no longer live — skipped here AND by the store
            recv_ts, src_path = src
            if not os.path.isfile(src_path):
                continue  # row still live but its JPEG is gone from disk
            # Through the SHARED `crop_rel_path` (not a local path rule), so a crop cut
            # here lands on exactly the path a re-cut to this geometry would have written
            # — which is what lets a later re-cut `relink` it instead of needing its frame.
            rel_path = crops.crop_rel_path(cat_id, decision, fr.frame_id, recv_ts, geometry)
            dest_abs = os.path.join(dataset_root, rel_path)
            # `margin` is the geometry's PIXEL half; the letterbox half is a read-time
            # resize the embedder applies, so it reaches the stamp and the path but never
            # the bytes. A margin cannot fail where a legacy cut would have succeeded — it
            # only expands a box that `_clamp_box` then trims at the frame edge.
            if not crops.materialize(
                src_path, fr.bbox, dest_abs, root=dataset_root, margin=margin
            ):
                continue  # crop couldn't be cut (bad box / write error) — skip its row
            crops_written += 1
            row["crop_path"] = rel_path
            row["geometry"] = geometry
            rows.append(row)
        try:
            inserted = store.add_dataset_items(rows)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return inserted, crops_written

    def _delete_crop_files(removed: "list[dict]") -> int:
        # Best-effort remove the crop files for deleted dataset_items rows; return the
        # count removed. crop_path is our own DB value, but realpath-contain it under
        # dataset_root anyway before unlinking (defence in depth), and swallow OSError
        # (an already-gone file is fine).
        #
        # EVERY GEOMETRY VARIANT goes, not just the row's current crop_path. A re-cut no
        # longer deletes the file it supersedes (that is what makes a geometry move
        # reversible), so a row can own several files: `cat_5/123_456.jpg` alongside
        # `cat_5/letterbox/123_456.jpg` and so on. Removing only the current one leaves
        # the others behind with no row — and `recut`'s relink branch trusts that a file
        # at a target path IS that row's crop there, so the next move would adopt an
        # orphan cut from a PREVIOUS bbox: stamp, bbox column and pixels silently
        # disagreeing. Crop files may outlive a geometry move; they must never outlive
        # their row.
        #
        # Globbed rather than enumerated from a list of known conventions, because a
        # store can hold a stamp this build cannot parse (some other build wrote it) and
        # that directory has to be swept too.
        root = os.path.realpath(store.dataset_root)
        removed_files = 0
        for item in removed:
            rel = item.get("crop_path")
            if not rel:
                continue
            subdir, base = os.path.split(native_relpath(rel))
            # The row's own crop_path may already be inside a geometry directory, so take
            # the CAT directory (the first component) as the search root.
            cat_dir = subdir.split(os.sep)[0] if subdir else ""
            # `glob.escape` the parts that come from config/DB: only the "*" we add is
            # meant to be magic, and a dataset root containing "[" would otherwise make
            # the pattern match nothing and silently skip the delete.
            stem = glob.escape(os.path.join(store.dataset_root, cat_dir))
            candidates = glob.glob(os.path.join(stem, glob.escape(base)))
            candidates += glob.glob(os.path.join(stem, "*", glob.escape(base)))
            for abs_candidate in candidates:
                abs_path = os.path.realpath(abs_candidate)
                if os.path.commonpath([root, abs_path]) != root:
                    continue
                try:
                    os.remove(abs_path)
                    removed_files += 1
                except OSError:
                    pass
        return removed_files

    @app.get("/api/crop-geometry")
    def api_crop_geometry_get():
        # The crop shape NEW labels are cut at. `geometry: null` = legacy. `readable`
        # false means the STORED value could not be parsed and legacy is being used
        # instead — surfaced rather than swallowed, since otherwise it is indistinguishable
        # from a deliberate legacy setting (see `_stored_crop_geometry`).
        geometry, margin, unreadable = _stored_crop_geometry()
        return {
            "geometry": geometry,
            "margin": margin,
            "readable": unreadable is None,
            "stored": unreadable,
        }

    @app.post("/api/crop-geometry")
    def api_crop_geometry_set(req: CropGeometryRequest):
        # Validated by the SAME `_resolve_geometry` a build and a validation run use, so a
        # value accepted here is one a build can ask for and one this canonicalises
        # identically — two spellings of one convention can never be stored as two.
        # Defined further down in this factory; both are plain closures resolved at call
        # time, and reusing it is the point: a second copy of the validation is how the
        # setting and the build would come to disagree about what `m10.0` means.
        resolved = _resolve_geometry(req.geometry)
        # Stored as the empty string for legacy, never a deleted key: `get_setting`
        # returns None for both, but writing the choice makes it visible in the settings
        # table as a decision someone made rather than one never taken.
        store.set_setting(_CROP_GEOMETRY_KEY, resolved or "")
        # ECHO the value just validated, like `/api/lighting` and `/api/location` do —
        # never a fresh read. `set_setting` and `get_setting` take the store lock
        # separately, and this route runs in Starlette's threadpool, so a second client's
        # write can land between them: the response would then pair THIS request's geometry
        # with THAT one's margin, an internally inconsistent answer.
        from compute.identification.embed import parse_geometry

        return {"geometry": resolved, "margin": parse_geometry(resolved)[1]}

    @app.post("/api/label")
    def api_label(req: LabelRequest):
        # Assign ONE identity to a whole visit's frames (validate → commit).
        cat_id = _validate_label(req)
        inserted, crops_written = _commit_label(req.decision, cat_id, req.frames)
        return {"inserted": inserted, "crops": crops_written}


    @app.get("/api/label/visit")
    def api_label_visit_state(
        start_id: int = Query(ge=1),
        end_id: int = Query(ge=1),
        oracle: str = Query(default=_LABEL_DEFAULT_ORACLE),
    ):
        """Can the user app confirm this span in one tap, and what does it already hold?

        The probe behind the playback modal's confirm button (user-app-visit-labelling
        spec). Read-only; the whole rule lives in ``Store.visit_label_state`` so this and
        the POST below cannot disagree about when a confirmation is allowed.
        """
        _validate_oracle(oracle)
        _validate_visit_span(start_id, end_id, _VISIT_LABEL_SPAN_HINT)
        return store.visit_label_state(oracle, start_id, end_id)

    @app.post("/api/label/visit")
    def api_label_visit(
        req: VisitLabelRequest, oracle: str = Query(default=_LABEL_DEFAULT_ORACLE)
    ):
        """Confirm a visit span's shown identity — the user app's one-tap label.

        Labels EVERY undecided present frame in the span with the one identity, which is
        what the person tapping perceives as one visit: a user-facing event clusters motion
        frames while an annotation visit clusters detected undecided ones, so a span can
        hold several of the latter. Grades stay per annotation visit, so the rows are
        graded exactly as the desk queue would have graded them.
        """
        _validate_oracle(oracle)
        _validate_visit_span(req.start_id, req.end_id, _VISIT_LABEL_SPAN_HINT)
        state = store.visit_label_state(oracle, req.start_id, req.end_id)
        # 409, not 400: the request was well-formed and WAS true when the phone drew the
        # button — the span's state moved underneath it. `detail` is a sentence rather than
        # a machine-readable shape because it is rendered straight onto the phone's failure
        # line (which reads `detail` as a string), and because the reader has already been
        # advanced past this visit: a code they would have to interpret is no use there.
        if not state["can_confirm"]:
            raise HTTPException(status_code=409, detail=_VISIT_LABEL_REFUSALS[state["reason"]])
        resolved = state["identity"]["cat_id"]
        if resolved != req.cat_id:
            now = state["identity"]["cat_name"] or "an unnamed cat"
            raise HTTPException(
                status_code=409,
                detail=(
                    "this visit no longer reads as the cat that was confirmed"
                    f" (it now reads as {now})"
                ),
            )

        # The span's undecided frames, taken from the SAME reader the desk queue uses so
        # both label the same universe (`_ANNOTATE_MIN_CONF` floor included) and each
        # crop's grade is seeded against its own visit's peak box area.
        frames = [
            LabelFrame(frame_id=fr["id"], bbox=fr["bbox"], quality=fr["seed_quality"])
            for visit in store.annotation_visits(oracle, req.start_id, req.end_id)
            for fr in visit["frames"]
        ]
        inserted, crops_written = _commit_label(
            "identified", resolved, frames, source=_LABEL_SOURCE_USER_CONFIRM
        )
        # The flag clears ONLY on a recorded write (changelog 227). `inserted == 0` is the
        # ordinary aged-out path — the frames left the ring buffer between the probe and
        # the tap — and flags are never pruned, so dropping the mark here would discard
        # both the mark and the decision in silence.
        flag_cleared = 0
        if inserted:
            flag_cleared = store.delete_label_flags_overlapping(req.start_id, req.end_id)
        return {
            "inserted": inserted,
            "crops": crops_written,
            "cat_id": resolved,
            "cat_name": state["identity"]["cat_name"],
            "flag_cleared": flag_cleared,
        }

    @app.get("/api/label/labeled")
    def api_label_labeled(
        oracle: str = Query(default=_LABEL_DEFAULT_ORACLE),
        since_id: "int | None" = Query(default=None),
        until_id: "int | None" = Query(default=None),
    ):
        # The undo / re-label feed: already-decided visits for the window, newest-
        # labelled first. Same oracle gate + bucket scope as the queue endpoint.
        if oracle not in ANALYZER_NAMES:
            raise HTTPException(
                status_code=400,
                detail=f"unknown oracle {oracle!r}; known: {ANALYZER_NAMES}",
            )
        _validate_bounds(since_id, until_id)
        visits = store.labeled_visits(oracle, since_id, until_id)
        return {"visits": visits, "total": len(visits)}

    @app.post("/api/label/relabel")
    def api_label_relabel(req: LabelRequest):
        # Change a labelled visit's decision: delete its existing rows + crop files,
        # then commit the new label (re-materialising crops). Validated up front like
        # /api/label. Deleting first keeps the (src_frame_id, src_recv_ts) UNIQUE
        # slot free so the re-commit's INSERT isn't ignored as a duplicate.
        cat_id = _validate_label(req)
        removed = store.delete_dataset_items([fr.frame_id for fr in req.frames])
        _delete_crop_files(removed)
        inserted, crops_written = _commit_label(req.decision, cat_id, req.frames)
        return {"deleted": len(removed), "inserted": inserted, "crops": crops_written}

    @app.post("/api/label/delete")
    def api_label_delete(req: DeleteRequest):
        # Undo: drop the label rows for these frames and their crop files, so the
        # frames return to the annotation queue.
        removed = store.delete_dataset_items(req.frame_ids)
        removed_files = _delete_crop_files(removed)
        return {"deleted": len(removed), "crops_removed": removed_files}

    @app.post("/api/label/ignore")
    def api_label_ignore(req: IgnoreRequest):
        # Mark a visit's frames ``ignored`` (admin-next P4): one crop-less dataset_items
        # row per frame — "reviewed, skip" — so the queue's "already decided" test drops
        # the event. No crop I/O (no crop/box/quality/cat), so no _commit_label /
        # materialize path; add_dataset_items resolves src_recv_ts, skips evicted frames,
        # and dedups on (src_frame_id, src_recv_ts). Reversible via /api/label/delete or
        # /api/label/relabel, like any other label. ``inserted`` < len(frame_ids) means
        # some frames were evicted or already decided.
        rows = [{"frame_id": int(fid), "label_kind": "ignored"} for fid in req.frame_ids]
        inserted = store.add_dataset_items(rows)
        return {"ignored": inserted}

    # --- "Mark for labelling" flags ----------------------------------------
    #
    # The household user's one-tap gesture from the user dashboard's playback modal,
    # worked later in the admin Annotation page's Flagged mode (see the
    # user-flag-for-labelling spec). Four routes: flag a span, list the bare spans
    # (what the phone needs to draw the ⚑ — cheap enough to fetch beside the feed),
    # un-mark by span, dismiss one by id; plus the admin's resolve, below.

    @app.post("/api/label/flags")
    def api_label_flag(req: FlagSpanRequest):
        # Idempotent by span OVERLAP (the store probes), so a double-tap returns the
        # existing flag rather than minting a second. A span with no live frames is a
        # 409, not a 404: the ids were legitimate, the frames have simply aged out —
        # and with no frames there is never a crop to label.
        try:
            flag = store.add_label_flag(req.start_id, req.end_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if flag is None:
            raise HTTPException(
                status_code=409, detail="those frames have aged out — nothing left to label"
            )
        return flag

    @app.get("/api/label/flags")
    def api_label_flags():
        flags = store.list_label_flags()
        return {"flags": flags, "total": len(flags)}

    @app.post("/api/label/flags/unmark")
    def api_label_unmark(req: FlagSpanRequest):
        # The phone's un-mark: clears EVERY flag overlapping the event span. Idempotent
        # — un-marking something already unmarked is `{deleted: 0}`, not an error.
        try:
            deleted = store.delete_label_flags_overlapping(req.start_id, req.end_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"deleted": deleted}

    @app.delete("/api/label/flags/{flag_id}")
    def api_label_flag_delete(flag_id: int):
        # The admin's dismiss: one flag by id, leaving any label on its frames alone.
        return {"deleted": store.delete_label_flag(flag_id)}

    @app.get("/api/label/flagged")
    def api_label_flagged(oracle: str = Query(default=_LABEL_DEFAULT_ORACLE)):
        # The admin Flagged feed: each flag resolved to a labellable visit + its
        # coverage-derived state. Same oracle gate as every other oracle-taking route.
        if oracle not in ANALYZER_NAMES:
            raise HTTPException(
                status_code=400,
                detail=f"unknown oracle {oracle!r}; known: {ANALYZER_NAMES}",
            )
        visits = store.flagged_visits(oracle)
        return {"visits": visits, "total": len(visits)}

    # --- Direction labels (admin Direction page) ----------------------------
    #
    # A person says what each visit did at the flap; the direction replay tool scores its
    # guess against that. Its own functions do the work, so page and command line agree.

    @app.get("/api/direction/day")
    def api_direction_day(date: "datetime.date | None" = Query(default=None)):
        # No date = yesterday, the newest day whose visits are all in.
        from compute.tools import direction_replay

        return direction_replay.day_view(
            store, date or datetime.date.today() - datetime.timedelta(days=1)
        )

    @app.get("/api/direction/results")
    def api_direction_results():
        from compute.tools import direction_replay

        return direction_replay.results_view(store)

    @app.post("/api/direction/label")
    def api_direction_label(req: DirectionLabelRequest):
        # ``label: null`` clears it. A visit is addressed by its TIMES: frame ids restart
        # at 1 after a Clear, and these labels outlive one.
        try:
            if req.label is None:
                return {"deleted": store.delete_direction_labels(req.start_ts, req.end_ts)}
            return store.set_direction_label(req.start_ts, req.end_ts, req.label)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/label/crop/{frame_id}")
    def api_label_crop(frame_id: int, box: str = Query(...)):
        # Crop the stored JPEG to box on the fly (rep crop + filmstrip previews). The
        # box is a "x1,y1,x2,y2" pixel-space string the client round-trips from the
        # detection; a malformed one is a client error (400). An unknown row or an
        # evicted/missing file → 404. A degenerate box (after clamping) → 400.
        try:
            coords = _parse_box(box)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        path = store.path_for(frame_id)
        if path is None or not os.path.isfile(path):
            raise HTTPException(status_code=404, detail="frame not found")
        try:
            data = crops.crop_bytes(path, coords)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        # Cacheable for a short while: the annotation UI PREFETCHES the next visits'
        # crops so a keypress paints from cache instead of waiting on a fresh decode,
        # and this response carries no validator of its own (unlike /media's
        # FileResponse), so without an explicit lifetime the browser refetches it and
        # the prefetch buys nothing. Deliberately short, not immutable: `frames.id` is
        # REUSED after a clear() (entry 143), so a (frame_id, box) URL is only
        # immutable within a session, not forever.
        return Response(
            content=data,
            media_type="image/jpeg",
            headers={"Cache-Control": "private, max-age=120"},
        )

    # --- Training page: feasibility validation (learning-loop Train stage) ----------
    #
    # The Train stage's Validate step, run as a background job on a SECOND, dedicated
    # queue (``training_manager``), sibling to ``analysis_manager`` but never sharing
    # its dedup namespace or queue slot — training and oracle sweeps are unrelated
    # workflows and may run concurrently (see the training-page spec). Error mapping
    # mirrors ``/api/analysis/*``: a bad grade is a client mistake (400) and the missing
    # embed deps (torch/torchvision/OpenCV) surface SYNCHRONOUSLY as a 503 with the
    # install hint, not as a delayed ``status().error``. ``Embedder`` is imported LAZILY
    # inside the run endpoint so this module stays torch-free at import.

    def _resolve_geometry(geometry: "str | None") -> "str | None":
        # The crop convention Build and Validate both take. `None`/`""` mean LEGACY
        # (squash resize, margin 0) — not "any geometry": a gallery is built from one
        # convention, and there is deliberately no way to ask for a mixed one.
        # Canonicalised so `m10` and `m10.0` are one request rather than two that dedup
        # apart and claim different artifact dirs; an unparseable value is a 400 rather
        # than a silent fallback to legacy, which would build the wrong crop set.
        if not geometry:
            return None
        # Lazy like every other `compute.identification.embed` import here. That module
        # keeps torch out of its module scope on purpose, so this one is cheap either way
        # — imported inline to match the surrounding discipline, not because it is heavy.
        from compute.identification.embed import geometry_descriptor, parse_geometry

        # Validate with the function that actually RAISES. `canonical_geometry` swallows
        # `parse_geometry`'s ValueError and returns the input unchanged — deliberately, so
        # an unrecognised STORED stamp reads as "some other build's convention" rather than
        # crashing a read. That is the wrong reading for request input: it would let
        # `geometry=hexagon` through to a `geometry = ?` filter that matches nothing, and
        # the run would report zero crops instead of the 400 this promises. Same
        # parse-then-render order `build_gallery` and `recut_crops.main` use, so a
        # parseable value resolves byte-identically to `canonical_geometry`.
        try:
            resolved = geometry_descriptor(*parse_geometry(geometry))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"bad geometry: {exc}") from exc
        return resolved

    def _resolve_exclusions(exclude_cat_ids: "list[int] | None") -> "list[int] | None":
        # The shared cat-exclusion selection Build and Validate both take (see the
        # gallery-build cat-exclusion spec). `None`/`[]` both mean "exclude nothing" ->
        # `None` at the store/manager boundary, the same collapse `qualities` applies, and
        # the ids are sorted+deduped so two spellings of one request are one request.
        #
        # An id naming NO roster cat is a 400: a stale UI holding a deleted cat's id is
        # asking to exclude something that does not exist, and silently ignoring it would
        # build a gallery the operator did not ask for. An id naming a RETIRED cat is
        # accepted as a no-op — `active_only` already excludes it, so rejecting it would
        # turn a harmless stale tick into an error.
        if not exclude_cat_ids:
            return None
        wanted = sorted({int(c) for c in exclude_cat_ids})
        known = {c["id"] for c in store.list_cats()}
        unknown = [c for c in wanted if c not in known]
        if unknown:
            raise HTTPException(
                status_code=400, detail=f"no such cat(s): {unknown!r}"
            )
        return wanted

    @app.post("/api/training/feasibility/run")
    def api_training_feasibility_run(req: FeasibilityRunRequest):
        # Validate the grade selection FIRST (400) — a client mistake, before any deps
        # or store work. ``null`` and ``[]`` both mean "all grades" → ``None`` at the
        # store/manager boundary (no filter), so the two spell the same request.
        if req.qualities is not None:
            bad = [q for q in req.qualities if q not in _QUALITIES]
            if bad:
                raise HTTPException(
                    status_code=400,
                    detail=f"quality must be a subset of {_QUALITIES}, got {bad!r}",
                )
        qualities = list(req.qualities) if req.qualities else None
        excluded = _resolve_exclusions(req.exclude_cat_ids)
        geometry = _resolve_geometry(req.geometry)
        _refuse_during_recut()

        # Cheap cold-start pre-check on the labelled-crop counts FIRST — before the
        # (seconds-long, torch-importing) ensure_available. Fewer than 2 crops or 2 distinct
        # cats is the empty-state (nothing separable to measure yet), so return the friendly
        # "label at least two cats" next-step WITHOUT enqueuing (HTTP 200, enough=False).
        # Ordering this ABOVE the dep check matters: on a box without the analysis extras a
        # first-run operator with no labels should be told to LABEL DATA (the real next step),
        # not to install torch — the dependency only blocks once there is data to embed.
        # The exclusion is applied here, not just in the probe: it is the only parameter that
        # can drop whole CATS, so the guard must count exactly what the run will embed.
        n_crops, n_cats = store.count_identified_crops(
            tuple(qualities) if qualities else None,
            active_only=True,
            exclude_cat_ids=tuple(excluded) if excluded else None,
            geometry=geometry,
            geometry_filter=True,
        )
        if n_crops < 2 or n_cats < 2:
            # Name EVERY cause, not the first one that fires. "Not enough labelled data" is
            # misleading when the operator has plenty and has merely deselected too much,
            # and equally so for a geometry nothing has been re-cut to yet (the ordinary
            # state right after switching convention) — and both can hold at once, since
            # `count_identified_crops` ANDs the two filters. A chain that stopped at the
            # geometry clause left the operator to re-cut, re-run, and only then discover
            # the exclusion was independently blocking. Same hints-list shape as
            # `gallery.build_gallery`, which already reports both together.
            hints: "list[str]" = []
            if geometry and n_crops == 0:
                hints.append(
                    f"No crops are cut at geometry {geometry!r} yet — re-cut them from "
                    "the Tools page (Crop shape) or validate at the current one."
                )
            if excluded:
                hints.append(
                    f"{len(excluded)} cat(s) are excluded — re-include one, or label "
                    "at least two cats before validating."
                )
            if not hints:
                hints.append("Label at least two cats before validating.")
            return {
                "enough": False,
                "n_crops": n_crops,
                "n_cats": n_cats,
                "message": (
                    f"Not enough labelled data yet: {n_crops} crop(s) across {n_cats} "
                    "cat(s). " + " ".join(hints)
                ),
            }

        # There IS data to embed — now check the heavy embed deps SYNCHRONOUSLY (mirroring
        # /api/analysis/run's ensure_available), so a missing-torch environment fails at
        # request time with the install hint (503) rather than as a delayed status().error.
        # Import Embedder here (not at module scope) so app import stays torch-free.
        from compute.identification.embed import Embedder

        try:
            Embedder().ensure_available()
        except ImportError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

        # Enough to run: enqueue on the training queue. The manager dedups only a
        # double-click of the currently-RUNNING job, never a pending re-run — a
        # feasibility run reads the growing labelled set, so a deliberate re-run after
        # more labelling is not a duplicate and must enqueue.
        return {
            **training_manager.enqueue_feasibility(store, qualities, excluded, geometry),
            "enough": True,
        }

    @app.post("/api/training/cancel")
    def api_training_cancel():
        # Cancel the RUNNING feasibility job → the embed loop aborts at the next batch
        # boundary (the probe honours the manager's stop signal), the worker's finally
        # records it "canceled" with NO feasibility_runs row, and promotes the next
        # pending job. Idempotent no-op when idle.
        training_manager.cancel()
        return training_manager.status()

    @app.post("/api/training/queue/clear")
    def api_training_queue_clear():
        # Drop every PENDING training job; the running one finishes normally then, finding
        # an empty deque, promotes nothing and the manager goes idle.
        training_manager.clear_pending()
        return training_manager.status()

    @app.post("/api/training/queue/stop-all")
    def api_training_queue_stop_all():
        # Clear pending AND cancel the running job, atomically under the manager lock so no
        # pending job is promoted between the two — "stop everything".
        training_manager.stop_all()
        return training_manager.status()

    @app.get("/api/training/status")
    def api_training_status():
        # The poll the Training page renders: the running job's kind/params + done/total
        # for the progress+ETA line, the pending queue, the finished-job history, and the
        # last successful run's summary (incl run_id) so a poll arriving after completion
        # can point the iframe at its report without a second fetch.
        return training_manager.status()

    @app.get("/api/training/feasibility/runs")
    def api_training_feasibility_runs():
        # The durable validation-run history, most-recent-first, each with its metrics,
        # run_id, and a report_available flag (false once its report dir was pruned) — the
        # source for the panel's recent-runs list. Capped at 100 rows.
        return {"runs": store.feasibility_runs(limit=100)}

    @app.get("/api/training/feasibility/report/{run_id}")
    def api_training_feasibility_report(run_id: int):
        # Serve a run's self-contained feasibility.html into the page's iframe. 404 once
        # that run's report dir has been pruned (its metrics row still lists, flagged
        # report_available=false) — the page shows a "re-run to regenerate" placeholder
        # rather than loading a 404 into the iframe.
        path = store.feasibility_run_report_path(run_id)
        if path is None:
            return Response(status_code=404)
        return FileResponse(path, media_type="text/html")

    @app.delete("/api/training/feasibility/runs/{run_id}")
    def api_training_feasibility_run_delete(run_id: int):
        # Discard one validation run: its metrics row AND its report dir. Nothing
        # references a run (validation scores the labelled data, not a gallery), so there
        # is no in-use case to refuse — only a 404 for an unknown id. Distinct from
        # prune_feasibility_reports, which frees disk but keeps every row.
        try:
            return store.delete_feasibility_run(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    # --- Training page: gallery build + promote; Activity/Training: identify -------
    #
    # The learning loop's remaining Train -> Run surface (see the
    # identification-gallery-activity spec): build a versioned gallery from labelled
    # crops, promote one version active, and run identify passes against it. Error
    # mapping mirrors the feasibility block above and ``/api/analysis/run``: a bad
    # grade/window is a client mistake (400/409) and the missing embed deps surface
    # SYNCHRONOUSLY as a 503 with the install hint, not a delayed ``status().error``.
    # ``Embedder`` is imported LAZILY inside each endpoint so this module stays
    # torch-free at import. Promotion itself is a synchronous status flip on the
    # store — not a queued job (see the spec's "promote is synchronous" decision).

    @app.post("/api/training/gallery/build")
    def api_training_gallery_build(req: GalleryBuildRequest):
        # Validate the grade selection FIRST (400) — a client mistake, before any
        # deps or store work. ``null``/``[]`` both mean "all grades" -> ``None`` at
        # the store/manager boundary, exactly like ``/api/training/feasibility/run``.
        if req.qualities is not None:
            bad = [q for q in req.qualities if q not in _QUALITIES]
            if bad:
                raise HTTPException(
                    status_code=400,
                    detail=f"quality must be a subset of {_QUALITIES}, got {bad!r}",
                )
        qualities = list(req.qualities) if req.qualities else None
        excluded = _resolve_exclusions(req.exclude_cat_ids)
        geometry = _resolve_geometry(req.geometry)
        _refuse_during_recut()

        # Cheap cold-start pre-check on the labelled-crop counts FIRST — before the
        # (seconds-long, torch-importing) ensure_available. Same ordering rationale
        # as feasibility: an operator with no labels yet should be told to LABEL
        # DATA, not to install torch.
        n_crops, n_cats = store.count_identified_crops(
            tuple(qualities) if qualities else None,
            active_only=True,
            exclude_cat_ids=tuple(excluded) if excluded else None,
            geometry=geometry,
            geometry_filter=True,
        )
        if n_crops < 2 or n_cats < 2:
            # Every cause, not the first that fires — see the identical reasoning on the
            # feasibility endpoint above, and the hints list in `gallery.build_gallery`.
            hints: "list[str]" = []
            if geometry and n_crops == 0:
                hints.append(
                    f"No crops are cut at geometry {geometry!r} yet — re-cut them from "
                    "the Tools page (Crop shape) or build at the current one."
                )
            if excluded:
                hints.append(
                    f"{len(excluded)} cat(s) are excluded — re-include one, grade "
                    "representative crops as gallery, or widen the selection."
                )
            if not hints:
                hints.append("Grade representative crops as gallery, or widen the selection.")
            return {
                "enough": False,
                "n_crops": n_crops,
                "n_cats": n_cats,
                "message": (
                    f"Not enough labelled data: {n_crops} crop(s) across {n_cats} "
                    "cat(s). " + " ".join(hints)
                ),
            }

        # There IS data to embed — check the heavy embed deps SYNCHRONOUSLY (mirroring
        # /api/training/feasibility/run), so a missing-torch environment fails at
        # request time with the install hint (503) rather than as a delayed
        # status().error. Import Embedder here (not at module scope) so app import
        # stays torch-free.
        from compute.identification.embed import Embedder

        try:
            Embedder().ensure_available()
        except ImportError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

        # Enough to run: enqueue on the training queue (same dedup-running-only
        # semantics as the other training enqueues — see TrainingManager). The cap is NOT
        # pre-checked against the counts above: it can only reduce crops per cat, never the
        # number of cats, so it cannot turn a passing set into an unbuildable one. The
        # EXCLUSION can, which is why it IS applied to the pre-check above — that premise
        # holds for the cap alone.
        return {
            **training_manager.enqueue_gallery_build(
                store, qualities, req.max_per_cat, excluded, geometry
            ),
            "enough": True,
        }

    @app.get("/api/training/models")
    def api_training_models():
        # The Promote panel's list (newest-first, each flagging gallery_available)
        # plus the Activity/Training "active model" readout (None if nothing has
        # been promoted yet).
        return {"models": store.list_model_versions(), "active": store.active_model()}

    @app.post("/api/training/models/{model_id}/promote")
    def api_training_models_promote(model_id: int):
        # Synchronous status flip, not a queued job — promote is a trivial single-row
        # transaction (see the spec). Accepts any existing version, including a
        # retired one (that's the rollback path). An unknown id is a 404 (nothing to
        # promote); a known id whose gallery.npz has gone missing from disk is a 409
        # (a real conflict — the artifact this row names no longer exists).
        try:
            return store.promote_model(model_id)
        except ValueError as exc:
            msg = str(exc)
            status_code = 404 if "no such model" in msg else 409
            raise HTTPException(status_code=status_code, detail=msg)

    @app.post("/api/training/models/{model_id}/threshold")
    def api_training_models_threshold(model_id: int, req: ModelThresholdRequest):
        # Synchronous store write, same shape as promote — no queue, one small
        # transaction (open-set-scoring-and-calibration spec's "threshold is a
        # setting" decision). Applied at READ in Store.events(), so this takes
        # effect on the next page load with no re-identify pass — which is also why
        # it RESTATES the household's Visits/Activity figures across all recorded
        # history the instant it lands; the UI carries the warning, not this route.
        # ``req.threshold=None`` is the deliberate "restore the uncalibrated
        # fail-safe" act (the request model makes it required-but-nullable so it can
        # never be an accidental default). An out-of-range value is already rejected
        # by the Field bounds above before this body runs; the store re-validates
        # the same bound for any caller that reaches it directly, and that failure
        # (never reachable via this route) would map to 400, alongside an unknown
        # model id mapping to 404 as promote's own ValueError split does.
        try:
            return store.set_model_threshold(
                model_id, req.threshold, source_run_id=req.source_run_id
            )
        except ValueError as exc:
            msg = str(exc)
            status_code = 404 if "no such model" in msg else 400
            raise HTTPException(status_code=status_code, detail=msg)

    @app.delete("/api/training/models/{model_id}")
    def api_training_models_delete(model_id: int):
        # Discard a version that isn't in use: its row, its identifications, and its
        # gallery.npz dir. Synchronous like promote (one small txn + one rmtree). An
        # unknown id is a 404; the ACTIVE version is a 409 — identification reads it, so
        # promote another version first. Irreversible: the version can no longer be
        # rolled back to and the visits it named lose their identity rows.
        try:
            return store.delete_model_version(model_id)
        except ValueError as exc:
            msg = str(exc)
            status_code = 404 if "no such model" in msg else 409
            raise HTTPException(status_code=status_code, detail=msg)

    @app.post("/api/identify/run")
    def api_identify_run(req: IdentifyRunRequest):
        # No active model -> 409: nothing to identify against. This is the same
        # "build & promote a gallery first" guard the Activity/Training UI shows as
        # a disabled control with a note, checked again here for a direct API caller.
        if store.active_model() is None:
            raise HTTPException(
                status_code=409, detail="no active model; build & promote a gallery first"
            )
        _validate_bounds(req.since_id, req.until_id)

        # Same synchronous embed-deps check as gallery/build — 503 with the install
        # hint rather than a delayed status().error.
        from compute.identification.embed import Embedder

        try:
            Embedder().ensure_available()
        except ImportError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

        return {
            **training_manager.enqueue_identify(store, req.since_id, req.until_id),
            "enough": True,
        }

    @app.post("/api/identify/visit")
    def api_identify_visit(req: VisitIdentifyRequest):
        """Detect + identify ONE visit span — the per-visit button on both dashboards.

        Where ``/api/identify/run`` assumes its window is already detected, this runs the
        detect half too, which is what turns an ``unanalyzed`` event into a real subject.
        """
        _validate_visit_span(
            req.start_id, req.end_id, "use a Motion-tuning sweep for a range this wide"
        )

        # The deps check follows the HALVES, not the endpoint. Detect always runs, so its
        # analyzer's deps are always required; the embedder's are required only when a
        # gallery exists to identify against. Gating on the embedder unconditionally (as
        # /api/identify/run does) would 503 the detect-only job that the no-model case
        # exists to allow — and pre-gallery is the normal state in Phase 1.
        model = store.active_model()
        try:
            get_analyzer("yolo-serial").ensure_available()
            if model is not None:
                from compute.identification.embed import Embedder

                Embedder().ensure_available()
        except ImportError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

        return {
            **training_manager.enqueue_visit_identify(store, req.start_id, req.end_id),
            # Lets the UI say which halves will run BEFORE the job starts. Read here, so a
            # promotion landing mid-job doesn't retroactively change what the caller was
            # told; the run re-reads active_model() itself and is the authority.
            "will_identify": model is not None,
        }

    return app
