"""The door-mic keeper: pull the Pi's ``/audio``, stamp it, keep only what a visit claims.

The Pi captures its mic continuously and serves it like ``/stream`` (see
``docs/specs/2026-12-30-mic-sound-in-visit-videos.md``). This module is the PC side:

- **Stamping** (``Anchor``). Each part carries the Pi-side *age* of its newest sample
  and the sample index of its first. ``arrival − age − (index of the last sample)/16 kHz``
  estimates the wall time of sample 0 of the capture epoch; network queueing only ever
  adds delay, so the anchor is the MINIMUM estimate over the last 60 s, and every
  sample's time is ``anchor + index/16``. A new epoch or a reconnect resets it. The
  clock is ``time.time()``, the one ``frames.recv_ts`` uses, so no clock sync is needed.
- **Chunking** (``Chunker``). Samples go into 5 s chunks on whole-chunk boundaries of
  that clock, held in a 3 min RAM ring; what the stream never delivered is silence.
- **First decision** (``decide_capture``). A closed chunk is written at once if it
  overlaps a motion cluster (padded 1 s); in a gap after a cluster it waits until it is
  2.5 min old and is kept only if the gap is bridgeable (≤ ``_BRIDGE_MAX_GAP_MS``);
  near no motion it is dropped and never touches disk.
- **Second decision** (``AudioKeeper.sweep``). Once a minute (and at launch) chunk
  files over 48 h old are deleted, and a file ≥ 10 min old whose time detection has
  covered is kept only if a feed visit (``Store.events``, bridged, any subject) claims
  it. Confirmation is in memory, so a restart re-checks — harmless.
- **Clear** (``AudioKeeper.clear`` / ``clear_audio_dir``) empties the ring and the dir.

``AUDIO_OFFSET_MS`` is deliberately NOT applied here: the clip applies it when it
places chunks, so changing it re-times chunks already on disk.
"""
from __future__ import annotations

import logging
import os
import subprocess
import tempfile
import threading
import time
from collections import deque
from typing import Callable

import numpy as np

from compute.collection.audio_files import (
    AUDIO_CHUNK_MS,
    AUDIO_RETENTION_MS,
    audio_root,
    chunk_path,
    list_chunks,
)
from compute.collection.store import _BRIDGE_MAX_GAP_MS, _VISIT_GAP_MS
from shared.wire import AUDIO_RATE

logger = logging.getLogger(__name__)

SAMPLES_PER_MS = AUDIO_RATE / 1000.0  # 16
CHUNK_SAMPLES = int(AUDIO_CHUNK_MS * SAMPLES_PER_MS)  # 80 000
# Sliding window of the anchor's minimum.
ANCHOR_WINDOW_MS = 60_000
# RAM ring of undecided chunks (~6 MB of PCM at 3 min).
RING_MS = 180_000
# A chunk is decided this long after its end: a motion frame up to 1 s after the
# chunk still pads over it, and the collector needs a moment to store it.
CLOSE_DELAY_MS = 2_000
# A motion cluster's reach either side when deciding overlap / claim.
CLUSTER_PAD_MS = 1_000
# A chunk in a gap after a cluster is decided once it is this old (from its end).
GAP_DECIDE_MS = 150_000
# The claim sweep looks only at files at least this old (from their start) ...
SWEEP_MIN_AGE_MS = 10 * 60_000
# ... and runs this often (and once at launch).
SWEEP_INTERVAL_S = 60.0
# The decision tick.
TICK_S = 1.0
# yolo_oracle's persisted frame watermark (compute/learning/yolo_oracle.py).
_YOLO_WATERMARK_KEY = "yolo_oracle_watermark"
# A chunk encode should take well under a second; a hung ffmpeg is killed after this.
_ENCODE_TIMEOUT_S = 20.0
# AAC bitrate of a stored chunk (~15 MB per kept hour).
_CHUNK_BITRATE = "32k"


# --- Stamping -------------------------------------------------------------------


class Anchor:
    """Wall time (PC clock, ms) of sample 0 of the current capture epoch.

    ``observe`` one part at a time; ``value`` is the minimum ``arrival − age −
    (last index)/16`` over the last ``window_ms`` of arrivals (a monotonic deque),
    so a part that queued behind the network reads later and never moves the
    anchor, while the Pi's sound clock drifting against the PC is absorbed as old
    minima slide out of the window.
    """

    def __init__(self, window_ms: int = ANCHOR_WINDOW_MS) -> None:
        self._window_ms = window_ms
        self.epoch: "str | None" = None
        self._q: "deque[tuple[float, float]]" = deque()  # (arrival_ms, estimate), estimates ascending

    def reset(self) -> None:
        self.epoch = None
        self._q.clear()

    def observe(self, epoch: str, seq: int, n_samples: int, age_ms: int, arrival_ms: float) -> None:
        if epoch != self.epoch:
            self.reset()
            self.epoch = epoch
        last_idx = seq + max(n_samples, 1) - 1
        est = arrival_ms - age_ms - last_idx / SAMPLES_PER_MS
        while self._q and self._q[-1][1] >= est:
            self._q.pop()
        self._q.append((arrival_ms, est))
        while self._q and self._q[0][0] < arrival_ms - self._window_ms:
            self._q.popleft()

    @property
    def value(self) -> "float | None":
        return self._q[0][1] if self._q else None

    def sample_ms(self, idx: int) -> float:
        """Wall time of sample ``idx`` of the current epoch (requires an observation)."""
        if not self._q:
            raise RuntimeError("anchor has no observation")
        return self._q[0][1] + idx / SAMPLES_PER_MS


# --- Chunking -------------------------------------------------------------------


class Chunker:
    """5 s chunks of mono int16 PCM on whole-chunk boundaries of the PC clock.

    Placement is on the absolute sample grid ``round(t_ms × 16)``, so chunk ``k``
    holds grid samples ``[k·80000, (k+1)·80000)`` and starts at ``k·5000`` ms.
    Unwritten samples stay zero (silence). Chunks already taken, or older than the
    ring, ignore late samples. Not thread-safe; the keeper locks around it.
    """

    def __init__(self, ring_ms: int = RING_MS) -> None:
        self._ring_ms = ring_ms
        self._chunks: "dict[int, np.ndarray]" = {}  # chunk index → PCM
        self._done: "set[int]" = set()  # indices taken (written or dropped)

    def add(self, t0_ms: float, pcm: "np.ndarray", now_ms: float) -> None:
        if pcm.size == 0:
            return
        g = int(round(t0_ms * SAMPLES_PER_MS))
        oldest_k = int((now_ms - self._ring_ms) // AUDIO_CHUNK_MS)
        i = 0
        n = pcm.size
        while i < n:
            k, off = divmod(g + i, CHUNK_SAMPLES)
            take = min(CHUNK_SAMPLES - off, n - i)
            if k >= oldest_k and k not in self._done:
                buf = self._chunks.get(k)
                if buf is None:
                    buf = self._chunks[k] = np.zeros(CHUNK_SAMPLES, dtype=np.int16)
                buf[off:off + take] = pcm[i:i + take]
            i += take
        self._expire(now_ms)

    def _expire(self, now_ms: float) -> None:
        oldest_k = int((now_ms - self._ring_ms) // AUDIO_CHUNK_MS)
        for k in [k for k in self._chunks if k < oldest_k]:
            del self._chunks[k]
        self._done = {k for k in self._done if k >= oldest_k}

    def closed(self, now_ms: float, delay_ms: int = CLOSE_DELAY_MS) -> "list[int]":
        """Start times (ms) of held chunks whose end is ``delay_ms`` in the past."""
        return sorted(
            k * AUDIO_CHUNK_MS for k in self._chunks
            if (k + 1) * AUDIO_CHUNK_MS + delay_ms <= now_ms
        )

    def take(self, start_ms: int) -> "np.ndarray | None":
        """Remove and return a chunk's PCM, marking it decided."""
        k = start_ms // AUDIO_CHUNK_MS
        self._done.add(k)
        return self._chunks.pop(k, None)

    def held(self) -> "list[int]":
        return sorted(k * AUDIO_CHUNK_MS for k in self._chunks)

    def clear(self) -> None:
        self._chunks.clear()
        self._done.clear()


# --- First decision --------------------------------------------------------------

KEEP, DROP, WAIT = "keep", "drop", "wait"


def motion_window(start_ms: int) -> "tuple[int, int]":
    """The recv_ts range of motion frames ``decide_capture`` needs for a chunk."""
    reach = _BRIDGE_MAX_GAP_MS + CLUSTER_PAD_MS + _VISIT_GAP_MS
    return start_ms - reach, start_ms + AUDIO_CHUNK_MS + reach


def _clusters(motion_ts: "list[int]") -> "list[tuple[int, int]]":
    """``(first, last)`` recv_ts per motion cluster, split at gaps > ``_VISIT_GAP_MS``
    (the rule ``Store._gap_split`` applies to the feed)."""
    out: "list[tuple[int, int]]" = []
    for ts in motion_ts:
        if out and ts - out[-1][1] <= _VISIT_GAP_MS:
            out[-1] = (out[-1][0], ts)
        else:
            out.append((ts, ts))
    return out


def decide_capture(start_ms: int, motion_ts: "list[int]", now_ms: float) -> str:
    """Keep, drop, or wait on the closed chunk ``[start, start + 5 s)``.

    ``motion_ts`` are the ascending recv_ts of motion frames in ``motion_window``.
    Keep at once when a cluster padded by 1 s overlaps the chunk. Otherwise the
    chunk is in a gap: with no cluster within the bridge cap before it, nothing can
    bridge across it — drop. With the next cluster already seen, keep iff the gap
    is ≤ ``_BRIDGE_MAX_GAP_MS``. With none seen yet, wait until the chunk is 2.5 min
    old (by then any bridgeable next cluster has arrived), then drop.
    """
    end = start_ms + AUDIO_CHUNK_MS
    clusters = _clusters(motion_ts)
    for first, last in clusters:
        if first - CLUSTER_PAD_MS < end and last + CLUSTER_PAD_MS > start_ms:
            return KEEP
    prev = [c for c in clusters if c[1] + CLUSTER_PAD_MS <= start_ms]
    nxt = [c for c in clusters if c[0] - CLUSTER_PAD_MS >= end]
    if not prev or start_ms - prev[-1][1] > _BRIDGE_MAX_GAP_MS:
        return DROP
    if nxt:
        return KEEP if nxt[0][0] - prev[-1][1] <= _BRIDGE_MAX_GAP_MS else DROP
    return DROP if now_ms - end >= GAP_DECIDE_MS else WAIT


# --- Encoding --------------------------------------------------------------------


def encode_chunk(pcm: "np.ndarray", dest: str, ffmpeg_exe: "str | None" = None) -> None:
    """Encode mono 16 kHz int16 PCM to AAC-LC ``.m4a`` at ``dest``, atomically.

    The PCM goes to ffmpeg through a temp ``.raw`` beside the destination (the
    clip's ``_popen_low_priority`` launcher gives ffmpeg no stdin), the output to a
    temp ``.m4a.tmp``, renamed into place only on success — so ``list_chunks`` never
    sees a half-written file. Raises ``RuntimeError`` on an ffmpeg failure.
    """
    from compute.api import clip

    exe = ffmpeg_exe or clip.ffmpeg_tool()[0]
    root = os.path.dirname(dest)
    os.makedirs(root, exist_ok=True)
    fd, raw = tempfile.mkstemp(prefix=".pcm-", suffix=".raw", dir=root)
    tmp = dest + ".tmp"
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(np.ascontiguousarray(pcm, dtype="<i2").tobytes())
        cmd = [
            exe, "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
            "-f", "s16le", "-ar", str(AUDIO_RATE), "-ac", "1", "-i", raw,
            "-c:a", "aac", "-b:a", _CHUNK_BITRATE, "-ar", str(AUDIO_RATE), "-ac", "1",
            "-f", "mp4", tmp,
        ]
        proc = clip._popen_low_priority(cmd, subprocess.PIPE)
        try:
            _, err = proc.communicate(timeout=_ENCODE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise RuntimeError("chunk encode timed out")
        if proc.returncode != 0:
            tail = (err or b"").decode("utf-8", "replace").strip()[-300:]
            raise RuntimeError(f"ffmpeg exited {proc.returncode}: {tail}")
        os.replace(tmp, dest)
    finally:
        for p in (raw, tmp):
            try:
                os.remove(p)
            except FileNotFoundError:
                pass


def clear_audio_dir(root: str) -> int:
    """Delete every file under the audio dir (chunks and temp names). Returns the count."""
    n = 0
    try:
        names = os.listdir(root)
    except FileNotFoundError:
        return 0
    for name in names:
        try:
            os.remove(os.path.join(root, name))
            n += 1
        except (FileNotFoundError, IsADirectoryError, PermissionError):
            pass
    return n


# --- The keeper ------------------------------------------------------------------


class AudioKeeper:
    """Two daemon threads: a reader (``/audio`` → anchor → chunker) and a ticker
    (capture decisions every second, the sweep every minute and at launch).

    ``client`` is an ``EdgeClient`` (only ``iter_audio_reconnecting`` is used);
    ``now`` and ``encoder`` are injectable for tests.
    """

    def __init__(
        self,
        client,
        store,
        *,
        root: "str | None" = None,
        now: "Callable[[], float] | None" = None,
        encoder: "Callable[[np.ndarray, str], None] | None" = None,
    ) -> None:
        self._client = client
        self._store = store
        self.root = root or audio_root(store.media_root)
        self._now = now or (lambda: time.time() * 1000.0)
        self._encode = encoder or encode_chunk
        self._anchor = Anchor()
        self._chunker = Chunker()
        self._lock = threading.Lock()  # anchor + chunker + generation
        self._disk_lock = threading.Lock()  # writes / deletes under root
        self._generation = 0  # bumped by clear(), so an in-flight encode is discarded
        self._confirmed: "set[int]" = set()
        self._stop = threading.Event()
        self._threads: "list[threading.Thread]" = []
        self._last_sweep = 0.0
        self.last_error: "str | None" = None

    # -- lifecycle --

    def start(self) -> None:
        if self._threads:
            return
        self._stop.clear()
        self._threads = [
            threading.Thread(target=self._read_loop, name="audio-reader", daemon=True),
            threading.Thread(target=self._tick_loop, name="audio-ticker", daemon=True),
        ]
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        self._stop.set()

    def join(self, timeout: float = 5.0) -> None:
        for t in self._threads:
            t.join(timeout)
        self._threads = []

    @property
    def running(self) -> bool:
        return any(t.is_alive() for t in self._threads)

    # -- reading --

    def ingest(self, part) -> None:
        """Place one ``AudioPart`` (or reset on an ``AudioReconnect``)."""
        from compute.ingest.client import AudioReconnect

        with self._lock:
            if isinstance(part, AudioReconnect):
                self._anchor.reset()
                return
            pcm = np.frombuffer(part.pcm, dtype="<i2")
            self._anchor.observe(part.meta.epoch, part.meta.seq, pcm.size, part.meta.age_ms, part.arrival_ms)
            t0 = self._anchor.sample_ms(part.meta.seq)
            self._chunker.add(t0, pcm, self._now())

    def _read_loop(self) -> None:
        while not self._stop.is_set():
            try:
                for part in self._client.iter_audio_reconnecting(stop=self._stop):
                    self.ingest(part)
                    if self._stop.is_set():
                        return
            except Exception as exc:  # never let the reader die silently
                self.last_error = f"audio reader: {exc}"
                logger.exception("audio reader failed; restarting")
                self._stop.wait(5.0)

    # -- deciding --

    def tick(self) -> None:
        """Decide every closed chunk in the ring: write, drop, or leave waiting."""
        now = self._now()
        with self._lock:
            starts = self._chunker.closed(now)
        for start in starts:
            lo, hi = motion_window(start)
            motion = self._store.motion_recv_ts_between(lo, hi)
            verdict = decide_capture(start, motion, now)
            if verdict == WAIT:
                continue
            with self._lock:
                pcm = self._chunker.take(start)
                gen = self._generation
            if verdict == KEEP and pcm is not None:
                self._write(start, pcm, gen)

    def _write(self, start: int, pcm: "np.ndarray", gen: int) -> None:
        with self._disk_lock:
            if gen != self._generation:
                return  # cleared since this chunk was taken
            try:
                self._encode(pcm, chunk_path(self.root, start))
                self.last_error = None
            except Exception as exc:
                self.last_error = f"chunk encode: {exc}"
                logger.warning("audio chunk %s not written: %s", start, exc)

    def _tick_loop(self) -> None:
        try:
            self.sweep()  # the launch sweep
        except Exception:
            logger.exception("audio launch sweep failed")
        self._last_sweep = time.monotonic()
        while not self._stop.wait(TICK_S):
            try:
                self.tick()
                if time.monotonic() - self._last_sweep >= SWEEP_INTERVAL_S:
                    self._last_sweep = time.monotonic()
                    self.sweep()
            except Exception as exc:
                self.last_error = f"audio tick: {exc}"
                logger.exception("audio tick failed")

    # -- sweeping --

    def _covered_through(self) -> "tuple[bool, int | None]":
        """``(caught_up, recv_ts)`` of the detection worker's watermark frame."""
        raw = self._store.get_setting(_YOLO_WATERMARK_KEY)
        wm = int(raw) if raw is not None else 0
        hi = self._store.frame_id_bounds()[1]
        if hi is None:
            return True, None
        return wm >= hi, self._store.frame_recv_ts(wm) if wm else None

    def sweep(self) -> None:
        """The 48 h rule, then the claim check on old-enough, covered, unconfirmed files."""
        now = self._now()
        chunks = list_chunks(self.root)
        keep: "list[tuple[int, str]]" = []
        with self._disk_lock:
            for start, path in chunks:
                if start < now - AUDIO_RETENTION_MS:
                    _remove(path)
                    self._confirmed.discard(start)
                else:
                    keep.append((start, path))
        caught_up, wm_ts = self._covered_through()

        def covered(start: int) -> bool:
            # Detection decides the bridge, and the bridge's far side lies up to the cap
            # after the chunk — so the chunk's grouping is final only once detection has
            # passed that far, or has caught up with every stored frame.
            if caught_up:
                return True
            return wm_ts is not None and wm_ts >= start + AUDIO_CHUNK_MS + _BRIDGE_MAX_GAP_MS

        due = [
            (s, p) for s, p in keep
            if s not in self._confirmed and now - s >= SWEEP_MIN_AGE_MS and covered(s)
        ]
        for group in _groups(due):
            self._claim(group)

    def _claim(self, group: "list[tuple[int, str]]") -> None:
        reach = _BRIDGE_MAX_GAP_MS + CLUSTER_PAD_MS + _VISIT_GAP_MS
        t0 = group[0][0] - reach
        t1 = group[-1][0] + AUDIO_CHUNK_MS + reach
        since, until = self._store.resolve_ts_range(t0, t1)
        spans: "list[tuple[int, int]]" = []
        floor = None  # chunks before this may sit in a truncated (partial) event
        if since is not None and until is not None and since <= until:
            res = self._store.events(since, until, min_frames=1, with_subject=False)
            spans = [(e["start_ts"] - CLUSTER_PAD_MS, e["end_ts"] + CLUSTER_PAD_MS) for e in res["events"]]
            if res.get("truncated"):
                floor = min((s for s, _ in spans), default=t1)
        with self._disk_lock:
            for start, path in group:
                end = start + AUDIO_CHUNK_MS
                if any(a < end and b > start for a, b in spans):
                    self._confirmed.add(start)
                elif floor is not None and start < floor:
                    continue  # undecidable this round
                elif os.path.exists(path):
                    _remove(path)

    # -- clear --

    def clear(self) -> int:
        """Empty the RAM ring and the audio dir (the admin's Clear)."""
        with self._lock:
            self._chunker.clear()
            self._generation += 1
        with self._disk_lock:
            self._confirmed.clear()
            return clear_audio_dir(self.root)

    def status(self) -> dict:
        with self._lock:
            held = len(self._chunker.held())
        return {
            "running": self.running,
            "files": len(list_chunks(self.root)),
            "held_chunks": held,
            "last_error": self.last_error,
        }


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def _groups(chunks: "list[tuple[int, str]]", max_span_ms: int = 10 * 60_000) -> "list[list[tuple[int, str]]]":
    """Split ascending chunks into runs whose span stays under ``max_span_ms`` and whose
    neighbours are within the bridge cap — one ``events`` read per run."""
    out: "list[list[tuple[int, str]]]" = []
    for c in chunks:
        if out and c[0] - out[-1][-1][0] <= _BRIDGE_MAX_GAP_MS and c[0] - out[-1][0][0] <= max_span_ms:
            out[-1].append(c)
        else:
            out.append([c])
    return out
