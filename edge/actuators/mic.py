"""The edge's microphone: one ``arecord`` capture, read in-process by two consumers.

docs/specs/2026-12-30-mic-sound-in-visit-videos.md ("Edge: one capture, two readers").
A single ``arecord -f S16_LE -r 16000 -c 2 -t raw`` runs for the life of the server (the
HAT's capture device is stereo-only; duplex with playback is measured working). A reader
thread cuts its output into ~200 ms blocks, averages L and R to mono, and:

- appends each block to a ~10 s ring, tagged ``(epoch, seq, mono_ts)`` — ``seq`` is the
  index of the block's first sample, from 0 at each capture start; ``epoch`` is a random id
  per start, so ``(epoch, seq)`` names a sample for good; ``mono_ts`` is ``time.monotonic()``
  when the block's last sample was read. ``GET /audio`` serves these.
- appends one RMS/peak dBFS reading per 100 ms to a short ring (``levels``) — the hook the
  heard-check reads in-process.

Nothing is written to disk. If ``arecord`` is missing or exits, ``last_error`` says why and
the capture retries every ``RETRY_S`` with a NEW epoch (seq restarting at 0).

Mono mix: integer ``(L + R) >> 1`` on int32 (floor division by two, no clipping possible).
``level_dbfs`` (status) is the PEAK of the most recent 100 ms reading.
"""
from __future__ import annotations

import logging
import math
import os
import secrets
import shutil
import subprocess
import threading
import time
from collections import deque
from typing import NamedTuple

import numpy as np

log = logging.getLogger(__name__)

# Env var naming a non-default ALSA capture device for ``arecord -D``.
CAPTURE_DEVICE_ENV = "CAT_EDGE_ALSA_CAPTURE_DEVICE"

RATE = 16000
CHANNELS = 2
BLOCK_FRAMES = 3200  # 200 ms
BLOCK_BYTES = BLOCK_FRAMES * CHANNELS * 2
RING_SAMPLES = 10 * RATE
LEVEL_SAMPLES = RATE // 10  # one reading per 100 ms
LEVEL_RING = 600  # 60 s of readings
SILENCE_DBFS = -120.0
RETRY_S = 30.0
_STDERR_TAIL_CHARS = 400
_EXIT_WAIT_S = 2.0


class Block(NamedTuple):
    """One mono block: ``seq`` = index of its first sample, ``pcm`` = int16 little-endian bytes."""

    seq: int
    pcm: bytes
    mono_ts: float  # time.monotonic() when its last sample was read

    @property
    def samples(self) -> int:
        return len(self.pcm) // 2


class Level(NamedTuple):
    mono_ts: float
    rms_dbfs: float
    peak_dbfs: float


def _dbfs(x: float) -> float:
    return SILENCE_DBFS if x <= 0 else max(SILENCE_DBFS, 20.0 * math.log10(x))


def default_popen(argv: "list[str]"):
    return subprocess.Popen(
        argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )


class MicCapture:
    def __init__(
        self,
        popen=None,
        which=None,
        device: "str | None" = None,
        retry_s: float = RETRY_S,
        clock=time.monotonic,
    ) -> None:
        self._popen = popen or default_popen
        self._which = which or shutil.which
        self._device = device if device is not None else (os.environ.get(CAPTURE_DEVICE_ENV) or None)
        self._retry_s = retry_s
        self._clock = clock
        self._cond = threading.Condition()
        self._stop_evt = threading.Event()
        self._thread: "threading.Thread | None" = None
        self._proc = None
        self._blocks: "deque[Block]" = deque()
        self._ring_samples = 0
        self._next_seq = 0
        self._levels: "deque[Level]" = deque(maxlen=LEVEL_RING)
        self._epoch: "str | None" = None
        self._capturing = False
        self._last_error: "str | None" = None

    # --- lifecycle -------------------------------------------------------------------

    def argv(self) -> "list[str]":
        argv = ["arecord", "-q"]
        if self._device:
            argv += ["-D", self._device]
        return argv + ["-f", "S16_LE", "-r", str(RATE), "-c", str(CHANNELS), "-t", "raw"]

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run, name="mic-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        proc = self._proc
        if proc is not None:
            self._end_proc(proc)
        with self._cond:
            self._capturing = False
            self._cond.notify_all()
        t = self._thread
        if t is not None:
            t.join(timeout=5)
        self._thread = None

    close = stop

    @staticmethod
    def _end_proc(proc) -> None:
        try:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=_EXIT_WAIT_S)
            except Exception:  # noqa: BLE001 — TimeoutExpired or a fake without timeout
                proc.kill()
        except Exception:  # noqa: BLE001
            pass

    # --- the capture loop ------------------------------------------------------------

    def _run(self) -> None:
        while not self._stop_evt.is_set():
            self._capture_once()
            if self._stop_evt.wait(self._retry_s):
                break
        with self._cond:
            self._capturing = False
            self._cond.notify_all()

    def _set_error(self, msg: str) -> None:
        log.warning("mic: %s", msg)
        with self._cond:
            self._last_error = msg
            self._capturing = False
            self._cond.notify_all()

    def _capture_once(self) -> None:
        try:
            proc = self._popen(self.argv())
        except FileNotFoundError:
            self._set_error("arecord not found")
            return
        except OSError as e:
            self._set_error(f"arecord failed to start: {e}")
            return
        self._proc = proc
        with self._cond:
            self._epoch = secrets.token_hex(4)
            self._blocks.clear()
            self._ring_samples = 0
            self._next_seq = 0
            self._last_error = None
            self._capturing = True
            self._cond.notify_all()
        try:
            while not self._stop_evt.is_set():
                raw = self._read_block(proc.stdout)
                if raw is None:
                    break
                stereo = np.frombuffer(raw, dtype="<i2").reshape(-1, CHANNELS).astype(np.int32)
                mono = ((stereo[:, 0] + stereo[:, 1]) >> 1).astype("<i2")
                self._append(mono)
        except (OSError, ValueError) as e:
            if not self._stop_evt.is_set():
                self._set_error(f"arecord read failed: {e}")
                self._end_proc(proc)
                self._proc = None
                return
        if self._stop_evt.is_set():
            self._end_proc(proc)
            self._proc = None
            return
        self._end_proc(proc)
        code = proc.poll()
        tail = ""
        try:
            if getattr(proc, "stderr", None) is not None:
                tail = proc.stderr.read().decode("utf-8", "replace").strip()[-_STDERR_TAIL_CHARS:]
        except (OSError, ValueError, AttributeError):
            pass
        self._proc = None
        self._set_error(f"arecord exited (code {code})" + (f": {tail}" if tail else ""))

    @staticmethod
    def _read_block(stream) -> "bytes | None":
        """One whole block, or None at EOF (a partial tail is dropped)."""
        buf = b""
        while len(buf) < BLOCK_BYTES:
            chunk = stream.read(BLOCK_BYTES - len(buf))
            if not chunk:
                return None
            buf += chunk
        return buf

    def _append(self, mono: "np.ndarray") -> None:
        now = self._clock()
        with self._cond:
            blk = Block(self._next_seq, mono.tobytes(), now)
            self._next_seq += blk.samples
            self._blocks.append(blk)
            self._ring_samples += blk.samples
            while self._ring_samples > RING_SAMPLES and len(self._blocks) > 1:
                self._ring_samples -= self._blocks.popleft().samples
            # Level readings: one per 100 ms of this block (blocks are whole multiples).
            for i in range(0, len(mono) - LEVEL_SAMPLES + 1, LEVEL_SAMPLES):
                seg = mono[i : i + LEVEL_SAMPLES].astype(np.float64) / 32768.0
                rms = float(np.sqrt(np.mean(seg * seg)))
                peak = float(np.max(np.abs(seg)))
                self._levels.append(Level(now, _dbfs(rms), _dbfs(peak)))
            self._cond.notify_all()

    # --- queries ---------------------------------------------------------------------

    @property
    def available(self) -> bool:
        return self._capturing or self._which("arecord") is not None

    @property
    def capturing(self) -> bool:
        with self._cond:
            return self._capturing

    @property
    def epoch(self) -> "str | None":
        with self._cond:
            return self._epoch

    def levels(self, since_mono: float = 0.0) -> "list[Level]":
        """Readings newer than ``since_mono`` (monotonic), oldest first."""
        with self._cond:
            return [lv for lv in self._levels if lv.mono_ts > since_mono]

    def status(self) -> dict:
        with self._cond:
            level = self._levels[-1].peak_dbfs if (self._capturing and self._levels) else None
            capturing = self._capturing
            epoch = self._epoch if capturing else None
            err = self._last_error
        return {
            "available": capturing or self._which("arecord") is not None,
            "capturing": capturing,
            "device": self._device,
            "epoch": epoch,
            "level_dbfs": None if level is None else round(level, 1),
            "last_error": err,
        }

    # --- /audio support --------------------------------------------------------------

    def open_reader(self, epoch: "str | None", from_seq: "int | None"):
        """Atomic start of a new reader → ``(live_epoch, blocks, next_seq)``.

        Resume rules: same epoch and ``from_seq`` in the ring → from exactly that sample
        (the containing block is trimmed so its seq == from_seq); same epoch but older
        than the ring → from the oldest block; anything else → the live edge (no backlog).
        ``live_epoch`` is None when not capturing.
        """
        with self._cond:
            if not self._capturing or self._epoch is None:
                return None, [], 0
            blocks: "list[Block]" = []
            if epoch == self._epoch and from_seq is not None and self._blocks:
                oldest = self._blocks[0].seq
                if from_seq < oldest:
                    blocks = list(self._blocks)
                elif from_seq < self._next_seq:
                    for b in self._blocks:
                        end = b.seq + b.samples
                        if end <= from_seq:
                            continue
                        if b.seq < from_seq:
                            off = (from_seq - b.seq) * 2
                            b = Block(from_seq, b.pcm[off:], b.mono_ts)
                        blocks.append(b)
            return self._epoch, blocks, self._next_seq

    def blocks_from(self, epoch: "str | None", from_seq: "int | None") -> "list[Block]":
        return self.open_reader(epoch, from_seq)[1]

    def wait_blocks(self, epoch: str, next_seq: int, timeout: float = 1.0) -> "list[Block] | None":
        """Blocks with ``seq >= next_seq`` once any exist ([] on timeout).

        None when the epoch changed or capture stopped — the response should end.
        """
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                if not self._capturing or self._epoch != epoch:
                    return None
                if self._next_seq > next_seq:
                    return [b for b in self._blocks if b.seq >= next_seq]
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return []
                self._cond.wait(remaining)
