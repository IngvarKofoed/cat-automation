"""Tests for the edge microphone capture (edge/actuators/mic.py). No ALSA: a fake
``arecord`` process whose stdout the test feeds."""
from __future__ import annotations

import io
import math
import queue
import time

import numpy as np

from edge.actuators import mic as micmod
from edge.actuators.mic import BLOCK_BYTES, BLOCK_FRAMES, RING_SAMPLES, MicCapture


class FakeStdout:
    def __init__(self) -> None:
        self.q: "queue.Queue[bytes | None]" = queue.Queue()
        self.buf = b""
        self.eof = False

    def feed(self, data: bytes) -> None:
        self.q.put(data)

    def close_eof(self) -> None:
        self.q.put(None)

    def read(self, n: int) -> bytes:
        while not self.buf and not self.eof:
            item = self.q.get()
            if item is None:
                self.eof = True
            else:
                self.buf += item
        out, self.buf = self.buf[:n], self.buf[n:]
        return out


class FakeProc:
    def __init__(self, stderr: bytes = b"", code: "int | None" = None) -> None:
        self.stdout = FakeStdout()
        self.stderr = io.BytesIO(stderr)
        self.code = code
        self.argv: "list[str]" = []

    def poll(self):
        return self.code

    def terminate(self):
        if self.code is None:
            self.code = -15
        self.stdout.close_eof()

    def kill(self):
        self.terminate()

    def wait(self, timeout=None):
        return self.code


class Popen:
    """Hands out FakeProcs in order; records argv."""

    def __init__(self, *procs) -> None:
        self.procs = list(procs)
        self.argvs: "list[list[str]]" = []

    def __call__(self, argv):
        self.argvs.append(argv)
        p = self.procs.pop(0)
        if isinstance(p, Exception):
            raise p
        return p


def stereo(left, right) -> bytes:
    a = np.empty(len(left) * 2, dtype="<i2")
    a[0::2] = left
    a[1::2] = right
    return a.tobytes()


def block(value_l=0, value_r=0) -> bytes:
    return stereo(np.full(BLOCK_FRAMES, value_l), np.full(BLOCK_FRAMES, value_r))


def wait_until(pred, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.005)
    return False


def make(proc, **kw):
    m = MicCapture(popen=Popen(proc), which=lambda _: "/usr/bin/arecord", device=kw.pop("device", None), **kw)
    return m


def test_argv_device_env(monkeypatch):
    monkeypatch.setenv(micmod.CAPTURE_DEVICE_ENV, "plughw:CARD=x,DEV=0")
    assert "-D" in MicCapture().argv()
    assert MicCapture().argv() == [
        "arecord", "-q", "-D", "plughw:CARD=x,DEV=0", "-f", "S16_LE", "-r", "16000", "-c", "2", "-t", "raw"
    ]
    monkeypatch.setenv(micmod.CAPTURE_DEVICE_ENV, "")
    assert "-D" not in MicCapture().argv()


def test_mono_average_and_tagging():
    p = FakeProc()
    m = make(p)
    m.start()
    try:
        p.stdout.feed(block(1000, 3001))
        p.stdout.feed(block(-5, -6))
        assert wait_until(lambda: m.status()["epoch"] and len(m.blocks_from(None, None)) == 0 and m._next_seq == 2 * BLOCK_FRAMES)
        epoch = m.epoch
        blocks = m.blocks_from(epoch, 0)
        assert [b.seq for b in blocks] == [0, BLOCK_FRAMES]
        a = np.frombuffer(blocks[0].pcm, dtype="<i2")
        assert len(a) == BLOCK_FRAMES and set(a.tolist()) == {2000}  # (1000+3001)>>1
        b = np.frombuffer(blocks[1].pcm, dtype="<i2")
        assert set(b.tolist()) == {-6}  # floor((-5-6)/2) = -6
        assert blocks[1].mono_ts >= blocks[0].mono_ts
    finally:
        m.stop()


def test_ring_bound_and_resume_rules():
    p = FakeProc()
    m = make(p)
    m.start()
    try:
        n = RING_SAMPLES // BLOCK_FRAMES + 5  # 55 blocks, ring holds 50
        for i in range(n):
            p.stdout.feed(block(i, i))
        assert wait_until(lambda: m._next_seq == n * BLOCK_FRAMES)
        epoch = m.epoch
        ring = m.blocks_from(epoch, 0)  # older than ring -> oldest block
        assert sum(b.samples for b in ring) == RING_SAMPLES
        assert ring[0].seq == 5 * BLOCK_FRAMES
        # In-ring resume trims to the exact sample.
        want = 20 * BLOCK_FRAMES + 100
        got = m.blocks_from(epoch, want)
        assert got[0].seq == want and got[0].samples == BLOCK_FRAMES - 100
        assert got[-1].seq == (n - 1) * BLOCK_FRAMES
        # Unknown epoch, no epoch, beyond the edge -> live edge (no backlog).
        assert m.blocks_from("nope", 0) == []
        assert m.blocks_from(None, None) == []
        assert m.blocks_from(epoch, n * BLOCK_FRAMES + 10) == []
        assert m.open_reader(epoch, None)[2] == n * BLOCK_FRAMES
    finally:
        m.stop()


def test_wait_blocks_wakes_and_ends_on_stop():
    p = FakeProc()
    m = make(p)
    m.start()
    try:
        p.stdout.feed(block())
        assert wait_until(lambda: m._next_seq == BLOCK_FRAMES)
        epoch = m.epoch
        assert m.wait_blocks(epoch, BLOCK_FRAMES, timeout=0.05) == []
        p.stdout.feed(block())
        got = m.wait_blocks(epoch, BLOCK_FRAMES, timeout=2)
        assert [b.seq for b in got] == [BLOCK_FRAMES]
    finally:
        m.stop()
    assert m.wait_blocks(epoch, 0, timeout=0.05) is None


def test_exit_sets_error_then_retries_with_new_epoch():
    p1 = FakeProc(stderr=b"arecord: main:831: audio open error\n")
    p2 = FakeProc()
    m = MicCapture(popen=Popen(p1, p2), which=lambda _: "x", retry_s=0.05)
    m.start()
    try:
        p1.stdout.feed(block())
        assert wait_until(lambda: m.capturing)
        first = m.epoch
        p1.code = 1
        p1.stdout.close_eof()
        assert wait_until(lambda: m.status()["last_error"] is not None)
        err = m.status()["last_error"]
        assert "exited (code 1)" in err and "audio open error" in err
        assert wait_until(lambda: m.capturing and m.epoch != first)
        assert m.status()["last_error"] is None
        p2.stdout.feed(block())
        assert wait_until(lambda: m._next_seq == BLOCK_FRAMES)  # seq restarted at 0
    finally:
        m.stop()


def test_not_found():
    m = MicCapture(popen=Popen(FileNotFoundError()), which=lambda _: None, retry_s=60)
    m.start()
    try:
        assert wait_until(lambda: m.status()["last_error"] == "arecord not found")
        s = m.status()
        assert s["capturing"] is False and s["available"] is False and s["level_dbfs"] is None
    finally:
        m.stop()


def test_levels_sine_and_silence():
    p = FakeProc()
    m = make(p)
    m.start()
    try:
        t = np.arange(BLOCK_FRAMES)
        sine = np.round(32767 * np.sin(2 * np.pi * 1000 * t / 16000)).astype(np.int16)
        p.stdout.feed(stereo(sine, sine))
        p.stdout.feed(block(0, 0))
        assert wait_until(lambda: len(m.levels()) == 4)
        lv = m.levels()
        assert lv[0].peak_dbfs > -0.1
        assert math.isclose(lv[0].rms_dbfs, lv[0].peak_dbfs - 3.01, abs_tol=0.1)
        assert lv[2].rms_dbfs == -120.0 and lv[2].peak_dbfs == -120.0
        assert m.levels(since_mono=lv[-1].mono_ts) == []
        assert m.status()["level_dbfs"] == -120.0
    finally:
        m.stop()
