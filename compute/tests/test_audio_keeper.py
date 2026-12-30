"""Tests for the door-mic keeper (compute/collection/audio_keeper.py) and the chunk-file
contract (compute/collection/audio_files.py) — see the mic-sound-in-visit-videos spec."""
from __future__ import annotations

import os
import subprocess

import numpy as np
import pytest

from compute.collection import audio_files, audio_keeper as ak
from compute.collection.audio_files import AUDIO_CHUNK_MS, chunk_path, chunks_overlapping, list_chunks
from compute.collection.store import VISIT_BRIDGE_SINCE_KEY, Store
from compute.ingest import StreamFrame
from compute.ingest.client import AudioPart, AudioReconnect
from shared.wire import AudioPartMeta, StreamFrameMeta

BASE = 1_700_000_000_000  # a multiple of 5000
_JPEG = b"\xff\xd8\xff\xe0fake\xff\xd9"
H = 3600 * 1000


# --- chunk files -------------------------------------------------------------


def test_chunk_files(tmp_path):
    root = str(tmp_path / "audio")
    assert list_chunks(root) == []  # missing dir → none
    os.makedirs(root)
    for s in (BASE, BASE + 5000, BASE + 20000):
        open(chunk_path(root, s), "wb").close()
    open(os.path.join(root, f"{BASE + 10000}.m4a.tmp"), "wb").close()
    open(os.path.join(root, ".pcm-x.raw"), "wb").close()
    assert [s for s, _ in list_chunks(root)] == [BASE, BASE + 5000, BASE + 20000]
    assert [s for s, _ in chunks_overlapping(root, BASE + 4999, BASE + 5001)] == [BASE, BASE + 5000]
    assert [s for s, _ in chunks_overlapping(root, BASE + 10000, BASE + 20000)] == []
    assert [s for s, _ in chunks_overlapping(root, BASE + 10000, BASE + 20001)] == [BASE + 20000]


def test_audio_root_is_sibling_of_media(tmp_path):
    assert audio_files.audio_root(str(tmp_path / "media")) == str(tmp_path / "audio")


# --- anchor --------------------------------------------------------------------


def test_anchor_takes_minimum_and_ignores_late_arrivals():
    a = ak.Anchor()
    # True sample-0 time T. Each 200 ms block (3200 samples) is sent when captured,
    # with network delay of 5 ms, plus jitter on some parts.
    T = BASE + 123.0
    jitter = [0, 40, 0, 300, 10, 0, 90, 0]
    for i, j in enumerate(jitter):
        seq = i * 3200
        last_sample_ms = T + (seq + 3199) / 16
        a.observe("e", seq, 3200, age_ms=2, arrival_ms=last_sample_ms + 2 + 5 + j)
        assert a.value == pytest.approx(T + 5, abs=0.001)  # late parts never move it


def test_anchor_resets_on_new_epoch():
    a = ak.Anchor()
    a.observe("e1", 0, 3200, 0, BASE + 200)
    old = a.value
    a.observe("e2", 0, 3200, 0, BASE + 10_000)
    assert a.epoch == "e2"
    assert a.value == pytest.approx(BASE + 10_000 - 3199 / 16)
    assert a.value != old


def test_anchor_window_slides():
    a = ak.Anchor(window_ms=1000)
    a.observe("e", 0, 16, 0, BASE + 1)  # estimate BASE
    a.observe("e", 16, 16, 0, BASE + 2 + 50)  # estimate BASE+50 (later)
    assert a.value == pytest.approx(BASE + 1 - 15 / 16)
    a.observe("e", 16 * 200, 16, 0, BASE + 3000 + 200 + 50)
    assert a.value > BASE + 40  # the old minimum slid out


def test_reconnect_backlog_lands_at_right_time(tmp_path):
    k = _keeper(tmp_path, now=BASE + 60_000)
    # Live blocks of 1 s each, then a reconnect whose backlog of older blocks arrives
    # at once, each with an age telling how long ago it was captured.
    T = BASE + 10_000.0
    tone = np.full(16000, 1000, dtype=np.int16)
    k.ingest(_part("e", 0, tone, age=0, arrival=T + 999.9375 + 3))
    k.ingest(AudioReconnect("drop"))
    # The backlog: block 2 (samples 32000..) captured at T+2 s.. T+3 s, sent at T+6 s.
    k.ingest(_part("e", 32000, tone, age=int(6000 - 2999.9375), arrival=T + 6000 + 3))
    pcm = k._chunker._chunks[(BASE + 10_000) // AUDIO_CHUNK_MS]
    off = int(round(2000 * 16)) + int(round(3 * 16))  # T+2 s, plus the 3 ms network delay
    assert pcm[off - 2] == 0 and pcm[off + 2] == 1000


# --- chunker -------------------------------------------------------------------


def test_chunks_align_to_clock_and_fill_silence():
    c = ak.Chunker()
    now = BASE + 20_000
    # 3 s of tone 1 s into chunk BASE: 1 s..4 s, all inside chunk BASE.
    c.add(BASE + 1000, np.full(48000, 7, dtype=np.int16), now)
    # 2 s across a boundary: BASE+9000 .. BASE+11000 → chunks BASE+5000 and BASE+10000
    c.add(BASE + 9000, np.full(32000, 9, dtype=np.int16), now)
    assert c.held() == [BASE, BASE + 5000, BASE + 10000]
    a = c.take(BASE)
    assert a.size == 80000
    assert (a[:16000] == 0).all() and (a[16000:64000] == 7).all() and (a[64000:] == 0).all()
    b = c.take(BASE + 5000)
    assert (b[:64000] == 0).all() and (b[64000:] == 9).all()
    d = c.take(BASE + 10000)
    assert (d[:16000] == 9).all() and (d[16000:] == 0).all()
    # A taken chunk ignores late samples.
    c.add(BASE, np.full(10, 1, dtype=np.int16), now)
    assert c.held() == []


def test_chunker_closed_and_ring_expiry():
    c = ak.Chunker(ring_ms=60_000)
    c.add(BASE, np.ones(10, dtype=np.int16), BASE + 1)
    assert c.closed(BASE + 5000 + ak.CLOSE_DELAY_MS - 1) == []
    assert c.closed(BASE + 5000 + ak.CLOSE_DELAY_MS) == [BASE]
    c.add(BASE + 70_000, np.ones(10, dtype=np.int16), BASE + 70_000)
    assert c.held() == [BASE + 70_000]


# --- capture decision ------------------------------------------------------------


def _motion(start, end, step=200):
    return list(range(start, end + 1, step))


def test_overlapping_chunk_kept_at_once():
    m = _motion(BASE + 3000, BASE + 4000)
    assert ak.decide_capture(BASE, m, BASE + 7000) == ak.KEEP
    # The 1 s pad: a cluster starting 0.5 s after the chunk still claims it.
    assert ak.decide_capture(BASE, _motion(BASE + 5500, BASE + 6000), BASE + 7000) == ak.KEEP


def test_gap_chunk_waits_then_kept_when_bridgeable():
    prev = _motion(BASE, BASE + 2000)
    s = BASE + 30_000  # in the gap
    assert ak.decide_capture(s, prev, s + 10_000) == ak.WAIT
    nxt = _motion(BASE + 2000 + 100_000, BASE + 2000 + 101_000)
    assert ak.decide_capture(s, prev + nxt, s + 140_000) == ak.KEEP
    # With no next cluster by 2.5 min it is dropped.
    assert ak.decide_capture(s, prev, s + AUDIO_CHUNK_MS + ak.GAP_DECIDE_MS) == ak.DROP


def test_gap_over_cap_dropped():
    prev = _motion(BASE, BASE + 2000)
    nxt = _motion(BASE + 2000 + 130_000, BASE + 2000 + 131_000)
    assert ak.decide_capture(BASE + 30_000, prev + nxt, BASE + 200_000) == ak.DROP
    # A chunk further than the cap after the last cluster can never be bridged.
    assert ak.decide_capture(BASE + 125_000, prev, BASE + 131_000) == ak.DROP


def test_isolated_chunk_dropped():
    assert ak.decide_capture(BASE, [], BASE + 7000) == ak.DROP
    # A chunk shortly BEFORE a visit (beyond the pad) is not kept.
    assert ak.decide_capture(BASE, _motion(BASE + 8000, BASE + 9000), BASE + 10_000) == ak.DROP


def test_ten_quiet_minutes_write_nothing(tmp_path):
    clock = {"now": BASE}
    k = _keeper(tmp_path, now=lambda: clock["now"])
    written = []
    k._encode = lambda pcm, dest: written.append(dest)
    seq = 0
    for i in range(600 * 5):  # 10 min of 200 ms blocks
        clock["now"] = BASE + (i + 1) * 200
        k.ingest(_part("e", seq, np.full(3200, 5, dtype=np.int16), age=0, arrival=clock["now"]))
        seq += 3200
        if i % 5 == 0:
            k.tick()
    assert written == []
    assert not os.path.exists(k.root) or os.listdir(k.root) == []


def test_tick_writes_chunk_overlapping_motion(tmp_path):
    clock = {"now": BASE}
    store = _store(tmp_path)
    k = _keeper(tmp_path, store=store, now=lambda: clock["now"])
    written = {}
    k._encode = lambda pcm, dest: written.__setitem__(dest, pcm.copy())
    _frames(store, BASE + 6000, BASE + 8000)
    seq = 0
    for i in range(100):  # 20 s
        clock["now"] = BASE + (i + 1) * 200
        k.ingest(_part("e", seq, np.full(3200, 5, dtype=np.int16), age=0, arrival=clock["now"]))
        seq += 3200
        k.tick()
    # Motion 6–8 s, padded 5–9 s: only chunk BASE+5000. The pad reaches 5.0 s, the
    # (half-open) end of chunk BASE, so that one is dropped.
    assert sorted(written) == [chunk_path(k.root, BASE + 5000)]


# --- sweep -----------------------------------------------------------------------


def test_sweep_48h_and_claims(tmp_path):
    store = _store(tmp_path)
    now = BASE + 3 * H
    k = _keeper(tmp_path, store=store, now=now)
    os.makedirs(k.root, exist_ok=True)
    old = BASE + 3 * H - 49 * H
    visit = BASE + H  # a visit 2 h ago, frames 2 s long
    _frames(store, visit + 1000, visit + 3000)
    _frames(store, now - 60_000, now - 59_000)  # newer frames, so detection is past
    claimed = visit
    unclaimed = visit + 10 * 60_000  # covered by detection, no visit
    for s in (old, claimed, unclaimed):
        open(chunk_path(k.root, s), "wb").close()
    store.set_setting("yolo_oracle_watermark", str(store.latest_id()))
    k.sweep()
    left = [s for s, _ in list_chunks(k.root)]
    assert left == [claimed]
    assert claimed in k._confirmed


def test_sweep_keeps_uncovered_and_young(tmp_path):
    store = _store(tmp_path)
    now = BASE + 3 * H
    k = _keeper(tmp_path, store=store, now=now)
    os.makedirs(k.root, exist_ok=True)
    ids = _frames(store, BASE + H, BASE + H + 2000)
    _frames(store, now - 1000, now)
    store.set_setting("yolo_oracle_watermark", str(ids[0]))  # detection far behind
    uncovered = BASE + H + 30 * 60_000
    young = now - 5 * 60_000
    for s in (uncovered, young):
        open(chunk_path(k.root, s), "wb").close()
    k.sweep()
    assert [s for s, _ in list_chunks(k.root)] == [uncovered, young]


def test_person_or_no_subject_cluster_claims(tmp_path):
    # Frames with no detection at all, or a person box: any motion cluster is a visit.
    store = _store(tmp_path)
    now = BASE + H
    k = _keeper(tmp_path, store=store, now=now)
    os.makedirs(k.root, exist_ok=True)
    _frames(store, BASE + 1000, BASE + 2000)  # no analysis rows
    ids = _frames(store, BASE + 60_000 + 1000, BASE + 60_000 + 2000)
    store.write_analysis_batch(
        [(fid, "yolo-serial", False, None, {"boxes": [[1, 1, 5, 5, 0.9, 0]]}) for fid in ids]
    )
    for s in (BASE, BASE + 60_000):
        open(chunk_path(k.root, s), "wb").close()
    store.set_setting("yolo_oracle_watermark", str(store.latest_id()))
    k.sweep()
    assert [s for s, _ in list_chunks(k.root)] == [BASE, BASE + 60_000]


def test_keeper_clear_empties_ring_and_dir(tmp_path):
    k = _keeper(tmp_path, now=BASE + 10_000)
    os.makedirs(k.root, exist_ok=True)
    open(chunk_path(k.root, BASE), "wb").close()
    k.ingest(_part("e", 0, np.ones(3200, dtype=np.int16), 0, BASE + 9000))
    assert k._chunker.held()
    k.clear()
    assert k._chunker.held() == []
    assert os.listdir(k.root) == []


def test_api_clear_empties_audio_dir(tmp_path):
    from fastapi.testclient import TestClient

    from compute.api.app import create_app

    store = _store(tmp_path)
    root = audio_files.audio_root(store.media_root)
    os.makedirs(root)
    open(chunk_path(root, BASE), "wb").close()
    client = TestClient(create_app(store=store, start_collector=False))
    assert client.post("/api/clear").status_code == 200
    assert os.listdir(root) == []


# --- encode ------------------------------------------------------------------------


def test_encode_chunk_writes_readable_mono_aac(tmp_path):
    imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    t = np.arange(ak.CHUNK_SAMPLES) / 16000
    pcm = (8000 * np.sin(2 * np.pi * 440 * t)).astype(np.int16)
    dest = chunk_path(str(tmp_path / "audio"), BASE)
    ak.encode_chunk(pcm, dest, ffmpeg_exe=exe)
    assert os.listdir(tmp_path / "audio") == [os.path.basename(dest)]  # temp files gone
    info = subprocess.run([exe, "-hide_banner", "-i", dest], capture_output=True, text=True).stderr
    assert "Audio: aac" in info and "16000 Hz" in info and "mono" in info
    raw = subprocess.run(
        [exe, "-loglevel", "error", "-i", dest, "-f", "s16le", "-ac", "1", "-ar", "16000", "-"],
        capture_output=True,
    ).stdout
    decoded = np.frombuffer(raw, dtype="<i2")
    assert abs(decoded.size - pcm.size) < 1600
    assert np.abs(decoded).max() > 4000


# --- helpers -----------------------------------------------------------------------


class _NullStore:
    media_root = "/nonexistent/media"

    def motion_recv_ts_between(self, a, b):
        return []


def _store(tmp_path) -> Store:
    s = Store(db_path=str(tmp_path / "index.db"), media_root=str(tmp_path / "media"), max_bytes=10**9)
    s.set_setting(VISIT_BRIDGE_SINCE_KEY, str(BASE - 1))
    return s


def _keeper(tmp_path, *, store=None, now=BASE):
    clock = now if callable(now) else (lambda: now)
    return ak.AudioKeeper(None, store or _NullStore(), root=str(tmp_path / "audio"), now=clock)


def _part(epoch, seq, pcm, age, arrival):
    return AudioPart(AudioPartMeta(epoch, seq, age), pcm.astype("<i2").tobytes(), arrival)


_fseq = [0]


def _frames(store, start, end, step=200):
    ids = []
    for ts in range(start, end + 1, step):
        _fseq[0] += 1
        meta = StreamFrameMeta(frame_id=_fseq[0], ts=ts, motion=True, bbox=None, area=0.05)
        ids.append(store.add(StreamFrame(meta, _JPEG), recv_ts_ms=ts))
    return ids
