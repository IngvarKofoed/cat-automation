"""Stored relpaths resolve whichever host's separator wrote them (2026-12-19-store-paths-any-separator).

One store is shared by the compute PC's Windows and Linux installs. Windows writes
``frames.path`` / ``dataset_items.crop_path`` with backslashes; on Linux such a row is
one filename, not a path. On 2026-12-19 that made the launch orphan sweep read every
Windows-written frame as unreferenced and delete them. These tests rewrite rows into the
other host's form and check that nothing is lost and every reader still finds the file.
"""
from __future__ import annotations

import os

from compute.collection import cleanup
from compute.collection.cleanup import CleanupManager
from compute.collection.store import Store, native_relpath
from compute.ingest import StreamFrame
from shared.wire import StreamFrameMeta

_JPEG = b"\xff\xd8\xff\xe0" + b"body" + b"\xff\xd9"


def _store(tmp_path) -> Store:
    return Store(
        db_path=str(tmp_path / "index.db"),
        media_root=str(tmp_path / "media"),
        max_bytes=10_000_000,
        dataset_root=str(tmp_path / "dataset"),
    )


def _seed(store: Store, n: int) -> list[int]:
    ids = []
    for fid in range(1, n + 1):
        meta = StreamFrameMeta(frame_id=fid, ts=fid, motion=True, bbox=(0.1, 0.1, 0.2, 0.2), area=0.05)
        ids.append(store.add(StreamFrame(meta, _JPEG), recv_ts_ms=1_700_000_000_000 + fid))
    return ids


def _as_windows_rows(store: Store) -> None:
    """Rewrite every frame row's path the way the Windows install stores it."""
    store._conn.execute("UPDATE frames SET path = replace(path, '/', '\\')")
    store._conn.commit()


def _media_files(tmp_path) -> int:
    return sum(len(files) for _, _, files in os.walk(tmp_path / "media"))


def test_native_relpath_accepts_both_separators():
    want = os.path.join("2026-07-28", "18", "1_f1.jpg")
    assert native_relpath("2026-07-28\\18\\1_f1.jpg") == want
    assert native_relpath("2026-07-28/18/1_f1.jpg") == want
    assert native_relpath("cat_1\\letterbox+m10\\2118_1.jpg") == os.path.join("cat_1", "letterbox+m10", "2118_1.jpg")


def test_orphan_sweep_keeps_windows_written_frames(tmp_path):
    store = _store(tmp_path)
    _seed(store, 5)
    _as_windows_rows(store)
    assert store.orphan_estimate()["count"] == 0
    res = store.delete_orphan_batch(list(store.iter_media_relpaths()))
    assert res["deleted"] == 0
    assert _media_files(tmp_path) == 5


def test_manager_orphan_sweep_keeps_windows_written_frames(tmp_path):
    store = _store(tmp_path)
    _seed(store, 5)
    _as_windows_rows(store)
    mgr = CleanupManager()
    mgr.start_orphan(store)
    _wait_idle(mgr)
    st = mgr.status()
    assert st["error"] is None, st
    assert st["result"]["deleted"] == 0
    assert _media_files(tmp_path) == 5


def test_orphan_probe_matches_a_disk_path_in_the_other_form(tmp_path):
    # The reverse case: rows in this host's form, a candidate in the other host's form
    # (what a Windows walk yields against Linux-written rows). Referenced, so kept.
    store = _store(tmp_path)
    _seed(store, 2)
    rels = list(store.iter_media_relpaths())
    flipped = [r.replace(os.sep, "\\") if os.sep == "/" else r.replace(os.sep, "/") for r in rels]
    with store._lock:
        assert all(store._frame_row_references_locked(r, confirm=True) for r in flipped)
    assert store.delete_orphan_batch(flipped)["deleted"] == 0
    assert _media_files(tmp_path) == 2


def test_true_orphan_still_swept_beside_windows_rows(tmp_path):
    store = _store(tmp_path)
    _seed(store, 3)
    _as_windows_rows(store)
    orphan = tmp_path / "media" / "2020-01-01" / "00" / "1577836800000_f9.jpg"
    orphan.parent.mkdir(parents=True)
    orphan.write_bytes(_JPEG)
    res = store.delete_orphan_batch(list(store.iter_media_relpaths()))
    assert res["deleted"] == 1
    assert not orphan.exists()
    assert _media_files(tmp_path) == 3


def test_readers_resolve_windows_written_rows(tmp_path):
    store = _store(tmp_path)
    ids = _seed(store, 3)
    _as_windows_rows(store)
    assert os.path.isfile(store.path_for(ids[0]))
    assert all(os.path.isfile(p) for _, _, p in store.span_frame_paths(ids[0], ids[-1]))
    assert all(os.path.isfile(p) for _, p in store.frame_sources(ids).values())
    assert all(os.path.isfile(p) for _, p in store.iter_time_order())
    assert all(os.path.isfile(p) for p in store.recent_before(ids[-1], 2))


def test_unlink_removes_a_windows_written_frame(tmp_path):
    # Eviction and purges delete through _unlink; a raw join would miss the file and
    # leave it on disk with no row.
    store = _store(tmp_path)
    ids = _seed(store, 1)
    _as_windows_rows(store)
    rel = store._conn.execute("SELECT path FROM frames WHERE id = ?", (ids[0],)).fetchone()[0]
    store._unlink(rel)
    assert _media_files(tmp_path) == 0


def test_breaker_refuses_a_batch_of_mass_orphans(tmp_path):
    store = _store(tmp_path)
    for i in range(5):
        p = tmp_path / "media" / "d" / "h" / f"{1_600_000_000_000 + i}_f{i}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(_JPEG)
    res = store.delete_orphan_batch(list(store.iter_media_relpaths()), max_delete=4)
    assert res == {"deleted": 0, "bytes": 0, "refused": 5}
    assert _media_files(tmp_path) == 5


def test_breaker_ignores_files_already_gone(tmp_path):
    # The walk holds no lock: eviction or a purge can remove a listed file (and its row)
    # before its batch is probed. Those are not orphans and must not trip the breaker.
    store = _store(tmp_path)
    gone = [os.path.join("d", "h", f"{1_600_000_000_000 + i}_f{i}.jpg") for i in range(5)]
    assert store.delete_orphan_batch(gone, max_delete=0) == {"deleted": 0, "bytes": 0}


def test_manager_sweep_stops_at_the_delete_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(cleanup, "_ORPHAN_BATCH", 3)
    monkeypatch.setattr(cleanup, "_ORPHAN_MAX_DELETES", 4)
    store = _store(tmp_path)
    for i in range(10):
        p = tmp_path / "media" / "d" / "h" / f"{1_600_000_000_000 + i}_f{i}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(_JPEG)
    mgr = CleanupManager()
    mgr.start_orphan(store)
    _wait_idle(mgr)
    st = mgr.status()
    assert st["error"] and "orphan sweep stopped" in st["error"]
    # First batch of 3 is within the limit; the second would cross it and is refused whole.
    assert _media_files(tmp_path) == 7


def _wait_idle(mgr: CleanupManager, tries: int = 500) -> None:
    import time
    for _ in range(tries):
        if not mgr.running:
            return
        time.sleep(0.005)
    raise AssertionError("cleanup manager did not go idle")
