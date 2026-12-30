"""The door-mic chunk-file contract: one definition the keeper and the clip share.

Kept sound lives as 5 s AAC chunk files under ``<root>/audio/<start_ms>.m4a``,
where ``<root>`` is the collection dir (the parent of ``media/``), so it is a
sibling of ``media/`` and ``dataset/``: the frames' byte cap and eviction never
touch it. There is no database table — the directory is the record, and a
chunk's name is the PC wall-clock epoch-ms (the clock ``frames.recv_ts`` uses) of
its first sample. Chunks start on whole ``AUDIO_CHUNK_MS`` boundaries of that
clock. A file is written to a temp name and renamed, so a half-written chunk is
never listed (``list_chunks`` skips anything that is not ``<digits>.m4a``).

See ``audio_keeper`` (writes, sweeps, clears) and ``compute/api/clip.py`` (mixes
the chunks a visit's window overlaps into its MP4).
"""
from __future__ import annotations

import os
import re

# Length of one chunk file, and the grid chunk starts sit on (PC wall clock).
AUDIO_CHUNK_MS = 5000
# A chunk file is deleted once its start is more than this far in the past.
AUDIO_RETENTION_MS = 48 * 3600 * 1000
# Shift of the audio against the frames, applied when a clip places its chunks
# (positive = sound later). 0 until the on-device clap check shows a steady lead or
# lag; applied at clip time, not when stamping, so changing it re-times every chunk
# already on disk rather than only the ones recorded after the change.
AUDIO_OFFSET_MS = 0

_CHUNK_NAME = re.compile(r"^(\d+)\.m4a$")


def audio_root(media_root: str) -> str:
    """``<dirname(media_root)>/audio`` — the sibling of ``media/`` holding chunks."""
    return os.path.join(os.path.dirname(os.path.abspath(media_root)), "audio")


def chunk_path(root: str, start_ms: int) -> str:
    """The final path of the chunk starting at ``start_ms``."""
    return os.path.join(root, f"{int(start_ms)}.m4a")


def list_chunks(root: str) -> "list[tuple[int, str]]":
    """Every complete chunk under ``root`` as ``(start_ms, path)``, oldest first.

    Temp files (anything not named ``<digits>.m4a``) are skipped. A missing
    directory is no chunks.
    """
    try:
        names = os.listdir(root)
    except FileNotFoundError:
        return []
    out = []
    for name in names:
        m = _CHUNK_NAME.match(name)
        if m:
            out.append((int(m.group(1)), os.path.join(root, name)))
    out.sort()
    return out


def chunks_overlapping(root: str, t0_ms: int, t1_ms: int) -> "list[tuple[int, str]]":
    """Chunks whose span ``[start, start + AUDIO_CHUNK_MS)`` overlaps ``[t0, t1)``."""
    return [(s, p) for s, p in list_chunks(root) if s < t1_ms and s + AUDIO_CHUNK_MS > t0_ms]
