# Frames stamped when they arrive, not when the next one does

The stream client now reads each `/stream` part without reading ahead, so a frame's `recv_ts` is when it
landed. Before, frames were stamped 200–400 ms late at 5 fps, and small night JPEGs arrived in bursts.

## Detail
- Cause: `io.BufferedReader` over urllib3's raw response. urllib3 returns a buffer fill only once that many
  bytes exist, so each part waited until enough of the next part had arrived. Measured against a local fake
  edge (chunked and close-delimited alike): 4 KB frames lagged up to 1.6 s, 60 KB frames 200–400 ms; after the
  change, 0–1 ms. `_EagerReader` in `compute/ingest/client.py` takes only bytes already available (`read1`).
- Found while measuring door-mic sync (`2026-12-30-visit-clips-carry-sound`): the audio was stamped exactly,
  so the picture trailed the sound by the frames' lag, most of the 0.3 s sync budget.
- From this build on, `recv_ts` is earlier than before by that lag; stored frames are not re-stamped. Gaps
  between frames are now real gaps rather than arrival bursts, which only sharpens the 2 s visit split.
- Not verified against the real Pi's werkzeug stream; the fake edge used the same multipart framing.
