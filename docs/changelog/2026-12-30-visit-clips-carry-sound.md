# Visit clips carry the door mic's sound

Downloaded visit clips now carry the door mic's sound as an AAC track, each saved chunk placed by its own timestamp.
The Pi streams the mic over `GET /audio` and stores nothing; the PC keeps sound only where a visit claims it.
That sound is kept 48 h and Clear wipes it. A sitting cat is now held at its real length, up to the 2-minute bridge cap.

## Detail
- Design and rejected alternatives: `docs/specs/2026-12-30-mic-sound-in-visit-videos.md`. Builds on `2026-11-11-visit-bridges-sitting-cat` and `2026-10-31-visit-clip-download-mp4`.
- The hold ceiling rise in `plan_clip` (`2026-11-01-clip-timed-from-recv-ts`) means a clip now runs wall time across a bridged sit, so a sit clip is up to 2 minutes longer than its frames alone. The old 2 s clamp is gone.
- Rejected storing audio on the Pi: SD wear, and it breaks "the Pi stores nothing". The Pi keeps only a ~10 s RAM ring for reconnects.
- Rejected stamping audio on the Pi: no RTC, and the `X-Audio-Age-Ms` header gives the same answer with no clock sync.
- Rejected writing everything to disk and deleting unclaimed sound later: it would put every conversation at the door on disk for minutes. Unclaimed chunks are dropped from RAM at capture.
- Rejected concatenating chunks end to end: each AAC encode adds a priming delay, so a 5 min visit would drift over half a second. Each chunk is placed at its own offset instead.
- Rejected cutting sound to match the squeezed video timeline of a sit: the sound of a sit is worth keeping.
- Rejected claiming sound only for cat visits: a person talking at the door is part of what happened there, and the privacy text says so.
- Rejected a mic on/off switch, in review. Clear wipes the audio, and unplugging the HAT is the off switch.
- Rejected a size cap on the 48 h store: at ~15 MB per visit-hour it is not needed.
- Rejected keeping every short-gap chunk without the claim sweep: it keeps sound no visit claims.
- Binds: `/audio` has no auth, like `/stream`. Door sound leaves the LAN only inside a downloaded clip.
- Limit: a chunk that detection never covers stays until the 48 h rule removes it.
- Limit: claim confirmation lives in memory, so a restart re-checks. This is harmless.
- Limit: if the yolo worker was off and re-seeded its watermark, the skipped frames carry no boxes. A gap there won't bridge, so its sound is swept.
- Unverified: A/V sync within ~0.3 s and the Capture gain are tested only with synthetic tones locally. Nothing has been checked on catpi.
- Owed on catpi: set the Capture mixer and `AUDIO_OFFSET_MS` from a real check. `arecord`'s own ALSA buffering
  (default periods, not tuned) means a block is read, and so stamped, somewhat after its samples were heard, so a
  steady lag of sound behind picture is the expected finding; `AUDIO_OFFSET_MS` is where it is corrected.
- `AUDIO_OFFSET_MS` is applied when a clip places its chunks, not when the keeper stamps them, so changing it
  re-times every chunk already on disk. Rejected applying it at stamping: only new recordings would move.
- Sync depends on frames being stamped on arrival too: see `2026-12-30-frames-stamped-on-arrival`, found while
  measuring this (the audio was exact; the picture trailed by a frame or more).
- Detection coverage for the claim sweep is stricter than "watermark past the chunk": the yolo worker must have
  caught up, or its watermark frame must lie 2 min (the bridge cap) past the chunk's end, since the bridge's far
  side can be that far away. Chunk encode writes the PCM to a temp `.raw` beside the output rather than stdin,
  because the clip's low-priority launcher gives ffmpeg no stdin.
