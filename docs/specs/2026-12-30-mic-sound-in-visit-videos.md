# Mic: sound in visit videos

A downloaded visit video (`GET /api/clip`) is silent today, though the WM8960 HAT's mic
hears everything at the door: hissing, the flap, the alarm. This card has the Pi capture
the mic all the time as **one** recorder and serve it as a continuous audio stream, the
same way it serves `/stream`. The compute pulls it, stamps each block on arrival against
the clock `recv_ts` uses, and keeps only the sound a visit claims, as compressed mono
chunks deleted 48 h after recording. `/api/clip` then mixes the visit's sound into the
MP4 as AAC, lined up with the frames. The Pi stores nothing, and no audio leaves the LAN
except inside a clip the household downloads.

## Outcome

**What you get:**

- A visit downloaded from the user app plays with sound on an iPhone: the alarm, the
  flap, a hiss, heard where they happen in the picture (within about 0.3 s). A visit
  where the cat sat still now runs as long as it really did, holding the last frame
  through the sit while its sound plays.
- Sound is kept only around visits (anything moving at the door, a person included), for
  48 hours, and Clear wipes it along with the frames. Older visits, and visits recorded while
  the mic or the PC's audio pull was down, still download, silent, exactly as today.
- One continuous mic capture on the Pi, with a loudness reading the alarm heard-check card
  can use instead of opening a second recorder (the card allows only one).
- CONCEPT and ARCHITECTURE say plainly that a door mic records speech near the door
  during a visit, keeps it 48 h on the PC, and never sends it off the LAN except in a clip
  the household downloads.

**How to verify:**

- Press *Test alarm* in the admin with a cat (or a person) in view, so a visit is
  recorded. Download that visit from the user app: the alarm is audible, and it starts
  within ~0.3 s of when the frames show the drop release (or a hand clap in view lines up
  with the clap you hear).
- Download a visit from more than 48 h ago: it downloads, silent, as before. The PC's
  `audio/` folder holds no file older than 48 h.
- Download a visit where a cat sat still for a minute: the clip runs that minute on the
  held frame, and the sound after the sit is still in sync with the picture.
- Press Clear in the admin: the PC's `audio/` folder is empty afterwards.
- Leave the door quiet for 10 minutes with nobody passing: no new audio files appear.
- With the mic unplugged or the edge's capture failing, a new visit still downloads,
  silent, and the Pi's config page / `GET /api/mic` says why the mic is down.

## Key decisions

- **The Pi streams, the PC cuts** (reuses). `GET /audio` is a long-lived multipart
  response like `/stream`; the PC is the client, so the pure-server rule holds. The Pi
  keeps only a ~10 s RAM ring for reconnects and writes nothing to disk.
- **One recorder, shared in-process** (new). An edge `MicCapture` owns the only `arecord`
  and fans its blocks out to the `/audio` ring and to a short ring of loudness readings.
  Anything else on the edge that needs the mic (the heard-check card) reads from it; no
  second `arecord` is ever opened, because the card has one capture subdevice.
- **Timing: arrival stamp minus the block's age** (new). Each part carries the Pi-side
  *age* of its newest sample (a duration on the Pi's monotonic clock, so no clock sync)
  and a running sample index. The PC times a connection's samples from one anchor
  (`arrival − age`, the minimum seen over a sliding minute), so network jitter doesn't
  wobble the timeline and ring backlog after a reconnect still lands at the right time.
- **Stored as 5 s chunk files, named by their start time** (new). `<root>/audio/<start_ms>.m4a`,
  AAC-LC mono 16 kHz ~32 kbps (≈15 MB per hour kept). No database table: the directory
  is the record. A sibling of `media/` and `dataset/`, so the frames' byte cap and
  eviction never touch it, and the 48 h rule is a file sweep. Clear does delete it: with
  every visit gone, no kept sound has a visit left to claim it.
- **Each chunk placed by its own timestamp in the clip** (new). The clip puts every chunk
  at `start_ms − first frame's recv_ts`, silence where none exists, rather than
  concatenating chunks end to end. A capture gap or an encoder's priming delay therefore
  never accumulates into drift across a long visit.
- **Kept = claimed by a visit, decided twice** (new). At capture, a chunk is written if it
  overlaps a motion cluster or a gap of ≤ 2 min between two (the bridge cap); everything
  else is dropped from RAM. Later, once detection has covered it, a sweep deletes chunks
  no feed visit claims, so a gap the bridge rule did not join loses its sound. A visit is
  any motion cluster as `Store.events` groups it, cat or not: a person talking at the door
  is kept too, and the privacy text says so.
- **The clip runs wall time across a bridged sit** (extends). `plan_clip` clamps each
  frame's hold to `step × _VISIT_GAP_MS`, which squeezed a sit (no frames stored under
  motion-only storage) to 2 s. The ceiling rises to `_BRIDGE_MAX_GAP_MS`, so the last
  frame before a sit holds for its real length and the wall-clock-placed sound stays in
  sync after it.
- **AAC via the encoder `/api/clip` already uses** (reuses). `imageio-ffmpeg`'s ffmpeg and
  its native `aac` encoder, used both to write chunks and to mux the clip. No new
  dependency on either tier: the edge uses `arecord` from alsa-utils, already present
  for `aplay`.
- **Gain lowered in host config, ALC off** (extends). The *Capture* mixer drops until the
  alarm peaks just under 0 dBFS instead of flat-clipping, saved with `alsactl store`, and
  documented next to the `CAT_EDGE_ALSA_DEVICE` drop-in. ALC stays off, or the
  heard-check loses its contrast.

## Goals

- Hear a visit in its downloaded video, in sync well enough to tell what made a sound.
- Keep audio only where a visit is, and only for 48 h, by a rule of its own.
- Give the later mic work one continuous capture to build on.

## Non-goals

- Sound in the dashboard's player, live listening, or any audio stream meant for people.
- A mic on/off switch in any UI. `/audio` stays open on the LAN like `/stream`; the
  privacy text states both.
- Frame-accurate sync, or syncing the Pi's and PC's clocks.
- Classifying sounds (hiss, fight), notifications on sound.
- The heard/silent alarm check itself: its own card. This card only gives it a capture
  to read from.
- Keeping audio longer than 48 h, outside visits, or under a size cap.

## Design

### Edge: one capture, two readers

`edge/actuators/mic.py` adds `MicCapture`, started with the server. It runs
`arecord -q -D $CAT_EDGE_ALSA_CAPTURE_DEVICE -f S16_LE -r 16000 -c 2 -t raw` (ALSA's
default capture device when the env var is unset; the deployed node names
`plughw:CARD=wm8960soundcard,DEV=0` in the same drop-in as the playback device). A reader
thread takes ~200 ms blocks, averages L and R to mono, and:

- appends the block to a ~10 s ring, each block tagged with its sample index (from 0 at
  each capture start), the capture **epoch** (a random id per start), and the monotonic
  time its last sample was read;
- appends one RMS/peak dBFS reading per 100 ms to a short ring. `MicCapture.levels(since)`
  returns them in-process; that is the hook the heard-check card reads.

If `arecord` is missing or exits, `MicCapture` records `last_error`, retries every 30 s,
and the epoch changes on each restart. Playback is unaffected (duplex measured working).

Two endpoints, beside the sound endpoints in `edge/server/app.py`:

- `GET /audio[?epoch=E&from=N]` — `multipart/x-mixed-replace`, one part per block,
  body `audio/L16;rate=16000;channels=1` (little-endian, as captured), headers
  `X-Audio-Epoch`, `X-Audio-Seq` (index of the block's first sample) and `X-Audio-Age-Ms`
  (how long ago, at send time, its last sample was captured). With `epoch`/`from` matching
  the live capture it resumes from that sample if the ring still holds it, else from the
  oldest block; otherwise it starts at the live edge. `503` while the mic is down.
- `GET /api/mic` → `{available, capturing, device, epoch, level_dbfs, last_error}`, shown
  as one *Mic* line in the config page's Sound section.

The header format and parser live in `shared/wire.py` next to the frame part headers, so
both tiers agree on one definition.

### Compute: pull, stamp, keep

`compute/ingest/client.py` gains `iter_audio_reconnecting()`, parsing `/audio` the way
`iter_stream` parses `/stream`, and resuming with the last epoch and sample index it saw.

`compute/collection/audio_keeper.py` runs as its own daemon thread, started beside the
collector. It is independent of `CollectorManager`'s freeze: with ingest frozen no motion
frames arrive, so nothing gets kept anyway.

- **Stamping.** For each part, `estimate = arrival_ms − age_ms − (samples before the
  block's last sample)/16 kHz` gives the wall time of sample 0 of the epoch. The anchor is
  the minimum estimate over the last 60 s (queueing only ever adds delay), and every
  sample's time is `anchor + index/16000`. A new connection or epoch resets it; the
  sliding minimum also absorbs the Pi's sound-clock drift against the PC (tens of ms per
  hour). One constant, `AUDIO_OFFSET_MS` (default 0), shifts audio against frames if the
  on-device check shows a steady lead or lag.
- **Chunking.** Samples are cut into 5 s chunks on whole-chunk boundaries of the PC
  clock and held in a RAM ring of 3 minutes (~6 MB of PCM). A chunk closes when its 5 s
  are past; a part of a chunk the stream never delivered is silence.
- **First decision (capture).** A closed chunk that overlaps a motion cluster
  (stored motion frames with gaps ≤ `_VISIT_GAP_MS`, padded 1 s each side) is encoded and
  written at once, so a visit downloaded seconds after it ends already has its sound but
  the last few seconds. A chunk in a gap is decided once it is 2.5 min old: written if the
  gap between the clusters either side is ≤ `_BRIDGE_MAX_GAP_MS`, dropped otherwise. A
  chunk near no motion is dropped and never touches disk.
- **Second decision (claim sweep).** Once a minute, each chunk file ≥ 10 min old that has
  not been confirmed, and whose time the detection worker has covered, is checked against
  the feed's visits — the same grouping `Store.events` serves, with the saved bridge
  start, and no `min_frames` or subject filter: any motion cluster claims sound, whether
  a cat, a person or nothing was detected in it. Claimed: confirmed and left alone. Unclaimed: deleted. A chunk detection never
  covers stays until the 48 h rule. Confirmation is held in memory, so a restart
  re-checks, which is harmless.
- **48 h rule.** The same once-a-minute sweep, and one at launch, deletes every chunk file
  whose `start_ms` is more than 48 h ago.
- **Clear.** `Store.clear()`'s caller in the admin also empties `<root>/audio/` and the
  keeper's RAM ring. Nothing else deletes audio: not the byte cap, not eviction.

Encoding a chunk is one short `imageio-ffmpeg` call at below-normal priority (the
`_popen_low_priority` used by clips), PCM in on stdin, `.m4a` out via a temp name and
rename, so a half-written file is never read.

### `/api/clip` with sound

`plan_clip`'s per-frame ceiling becomes `max(step × _VISIT_GAP_MS, _BRIDGE_MAX_GAP_MS)`,
so a gap inside a visit is held at its real length up to the bridge cap; its comment,
which assumed no in-visit gap exceeds 2 s, is updated to say why. A held frame is one
frame of long duration under `-fps_mode vfr`, so a 2 min sit adds almost nothing to the
encode time or the file size, and the 45 s timeout stands; the on-device check confirms
it on a long sit.

After `plan_clip`, the clip's window is `[first kept frame's recv_ts, + sum(durations)]`,
the exact span the video runs. The route lists the chunk files overlapping it. If there
are none, the encode is exactly today's: no audio track. Otherwise the ffmpeg command in
`compute/api/clip.py` takes the chunks as extra inputs, delays each to its offset in the
window, mixes them over silence, trims to the window, and writes one AAC mono track
(~48 kbps) into the same MP4 beside the H.264 video. A visit with sound for only part of
its span plays silence for the rest. The encode lock, timeout, disconnect handling and
`+faststart` are unchanged; the audio adds well under a second of encode per 5 min.

### Host config and docs

- **Mixer gain.** On catpi, lower *Capture* from 100 % until *Test alarm* peaks around
  −3 dBFS on `GET /api/mic` with quiet-room level still ≥ 20 dB below it, keep ALC off,
  and `alsactl store`. Documented in ARCHITECTURE *Deployment* with the playback device
  drop-in and the new `CAT_EDGE_ALSA_CAPTURE_DEVICE`.
- **CONCEPT**: the at-a-glance section says a downloaded visit carries its sound; *Status
  & phasing* says the mic records continuously but keeps sound only while something moves
  at the door, 48 h, that this includes speech near the door, that there is no mic switch
  (unplugging the HAT is the off switch), and that Clear wipes the sound with the frames.
- **ARCHITECTURE**: the `/audio` and `/api/mic` surfaces in the Pi's section and
  *Communication and data flow*; the audio rule in *Storage*; *Guiding principles* 4 and
  *Security & privacy* extended from imagery to audio, naming speech, the 48 h limit,
  Clear, and that `/audio` is open to any device on the LAN like `/stream`;
  the clip row of the dashboard table and the tech-stack row mention the AAC track.
- One changelog entry, `docs/changelog/2026-12-30-visit-clips-carry-sound.md`.

## Open questions

- **Q:** Should mono be the average of L and R, or just the left input? **Default:**
  the average. Both inputs are on; averaging loses nothing and halves uncorrelated noise.
- **Q:** Does the clip's audio need a fixed offset against the frames? **Default:**
  `AUDIO_OFFSET_MS = 0`; set it once from the clap check on catpi if the lag is steady
  and over ~0.1 s.
- **Q:** Should the 48 h store have a size cap as a safety net? **Default:** no. At
  ~15 MB per visit-hour even a busy door stays under a few hundred MB.

## Alternatives considered

- **Store audio on the Pi and have the PC fetch visit spans.** Breaks "the Pi stores
  nothing", wears the SD card, and still needs the PC's visits to know what to keep.
- **Stamp audio on the Pi.** The Pi has no RTC and frames are already timed on the PC;
  an age header gets the same answer with no clock sync.
- **Write everything to disk and delete unclaimed later.** Simpler, but puts every
  conversation at the door on disk for minutes. The RAM ring means unclaimed sound
  never reaches it.
- **Keep every ≤ 2 min gap's sound without the sweep.** Simpler, but keeps sound no visit
  claims, which the brief rules out.
- **Audio follows the video's squeezed timeline** (cut the sound where a sit is clamped,
  keep only motion chunks). Rejected in review: the sound of a sit is worth hearing.
- **Only cat visits claim sound.** Rejected in review: keeps less speech, but a person
  at the door is part of what happened there.
- **A mic switch on the Pi.** Rejected in review, as in Refine: Clear wiping the audio is
  enough for now.
- **Concatenate chunks end to end.** Each AAC encode adds a priming delay, so a 5 min
  visit would drift by over half a second.

## Implementation strategy

*Not part of the design — a starting point for whoever builds this.*

- **Multi-agent: the lead plus 3 chunks.** The lead first settles the `/audio` part headers
  in `shared/wire.py` and the chunk-file contract (`<root>/audio/<start_ms>.m4a`), then
  builds `compute/ingest` audio parsing and `compute/collection/audio_keeper.py` (stamping,
  both keep decisions, the 48 h sweep, the Clear hook). In parallel: one subagent builds
  `edge/actuators/mic.py`, `/audio`, `/api/mic` and the Mic line on the config page;
  another adds the audio track and the raised hold ceiling to `compute/api/clip.py`
  against the chunk contract; a third
  writes the CONCEPT/ARCHITECTURE text and changelog once the code is in.
- **Opus 5.5 lead, Sonnet 5.5 for the edge and clip chunks, Haiku 5.5 for the docs.**
  The timing and the claim rules are where the `(new)` decisions get interpreted; the edge
  capture and the ffmpeg mix follow a settled contract. The on-device check (gain, sync)
  needs the person on catpi.
