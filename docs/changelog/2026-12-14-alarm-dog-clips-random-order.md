# Alarm plays six clips, dog barks included, in random order

The Pi ships four dog-bark clips (`alarm3`–`alarm6`) beside `alarm1`/`alarm2`. An alarm
episode plays all six in a random order: every clip once per round, reshuffled each round,
never one twice running. It always opens with one of the three shortest of the six
(`OPENING_CLIPS`: `alarm6`, `alarm5`, `alarm4`). Replaces the alternation of
`2026-10-27-foreign-cat-alarm-built`.

## Detail
- Sources (freesound IDs, kept for attribution; licences not checked): `alarm3` stray dog
  (276085, 2.65 s), `alarm4` triple bark (418108, 1.80 s), `alarm5` growl (483190, 1.70 s),
  `alarm6` distant barking (485961, 1.07 s). All were re-encoded to 16-bit PCM 44.1 kHz stereo
  with macOS `afconvert`, which matters for two of them: `alarm4` was 32-bit float (peak 0.93,
  so nothing clips) and `alarm6` was 24-bit. Levels are untouched, and `alarm3` peaks at
  −5.5 dBFS, so it plays ~4–5 dB softer than the rest.
- `alarm2` (6.47 s) is still the longest, so a crashed compute still leaves at most 6.5 s of
  sound.
- The three shortest happen to be all dog barks, so the original alarms never open. Tried
  and dropped: opening with `alarm1`, `alarm2` or `alarm6`, which lets an alarm open with
  `alarm2`, the 6.47 s clip, and that clip plays out in full even if the cat leaves at once.
- Rejected: an independent random pick each time, excluding only the clip just played. A
  clip could then return after one other, and another could go unplayed for a long time.
  Rounds play every clip once before any repeats.
- The openers are a constant in `deterrent.py`, not read at run time. A test reads the
  shipped WAVs and fails if `CLIPS` stops matching them, or if the three shortest change.
  Rejected: fetching durations from the Pi's `GET /api/sound` when an episode starts,
  which puts a request before the first clip. Also rejected: the compute reading
  `edge/` files at run time, which couples the two tiers.
- A failed play now MOVES ON to the next clip; before, it retried the same one. A compute
  updated before the Pi would otherwise ask every pass for a clip the Pi lacks (404), and
  the alarm would never sound. A failed ask does not count as heard: the next clip must
  still differ from the last one PLAYED, and an episode nothing has sounded in yet still
  asks for an untried short clip next. Known limit: each missing clip still costs one silent
  ~1 s pass and a `clips_failed` — so on a Pi without the dog clips, which are all three
  openers, every episode opens with ~3 s of silence. A Pi that is disabled (423) or busy
  (409) still keeps the same clip.
- Deploy: the Pi lists its clips once at start-up, so it needs the files AND a `cat-edge`
  restart. Update it before or with the compute. Admin Start's *Pi speaker* row lists what
  the Pi has: it read `alarm1, alarm2` when this was written.
- The admin card has six test buttons now, and the Pi's config page lists clips from
  `GET /api/sound` with no change.
- Verified: the compute alarm tests pass (158, five runs, since order is random), and the
  edge tests pass (212, in a scratch Python 3.14 venv built from `edge/requirements.txt`).
  The admin card was checked in Chromium through `frontend-dev.sh` against the live compute
  PC: six buttons on one row, no console errors. No button was pressed, and nothing has
  played through the real speaker.
