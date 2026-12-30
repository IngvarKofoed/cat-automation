# Owed follow-ups

Work this project owes and hasn't done, written and drained by Claude — the rules are
under *Owed follow-ups* in `CLAUDE.md`. Items are deleted when the work lands, so this
is not a record of anything; `docs/changelog/` is. A line you add here is read as a request.

- **Alarm frontier claims a closed visit's unprocessed tail as checked** — with no open visit
  the alarm step reports an idle caught-up pass and sets the frontier to the tick's start, so
  frames nobody identified count toward the 2 s hold; it sounded at Sultan on 14 Nov 17:28.
  Surfaced by `2026-11-15-night-lighting-priority-parked`.
- **Space on a focused player button plays/pauses instead of pressing it** — the player's key
  handler takes Space for playback on any focused button and prevents the default, so a
  keyboard user can only press Read more, Yes or Label later with Enter. Surfaced by
  `2026-11-16-player-alarm-row-one-line`.
- **A long sit by Sultan still flips the alarm's visit vote** — model 7 names him Store Jihn while
  he sits hunched, and a 7 s sit outnumbered his walking frames on 23 Nov 18:41, so the alarm
  sounded at him through the vote itself. Fix by labelling his sits and rebuilding, or by not
  counting a still cat's near-identical frames as many votes. Surfaced by
  `2026-12-14-alarm-takeover-net-off`.
- **Door mic gain and audio sync unchecked on catpi** — the *Capture* mixer is not yet lowered there (the
  alarm flat-clips), and `AUDIO_OFFSET_MS` is 0 and untested; set the gain to about −3 dBFS alarm peak with
  ALC off and `alsactl store`, and set the offset from a clap in view. Surfaced by
  `2026-12-30-visit-clips-carry-sound`.
