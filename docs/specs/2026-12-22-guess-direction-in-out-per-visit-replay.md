# Guess direction (in/out) per visit — replay tool

Nothing in the system detects direction, so nothing can say whether a cat came in or went
out, and the Who's home page was removed while it waited on that
(`2026-09-23-whos-home-placeholder-removed`). The camera sits above the flap, so the flap
is the bottom edge of the frame: a cat that walks in from the yard and is last seen at the
bottom edge went through it, and one first seen at the bottom edge and last seen out in the
yard came out of it. This spec builds that guess as a **read-only replay tool**,
`compute/tools/direction_replay.py`, in the mould of `compute/tools/alarm_replay.py`. It
guesses *entered / left / no crossing / unsure* for every past visit in a date range,
scores the guesses against a hand-written labels file, and says whether the rule clears
the bar to go on the dashboard. Nothing is stored and nothing in the app changes.

## Outcome

**What you get:**

- `python -m compute.tools.direction_replay --since D --until D` prints totals per guess
  over every cat visit in the range; adding `--list` also prints one line per visit (time,
  cat name if a gallery is active, guess, and where the cat was first and last seen).
- With `--labels file.csv` (lines of visit start time + `entered` / `left` / `none`) it
  prints accuracy, the false-crossing rate on no-crossing visits, how many `entered` and
  `left` visits it got right, how many labelled visits it called unsure, and a PASS / FAIL / NOT ENOUGH LABELS verdict against the bar.
- Every visit it got wrong is listed with its time and both answers, so it can be found in
  the player.
- `--edge` and `--band` change the flap edge and band width, and a band sweep shows the
  accuracy each width would have scored, so the band can be picked from the data.

**How to verify:**

- Run it with `--list` over a day you know: a cat you watched come in through the flap shows `entered`,
  one you watched go out shows `left`, one that sat on the step and wandered off shows
  `none`.
- Write a labels file with one deliberately wrong label: that visit appears in the wrong
  list with both answers, and the accuracy drops by one visit.
- A visit with two cats in shot shows `unsure (two cats)` and is left out of the accuracy
  number but counted in the unsure total.
- The tool calls no `Store` method that writes, and on a fixture store the row count of
  every table and the media-dir file list are identical before and after a run. (Building
  the `Store` may touch the DB's WAL files and run the additive migration, as every tool's
  does, and the live app keeps collecting meanwhile, so "byte-for-byte" is not the check.)

**Nothing to try:** it is a command-line tool run on the compute PC; nothing in the
dashboard or the admin workbench changes.

## Key decisions

- **Read-only replay tool, shaped like `alarm_replay`** (reuses). Same CLI shape
  (`--since` / `--until` inclusive local days), same `_build_store` / `_resolve_root`
  from `diagnose_misses`, same `ReplayRefused` → non-zero exit when the range can't be
  answered honestly (no frames, no visits, truncated walk). Calls no `Store` method that
  writes.
- **Visits are the feed's own, as the player shows them** (diverges). The tool walks
  `Store._walk_events` with the *saved* bridge start date, not `bridge_since_ms=0` as
  `alarm_replay` does. Labels are written from the player, so the tool must cut visits
  exactly where the player does, or a label lands on the wrong visit.
- **Counted frames are detections only, no gallery needed** (diverges). A frame counts
  when it is a motion frame inside the visit's span with a `yolo-serial` cat box ≥
  `_ANNOTATE_MIN_CONF` (0.3) — the feed's noise floor. Unlike `Store.alarm_frames` it does
  *not* require an identification match: direction doesn't depend on who the cat is, and
  the tool should work under any model, or none. The cat's name is shown only as context.
- **One new read method on `Store`** (extends). `direction_frames(since_id, until_id)`
  returns, per counted motion frame, `(id, recv_ts, path, cat_boxes)` with *every* cat box
  ≥ 0.3 (not just `_best_box`), parsed with the existing `_detail_boxes` / `_box_class`.
  `_present_frames` is close but keeps only the best box and ignores motion, so it can't
  see a second cat.
- **First/last position = the box's edge nearest the flap, as a fraction of the frame**
  (new). For the default bottom edge that is `1 − y2 / H`: 0 at the flap edge, 1 at the far
  side. `H` is read from the stored JPEG of the visit's first counted frame (boxes are in
  the stored JPEG's pixel space; `frames` keeps no size, and the clip rectangle can change
  over history). A box is "in the band" when its distance ≤ `--band`.
- **Two cats → unsure, with nested boxes merged first** (new). A frame holds two cats only
  when two of its cat boxes ≥ 0.3 are not nested — a box covering ≥ 80% of the smaller
  box's area is the same cat. The recall-first detector puts a second box on one cat's head
  (the reason the annotation queue's two-cat check was removed), and without the merge
  ordinary visits would read as two cats.
- **Labels are a CSV the tool reads; scoring stays in the tool** (new). No table, no UI,
  nothing persisted. The bar (≥ 90% correct, < 5% of no-crossing visits called a crossing,
  and ≥ 80% of `entered` and of `left` visits guessed right) is a constant in the tool, alongside minimum label counts below which the verdict is
  NOT ENOUGH LABELS — checked first, so it wins over both PASS and FAIL.

## Goals

- Find out whether first/last position against a flap band guesses direction well enough
  to go on the dashboard.
- Make every miss inspectable in the player, so a failing rule can be understood rather
  than just scored.
- Let the band width be chosen from labelled data rather than guessed.

## Non-goals

- Showing direction in the feed, or an occupancy / Who's home page — follow-up cards once
  this passes the bar.
- A frame-to-frame tracker (ByteTrack/SORT), or following two cats separately.
- Non-vision sensors (flap or beam); they stay the fallback if vision falls short.
- Any change to the alarm, the door, notifications, or the stored schema.
- A labelling UI, or storing labels or guesses in the database.

## Design

### Visits and frames

`replay(store, since, until, edge, band, labels)` resolves the range to frame ids
(`resolve_ts_range`), walks the feed with `_walk_events(walk_from, max_pages=…,
with_subject=False)` — saved bridge date, same page budget per day as `alarm_replay` — and
keeps every visit overlapping the range, reported whole. A visit under way at the first
midnight is reported from its true start when that start is at most 30 minutes before
the midnight (the walk begins there); one begun earlier is reported from the walk's first
frame. If a gallery is active the
walk's `identity` gives each visit a name for display; otherwise it shows none.

One `direction_frames` read covers the walked span; frames are assigned to visits by
`start_id ≤ id ≤ end_id`. Visits with no counted frame are not cat visits: they are counted
in a "no cat boxes" total and get no guess (a label pointing at one is reported as such).

### The guess

For each visit with counted frames, ordered by `(recv_ts, id)`:

1. If any counted frame holds two cats (see Key decisions) → **unsure (two cats)**.
2. If it has only one counted frame → **unsure (one frame)**: first and last are the same
   sighting, so there is nothing to compare.
3. `first` = distance-to-flap of the best box in the first counted frame; `last` = the
   same for the last counted frame. With `in(x) = x ≤ band`:
   - not `in(first)`, `in(last)` → **entered** (came from the yard, gone at the flap)
   - `in(first)`, not `in(last)` → **left**
   - both the same → **none** (walked past, or came out and went back in)

`--edge bottom|top|left|right` (default `bottom`) picks which frame edge is the flap; the
distance is measured from the box's side nearest that edge. `--band` (default `0.15`) is
the band's depth as a fraction of the frame. Both are module constants overridable on the
command line.

### Labels file

CSV, one visit per line, header `start,label` with an optional third `note` column:

```
start,label,note
2026-12-01 18:41:07,entered,Sultan
2026-12-01 19:02:55,none,neighbour on the step
```

`start` is local time as the player shows it; `label` is `entered`, `left` or `none`. A
label matches the visit whose `[start_ts, end_ts]` contains it, else the visit starting
nearest to it within 5 s. A label matching no visit, or a visit with no cat boxes, is
listed as unmatched and not scored; two labels on one visit, or an unknown label word, is
a refusal naming the line. Labels outside `--since` / `--until` are ignored with a count.

### Report

1. Header: range, edge, band, visits, cat visits, no-cat-box visits.
2. Totals per guess over every cat visit in the range, labelled or not, with the unsure
   reasons broken out.
3. With labels: a 3×3 confusion table (label × guess) over the scored visits; accuracy =
   correct ÷ scored, where *scored* means labelled, matched and not unsure; the
   false-crossing rate = labelled-`none` visits guessed `entered`/`left` ÷ labelled-`none`
   scored visits; and labelled visits it called unsure, counted but not scored.
4. Verdict, checked in this order: **NOT ENOUGH LABELS** when fewer than 30 visits are
   scored, fewer than 20 of them are labelled `none` (below that, one miss moves the
   false-crossing rate past 5% on its own), or fewer than 10 each are labelled `entered`
   and `left` — every minimum counts scored visits only, so a labelled visit called unsure
   adds nothing toward it — this wins over both PASS and FAIL, and every figure is still printed; else
   **PASS** when accuracy ≥ 90%, false-crossing < 5%, and crossing recall ≥ 80% for
   `entered` and for `left` separately (labelled-`entered` scored visits guessed `entered`
   ÷ labelled-`entered` scored visits, and the same for `left`); else **FAIL**, naming
   which condition missed. The recall bar is what stops a rule that answers `none` to
   everything from passing on a door where most visits are non-crossings.
5. Wrong list: every scored visit it got wrong — start time, cat name, label, guess, first
   and last distance — then the labelled visits it called unsure, in the same form.
6. Band sweep (with labels): accuracy and false-crossing rate at bands 0.05 to 0.40 in
   steps of 0.05, so the default can be moved by evidence.

Without `--list` the report is the header, the totals per guess and, with labels, the
score sections above. `--list` adds the per-visit line for every visit, not just the wrong
ones.

### Recording the result

The build's changelog entry records the tool. The accuracy found and whether it passed the
bar go in a **second entry** written after the person has labelled visits and run the
tool on the compute PC — the store and the labels only exist there.

## Open questions

- **Q:** Should a high share of unsure labelled visits block PASS? A rule that calls
  half the visits unsure could still score 100% on the rest. **Default:** no, but the
  unsure count is printed next to the verdict and goes into the results changelog entry;
  revisit if it is large.
- **Q:** Is the first and last single frame enough, or should each end be the median of
  the first / last 3 counted frames? **Default:** single frames; switch only if the wrong
  list shows one stray box deciding visits.
- **Q:** Does the player show visit start times to the second? **Default:** assume yes; the
  5 s tolerance and containment match cover small slips, and a minute-only time is a
  refusal rather than a guess.

## Alternatives considered

- **`bridge_since_ms=0` as in `alarm_replay`.** Would regroup old visits differently from
  the player the labels were read from. Rejected.
- **`Store.alarm_frames` as the frame source.** Requires a gallery match per frame, so
  direction would depend on the active model and vanish without one. Rejected.
- **Box centre instead of the near edge.** A cat leaving through the flap at the bottom of
  frame has its centre well inside the frame on its first sighting; the near edge is what
  reaches the flap. Kept as a possible sweep option if the near edge misses.
- **Guarding the bar without a recall condition** — printing per-class recall and leaving
  the call to the reader, or a second "coverage" bar counting unsure as wrong. Rejected for
  a hard recall bar on `entered` and `left`, so PASS alone can be trusted.
- **Labels as JSON.** CSV is easier to type and to paste times into by hand.
- **An admin workbench page (with or without in-app labelling).** Raised because the owner
  is often away with only SSH access. Rejected: the tool runs over SSH as is, and the player
  for labelling is reachable through an SSH port forward, so a page would only add build
  size, and in-app labelling would need the stored labels the brief rules out.

## Implementation strategy

*Not part of the design — a starting point for whoever builds this.*

- **Single agent, Sonnet 5.5.** One new tool, one read method on `Store`, and their tests,
  all on one code path that mirrors `alarm_replay` closely; the rule is fully pinned here,
  so there is nothing to interpret that would need Opus, and no chunk worth handing off.

## Amendments

- 2026-12-22: The label minimums count scored visits only, not labelled visits called unsure. The spec didn't say, and scored-only matches the 30-scored minimum and the build.
- 2026-12-22: A visit straddling the first midnight is reported from its true start only if that start is within 30 minutes before it. No walk can reach back without bound; the build walks 30 minutes, and longer visits at midnight are rare.
- 2026-12-22: The Outcome now says the per-visit lines need `--list`, and the first verify step runs with it; the Report says what a plain run prints. The Outcome contradicted the Design, and the person chose to keep the build, which follows the Design.
- 2026-12-22: Labelling moved to an admin *Direction* page with labels stored in the database, reversing the CSV-only decision, the "no labelling UI" non-goal and the rejected admin page above. About 150 visits are too many to type by hand. The CSV still works. See `docs/changelog/2026-12-22-direction-labels-admin-page.md`.
