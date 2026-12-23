# A visit marked for labelling doesn't move who's home

When the household marks a misnamed visit for labelling (the ⚑ on Activity), that visit
stops counting toward who's home until the ⚑ is cleared. Today `Store.home_status` folds
every visit the feed names after a resident, so a visit the model credited to the wrong cat
still sets that cat's Home/Out and "since". The fix: `home_status` drops any visit whose
frame span overlaps a `label_flags` row before the fold. The Activity card of a marked visit
shows no in/out arrow, and its ⚑ says the visit is being checked and isn't counted.
Nothing else that reads visits changes.

## Outcome

**What you get:**

- Marking a misnamed visit on Activity takes it out of who's home: the named cat's Home/Out
  and "since" on the Cats page go back to what they were before that visit, and the visit
  raises no "may be wrong" either.
- The visit counts again once its ⚑ is cleared: by un-marking it, by the one-tap confirm, or
  by labelling or dismissing it in admin's Flagged list (both delete the flag). After an admin
  label it counts under the model's name, which may still be wrong until a gallery rebuild.
- While marked, the visit's Activity card has no in/out arrow, and the ⚑'s tooltip (and the
  card's screen-reader label) says it is being checked and isn't counted for who's home.
- Activity's names and pills, the Visits counts and the alarm are unchanged.

**How to verify:**

- Pick a resident visit on Activity that carries an arrow and is that cat's newest crossing.
  Note the cat's status on Cats. Mark the visit: its arrow goes at once, and on opening Cats
  the cat shows the status and "since" of its previous crossing or correction.
- Hover (or long-press) the ⚑ on that card: it reads that the visit is being checked and
  isn't counted for who's home.
- Un-mark the visit: the arrow returns, and Cats shows the visit's crossing again.
- Mark a visit, then label it in admin's Flagged list: the ⚑ is gone from the card, the arrow
  is back, and Cats counts the visit again under the model's name.
- The Visits page's numbers for that day are the same marked or not.

## Key decisions

- **Skip in `home_status`, before the fold** (extends). The check sits in the event loop of
  `Store.home_status` (`compute/collection/store.py`), next to the existing "not one of our
  cats" skip, so a marked visit never becomes a step at all: no crossing, no `unclear_visit`
  or `seen_outside` doubt, and no `direction_frames` read for it. `occupancy.fold` is
  untouched.
- **Same overlap rule as the ⚑** (reuses). A visit is marked when any flag satisfies
  `flag.end_id >= visit.start_id AND flag.start_id <= visit.end_id` against the feed event's
  own span: the rule `add_label_flag`, `delete_label_flags_overlapping` and the client's
  `isFlagged` already share, so the card and the Cats page can't disagree about which visit
  is out.
- **Flags read once per pass, bounded by the walked id range** (new). One query per
  `_HOME_DAYS` pass, `SELECT start_id, end_id FROM label_flags WHERE end_id >= lo AND
  start_id <= hi`, under the store lock like the `home_corrections` read beside it. Not
  `list_label_flags()`: its 500-row cap is newest-first by creation, which is the wrong cut
  for a time window, and the table has an index on `(start_id, end_id)` already.
- **Still computed on read, nothing stored** (reuses). Who's home is a fold on every read
  (`2026-12-22-whos-home`), so marking, un-marking or confirming takes effect on the next
  `GET /api/cats/home` with no invalidation. The flag routes don't change.
- **Only who's home reads the flag** (reuses). The feed's `direction` field, Visits counts
  (`door-stats`), the alarm's vote and the annotation queue keep ignoring flags. The arrow is
  hidden in the client, not by blanking `direction` on the server, so the Direction page,
  replay tool and anything else reading `direction` keep the guess.
- **The card hides the arrow and rewords the ⚑** (extends). `dirMark(ev)` returns nothing
  for a flagged visit, and `flagMark()` gets the new title. Because a tap toggles the flag
  without rebuilding the rail, `renderActivityRowMarks` now repaints the arrow too.

## Goals

- A misnamed visit, once marked, stops misplacing the cat it was misnamed as.
- The person marking it can see on the card that the visit is out of who's home.

## Non-goals

- Counting a labelled visit as the labelled cat. The model's name stays until a gallery
  rebuild, as today.
- Changing how flags are added, cleared or listed in admin.
- Direction-guess accuracy, and the two-cats-in-one-visit `unsure` limit.
- Taking a marked visit out of Activity, Visits or the alarm.

## Design

### Server: `Store.home_status`

Inside each `_HOME_DAYS` pass, once `lo, hi` are resolved and before the event loop, read the
flags overlapping `[lo, hi]` (the query above) into a short list of `(start_id, end_id)`.
In the loop, after the existing `cid not in steps or e["start_ts"] < start` skip, add:

```python
if any(f_end >= e["start_id"] and f_start <= e["end_id"] for f_start, f_end in flags):
    continue
```

Placing it before the `visits[key]` cache means a marked visit is never direction-guessed,
so marking makes the read a little cheaper, not dearer. The flag list per pass is a handful
of rows, so the linear `any` is fine.

Because the visit is simply absent from the steps, the fold falls back on its own: the cat's
status is set by its previous crossing or correction, and if a marked visit was the only
thing keeping a cat at two settling steps in the 2-day window, the existing widening to 14
days already applies. The edge case where a cat's only crossing is marked gives `UNKNOWN`,
which the Cats page already renders.

Clearing paths need no change: un-mark (`/api/label/flags/unmark`), the one-tap confirm
(which clears overlapping flags only on a recorded write), admin's dismiss, and a label saved
in admin's Flagged mode (which calls `DELETE /api/label/flags/{id}` after every recorded write)
all delete rows, and the next read counts the visit again. So the exclusion lasts until
someone works the flag, not until the name is right: a visit labelled in Flagged mode goes
back into who's home under the model's wrong name until a gallery rebuild renames it. This is
accepted (decided in review). Only a label made from the ordinary queue leaves the flag in
place.

The skip applies to any ⚑, not just misnamed visits. A correctly named visit marked for
another reason (poor detection, say) also drops out, and the card's ⚑ tooltip is the only
notice; the Cats page says nothing (decided in review).

### Client: `compute/api/web/user/index.html`

- `dirMark(ev)`: return `null` when `isFlagged(ev)`. Every caller (card builder,
  `refreshActivityRow`) then draws no arrow for a marked visit.
- `visitAriaExtras(ev)`: leave out the direction text for a flagged visit, and its flag
  sentence becomes "Marked for labelling: being checked, not counted for who's home."
- `flagMark()`: title "Being checked: not counted for who's home". The player's footer button
  keeps its "⚑ Marked" text; it is the toggle, not the explanation.
- `renderActivityRowMarks(ev)`: after the ✓/⚑ repaint, also remove or insert the `.dir-mark`
  (inserted before the first of `.alarm-mark, .label-mark, .flag-mark`, the order the card
  builder uses), so marking or un-marking flips the arrow at once without a reload. The
  chip-row creation guard there must also allow a row whose only mark is the returning arrow.

The Cats page already fetches `/api/cats/home` on each load, so it shows the new status the
next time it is opened; nothing pushes it.

### Tests

`compute/tests/test_whos_home.py` gains cases for: a flagged crossing doesn't count and the
cat falls back to its earlier crossing; falls back to an earlier correction; un-marking
(`delete_label_flags_overlapping`) restores it; a flag overlapping only part of a visit's
span still excludes it; a flag on another cat's visit leaves this cat alone.

## Open questions

- **Q:** Should the alarm's per-visit verdict or the Visits counts also skip a marked visit
  later? **Default:** no, out of scope by the brief; a separate card if wanted.

## Alternatives considered

- **Blank `direction` on flagged visits in the feed.** One change would hide the arrow and
  the crossing together, but it would also change what the Direction page and replay tool
  see, and the brief keeps Activity unchanged. Rejected.
- **Read the flag through `list_label_flags()`.** Reuses an existing call but its newest-
  created 500-row cap is the wrong bound for a time window. Rejected for the range query.
- **Keep the visit out after an admin label clears the ⚑** (skip a visit whose human label
  disagrees with the feed's name). Rejected in review: more to build; the accepted gap is that
  a visit labelled in Flagged mode counts under its wrong name until a rebuild.
- **Stop admin's Flagged-mode label from deleting the flag.** Rejected in review: it changes
  admin, and the Flagged list would stop draining as visits are labelled.
- **Say on the Cats page that a cat has a visit being checked.** Rejected in review: the
  card's ⚑ tooltip is notice enough.
- **A separate 'wrong cat' gesture that alone drives the exclusion.** Rejected in review: any
  ⚑ takes the visit out.

## Implementation strategy

*Not part of the design — a starting point for whoever builds this.*

- **Single agent, Sonnet 5.5.** A few lines in `Store.home_status`, a few small edits in one
  client file, and the tests in `test_whos_home.py`, all `(reuses)`/`(extends)` on one code
  path. No chunk worth handing off, and nothing to interpret that needs Opus.
