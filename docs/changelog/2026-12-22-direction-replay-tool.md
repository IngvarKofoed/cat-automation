# Direction replay tool guesses entered / left / none per visit

`python -m compute.tools.direction_replay --since D --until D` now guesses, for every past cat visit,
whether the cat entered, left, or did not cross the flap, from where it was first and last seen
against the frame's flap edge (bottom by default). Read-only; nothing is stored or shown in the app.
Visits are cut with the saved bridge start date, exactly as the player shows them, so labels line up.

## Detail
- Rejected `bridge_since_ms=0` (as `alarm_replay` uses): it would regroup old visits differently from
  the player the labels are read from.
- Rejected `Store.alarm_frames` as the frame source: it needs a gallery match, so direction would depend
  on the active model. New `Store.direction_frames` returns every cat box >= 0.3 on motion frames.
- Rejected the box centre for first/last position: the near edge is what reaches the flap. Kept as a
  possible sweep option if the near edge misses.
- A visit whose first counted frame's stored JPEG is missing or unreadable is `unsure (no image)`, counted
  in the unsure totals, rather than aborting the run (the frame size is read from the file).
- Two non-nested cat boxes in any frame -> `unsure (two cats)`; a box >= 80% inside another is the same cat
  (the recall-first detector boxes heads).
- The walk starts 30 min before the first midnight, so a visit under way then is reported from its true
  start; one begun more than 30 min earlier and still going is reported from the walk's first frame.
- Accuracy and the PASS / FAIL / NOT ENOUGH LABELS verdict are not known yet: they come in a second entry
  once visits are labelled and the tool is run on the compute PC (store and labels live only there).
- Context: occupancy was parked by `2026-09-23-whos-home-placeholder-removed` until direction could be answered.
