# Direction visits are labelled and scored on an admin page

The admin has a **Direction** page: it plays each cat visit of a day, takes one key for entered /
left / none / can't tell, and shows the replay tool's guess only after the answer. Below, it scores
every saved answer and gives the verdict. Answers live in the new `direction_labels` table.

## Detail
- Reverses the "no labelling UI, no stored labels, CSV only" decision of
  `2026-12-22-direction-replay-tool` (and its spec). The verdict needs about 150 labelled visits, and
  typing start times into a CSV beside the player does not scale to that.
- `direction_labels` is keyed by the visit's start and end TIME, never frame ids, because a Clear
  restarts ids at 1. It is hand-made output, so it survives `clear()` and eviction like
  `dataset_items`. Saving a label replaces every label it overlaps.
- The guess is hidden until a visit is answered, since a person shown it first tends to agree. It
  is hidden by the page only; `GET /api/direction/day` does carry it.
- Scoring stays in `compute.tools.direction_replay` (`day_view`, `results_view`), so page and command
  line cannot disagree. `--saved-labels` scores the page's answers; `--labels f.csv --save-labels`
  copies a file's labels in. That flag is the tool's only write.
- "None" means no crossing DURING the visit, even if the cat was already outside and walked off.
- A label goes to the visit it overlaps most. Two different labels on one visit (two visits that now
  read as one) leave it unanswered and are listed, where a CSV still refuses the run.
- A visit ended under 2 minutes ago is not offered: a later frame could still bridge onto it.
- A visit belongs to the day it started on, so one across midnight is asked once.
- The replay's feed walk now stops 30 minutes after the range instead of at the newest frame
  (`_walk_events(until_id=)`), so an old day stays cheap. A visit running more than 30 minutes past
  the last midnight is therefore cut.
- Limit: the results walk every day from the first to the last label, so labels far apart in time
  make them slower. One and two days took under half a second.
- The clip shows about 80 evenly spread frames plus every one of the first and last 15, since an even
  spread alone skipped a long visit's last moment, which decides the answer. Its middle can skip.
- A clicked button gives up focus: Space would otherwise press it again and answer the next visit. For
  the same reason a double click counts once, and no answer is taken before the visit's clip has loaded.
- Limit: a label whose frames were evicted can no longer be scored; only the label is kept.
- Not changed: the guess rule itself, the user app, and occupancy. They wait for the verdict.
