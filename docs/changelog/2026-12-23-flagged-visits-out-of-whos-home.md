# A visit marked for labelling no longer counts toward who's home

A visit the household marks for labelling (the ⚑) is left out of who's home until the ⚑ is cleared,
so a misnamed visit stops setting the wrong cat's Home/Out and "since". Its Activity card hides the
in/out arrow, and the ⚑ says it is being checked and not counted. Narrows `2026-12-22-whos-home`.
Spec: docs/specs/2026-12-23-a-visit-marked-for-labelling-doesn-t-mov.md.

## Detail
- Rejected blanking `direction` on flagged visits in the feed: the Direction page and the replay tool
  keep the guess. The arrow is hidden in the client only (`dirMark` returns nothing for a marked visit).
- Flags are read per `home_status` pass by id range (`end_id >= lo AND start_id <= top`), not via
  `list_label_flags`, whose 500 newest-created rows are the wrong cut for a time window.
- Any ⚑ excludes the visit, not only a misnamed one; the Cats page does not say a visit is being checked.
- Accepted gap: labelling or dismissing a visit in admin's Flagged list deletes the flag, so the visit
  counts again under the MODEL's name, which stays wrong until a gallery rebuild renames it.
- Still ignoring flags, by decision: Activity's names and pills, Visits (`door-stats`) counts, the alarm's
  vote and the annotation queue.
- A marked visit is skipped before its direction is guessed, so marking makes the read cheaper, not dearer.
