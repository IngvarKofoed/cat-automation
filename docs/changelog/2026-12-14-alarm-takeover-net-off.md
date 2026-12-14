# Alarm takeover net switched off; only the visit vote starts an alarm

The foreign-cat alarm's takeover net is OFF (`ALARM_TAKEOVER_ENABLED = False`): only the held
visit vote starts an alarm. It fired on Sultan sitting hunched, whom model 7 names Store Jihn
for 5 s at a time, so the net read a resident as a stranger taking over. Reverses
`2026-11-08-alarm-takeover-net`. A tailgating stranger now goes unalarmed.

## Detail
- Evidence, 23 Nov–14 Dec (42 alarms, model 7, threshold 0.46): the net started 4. Two
  were Sultan (3 Dec 17:49, 6 Dec 16:37; card Sultan, his crops), one was a dry leaf in the
  bottom-right corner (8 Dec 10:22), and one was split 50/50 between Sultan and Store Sultan
  (8 Dec 13:58, daylight). None was a clear catch. On 3 Dec its alarm also caused a second
  one: once it ended, the floor left only the sitting frames to vote on.
- Mechanism, from replaying `start_decision` on the per-frame names: walking frames read
  Sultan, sitting-hunched frames Store Jihn at distances 0.14–0.20, far inside the
  threshold. The visit vote and the card stayed Sultan. Only the net's last-5-s window saw
  a stranger.
- Replayed with the net off (1 s ticks, no processing lag, no inter-alarm floor; an
  approximation, not `alarm_replay`), 4 of the 42 alarms go: both on 3 Dec 17:49, 6 Dec
  16:37 and the 8 Dec leaf. Every neighbour-card alarm still starts inside its visit: 15 at
  the same second, 8 one second later, 6 two seconds later. For a lone neighbour at ~10 fps
  the net was also the faster path, at its 20th frame.
- Cost, accepted: a stranger who follows one of ours in and leaves before outvoting it gets
  no alarm. The net was added for one such visit (3 Nov 22:24, Jhinie), which was never
  labelled, so no tailgate has been confirmed at this door. `alarm_replay` cannot show a
  lost tailgate as an added miss, because its card is ours. It only shows as one fewer
  alarm on ours.
- Rejected: deleting the net. It stays built and tested behind the constant (its tests
  switch it on), so it is a one-line change back if a tailgate is ever confirmed. Also
  rejected: a stricter share or window. The misnamed sit is 100% "foreign" for 5–10 s, so
  no share separates it from a real stranger.
- Not fixed: 23 Nov 18:41 still sounds. There a 7 s sit outnumbered the walking frames so
  far, so the visit vote itself flipped. That needs Sultan's sitting frames in the gallery
  (label the visits, rebuild), or a vote that does not count near-identical frames of a
  still cat as many. The second is the "still cat votes as many" cause in
  `2026-11-15-night-lighting-priority-parked`.
- Untouched: the non-cat alarms (a peacock, a person twice, the 11:13 leaf) start through
  the vote and still would. `actions.trigger` keeps both values: old rows still read
  `takeover`, and the user page's explanation for them stays.
- Verified on the dev box only: the alarm tests pass (new: a tailgate and a misnamed
  sitting resident start nothing by default). The full suite fails the same 310 tests
  before and after. All are Python 3.9 (`int | None` annotations) in the dev venv. Takes
  effect on the compute PC only once it runs this code.
