# The foreign-cat alarm releases the drop mechanism while it sounds

When an alarm plays its first clip the PC unlocks the drop mechanism. If it was locked, it locks again 10 s
after the last clip. The gate is the Pi's "PC may control the lock" switch. The admin alarm card has a
*Drop mechanism* row that says whether it will release. Builds on `2026-12-27-door-lock-control`.

## Detail
- **Corrects `2026-12-27-door-lock-control`:** what the servo locks is a drop mechanism, not the cat flap or
  door. That entry misunderstood it, so its concern about shutting a cat out, and the "unlock when the PC is
  lost" follow-up it recorded, do not apply. The follow-up is dropped. The door is still untouched.
- Renamed everywhere to match (`drop_lock.py`, `DropLock`, the Pi page's *Drop mechanism*). The HTTP path stays
  `/api/lock` and the setting `lock_pc_allowed`, so the PC and a Pi not yet updated still agree.
- The Pi counts the relock: each clip renews a delayed lock due 10 s after that clip ends. Rejected
  relocking only when the alarm ends: a compute that died mid-alarm would leave it unlocked. The end asks once
  more only when no clip's delayed lock was confirmed. If that fails too, it stays unlocked.
- The alarm puts back what it found: one that was unlocked, or in an unknown state (a restarted Pi), is not
  locked afterwards.
- A lock, unlock or *Lock in 10 s* by hand during the alarm wins until the next alarm. `/api/lock` reports
  `lock_in_by` for this: `by` only says who last moved the arm. A Pi not yet updated lacks it, so there the
  alarm still replaces a delayed lock set by hand.
- Only an alarm clip that PLAYED releases it: not a test play, nor an alarm the Pi's speaker switch refuses.
- Rejected a second on/off switch on the PC: two switches can disagree, and the Pi's is the one at the door.
- A failing or switched-off mechanism never affects the sound; it is logged once and retried at the next clip.
- The alarm log does not record whether it was released.
- Tested against the real edge lock code and over HTTP, not on the real mechanism or with a real cat.
- Limit: switching "PC may control the lock" off during an alarm also cancels the PC's delayed lock, so the
  mechanism stays unlocked until someone presses Lock.
- Limit: if the answer to the alarm's first unlock is lost AND a person presses Lock before the next clip, that
  clip unlocks it again. Fixing it needs the Pi to number its commands.
