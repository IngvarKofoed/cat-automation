# Test alarm button plays a clip and releases the drop mechanism

The admin alarm card has a *Test alarm* button that does what an alarm does, for one short clip: it plays,
releases the drop mechanism, and has it locked again 10 s after the clip. It says what happened to the
mechanism. The six *Play* buttons still only play. Builds on `2026-12-27-alarm-releases-drop`.

## Detail
- It works with the alarm switched Off, as the other tests do, and is refused while a real alarm sounds.
- It uses the alarm's own release code (`AlarmDrop`), so a pass shows the PC-to-Pi path works. It does not
  test whether a cat would be recognised.
- Rejected making the *Play* buttons release it too: trying a sound should not drop anything.
- One clip only; a real alarm goes on with more. Its log row is an ordinary `test` row, without the drop.
