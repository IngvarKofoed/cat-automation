# Door lock: locked, unlocked, and lock after a delay

The flap can be locked (servo at 90 degrees) and unlocked (160) from the Pi's config page, or by the PC through
`GET`/`POST /api/lock`. A lock can be delayed; the page offers 10 s. The newest command always wins:
an unlock cancels a delayed lock. The PC is refused until a switch on the page allows it, and cannot
lock within 5 s of the last movement. Nothing in the system decides to move it yet.

## Detail
- The Pi counts the delay. Rejected counting it in the page: closing the page would leave the flap unlocked.
- Moving the servo by hand also cancels a delayed lock, and at any other angle the state reads unknown.
- `locked` is the last command, not a measurement: a blocked or unpowered servo still reads as moved.
- After an edge restart the state is unknown and the flap stays where it was. Rejected unlocking at start:
  every crash restart would open a flap someone had locked. A delayed lock is lost in a restart.
- A caller is the PC unless it says `by: "person"`, so PC code that forgets the field is still held to
  the PC's rules. It is a label on a trusted LAN, not security, and `/api/servo` has no such rules.
- Only the PC's locks are spaced out. Rejected limiting its unlocks: a waiting cat would be held up, and
  spacing the locks alone already bounds a lock/unlock loop.
- Repeating a delayed lock restarts the count, so a PC that repeats it keeps the flap open. Deliberate.
- Rejected a manual command that blocks the PC for a while: a switch shows which of the two is in charge.
- **Not built:** the revert to unlocked when the PC is lost, which `docs/ARCHITECTURE.md` describes.
- Nothing on the compute calls `/api/lock` yet. The owner plans to have the PC unlock when it plays a sound.
- Verified in a browser on a simulated servo, not on the real flap.
