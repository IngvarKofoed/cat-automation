# Servo signal stays on after a move when timed by hardware

With hardware PWM the servo's signal now stays on, so the arm holds its angle. Switching it off after
0.8 s sometimes cut a pulse short, which the servo read as a smaller angle, and it stepped back.
Software timing still releases. Reverses that part of `2026-12-27-servo-edge-control`.

## Detail
- Seen on the real servo: some moves to 160 stepped back a little. Ten moves between 90 and 160 with
  the signal left on never did.
- Accepted cost: a blocked arm keeps pushing and can overheat the servo. The owner's rod moves freely and
  the servo has its own 5 V supply; the config page carries the warning.
- Rejected timing the switch-off to fall between pulses: sysfs does not show where in a pulse the PWM is.
- Limit: a restart switches the signal off as the edge starts, so the arm may twitch once then.
- Limit: `systemctl stop` does NOT switch it off. SIGTERM ends the edge without its exit cleanup, so the
  PWM hardware keeps holding the arm until the edge starts again or the servo loses power.
