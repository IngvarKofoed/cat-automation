# Servo gets exact pulses and stays off its end stops

The servo is now driven through `lgpio` directly, so every degree has its own pulse width, and its
range is 20-160 degrees instead of 0-180. Before, 0 degrees sent 0.4 ms, shorter than the 0.5 ms an
SG90 accepts, which can jam the arm against its stop. Narrows `2026-12-27-servo-edge-control`.

## Detail
- Rejected gpiozero's `AngularServo`: its lgpio pin stores the duty cycle as a whole percent
  (`int(value * 100)`), so at 50 Hz it moves in 0.2 ms steps, about 19 degrees, rounded down.
  gpiozero's mock pins do not do this, which is why the first entry's check passed.
- Prompted by the real servo on catpi (GPIO 12) moving for two clicks, 0 then 90, and then stopping.
  The jam is a suspicion, not established: low supply voltage or a failed servo would look the same.
- `lgpio` opens `/dev/gpiochip0`, which is right for catpi. An older Pi 5 kernel would need chip 4.
