# Servo pulses timed by the Pi's PWM hardware when the boot config allows it

The servo uses hardware PWM when `/boot/firmware/config.txt` routes it to the servo's pin
(`dtoverlay=pwm,pin=12,func=4`, then a reboot), and software pulses otherwise. Software timing made the
real arm twist at the end of each move. The config page says which one is in use.

## Detail
- Host setup, not in the repo: the `dtoverlay` line. Without `func=4` the pin gets the wrong function;
  that reads as not routed, so software timing stays in use.
- The route is read from the device tree. Rejected only checking that a PWM device exists: an overlay
  on another pin would accept every command and pulse that pin instead.
- If the pin is routed but the PWM fails, the servo is unavailable with the reason. Rejected falling back
  to `lgpio` there: claiming the pin disconnects the hardware until the next reboot.
- Constraint: the Pi's analogue headphone output uses the same PWM, so the two cannot be used together.
  The alarm plays through the WM8960 HAT, which does not use it.
- The signal is still released 0.8 s after a move, as in `2026-12-27-servo-edge-control`.
- Only `pwmchip*` under a `soc/gpio@*` device tree is handled (catpi is one); a Pi 5 stays on software.
- Not verified on the Pi: tested against fake sysfs and device-tree files only.
