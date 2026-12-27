# Servo control in the edge config UI, refused on the sound card's pins

The Pi's config page can turn an SG90 servo to an angle (`GET`/`POST /api/servo`). It is a manual
tool; nothing decides to move it. The pin is GPIO 18, or whatever `CAT_EDGE_SERVO_PIN` names.
GPIO 18-21 are refused when a WM8960 sound card is present, because driving them mutes the alarm.

## Detail
- **Binding constraint:** 18/19/20/21 are the WM8960 HAT's I2S bus (18 is the bit clock). The servo was
  wired to 18 on catpi, which plays the alarm through that HAT, so there it needs a free pin (GPIO 12
  suggested) plus the env var in a systemd drop-in. Until then the page shows why it is unavailable.
- The guard looks for `wm8960` in `/proc/asound/cards`. Another I2S sound card would not be caught.
- Independent of `CAT_EDGE_GPIO=0`, which catpi sets to free the relay pins for the same HAT.
- The signal is released 0.8 s after a move. Rejected holding it: gpiozero's PWM is software-timed, so an
  idle servo twitches, and a blocked arm would draw stall current from an under-volted Pi. The cost is
  that only gear friction holds the arm.
- Starting the edge never moves the arm, and the last angle is not saved.
- Rejected adding it to `GPIO_OUTPUTS`: those are HIGH/LOW levels, and the night light lists them as channels.
- 0 and 180 degrees are 0.5 and 2.4 ms pulses. SG90s vary, so the ends may need narrowing on the real one.
- Not verified: a real servo or Pi. Pulse widths were checked on gpiozero's mock pins only.
