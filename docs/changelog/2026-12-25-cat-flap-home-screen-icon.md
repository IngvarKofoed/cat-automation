# Cat-through-the-flap home-screen icon

The home-screen icon is now a cat-through-the-flap illustration, replacing the amber door-mark PNG
from `2026-08-02-installable-home-screen-app`. The user tab favicon is a blue-purple cat-flap mark
with orange ears. The unserved art source is `compute/api/web/user/apple-touch-icon-source.png`
(1254 px); the 180 px icon is a one-off cv2 `INTER_AREA` resize of it.

## Detail
- The shell links `/apple-touch-icon.png?v=2`: the route sends `max-age` of 1 week, so Safari could
  hand the old PNG to a re-pin. The route ignores the query; bump `v` on the next art change.
- Rejected: using the downscaled illustration as the favicon (a smudge at 16-32 px, hence the
  separate simple SVG mark). Rejected: a committed regeneration script (art changes rarely; the
  original icon was also a one-off).
- Not verified by the build: re-pinning on an iPhone to see the new icon is a manual check.
