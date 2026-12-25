# New home-screen icon: cat through the flap

The pinned user app's home-screen icon is today a plain amber door mark, a 180×180 PNG
drawn once with cv2 (`2026-08-02-installable-home-screen-app`), and its browser-tab
favicon is a matching tiny inline SVG. The household has a new illustration (a happy
orange-and-white cat coming through a cat flap, a green in-arrow and an orange out-arrow,
paw prints, on a blue-to-purple tile) and wants it on the home screen. This change commits
that illustration as the source image, replaces `apple-touch-icon.png` with a 180×180
downscale of it, and swaps the user app's tab favicon for a new simple SVG mark (a cat flap
with cat ears, in the illustration's blue-purple) that goes with it.

## Outcome

**What you get:**

- Pinning the user app to an iPhone home screen shows the cat-through-the-flap
  illustration instead of the amber door mark.
- The user app's browser tab shows a small blue-purple cat-flap mark with cat ears
  instead of the amber door.
- The full-size illustration is kept in the repo, so the icon can be regenerated from it.

**How to verify:**

- Open `/apple-touch-icon.png` (and `/apple-touch-icon-precomposed.png`) in a browser: a
  180×180 image of the cat coming through the flap, square corners, no cropping.
- Remove the pinned app from the iPhone home screen, open the user app in Safari and *Add
  to Home Screen*: the preview and the resulting icon are the new illustration, with
  rounded corners applied by iOS.
- Open the user app (`/`) in a desktop browser: the tab shows the new blue-purple mark.
  Open `/admin`: its tab is unchanged.

## Key decisions

- **Same route, same file path** (reuses). `/apple-touch-icon.png` and its
  `-precomposed` alias keep serving `compute/api/web/user/apple-touch-icon.png` through the
  existing `apple_touch_icon()` handler in `compute/api/app.py`. Only the file's bytes
  change, so no route, header or test contract moves.
- **Source image lives beside its derivative** (new).
  `compute/api/web/user/apple-touch-icon-source.png`, the 1254×1254 RGB original
  (~1.5 MB). The app has no static mount over `web/`, so it is never served; it is kept
  only so the 180×180 can be regenerated. Plain git, no LFS: one 1.5 MB file doesn't
  justify the tooling.
- **One-off downscale, no committed script** (reuses). The 180×180 is produced once with
  cv2 (`cv2.resize(..., interpolation=cv2.INTER_AREA)`, already a compute dependency) and
  written as an RGB PNG, as the old icon was "generated once with cv2". A script would be
  a file kept for an operation that happens when the art changes, which is rarely.
- **No crop, no mask** (reuses). The source is full-bleed and square; iOS applies its
  own rounded mask, so the downscale is the whole image. No alpha channel: iOS renders
  transparent pixels black on a home-screen icon.
- **Cache-busting query on the touch-icon link** (extends). The route sends
  `Cache-Control: public, max-age=604800`, so Safari can hand the old PNG to a re-pin
  for up to a week. The `<link rel="apple-touch-icon">` in `compute/api/web/user/index.html`
  becomes `href="/apple-touch-icon.png?v=2"`: a new URL, so the re-pin fetches fresh. The
  handler ignores the query. The bare root paths iOS probes on its own keep working.
- **Tab favicon stays an inline data-URI SVG** (reuses). The new mark replaces the `<link
  rel="icon">` data URI in the user `index.html`, same shape as today: no new file, no new
  route. The admin (`admin-next/index.html`) and the Pi config page keep their own icons.

## Goals

- The household's home-screen icon is the illustration they chose.
- The tab mark reads as the same app at 16–32 px.

## Non-goals

- Admin workbench and Pi config page icons.
- Re-theming the user app to the icon's colours: `theme-color`, the `--porch` amber
  accent and the app bar stay as they are.
- Editing or redrawing the illustration.
- A web app manifest, Android icon sizes, or any icon file beyond what exists today.

## Design

### Home-screen icon

1. Copy the source from its temp location,
   `/tmp/claude-1000/-home-ingvar-projects-cat-automation--claude-worktrees-new-icon-20a4d8/b6cd8552-0986-40ac-9c22-a3ad76ea4a1e/images/2.png`,
   to `compute/api/web/user/apple-touch-icon-source.png` first; the temp folder can be
   cleared. It must be the square 1254×1254 full-bleed one, not the rounded-corner `1.png`
   in the same folder. If the file is missing, or is not 1254×1254 with square corners,
   stop and ask the user for the image again. Do not fall back to `1.png` or any other
   image, and do not upscale or redraw.
2. Read it with cv2, `INTER_AREA`-resize to 180×180, and overwrite
   `compute/api/web/user/apple-touch-icon.png` as a 3-channel PNG.
3. In the user `index.html`, add `?v=2` to the `apple-touch-icon` link's `href`.

180 is the size iOS asks for on current iPhones, and the size the existing file and link
already use. Larger sizes would only matter for iPad or a manifest, both out of scope.

### Tab favicon

A 32×32 SVG, inlined as the URL-encoded data URI that replaces the current one on the
user page's `<link rel="icon">`:

- **Tile.** A rounded square (`rx` ≈ 7, as today) filled with a top-to-bottom linear
  gradient from the illustration's sky blue (≈ `#5ab0fa`) to its violet (≈ `#8b62f2`).
- **Flap frame.** A lighter rounded rectangle in the illustration's lavender-white frame
  colour (≈ `#ecebf8`), centred and slightly below centre, with a dark navy opening
  (≈ `#2b2a55`) inside it.
- **Ears.** Two small triangles in the cat's orange (≈ `#f4a64a`) rising out of the
  opening's bottom half, so the shape reads as "a cat in the flap" even at 16 px.

The exact coordinates and colours are the builder's call within that description. Check
it at 16 px in a real tab, where the ears are the detail most likely to vanish, and
enlarge them before adding any other detail. No arrows or paw prints: they would be noise
at that size.

### Record

A changelog entry stating that the cat-through-the-flap illustration replaces the amber
door-mark icon, citing `2026-08-02-installable-home-screen-app`, and naming where the
source image lives. No `ARCHITECTURE.md` change: it doesn't describe the icon.

## Open questions

- **Q:** Should the ears on the tab mark be the cat's orange, or the frame's
  lavender-white so the mark stays all blue-purple? **Default:** orange: one warm accent
  is what makes the ears read at 16 px and ties the mark to the cat in the illustration.

## Alternatives considered

- **Downscaled illustration as the favicon.** Rejected in Refine: at 16–32 px the cat,
  arrows and paw prints blur into a smudge.
- **Committing a regeneration script.** Rejected: the art changes rarely, and the
  previous icon set the precedent of a one-off cv2 generation.

## Implementation strategy

*Not part of the design — a starting point for whoever builds this.*

- **Single agent, Sonnet 5.5.** Two files edited (`index.html`, the PNG), one added (the
  source), plus the changelog entry. No code path changes and nothing to hand off; the
  only judgement is drawing a legible 16 px SVG, which needs an eye, not a stronger model.
