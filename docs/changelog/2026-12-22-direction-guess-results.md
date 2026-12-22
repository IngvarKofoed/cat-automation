# Direction guess is good enough to build who's home on

Scored on 173 labelled visits, the first/last-position guess is right 93.1% of the time and never
swapped entered for left. The formal verdict stays NOT ENOUGH LABELS (12 of 20 `none`), and could only
become FAIL. We go on anyway: replayed as home/out state, the guesses match the labels 99.8% of the time.

## Detail
- Labels: every cat visit of 18–21 Dec 2026 (171), plus three hand-picked on 22 Dec. Band 0.15, bottom
  edge. 161 of 173 correct; entered recall 92.8% (77/83), left recall 97.4% (76/78). One more
  labelled visit was `unsure (one frame)` and is not scored.
- The bar that fails: `none` called a crossing, 4 of 12 against < 5%. Eight more `none` answers, all
  guessed right, would still leave 4 of 20, so more labelling was stopped as pointless.
- Decided by the owner: judge the next step on home/out state per cat, not on single visits. Some
  misses are the right crossing put on a neighbouring visit (Kali 21 Dec 14:43 / 14:44), which moves
  the state by a minute.
- The state figure: 18–21 Dec, each named cat's last crossing by guess against by label, weighted by
  the time until its next visit; 39 minutes wrong in total. It is optimistic: it trusts the cat names
  and assumes no crossing went unseen.
- **Binding for who's home:** in 9 places the labels themselves have one cat entering or leaving twice
  in a row, so a crossing was unseen, a cat misnamed, or a label wrong. That page must be able to say
  "not sure".
- One label was corrected on recheck before scoring (Sultan 21 Dec 15:26:47, `none` to `entered`).
- Caveat: the labels were made before the page bugs in `2026-12-22-direction-labels-admin-page` were
  fixed (accidental answers, clips missing a few last frames). Checked by timing: two answers came
  within 1.5 s of the one before (18 Dec 17:18:47 Kali and 18:15:22 Saffi). The first looks accidental:
  it says `entered` though Kali stays far from the flap throughout. Not corrected at the time of writing.
- Band 0.10 scored slightly higher (94.2%) with the same false crossings. Not adopted: a two-visit
  difference on the data it would be chosen from.
- Known miss: a cat waiting just outside the flap starts at the edge and reads as `left` (Saffi 22 Dec
  09:43:59). No band fixes it; the cat's previous state might.
- Answers the question left open by `2026-12-22-direction-replay-tool`.
