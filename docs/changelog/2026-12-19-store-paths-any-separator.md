# Store paths resolve with either separator; orphan sweep capped at 100 deletes

Frame and crop paths stored on Windows (`a\b\c.jpg`) now resolve on Linux, and the other way round.
The orphan sweep compares paths regardless of separator.
It also refuses any batch that would take one sweep past 100 deletions, failing loudly instead.
Before this, the first Linux launch on the shared store read every Windows-written frame as
an orphan and deleted 4,980 live frames before it was stopped.

## Detail
- The 4,980 frames (28 Jul 18:00 to 29 Jul 10:00) were recovered with `ntfsundelete` and put back.
  One, `2026-07-29/06/1785299245846_f322326.jpg`, was partly overwritten and stays missing.
  No rows, labels or crops were lost.
- **Binding constraint:** the Windows install must run this code before it touches a store
  that Linux has written to. Older Windows code compares raw strings, so it would read Linux-written
  `a/b/c.jpg` rows as orphans in its launch sweep. The 100-delete cap exists only in this code.
- Rejected: rewriting every stored path to `/` once. It breaks older Windows code on the
  whole store at once, as above. It is also a 1M-row write on a shared disk, and nothing needs it,
  because reads normalize. New rows still store the writer's separator (`add`, `crop_rel_path`
  are unchanged).
- The cap refuses a whole batch BEFORE any confirm scan (entry 312's slow path), so a misread
  store costs one indexed probe per file and deletes nothing. A genuine mass orphaning
  (for example a restored older `index.db`) now needs cleaning by hand. That is deliberate.
- Readers fixed: `Store` media/crop joins (`path_for`, `span_frame_paths`, `frame_sources`,
  iterators, `labeled_crops`, avatar, `_unlink`), crop-variant deletion in the label API, and the
  `recut_crops` / `ir_lamp_timeline` / `diff_yolo_batch_serial` tools.
- Verified: the new tests fail on the old code (8 of 9) and pass now, and the full suite passes
  (1472). On a copy of the real DB against the real media, `orphan_estimate` reports 0, and all
  147,792 labelled crops resolve. Not verified: a Windows run of this code.
