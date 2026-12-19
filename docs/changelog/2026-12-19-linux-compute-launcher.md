# linux-compute.sh runs the compute PC's Linux install on the shared store

The compute PC now also boots Ubuntu. `linux-compute.sh` launches it with compute.ps1's
per-machine defaults: a 1 TiB cap and autostart on. Its store defaults to the Windows store
on the shared BitLocker disk, and the script refuses to start when that store's `index.db` is missing.
Its first run also installs CUDA torch from the PyTorch index and checks that the GPU is visible.

## Detail
- The store is located through `CAT_COLLECT_DIR`. A `data/` symlink in the clone was rejected,
  because the user prefers the environment variable. As a result, tools that default to
  `./data/collection` without reading the variable (`recut_crops`, `diagnose_misses`, the
  `--db` of `diff_yolo_batch_serial`) need `--dir`/`--db` here.
- The missing-store guard is there to protect data. The app would otherwise create a fresh
  empty store if the disk were locked or unmounted. Exporting the 1 TiB cap is required for the
  same reason, since the app's 5 GiB default would evict the shared store's media
  (see `2026-07-19-compute-ps1-exports-store-cap`).
- The first-run install is keyed on a marker file written after its last step, not on the venv
  existing, so an interrupted GPU install is retried on the next launch rather than skipped.
- Autostart defaults to on for this machine only, as in `2026-07-24-compute-ps1-autostart-default`.
  `compute.sh` stays off.
- Constraint: the store sits on NTFS (ntfs-3g, a FUSE filesystem) and is shared with the
  Windows install. Never run both installs against it at the same time.
- Unverified: a full first-run bootstrap and a launch. Only the syntax check and the
  missing-store refusal were exercised. Python here is 3.14, while Windows used 3.11.
