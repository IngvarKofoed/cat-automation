#!/usr/bin/env bash
#
# Start the compute (NVIDIA PC "brain") on the Linux install of the compute PC.
# Linux counterpart of compute.ps1, with the same per-machine defaults: a 1 TiB
# retention cap and collection autostarting at launch.
#
# What differs from compute.sh / compute.ps1:
#   - The store lives OUTSIDE the repo by default: on the BitLocker disk shared
#     with the Windows install (/mnt/elgrande/cat-automation/data/collection).
#     The script refuses to start if that store isn't there, so a locked or
#     unmounted disk can never make the app start a new, empty store.
#   - The edge defaults to the Pi's LAN address, 192.168.1.122:8000, not localhost:
#     nothing serves port 8000 on this PC, and catpi.local doesn't resolve from Linux.
#   - On first run it also installs the GPU stack (CUDA torch + torchvision from
#     the PyTorch index, then ultralytics + matplotlib) and checks that CUDA works.
#     See compute/requirements-analysis.txt for why torch must come from that index.
#
#   ./linux-compute.sh                          # edge defaults to the Pi at 192.168.1.122:8000
#   ./linux-compute.sh otherhost:8000           # edge as an argument (http:// added if omitted)
#   CAT_COLLECT_AUTOSTART=0 ./linux-compute.sh  # launch stopped (browse-only)
#
# Env:
#   CAT_PI_URL             edge base URL (default http://192.168.1.122:8000; the optional 1st arg wins over it)
#   CAT_COLLECT_DIR        store root      (default /mnt/elgrande/cat-automation/data/collection)
#   CAT_COLLECT_MAX_BYTES  retention cap   (default 1099511627776 = 1 TiB, as in compute.ps1)
#   CAT_COLLECT_PORT       web port        (default 8001; the edge uses 8000)
#   CAT_COLLECT_AUTOSTART  begin collecting at launch (default 1 HERE; set 0/false to launch stopped)
#   CAT_TORCH_INDEX        PyTorch wheel index for the first-run GPU install
#                          (default https://download.pytorch.org/whl/cu130; must be cu128+ for Blackwell)
#
# To rebuild the venv, delete .venv-compute and re-run.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

VENV="$ROOT/.venv-compute"
PY="$VENV/bin/python"

# --- Store: check it BEFORE anything else -----------------------------------
export CAT_COLLECT_DIR="${CAT_COLLECT_DIR:-/mnt/elgrande/cat-automation/data/collection}"
if [ ! -f "$CAT_COLLECT_DIR/index.db" ]; then
  echo "[compute] no store at $CAT_COLLECT_DIR (index.db missing)." >&2
  echo "[compute] Is the BitLocker disk unlocked and mounted? Run ~/unlock-elgrande.sh" >&2
  echo "[compute] To start a NEW empty store on purpose: mkdir -p <dir> && touch <dir>/index.db, then set CAT_COLLECT_DIR to <dir>." >&2
  exit 1
fi

# --- Venv bootstrap ---------------------------------------------------------
# Keyed on a marker written only after every install step succeeded, not on the
# venv's python existing: a failed GPU install (network, no wheel) would otherwise
# leave a venv the next launch treats as ready, without torch or ultralytics.
BOOTSTRAPPED="$VENV/.linux-compute-bootstrapped"
if [ ! -f "$BOOTSTRAPPED" ]; then
  if [ ! -x "$PY" ]; then
    # The compute code uses `str | None` unions, so it needs Python 3.10 or newer.
    if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
      echo "[compute] python3 is older than 3.10; the compute code needs 3.10+." >&2
      exit 1
    fi
    echo "[compute] creating virtualenv at .venv-compute ($(python3 --version))"
    python3 -m venv "$VENV"
  fi
  "$PY" -m pip install --upgrade pip >/dev/null
  "$PY" -m pip install -r "$ROOT/compute/requirements.txt"

  TORCH_INDEX="${CAT_TORCH_INDEX:-https://download.pytorch.org/whl/cu130}"
  echo "[compute] installing CUDA torch + torchvision from $TORCH_INDEX"
  # torch and torchvision must come from the CUDA index TOGETHER, and BEFORE
  # ultralytics. Otherwise pip pulls PyPI's CPU-only pair (see requirements-analysis.txt).
  "$PY" -m pip install torch torchvision --index-url "$TORCH_INDEX"
  "$PY" -m pip install ultralytics matplotlib

  if "$PY" -c 'import sys, torch; sys.exit(not torch.cuda.is_available())'; then
    echo "[compute] CUDA OK: $("$PY" -c 'import torch; print(torch.cuda.get_device_name(0))')"
  else
    echo "[compute] WARNING: torch cannot see the GPU, so ML runs on the CPU. Check nvidia-smi and CAT_TORCH_INDEX." >&2
  fi
  touch "$BOOTSTRAPPED"
fi

# --- Config -----------------------------------------------------------------
PORT="${CAT_COLLECT_PORT:-8001}"

if [ "$#" -ge 1 ]; then
  CAT_PI_URL="$1"
fi
# The Pi's address on the home LAN. If it changes, reserve it in the router or pass the new one.
CAT_PI_URL="${CAT_PI_URL:-http://192.168.1.122:8000}"
case "$CAT_PI_URL" in
  *://*) ;;
  *) CAT_PI_URL="http://$CAT_PI_URL" ;;
esac
export CAT_PI_URL

# Same store as compute.ps1, so use its 1 TiB cap. The app's 5 GiB default would
# make the collector evict this store's media down to 5 GiB.
export CAT_COLLECT_MAX_BYTES="${CAT_COLLECT_MAX_BYTES:-1099511627776}"

# Dedicated compute PC: collect at launch, as compute.ps1 does. A caller-set value wins.
export CAT_COLLECT_AUTOSTART="${CAT_COLLECT_AUTOSTART:-1}"
if [[ "${CAT_COLLECT_AUTOSTART,,}" =~ ^[[:space:]]*(1|true|yes|on)[[:space:]]*$ ]]; then
  AUTO="ON  (collecting at launch)"
else
  AUTO="off (click Start in the UI)"
fi

echo "[compute] edge stream: ${CAT_PI_URL}"
echo "[compute] store:       ${CAT_COLLECT_DIR}  (cap ${CAT_COLLECT_MAX_BYTES} bytes)"
echo "[compute] autostart:   ${AUTO}"
echo "[compute] user page:   http://localhost:${PORT}"
echo "[compute] admin UI:    http://localhost:${PORT}/admin   (Ctrl-C to stop)"

exec "$PY" -m uvicorn --factory compute.api.app:create_app --host 0.0.0.0 --port "$PORT"
