#!/usr/bin/env bash
# =====================================================================
# scripts/build_wheelhouse_fast.sh — (re)build the offline wheelhouse on the
# PROXIED build host (this machine has internet via the cluster proxy).
# Output: wheelhouse_fast/ — a directory of pure .whl files (git-ignored)
# that the air-gapped GPU box installs into .venv-fast with NO network and
# NO compiling (see scripts/build_venv_fast.sh).
#
# Source of truth = requirements-fast.lock, the exact `pip freeze` closure of
# the known-good training venv (.venv). Regenerate the lock only when you
# intentionally change that env:
#     .venv/bin/pip freeze --exclude-editable > requirements-fast.lock
#
# Why `pip wheel` (not `pip download`): it downloads wheels where they exist
# AND pre-builds wheels from sdist-only packages (aliyun/oss2 family, etc.)
# right here — so the offline box never has to build anything.
# Why NOT --only-binary=:all:  : it would hide those sdist-only releases and
# falsely report them as "no matching distribution".
#
# flash-attn / deepspeed are intentionally NOT in the lock (they need on-target
# CUDA compilation); the training scripts default to sdpa + plain DDP instead.
# =====================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

VENV="${VENV:-.venv}"                 # known-good source env on this host
WHEELS="${WHEELHOUSE:-wheelhouse_fast}"
LOCK="${LOCK:-requirements-fast.lock}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"  # provides torch/torchvision +cu128

[ -f "$LOCK" ] || { echo "ERROR: $LOCK missing — run: $VENV/bin/pip freeze --exclude-editable > $LOCK"; exit 1; }
mkdir -p "$WHEELS"

echo "[wheelhouse] building $WHEELS/ from $LOCK ($(wc -l < "$LOCK") pins) ..."
"$VENV/bin/pip" wheel \
  --no-deps \
  -r "$LOCK" \
  -w "$WHEELS" \
  --extra-index-url "$TORCH_INDEX" \
  2>&1 | tee "$WHEELS/_build.log"

# Bootstrap wheel: include a modern pip so the offline box can upgrade its
# bundled pip before installing (setuptools/wheel already come from the lock).
PIP_VER="$("$VENV/bin/pip" --version | awk '{print $2}')"
"$VENV/bin/pip" download --no-deps "pip==$PIP_VER" -d "$WHEELS" >/dev/null 2>&1 || \
  "$VENV/bin/pip" download --no-deps pip -d "$WHEELS" >/dev/null 2>&1 || true

echo "[wheelhouse] wheels: $(find "$WHEELS" -name '*.whl' | wc -l) | size: $(du -sh "$WHEELS" | cut -f1)"
echo "[wheelhouse] verify offline-installability with: scripts/verify_wheelhouse_fast.sh"
