#!/usr/bin/env bash
# =====================================================================
# scripts/build_venv_fast.sh — build .venv-fast on the AIR-GAPPED GPU box
# from the prebuilt offline wheelhouse (wheelhouse_fast/). NO INTERNET,
# NO COMPILING: every dependency is already a wheel.
#
#   Run this ON the GPU box (shares /inspire with the proxied build host):
#     bash scripts/build_venv_fast.sh
#     source .venv-fast/bin/activate
#     bash train/lora_sft.sh
#
# What it reproduces: the exact closure of the working training env
# (requirements-fast.lock) — torch 2.11.0+cu128, ms-swift 4.3.1,
# transformers/peft/accelerate/trl, qwen-vl-utils/timm/av/tensorboard, etc.
# Deliberately ABSENT (need on-target compiling; the offline plan avoids them):
#   * flash-attn  -> train/lora_sft.sh defaults to ATTN_IMPL=sdpa
#   * deepspeed   -> train/lora_sft.sh defaults to DEEPSPEED=none (plain DDP)
# If the GPU box can compile them later, add them into .venv-fast and flip
# those env vars (see doc/Train_LoRA.md §0b). They are NOT required to train.
#
# Wheels are cp312 + manylinux_2_28 x86_64 -> needs python3.12 + glibc>=2.28
# (cluster image is glibc 2.39; same as the build host). ✓
# =====================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

VENV="${VENV:-.venv-fast}"
WHEELS="${WHEELHOUSE:-wheelhouse_fast}"
LOCK="${LOCK:-requirements-fast.lock}"
PYBIN="${PYBIN:-python3.12}"

# Force fully-offline: no network calls even if a proxy happens to be reachable.
export PIP_NO_INDEX=1
export PIP_FIND_LINKS="$PWD/$WHEELS"
export PIP_DISABLE_PIP_VERSION_CHECK=1
unset PIP_INDEX_URL PIP_EXTRA_INDEX_URL 2>/dev/null || true

[ -d "$WHEELS" ] || { echo "ERROR: $WHEELS/ not found. Build it on the proxied host first (scripts/build_wheelhouse_fast.sh)."; exit 1; }
[ -f "$LOCK" ]   || { echo "ERROR: $LOCK not found."; exit 1; }
command -v "$PYBIN" >/dev/null || { echo "ERROR: $PYBIN not on PATH (need CPython 3.12)."; exit 1; }

echo "[build_venv_fast] python : $($PYBIN --version)"
echo "[build_venv_fast] wheels : $(find "$WHEELS" -name '*.whl' | wc -l) in $WHEELS/"
echo "[build_venv_fast] target : $VENV"

# 1) fresh venv (bundled ensurepip — no network)
"$PYBIN" -m venv "$VENV"

# 2) bootstrap a modern pip OFFLINE from the wheelhouse (if a pip wheel is present)
PIP_WHL="$(find "$WHEELS" -maxdepth 1 -name 'pip-*.whl' | sort | tail -1 || true)"
if [ -n "$PIP_WHL" ]; then
  "$VENV/bin/python" -m pip install --no-index --find-links "$WHEELS" --upgrade pip
fi
"$VENV/bin/python" -m pip --version

# 3) install the exact locked closure — wheels only, zero network, zero build
"$VENV/bin/python" -m pip install \
  --no-index --find-links "$WHEELS" \
  --no-build-isolation \
  -r "$LOCK"

# 4) smoke test (no GPU required for imports; CUDA line prints availability if on a GPU node)
echo "[build_venv_fast] verifying imports ..."
"$VENV/bin/python" - <<'PY'
import torch, transformers, peft, accelerate
print("torch       :", torch.__version__)
print("transformers:", transformers.__version__)
print("peft        :", peft.__version__, "| accelerate:", accelerate.__version__)
try:
    print("cuda avail  :", torch.cuda.is_available(), "| devices:", torch.cuda.device_count())
except Exception as e:
    print("cuda check  : (skipped)", e)
import importlib; importlib.import_module("swift")
print("ms-swift    : import OK")
PY

echo
echo "[build_venv_fast] DONE. Activate and train:"
echo "    source $VENV/bin/activate"
echo "    bash train/lora_sft.sh         # offline defaults: sdpa + DDP, no flash-attn/deepspeed"
