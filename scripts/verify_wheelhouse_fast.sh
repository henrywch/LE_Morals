#!/usr/bin/env bash
# =====================================================================
# scripts/verify_wheelhouse_fast.sh — prove the wheelhouse is COMPLETE and
# installs fully OFFLINE, by dry-running the air-gapped install here in a
# throwaway venv with the network forced off (--no-index). Catches any
# missing transitive wheel BEFORE you depend on it on the GPU box.
#
#   bash scripts/verify_wheelhouse_fast.sh        # ~1-2 min, then self-cleans
# =====================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

WHEELS="${WHEELHOUSE:-wheelhouse_fast}"
LOCK="${LOCK:-requirements-fast.lock}"
PYBIN="${PYBIN:-python3.12}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
unset PIP_INDEX_URL PIP_EXTRA_INDEX_URL 2>/dev/null || true

echo "[verify] wheels in $WHEELS/: $(find "$WHEELS" -name '*.whl' | wc -l)"
echo "[verify] clean-room venv: $TMP/v (network forced OFF)"

"$PYBIN" -m venv "$TMP/v"
PIP_WHL="$(find "$WHEELS" -maxdepth 1 -name 'pip-*.whl' | sort | tail -1 || true)"
[ -n "$PIP_WHL" ] && "$TMP/v/bin/python" -m pip install --no-index --find-links "$WHEELS" --upgrade pip

# Resolve+install the full closure offline. If ANY wheel is missing, this fails loudly.
"$TMP/v/bin/python" -m pip install --no-index --find-links "$WHEELS" --no-build-isolation -r "$LOCK"

echo "[verify] import smoke test ..."
"$TMP/v/bin/python" - <<'PY'
import torch, transformers, peft, accelerate, trl, datasets
import importlib; importlib.import_module("swift")
print("OK:", "torch", torch.__version__, "| transformers", transformers.__version__, "| ms-swift import OK")
PY

# Guard: the offline plan must NOT ship flash-attn/deepspeed
if "$TMP/v/bin/python" -m pip show flash-attn deepspeed >/dev/null 2>&1; then
  echo "[verify] WARNING: flash-attn/deepspeed present (unexpected for the offline plan)"
fi
echo "[verify] PASS — wheelhouse is complete and installs fully offline."
