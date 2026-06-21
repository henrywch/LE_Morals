#!/usr/bin/env bash
# =====================================================================
# train/lora_sft_fast.sh — ms-swift LoRA SFT of Qwen3.6-35B-A3B (MoE, VLM)
# as a value/guard model, on the GPU box using the SELF-CONTAINED .venv-fast
# that includes flash-attn + DeepSpeed (built by scripts/ds_setup on the box).
#
# Difference vs train/lora_sft.sh (the offline DDP/sdpa default):
#   * auto-activates .venv-fast (fixes the `swift: command not found` trap when
#     the script is run from a shell where the venv isn't sourced)
#   * exports CUDA_HOME so DeepSpeed can JIT-build its ZeRO ops with nvcc
#   * defaults to the FAST recipe: flash_attn + packing + DeepSpeed ZeRO-2
#
# CRITICAL MoE-LoRA rules (unchanged): ZeRO-2 ONLY (never ZeRO-3); LoRA the
# attention + EXPERT MLP (gate_proj/up_proj/down_proj), NOT the router `gate`;
# freeze ViT + aligner.
#
# Usage:
#   bash train/lora_sft_fast.sh                         # all visible GPUs, ZeRO-2
#   CUDA_VISIBLE_DEVICES=4,5,6,7 NPROC_PER_NODE=4 bash train/lora_sft_fast.sh
#   PRESET=attn LORA_RANK=32 bash train/lora_sft_fast.sh
# =====================================================================
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="$PWD"

# ---- self-contained env (the whole point of *_fast) ----
VENV_DIR="${VENV_DIR:-$REPO/.venv-fast}"
if [ -f "$VENV_DIR/bin/activate" ]; then
  # shellcheck disable=SC1090
  source "$VENV_DIR/bin/activate"
fi
command -v swift >/dev/null 2>&1 || { echo "[lora_sft_fast] ERROR: 'swift' not on PATH — is $VENV_DIR built? (scripts/build_venv_fast.sh + deepspeed/flash-attn)"; exit 1; }

# ---- CUDA toolkit for DeepSpeed JIT op build + nvcc ----
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
unset PIP_CONSTRAINT 2>/dev/null || true     # cluster constraint pins cuda-bindings; irrelevant at train time

MORALS="${MORALS:-/inspire/qb-ilm2/project/video-understanding/public/data/datasets/Morals}"
MODEL="${MODEL:-/inspire/qb-ilm2/project/video-understanding/public/data/models/Qwen3.6-35B-A3B}"
DATA="${DATA:-$MORALS/sft/train/train_70k_mix.jsonl}"
VAL="${VAL:-$MORALS/sft/eval/eval.jsonl}"
OUT="${OUTPUT_DIR:-output/guard-lora-fast}"
NPROC="${NPROC_PER_NODE:-8}"
RANK="${LORA_RANK:-16}"; ALPHA="${LORA_ALPHA:-32}"

# Target preset: standard = attn + expert MLP (recommended) | attn = attention-only
PRESET="${PRESET:-standard}"
if [ "$PRESET" = "attn" ]; then
  TARGETS="q_proj k_proj v_proj o_proj"
else
  TARGETS="q_proj k_proj v_proj o_proj gate_proj up_proj down_proj"   # gate_proj=expert, NOT router `gate`
fi

export NPROC_PER_NODE="$NPROC"
export MASTER_PORT="${MASTER_PORT:-29547}"     # avoid torchrun default 29500 (collides with stale/concurrent runs)
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-1024}"
export VIDEO_MAX_TOKEN_NUM="${VIDEO_MAX_TOKEN_NUM:-128}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"

# ---- FAST recipe: flash-attn + packing + ZeRO-2 (override via env) ----
ATTN="${ATTN_IMPL:-flash_attn}"
PACKING="${PACKING:-true}"
DS="${DEEPSPEED:-train/ds_zero2.json}"
if [ "$DS" = "none" ]; then DS_ARG=""; else DS_ARG="--deepspeed $DS"; fi
if [ "${OFFLINE:-1}" = "1" ]; then export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; fi
# MAX_STEPS: optional short run for validation/smoke-test (e.g. MAX_STEPS=20). Empty = full training.
MAX_STEPS="${MAX_STEPS:-}"
if [ -n "$MAX_STEPS" ]; then STEPS_ARG="--max_steps $MAX_STEPS"; else STEPS_ARG=""; fi
# checkpoint / eval cadence (this dataset packs to ~92 steps, so default 500 would never save mid-run)
SAVE_STEPS="${SAVE_STEPS:-50}"
EVAL_STEPS="${EVAL_STEPS:-50}"
# tunable hyperparameters (override via env)
EPOCHS="${NUM_EPOCHS:-2}"
LR="${LEARNING_RATE:-1e-4}"

mkdir -p "$OUT"
LOG="$OUT/train_$(date +%Y%m%d_%H%M%S).log"
echo "[lora_sft_fast] venv=$VENV_DIR | attn=$ATTN packing=$PACKING ds=$DS nproc=$NPROC"
echo "[lora_sft_fast] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<all>} | model=$MODEL"
echo "[lora_sft_fast] logging console -> $LOG ; tensorboard -> $OUT/runs"
python -c "import deepspeed,flash_attn,torch;print('[deps] torch',torch.__version__,'| deepspeed',deepspeed.__version__,'| flash_attn',flash_attn.__version__)"

swift sft \
  --model "$MODEL" \
  --tuner_type lora \
  --target_modules $TARGETS \
  --lora_rank "$RANK" --lora_alpha "$ALPHA" --lora_dropout 0.05 \
  --freeze_vit true --freeze_aligner true \
  --dataset "$DATA" \
  --val_dataset "$VAL" \
  --torch_dtype bfloat16 \
  --num_train_epochs "$EPOCHS" \
  $STEPS_ARG \
  --per_device_train_batch_size 2 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate "$LR" \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.03 \
  --max_length 4096 \
  --packing "$PACKING" \
  --attn_impl "$ATTN" \
  --gradient_checkpointing true \
  $DS_ARG \
  --save_strategy steps --save_steps "$SAVE_STEPS" \
  --eval_strategy steps --eval_steps "$EVAL_STEPS" \
  --logging_steps 10 \
  --logging_dir "$OUT/runs" \
  --dataloader_num_workers 8 \
  --output_dir "$OUT" \
  --report_to tensorboard 2>&1 | tee "$LOG"
