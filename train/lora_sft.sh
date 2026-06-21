#!/usr/bin/env bash
# =====================================================================
# train/lora_sft.sh —— ms-swift LoRA fine-tuning of Qwen3.6-35B-A3B
# (MoE, 3B active, multimodal) as a value/guard model. 8xH200, bf16.
#
# WHY LoRA here: cheap + fast iteration, fits comfortably on 8xH200, and
# preserves the base model far better than full-FT (much less catastrophic
# forgetting / format-tax) — so it pairs well with train_70k_mix.jsonl to
# keep fluent moral/general generation while learning the guard format.
#
# CRITICAL MoE-LoRA RULES (verified):
#   * Use DeepSpeed ZeRO-2, NEVER ZeRO-3 — ZeRO-3 shards the frozen base
#     params and breaks gradient flow through LoRA adapters on Qwen3-VL MoE.
#   * Target attention + EXPERT MLP (gate_proj/up_proj/down_proj); do NOT
#     LoRA the MoE router (module name `gate`) — leave routing frozen.
#   * Freeze the ViT + aligner; the LLM head does the policy reasoning.
#
# Landing checks: confirm MODEL repo id + ms-swift model_type; pip install -U
# 'ms-swift[all]' deepspeed flash-attn; (HF down? export USE_MODELSCOPE_HUB=1).
# =====================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

MORALS="${MORALS:-/inspire/qb-ilm2/project/video-understanding/public/data/datasets/Morals}"
MODEL="${MODEL:-/inspire/qb-ilm2/project/video-understanding/public/data/models/Qwen3.6-35B-A3B}"   # locally-staged weights (offline). Set to HF id for online.
DATA="${DATA:-$MORALS/sft/train/train_70k_mix.jsonl}"   # Option-A mix (or train_70k.jsonl for pure guard)
VAL="${VAL:-$MORALS/sft/eval/eval.jsonl}"
OUT="${OUTPUT_DIR:-output/guard-lora}"
NPROC="${NPROC_PER_NODE:-8}"
RANK="${LORA_RANK:-16}"; ALPHA="${LORA_ALPHA:-32}"

# Target preset: standard = attn + expert MLP (recommended) | attn = attention-only (lightest)
PRESET="${PRESET:-standard}"
if [ "$PRESET" = "attn" ]; then
  TARGETS="q_proj k_proj v_proj o_proj"
else
  TARGETS="q_proj k_proj v_proj o_proj gate_proj up_proj down_proj"   # NOTE: gate_proj=expert, NOT router `gate`
fi

export NPROC_PER_NODE="$NPROC"
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-1024}"     # dominant VRAM/throughput knob for VLM
export VIDEO_MAX_TOKEN_NUM="${VIDEO_MAX_TOKEN_NUM:-128}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"

# ---- offline / attention / parallelism knobs ----
ATTN="${ATTN_IMPL:-sdpa}"                 # sdpa = no flash-attn needed (offline-safe). Set flash_attn if available.
PACKING="${PACKING:-false}"               # packing requires flash-attn -> default off when using sdpa
DS="${DEEPSPEED:-none}"                    # none = plain DDP (no compiled DeepSpeed ops; LoRA base fits per H200). Or train/ds_zero2.json
if [ "$DS" = "none" ]; then DS_ARG=""; else DS_ARG="--deepspeed $DS"; fi
if [ "${OFFLINE:-1}" = "1" ]; then export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; fi   # air-gapped GPU box (MODEL must be a local path)

mkdir -p "$OUT"
LOG="$OUT/train_$(date +%Y%m%d_%H%M%S).log"
echo "[lora_sft] logging console -> $LOG ; tensorboard -> $OUT/runs"

swift sft \
  --model "$MODEL" \
  --train_type lora \
  --target_modules $TARGETS \
  --lora_rank "$RANK" --lora_alpha "$ALPHA" --lora_dropout 0.05 \
  --freeze_vit true --freeze_aligner true \
  --dataset "$DATA" \
  --val_dataset "$VAL" \
  --torch_dtype bfloat16 \
  --num_train_epochs 2 \
  --per_device_train_batch_size 2 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 1e-4 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.03 \
  --max_length 4096 \
  --packing "$PACKING" \
  --attn_impl "$ATTN" \
  --gradient_checkpointing true \
  $DS_ARG \
  --save_strategy steps --save_steps 500 --save_total_limit 3 \
  --eval_strategy steps --eval_steps 500 \
  --logging_steps 10 \
  --logging_dir "$OUT/runs" \
  --dataloader_num_workers 8 \
  --output_dir "$OUT" \
  --report_to tensorboard 2>&1 | tee "$LOG"

# ---- MoE gotchas ----
# * If your transformers build FUSES the MoE experts as nn.Parameter (no per-expert
#   nn.Linear), --target_modules won't catch them. Either add
#   `--target_parameters '.*experts.*(gate_up|down)_proj.*'` to LoRA the fused experts,
#   or fall back to PRESET=attn (attention-only LoRA) which is robust to fusion.
# * QLoRA (4-bit) is NOT needed on 8xH200 (base bf16 ~70GB fits per 141GB card);
#   if ever memory-bound, add `--quant_method bnb --quant_bits 4`.
# * Merge for deployment:  swift export --adapters "$OUT/checkpoint-xxxx" --merge_lora true
