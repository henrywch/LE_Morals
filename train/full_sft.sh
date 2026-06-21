#!/usr/bin/env bash
# =====================================================================
# train/full_sft.sh —— ms-swift 全量微调 Qwen3.6-35B-A3B (MoE, 多模态) 守护模型
# 8×H200, bf16, ZeRO-3, 冻结 ViT, 序列 packing + 梯度检查点。
#
# 落地前请核实：
#   1) MODEL 在 HF/ModelScope 的确切 repo id；
#   2) ms-swift 是否已注册该 model_type（`swift sft --model <id>` 通常可自动识别）；
#   3) `pip install -U ms-swift[all]` 版本支持该模型。
# 估算（来自 RESEARCH §2.4）：35B-A3B 全量 ≈ 1.6h / 1B tokens。
# =====================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-Qwen/Qwen3.6-35B-A3B}"
NPROC="${NPROC_PER_NODE:-8}"
OUT="${OUTPUT_DIR:-output/guard-sft}"
MORALS="${MORALS:-/inspire/qb-ilm2/project/video-understanding/public/data/datasets/Morals}"
DATA="${DATA:-$MORALS/sft/train/train_70k.jsonl}"   # balanced 70k blueprint set
VAL="${VAL:-$MORALS/sft/eval/eval.jsonl}"

export NPROC_PER_NODE="$NPROC"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"
# 若 HF 不可达，改用 ModelScope: export USE_MODELSCOPE_HUB=1

mkdir -p "$OUT"
LOG="$OUT/train_$(date +%Y%m%d_%H%M%S).log"
echo "[full_sft] logging console -> $LOG ; tensorboard -> $OUT/runs"

swift sft \
  --model "$MODEL" \
  --train_type full \
  --dataset "$DATA" \
  --val_dataset "$VAL" \
  --torch_dtype bfloat16 \
  --num_train_epochs 2 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 1e-5 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.03 \
  --max_length 4096 \
  --packing true \
  --gradient_checkpointing true \
  --freeze_vit true \
  --freeze_aligner false \
  --deepspeed "$(pwd)/train/ds_zero3.json" \
  --attn_impl flash_attn \
  --save_strategy steps \
  --save_steps 500 \
  --eval_strategy steps \
  --eval_steps 500 \
  --logging_steps 10 \
  --logging_dir "$OUT/runs" \
  --save_total_limit 3 \
  --dataloader_num_workers 8 \
  --output_dir "$OUT" \
  --report_to tensorboard 2>&1 | tee "$LOG"

# --- MoE 备注 ---
# * 全量FT MoE 用 ZeRO-3（ZeRO-2-only 的坑只针对 LoRA-on-MoE）。
# * 如需冻结 router：在新版 ms-swift 用 `--freeze_parameters_regex '.*router.*'`（视版本而定）。
# * 显存吃紧：把 ds_zero3.json 换成带 offload 的版本，或 --per_device_train_batch_size 1 + 增大累积。
# * 图像分辨率/视觉 token 影响显存与速度：可设 --max_pixels 控制（如 1003520）。
