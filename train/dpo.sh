#!/usr/bin/env bash
# =====================================================================
# train/dpo.sh —— (可选·提质阶段) 偏好优化降低误伤率(FPR)。
# 用 "安全判断(chosen) vs 过度拒答/误伤(rejected)" 成对数据继续训练 SFT 后的守护模型。
# 数据格式(swift DPO): 每行 {"messages":[...system,user...], "chosen":..., "rejected":...}
# =====================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-output/guard-sft}"        # 接 SFT 产物
NPROC="${NPROC_PER_NODE:-8}"
export NPROC_PER_NODE="$NPROC"

swift rlhf \
  --rlhf_type dpo \
  --model "$MODEL" \
  --train_type full \
  --dataset "${DATA:-data/processed/pref_train.jsonl}" \
  --torch_dtype bfloat16 \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 5e-6 \
  --beta 0.1 \
  --max_length 4096 \
  --gradient_checkpointing true \
  --freeze_vit true \
  --deepspeed "$(pwd)/train/ds_zero3.json" \
  --output_dir output/guard-dpo \
  --report_to tensorboard
