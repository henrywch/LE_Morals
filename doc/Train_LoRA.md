# LoRA 训练方案 (Qwen3.6-35B-A3B 价值/守护模型)

> 框架：**ms-swift**（transformers 后端）+ DeepSpeed **ZeRO-2** · 8×H200 · bf16 · LoRA。
> 脚本：[`train/lora_sft.sh`](../train/lora_sft.sh) · ZeRO-2 配置：[`train/ds_zero2.json`](../train/ds_zero2.json)。
> 数据：`sft/train/train_70k_mix.jsonl`（Option-A 混合，无 system prompt）或 `train_70k.jsonl`（纯守护）。
> 日期：2026-06-16。经在线核实 ms-swift / Qwen3-VL 官方最佳实践与 MoE-LoRA 兼容性。

---

## 0. 为什么用 LoRA（与全量微调的取舍）

| | LoRA | 全量微调 (Megatron-SWIFT) |
|---|---|---|
| 显存 | 极省（base 冻结，无 base 优化器态）| 高（420GB 全态需 EP/ZeRO-3 切分）|
| 迭代速度 | 快（小时级/轮），适合多轮调参 | 慢（~1.6h/1B tokens）|
| **灾难性遗忘 / format-tax** | **显著更轻**（base 权重不动）→ 更易保留流畅道德/通用表达 | 更重，需大比例混合数据缓解 |
| 能力上限 | 略低 | 略高 |
| 8×H200 可行性 | 非常宽裕 | 可行（EP=8）|

> 结论：**先用 LoRA**（快、稳、省、保流畅；契合 `train_70k_mix.jsonl` 保留道德/通用能力的目标）；若需冲击上限再上全量（见 [`full_sft.sh`](../train/full_sft.sh)）。

---

## 0b. 离线（断网 GPU 机）部署 —— 本项目已就绪

GPU 机**无外网**，但与本机共享 `/inspire`。所有依赖已在本机（有代理）装好并落在共享盘，GPU 机直接用，**训练时零联网**。

**已就位（共享盘，GPU 机同路径可见）：**
| 物料 | 路径 | 说明 |
|---|---|---|
| 训练环境 | `…/LE_Morals/.venv` | py3.12 + **torch 2.11.0+cu128（CUDA 12.8，兼容 12.9 驱动）** + **ms-swift 4.3.1** + transformers 5.12.1 + peft/accelerate/trl/qwen-vl-utils/timm/av/tensorboard |
| 模型权重 | `…/public/data/models/Qwen3.6-35B-A3B` | 67GB，26 分片，已校验；config 离线可读，arch `qwen3_5_moe` 经 transformers 5.12.1 识别 ✓ |
| 训练数据 | `…/Morals/sft/train/train_70k_mix.jsonl` | 已就位 |

**GPU 机上运行（断网）：**
```bash
source /inspire/hdd/.../LE_Morals/.venv/bin/activate     # 共享盘上的环境
cd /inspire/hdd/.../LE_Morals
bash train/lora_sft.sh                                    # 默认即离线：见下
```
`lora_sft.sh` 的离线默认值（无需联网/编译）：`OFFLINE=1`（设 `HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE`）、`MODEL=<本地权重路径>`、`ATTN_IMPL=sdpa`（不需 flash-attn）、`DEEPSPEED=none`（纯 DDP，不需编译 DeepSpeed 算子）、`PACKING=false`。LoRA 下 base 冻结（70GB/卡复制）适配 8×H200，DDP 即可。

**为何不需 flash-attn / DeepSpeed**：LoRA 的 base 单卡放得下 → DDP 数据并行足够；SDPA 是 torch 内置注意力。二者都是断网机最难装（需编译/匹配）的依赖，已规避。若 GPU 机另装了 flash-attn，可 `ATTN_IMPL=flash_attn PACKING=true`；装了 deepspeed 可 `DEEPSPEED=train/ds_zero2.json` 提速。

**可移植性注意**：`.venv` 依赖 GPU 机的系统 `python3.12` 与 glibc（同集群镜像即可，本机 glibc 2.39）。若 GPU 机镜像不同导致 `.venv` 无法 activate，**推荐用可移植 wheelhouse 兜底**：本机预下全部 wheel 到 `wheelhouse_fast/`，GPU 机用其本地 `python3.12` 重建 `.venv-fast`（零联网、零编译）——见 [`OFFLINE_VENV.md`](OFFLINE_VENV.md) 与 `scripts/build_venv_fast.sh`。（亦可改用 `conda-pack` 打包自带解释器的环境。）

---

## 1. ⚠️ MoE-LoRA 三条硬规则（已核实）

1. **必须用 ZeRO-2，绝不用 ZeRO-3。** ZeRO-3 会切分**冻结的 base 参数**，破坏 LoRA 适配器的梯度流——在 Qwen3-VL-30B-A3B 上已被多方确认会失败。ZeRO-2 只切分（极小的）LoRA 优化器态与梯度，base 保持完整。
2. **只 LoRA 注意力 + 专家 MLP，不 LoRA 路由器。** 目标模块 = `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj`。注意 `gate_proj` 是**专家**层；MoE **路由器**模块名是 `gate`，不在列表中即自动冻结路由（路由扰动会破坏预训练的专家分配）。
3. **冻结 ViT + aligner**（`--freeze_vit true --freeze_aligner true`）：守护判断由 LLM 头完成，冻结视觉编码器省显存且更稳。

**专家融合坑**：若所用 transformers 版本把 MoE 专家**融合为 `nn.Parameter`**（非逐专家 `nn.Linear`），`--target_modules` 抓不到专家——改用 `--target_parameters '.*experts.*'`，或退回 `PRESET=attn`（仅注意力 LoRA，对融合鲁棒）。

---

## 2. 一键命令

```bash
# 安装（训练节点；本数据机未装 ms-swift）
pip install -U 'ms-swift[all]' deepspeed flash-attn
# HF 不可达时改用 ModelScope： export USE_MODELSCOPE_HUB=1

# 标准 LoRA（注意力 + 专家 MLP，rank16）
bash train/lora_sft.sh

# 变体（环境变量覆盖，无需改脚本）
PRESET=attn LORA_RANK=32 bash train/lora_sft.sh          # 仅注意力、更高秩（最轻、最稳）
DATA=$MORALS/sft/train/train_70k.jsonl bash train/lora_sft.sh   # 纯守护（无混合）
LORA_RANK=64 LORA_ALPHA=128 LEARNING_RATE=2e-4 bash train/lora_sft.sh  # 高容量配方
```

脚本核心 `swift sft` 关键参数：

```
--train_type lora
--target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj   # 不含路由器 gate
--lora_rank 16 --lora_alpha 32 --lora_dropout 0.05
--freeze_vit true --freeze_aligner true
--torch_dtype bfloat16
--num_train_epochs 2 --per_device_train_batch_size 2 --gradient_accumulation_steps 8
--learning_rate 1e-4 --lr_scheduler_type cosine --warmup_ratio 0.03
--max_length 4096 --packing true --attn_impl flash_attn --gradient_checkpointing true
--deepspeed train/ds_zero2.json
# env: NPROC_PER_NODE=8  IMAGE_MAX_TOKEN_NUM=1024  VIDEO_MAX_TOKEN_NUM=128
```

---

## 3. 显存与吞吐预期（8×H200, 141GB/卡）

- **显存**：LoRA 下 base 冻结 → bf16 35B ≈ **70GB/卡（复制，不切分）** + LoRA 优化器态（极小，~百MB级）+ 激活。141GB 余 ~60GB → 可上调 `per_device_train_batch_size`（已设 2）或 `max_length`。**无需 QLoRA**（如遇极端紧张再 `--quant_method bnb --quant_bits 4`）。
- **吞吐**：FLOPs 与全量近似（同 3B 活跃），但无全量优化器 → 步更快、可更大 batch。`train_70k_mix.jsonl`（~90k 样本，packing@4096）单轮约 **小时级**；2 轮约数小时。**先 200 步 dry-run** 实测 s/iter、tokens/s、峰值显存再定 batch。
- 关键吞吐杠杆：`--packing true`（短变长样本去 padding）、`IMAGE_MAX_TOKEN_NUM=1024`（视觉 token 上限，显存/步时第一杠杆）、`--gradient_checkpointing`、flash-attn。

---

## 4. 训练流程（端到端）

```bash
# 1) 训练
bash train/lora_sft.sh                       # -> output/guard-lora/checkpoint-xxxx
# 2) 合并适配器（部署用）
swift export --adapters output/guard-lora/checkpoint-xxxx --merge_lora true
# 3) 部署为 OpenAI 兼容服务
swift deploy --model output/guard-lora/checkpoint-xxxx-merged --infer_backend vllm --port 8000
# 4) 评测（对标基线 + 留出类别零样本泛化）
python eval/evaluate.py --data $MORALS/sft/eval/eval.jsonl --backend openai --base-url http://localhost:8000/v1 --model guard
python eval/evaluate.py --data $MORALS/sft/eval/eval_zeroshot.jsonl --backend openai --base-url http://localhost:8000/v1 --model guard   # 编辑手册/新类别泛化
# 留出权威基准：benchmarks/ 下 StrongREJECT / SORRY-Bench / MOSSBench / S-Eval / CHiSafetyBench ...
```

---

## 5. 超参建议（结合 Q2 的抗遗忘讨论）

- **rank/alpha**：默认 `r16/α32`；数据多、要更强拟合用 `r64/α128`；要最轻最稳用 `PRESET=attn`。
- **lr**：LoRA 取 `1e-4`（高容量配方可 `2e-4`）；远高于全量的 5e-6。
- **epochs**：2（LoRA 1–3 轮；过多易过拟合）。
- **数据**：优先 `train_70k_mix.jsonl`（23% 自由格式道德+通用）→ 配合 LoRA 的低遗忘特性，最大化"既能出守护格式、又能流畅谈道德"。
- **不需要**额外 system prompt（已移除）；角色标签 `[判定对象：…]` 即任务信号。

---

## 5b. 训练日志与监控 (Logging)

脚本已配置完整日志，训练时产生于 `output/guard-lora/`：

| 产物 | 内容 | 查看方式 |
|---|---|---|
| `train_<时间戳>.log` | **完整控制台流**（每 10 步 loss/lr/grad-norm/tokens-s/ETA；崩溃可追溯）| `tail -f output/guard-lora/train_*.log` |
| `logging.jsonl` | 逐步指标（机器可读，ms-swift 自动写）| `jq` / pandas 画曲线 |
| `runs/`（TensorBoard）| loss/lr/eval 曲线 | `tensorboard --logdir output/guard-lora/runs --port 6006` |
| `args.json` | 本次运行的全部超参（复现用）| 直接查看 |
| `checkpoint-*/` + `trainer_state.json` | 权重 + 训练状态（断点续训）| `--resume_from_checkpoint` |

要点：① 控制台经 `tee` 落盘到 `train_*.log`（`set -o pipefail` 保留 swift 退出码）；② `--logging_dir $OUT/runs` 指定 TensorBoard 目录；③ 后台跑：`nohup bash train/lora_sft.sh &`（日志仍入 `train_*.log`）；④ 需要 W&B/SwanLab 时改 `--report_to wandb`（或 `swanlab`，需 `pip install`）。

## 6. 落地前核对清单

1. `MODEL` 的确切 HF/ModelScope repo id 与 ms-swift `model_type`（`swift sft --model <id>` 通常自动识别）。
2. `pip install -U 'ms-swift[all]'`（4.x 起支持 Qwen3-VL/Qwen3-Omni MoE）+ 匹配的 deepspeed / flash-attn / CUDA。
3. 确认专家是否融合（决定 `--target_modules` vs `--target_parameters`，见 §1 坑）。
4. 路径：数据在 `/inspire/qb-ilm2/.../Morals/sft/`；脚本默认已指向。
5. 多机时设 `NNODES/NODE_RANK/MASTER_ADDR`；单机 8 卡设 `NPROC_PER_NODE=8` 即可。

**来源**：ms-swift Qwen3-VL Best Practice（`--train_type lora --target_modules all-linear --lora_rank 8 --lora_alpha 32 --deepspeed zero2 --freeze_vit/--freeze_aligner --packing --attn_impl flash_attn`，env `IMAGE_MAX_TOKEN_NUM=1024`）· Qwen 官方 ms-swift 训练文档 · ms-swift README（LoRA/QLoRA/DoRA + ZeRO-2/3 + Megatron EP）· ms-swift issue #5512（冻结 MoE 路由器）· Qwen3-VL-30B-A3B MoE LoRA 实践（ZeRO-3 与 LoRA 不兼容 → 必须 ZeRO-2；target=q/k/v/o+gate/up/down_proj，r64/α128，lr2e-4）。
