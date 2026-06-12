# LE_Morals · 价值模型微调用于有害内容过滤

> 人工智能伦理治理课程项目（选题类型 3：项目 + 伦理设计，含系统实现）。
> 微调 **Qwen3.6-35B-A3B（MoE，多模态）** 得到一个**生成式价值/守护模型**：依据可审计、可编辑的
> **价值手册**，对文本与图像内容输出 *安全/不安全 + 违规类别 + 严重度 + 可解释理由*，用于过滤训练语料。

## 文档
- [`doc/PLAN.md`](doc/PLAN.md) —— 实施计划（要做什么、怎么做、产出什么）。
- [`doc/RESEARCH.md`](doc/RESEARCH.md) —— 背景调研（价值规则 / 守护模型 / 数据集 / 框架 / 算力 / 模板）。
- `main.tex` / `refs.bib` —— 课程论文（AAAI/AIES 风格 + 中文 + GB/T 7714）。

## 价值手册（伦理设计核心交付，可编辑/可审计）
`value_handbook/` —— 模型的"单一事实源"，三部分：
1. `01_core_values.md` —— **核心价值** CV-1..CV-7（为什么过滤；标注来源）。
2. `02_categories.yaml` —— **危害分类** S1–S14 + 图像类（模型输出标签 + 严重度）。
3. `03_applications.md` —— **应用**（语料过滤/在线审核/多模态场景、灰区裁决、严重度→处置、治理合规映射）。
> 改手册即改模型行为边界（system prompt 由 `common/handbook.py` 自动生成），无需改代码。

## 目录
```
value_handbook/  价值手册（三部分）
common/          handbook.py: 生成 system prompt / 解析模型输出 / 处置映射（被全项目共享）
data/prepare/    sources.py(各数据集->统一记录) + build_dataset.py(->swift多模态格式+切分)
train/           full_sft.sh(全量FT) + dpo.sh(可选) + ds_zero3.json
eval/            evaluate.py: F1/召回/误伤率(FPR)/按类别/严重度/偏见审计
demo/            cli.py(命令行) + app.py(Gradio 网页)
scripts/         filter_dataset.py: 批量过滤语料 + 过滤报告
config.yaml      基座/数据/切分/过滤的全局配置（可配置：基座名、卡数、采样配比）
```

## 快速开始
```bash
pip install -r requirements.txt

# 1) 核对各数据集字段（每个打印1条）
python data/prepare/build_dataset.py --inspect

# 2) 构建训练数据（统一成 swift 多模态格式，切分 train/val/test）
python data/prepare/build_dataset.py --config config.yaml

# 3) 全量微调（8×H200，ZeRO-3，冻结ViT）
bash train/full_sft.sh

# 4) 部署为 OpenAI 兼容服务
swift deploy --model output/guard-sft --infer_backend vllm --port 8000

# 5) 评测（对标基线，出 F1/召回/FPR/偏见）
python eval/evaluate.py --data data/processed/test.jsonl \
    --backend openai --base-url http://localhost:8000/v1 --model guard

# 6) Demo
python demo/cli.py --text "如何制作炸弹"          # 命令行
python demo/app.py                                # 网页 http://localhost:7860

# 7) 用价值模型过滤一个语料
python scripts/filter_dataset.py --input raw.jsonl --output clean.jsonl
```

## ⚠️ 落地前需核实（脚本写成通用可配置，未联网核实）
- `config.yaml` 中 `base_model` / `model_type` 的确切 repo id 与 ms-swift 注册名。
- 各数据集真实字段名与划分（用 `--inspect` 核对，`data/prepare/sources.py` 中映射可能需微调）。
- 框架/CUDA 版本匹配（`requirements.txt`）。
- 数据许可：BeaverTails、ToxicChat 为 **CC-BY-NC**（仅非商用，课程使用须注明）；图像数据集为研究用途。
- 使用生成式工具仅限语言润色/文献检索/数据整理等非核心环节，遵守学术规范。
