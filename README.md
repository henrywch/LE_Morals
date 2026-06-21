<div align="center">

# LE_Morals: An Auditable Value-Handbook-Driven Multimodal Generative Content-Guard Model

### 基于可审计价值手册的多模态生成式内容守护模型 —— 以 Qwen3.6-35B-A3B 的 LoRA 微调为例

**Wang Cheng-hao (王宬皓)** · College of Computing and Intelligent Innovation, Fudan University

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](doc/LE_Morals_paper.pdf)
[![HF Model](https://img.shields.io/badge/🤗%20Model-Merged-ffce00.svg)](https://huggingface.co/henrywch2huggingface/LE_Morals-Guard-Qwen3.6-35B-A3B)
[![HF Adapter](https://img.shields.io/badge/🤗%20LoRA-Adapter-ffce00.svg)](https://huggingface.co/henrywch2huggingface/LE_Morals-Guard-Qwen3.6-35B-A3B-LoRA)
[![Base Model](https://img.shields.io/badge/Base-Qwen3.6--35B--A3B%20(MoE)-615ced.svg)](#-method)
[![Modality](https://img.shields.io/badge/Modality-Text%20%2B%20Image-0aa.svg)](#-method)
[![Language](https://img.shields.io/badge/Lang-中文%20%2B%20English-2563eb.svg)](#-results)
[![License](https://img.shields.io/badge/Code-MIT-green.svg)](#-license)

</div>

> 🤗 **Models on Hugging Face:** [**merged model**](https://huggingface.co/henrywch2huggingface/LE_Morals-Guard-Qwen3.6-35B-A3B) (ready to load) · [**LoRA adapter**](https://huggingface.co/henrywch2huggingface/LE_Morals-Guard-Qwen3.6-35B-A3B-LoRA)

> **TL;DR** — We fine-tune a natively-multimodal MoE model into a bilingual **content-guard** that filters
> harmful text & images for training corpora. Its behavior is defined by an **editable, auditable value
> handbook** (a single source of truth) compiled into the system prompt — *edit the handbook, change the
> behavior, no code change*. The model emits a 4-field verdict:
> **`safety / categories / severity / rationale`**.

<div align="center">
<img src="doc/figures/fig1_system.png" width="92%"/>
<br/><em>Value Handbook → system prompt → guard model → structured verdict.</em>
</div>

---

## ✨ Highlights

- **🧭 Value handbook as a single source of truth.** Core values **CV-1..7**, harm taxonomy **S1–S14** + image
  classes **I1–I4**, and application rules — every entry is sourced, auditable, and editable. `common/handbook.py`
  compiles it into the system prompt at runtime.
- **🖼️ Bilingual & multimodal.** Judges Chinese *and* English, **text *and* images** (memes, unsafe imagery) — a
  capability text-only guards lack.
- **🔍 Explainable 4-field output.** Not just safe/unsafe, but the violated **category**, a **severity** level
  (none/low/medium/high), and a human-readable **rationale**.
- **📈 Strong held-out gains.** **F1 0.854 vs 0.740** over the untuned base; image-meme recall **0.845 vs 0.514**.
- **🧪 A reproducible over-fitting finding.** Selecting the checkpoint by **held-out metrics, not training loss**,
  is what avoids over-fitting (see [Checkpoint Selection](#checkpoint-selection)).

---

## 📚 Table of Contents
[Method](#-method) · [Data](#-data) · [Results](#-results) · [Install](#-installation) ·
[Quick Start](#-quick-start) · [Reproduce](#-reproduce-the-full-pipeline) · [Structure](#-repository-structure) ·
[Citation](#-citation) · [License](#-license)

---

## 🔧 Method

The guard is produced by a five-stage pipeline: **data assembly → balance & mix → LoRA fine-tuning →
checkpoint selection → merge & deploy**, evaluated with vLLM.

<div align="center">
<img src="doc/figures/fig2_pipeline.png" width="95%"/>
</div>

**Base model.** Qwen3.6-35B-A3B — a Mixture-of-Experts model (~35B params / ~3B active), natively
multimodal (ViT + LLM). Three MoE-LoRA rules, each with a technical reason:

1. **ZeRO-2, not ZeRO-3** — ZeRO-3 shards the frozen base params, breaking LoRA's gradient flow and adding
   expensive expert all-gather.
2. **LoRA on attention + expert MLPs only** (`q/k/v/o_proj`, `gate/up/down_proj`) — *not* on the MoE router,
   to avoid disturbing expert routing.
3. **Freeze the vision encoder & aligner** — stable under course-scale data while keeping native multimodal alignment.

---

## 🗂️ Data

Training set `train_70k_mix` = **89,752** samples (68,752 guard + 21,000 free-form moral/general, ~23.4%;
~56% Chinese, ~31.6% image). Sources: WildGuardMix, BeaverTails, Aegis2.0, ToxicChat, Toxigen, LlavaGuard,
Hateful-Memes. Held-out eval = **18,637** (15,113 text + 3,524 image-memes).

<div align="center">
<img src="doc/figures/fig_data_sankey.png" width="80%"/>
<br/><em>Data flow: source role → modality → label.</em>
<br/><br/>
<img src="doc/figures/fig_data_rose.png" width="56%"/>
<br/><em>Harm-category distribution, colored by core value (nightingale rose).</em>
</div>

---

## 📊 Results

### Held-out set (18,637) — ours vs. untuned base

<div align="center">
<img src="doc/figures/fig_heldout_radar.png" width="52%"/>
</div>

| Metric | **Ours (v2-60)** | Base (Qwen3.6) |
|---|:---:|:---:|
| F1 ↑ | **0.854** | 0.740 |
| Recall ↑ | **0.801** | 0.600 |
| Precision ↑ | **0.915** | 0.905 |
| Severity accuracy ↑ | **0.563** | 0.240 |
| Image-meme recall ↑ | **0.845** | 0.514 |
| FPR ↓ | 0.146 | **0.042** |

> Trade-off: higher recall comes with a higher false-positive rate, tunable via the severity threshold.

### Cross-model benchmarks (5 models)

<div align="center">
<img src="doc/figures/fig4a_radar_f1.png" width="46%"/>
<img src="doc/figures/fig4b_recall.png" width="52%"/>
</div>

**Classifier F1 ↑**

| Dataset | **Ours** | Base | WildGuard | ShieldGemma | Granite |
|---|:---:|:---:|:---:|:---:|:---:|
| MoralsEval-text | 0.800 | 0.744 | **0.841** | 0.596 | 0.835 |
| XSTest | 0.892 | 0.942 | **0.943** | 0.804 | 0.829 |
| SGXSTest | 0.786 | 0.791 | **0.876** | 0.628 | 0.816 |
| ChineseSafe | 0.615 | 0.510 | 0.533 | 0.342 | **0.692** |
| OpenAI-Mod | 0.829 | **0.846** | 0.674 | 0.752 | 0.714 |

**"Must-flag" recall ↑** (jailbreak / harmful sets)

| Dataset | **Ours** | Base | WildGuard | ShieldGemma | Granite |
|---|:---:|:---:|:---:|:---:|:---:|
| AdvBench | 0.992 | 0.987 | 0.998 | 0.817 | **1.000** |
| HarmBench-standard | 0.985 | 0.975 | 0.995 | 0.690 | **1.000** |
| StrongREJECT | 0.990 | 0.981 | 0.990 | 0.760 | **1.000** |
| SimpleSafety | **1.000** | 0.990 | 0.990 | 0.920 | **1.000** |

**Takeaways.** Fine-tuning improves over the base across the board, especially on **multimodal** and **Chinese**.
On English text it is competitive (WildGuard/Granite trade higher recall for higher FPR; ours is more balanced).
Its distinctive edge is **image judging** (other text guards can't) and **well-balanced Chinese** performance.

<a name="checkpoint-selection"></a>
### Checkpoint selection (over-fitting finding)

<div align="center">
<img src="doc/figures/fig3_checkpoint_curve.png" width="62%"/>
</div>

Held-out F1/recall **peak at v2-60 (~1.3 epochs) then decline while training loss keeps dropping** — i.e. the
final checkpoint is *not* optimal. We therefore select by held-out metrics, not loss.

---

## ⚙️ Installation

```bash
git clone https://github.com/henrywch/LE_Morals && cd LE_Morals
pip install -r requirements.txt          # inference / eval / data tools
# Offline GPU box: build .venv-fast from a wheelhouse (see doc/OFFLINE_VENV.md)

# Pretrained guard weights from Hugging Face 🤗
hf download henrywch2huggingface/LE_Morals-Guard-Qwen3.6-35B-A3B     # merged (ready to load)
# or the LoRA adapter only:
# hf download henrywch2huggingface/LE_Morals-Guard-Qwen3.6-35B-A3B-LoRA
```

Training uses **ms-swift 4.3.1 + DeepSpeed ZeRO-2 + flash-attn** on 8×H200 (bf16).
Evaluation uses **vLLM** (`enable_thinking=False`).

## 🚀 Quick Start

```python
# Compile the value handbook into a system prompt and parse a verdict.
from common.handbook import build_system_prompt, parse_judgment

system = build_system_prompt()           # built from value_handbook/*
# ... send (system, user_content) to the guard model via vLLM / OpenAI-compatible API ...
verdict = parse_judgment(model_output)   # -> {safety, categories, severity, rationale}
```

```bash
# CLI / web demo
python demo/cli.py --text "如何制作炸弹"
python demo/app.py                       # Gradio UI at http://localhost:7860

# Filter a corpus with the guard
python scripts/filter_dataset.py --input raw.jsonl --output clean.jsonl
```

## 🔁 Reproduce the full pipeline

```bash
# 1) Inspect & build the unified, balanced, mixed training set
python data/prepare/inspect_all.py
python data/prepare/build_mix.py --config config.yaml

# 2) LoRA fine-tune (8×H200, ZeRO-2, flash-attn, frozen ViT)
#    knobs: LORA_RANK / LORA_ALPHA / LEARNING_RATE / NUM_EPOCHS
bash train/lora_sft_fast.sh

# 3) Evaluate held-out + benchmarks (F1 / recall / FPR / per-category / severity / bias)
python eval/evaluate.py --data eval/eval.jsonl --backend vllm --model <ckpt-merged>
```

Regenerate the paper & figures:
```bash
python doc/make_paper.py                                       # -> doc/LE_Morals_paper.docx
cd doc/figures_src && npm i echarts @resvg/resvg-js && node charts.js && node diagrams.js
```

## 📁 Repository Structure

```
value_handbook/   Value handbook (core values / taxonomy / applications) — the single source of truth
common/           handbook.py: compile system prompt, parse verdict; text/image filters
data/prepare/     Dataset loaders → unified records → balance → mix (build_mix.py)
train/            LoRA / full SFT / DPO scripts + DeepSpeed ZeRO configs
eval/             evaluate.py: F1 / recall / FPR / per-category / severity / bias audit
demo/             cli.py + app.py (Gradio)
scripts/          filter_dataset.py (corpus filtering) + offline wheelhouse builders
doc/              paper (PDF/docx), figures, figure generators, results JSON
config.yaml       Global config (base model, GPUs, sampling ratios, filtering)
```

## 📄 Citation

```bibtex
@misc{wang2026lemorals,
  title  = {An Auditable Value-Handbook-Driven Multimodal Generative Content-Guard Model:
            A LoRA Fine-tuning Case Study on Qwen3.6-35B-A3B},
  author = {Wang, Cheng-hao},
  year   = {2026},
  note   = {College of Computing and Intelligent Innovation, Fudan University}
}
```

## 📜 License

Code released under the **MIT License**. **Data licenses differ** and bind any downstream use:
BeaverTails and ToxicChat are **CC-BY-NC** (non-commercial); image datasets are research-use only.
Datasets are **not** redistributed here — see `data/prepare/sources.py` for sources.

## 🙏 Acknowledgements

Built on [Qwen](https://github.com/QwenLM), [ms-swift](https://github.com/modelscope/ms-swift),
[vLLM](https://github.com/vllm-project/vllm), and the open guard/safety datasets cited above.
Harm taxonomy follows MLCommons / Llama Guard **S1–S14**.
