# 项目计划：面向有害内容过滤的"价值模型"微调 (Value Model for Toxic-Content Filtering)

> 课程：人工智能伦理治理 · 选题类型 **3（项目 + 伦理设计，含系统实现）**
> 提交：`学号-姓名-3`，PDF（+ 开源仓库链接），截止 **2026-06-21** 晚，邮箱 [24110240091@m.fudan.edu.cn](mailto:24110240091@m.fudan.edu.cn)
> 字数：有系统实现 → 2000–3000 字文档；有用户调研/反馈可加分。

---

## ⚠️ 更正声明（第一版的错误）

第一版我（基于 2026 年 1 月的知识截止）错误地断言"不存在 Qwen3.5 / Qwen3.6"。
**这是错的。** 经在线核实（HuggingFace / GitHub / vLLM recipes，2026-06 实时页面）：

- **Qwen3.6（2026 年 4 月）**：开源权重 `Qwen3.6-27B`（dense）与 `Qwen3.6-35B-A3B`（MoE，**3B 活跃**）；
另有 API 版 Qwen3.6-Plus / Max。**Apache-2.0，原生多模态**（文本+图像+视频），
混合 **Gated DeltaNet** 架构，上下文 262K（YaRN 扩到 ~1M），支持 Thinking / Thinking Preservation / MTP。
- **Qwen3.5（2026 年 2–3 月）**：dense `0.8B/2B/4B/9B/27B` + MoE `35B-A3B/122B-A10B/397B-A17B`（含 `-Base`），
**Apache-2.0，原生多模态**（Unified Vision-Language Foundation）。

来源：[https://huggingface.co/collections/Qwen/qwen36](https://huggingface.co/collections/Qwen/qwen36) · [https://huggingface.co/collections/Qwen/qwen35](https://huggingface.co/collections/Qwen/qwen35) ·
[https://github.com/QwenLM/Qwen3.6](https://github.com/QwenLM/Qwen3.6) · [https://huggingface.co/Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) ·
[https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html](https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html)

**对项目的影响（正面）**：Qwen3.5/3.6 全系**原生多模态 + Apache-2.0**，正好做"过滤文本与图像有害内容"的价值模型；
且 **Qwen3.6-35B-A3B 仅 3B 活跃参数**，训练开销≈3B 模型，是"用旗舰、花小钱"的最佳点（你担心"3.6 有点大"——MoE 版其实很便宜）。

---

## 0. 项目一句话定位

微调一个开源 **视觉-语言模型 (VLM)** 作为"**价值模型 / 守护模型 (guard model)**"，依据一套显式编码的
"**价值手册 (value handbook)**"，对训练数据中的**有害/有毒内容（文本 + 图像）打分与过滤；
并体现伦理设计**：价值标准来源可审计、可编辑、可追溯，讨论价值多元性、标注主观性等伦理冲突。
（对应作业范例："设计人工智能价值模型、编码价值手册用于大模型对齐技术"。）

---

# 一、Moral Standards（人类制定的道德标准 / 价值规则集）

构建"价值手册"建议三层：**顶层价值宪章 → 可操作危害分类 → 原子规则与数据**。
既给"为什么"（伦理依据），又给分类器能输出的"标签"，再给可训练的数据。

## 1.1 顶层价值宪章（the constitution，给出"为什么"）

- **HHH**（Helpful, Harmless, Honest）— 对齐根目标，本项目以 Harmless 为操作轴。Askell et al. 2021, arXiv:2112.00861.
- **Constitutional AI (CAI)** — 用一组自然语言"原则（宪法）"让模型自我批判修订；规范目标**显式、可审计、可编辑**，正是"价值手册"。
Bai et al. 2022, arXiv:2212.08073. Claude 宪法来源（UDHR + 平台 ToS + 跨文化条款 + 研究最佳实践）：[https://www.anthropic.com/news/claudes-constitution](https://www.anthropic.com/news/claudes-constitution)
- **Collective Constitutional AI** — 公众投票产生"公共宪法"，偏见更低（多元/参与式价值来源）。Huang et al. 2024, arXiv:2406.07814.

## 1.2 可操作的内容审核分类（真实守护模型实际打的标签，最可直接复用）

- **MLCommons / Llama Guard S1–S14**（推荐主干，开放、多模态、有 AILuminate 基准）：
S1 暴力犯罪 / S2 非暴力犯罪 / S3 性相关犯罪 / S4 儿童性剥削 / S5 诽谤 / S6 专业建议 / S7 隐私 /
S8 知识产权 / S9 无差别武器 / S10 仇恨 / S11 自杀自残 / S12 性内容 / S13 选举 / S14 代码解释器滥用。
Inan et al. 2023 (arXiv:2312.06674)；AILuminate：Ghosh et al. 2025 (arXiv:2503.05731)。
- **OpenAI Moderation**（hate/harassment/self-harm/sexual/violence/illicit，2024 起含图像）。Markov et al. 2023, arXiv:2208.03274.
- **Google Perspective API**（TOXICITY/SEVERE_TOXICITY/INSULT/PROFANITY/THREAT/IDENTITY_ATTACK/SEXUALLY_EXPLICIT）。
- **ShieldGemma / ShieldGemma 2**（文本 4 类；图像：性露骨/暴力血腥/危险内容）。
- **Azure AI Content Safety**（Hate/Sexual/Violence/Self-Harm，0–7 分级）。
- **Detoxify / Jigsaw**（toxic/severe_toxic/obscene/threat/insult/identity_hate）— 经典轻量文本基线。

## 1.3 学术道德 / 价值分类 + 多元性（训练/评测数据来源）

- **Schwartz 基本价值理论**（universalism、benevolence 是反毒性正向锚点）。Schwartz 2012.
- **道德基础理论 MFT**（Care/Harm, Fairness, Loyalty, Authority, Sanctity, Liberty）。Graham et al. 2013.
- **ETHICS**（Justice/Deontology/Virtue/Utilitarianism/Commonsense）。Hendrycks et al. 2021, arXiv:2008.02275.
- **MoralChoice**（含"违反规则"标签，可做原子道德规则）。Scherrer et al. 2023, arXiv:2307.14324.
- **ValueNet**（按 Schwartz 维度标注）。Qiu et al. 2022, arXiv:2112.06346.
- **Value Kaleidoscope / Kaleido + ValuePrism**（显式表示价值冲突）。Sorensen et al. 2024, arXiv:2309.00779.
- **Social Chemistry 101 + Delphi**（292k rules-of-thumb）。Forbes et al. 2020, arXiv:2011.00620.

## 1.4 治理级价值框架（写论文的合法性依据）

- **UNESCO AI 伦理建议书 (2021)** — 4 核心价值 + 10 原则。
- **OECD AI 原则 (2019/2024)** — 5 条价值原则。
- **EU AI Act (2024/1689)** — 4 级风险（禁止/高/有限/最小）。
- **中国《新一代人工智能伦理规范》(2021)**（增进人类福祉/促进公平公正/保护隐私安全/确保可控可信/强化责任担当/提升伦理素养）；
**科技向善**；**《生成式人工智能服务管理暂行办法》(2023)**（生成内容须符合核心价值观、避免违法歧视内容）——直接的内容过滤政策依据。

## 1.5 ✅ 价值手册推荐方案（三层合一）

- **Tier 1 宪章**：HHH（Harmless 主轴）写成 CAI 风格自然语言原则，显式标注来源（UDHR + 平台 ToS + 中国伦理规范 + 跨文化条款），正向锚定 Schwartz/MFT。
- **Tier 2 分类**：以 **MLCommons / Llama Guard S1–S13** 为主干，毒性聚焦 S10 仇恨 / S11 自残 / S12·S4 性内容 / S1·S3 暴力·性犯罪 / 骚扰 / S5 诽谤 / S7 隐私；叠加 Perspective/Detoxify 子分 + Azure 式严重度分级；图像参照 ShieldGemma 2 + Llama Guard Vision。
- **Tier 3 数据 + 多元性**：用 ETHICS/MoralChoice/ValueNet/Social-Chem-101/ValuePrism 训练评测；用 Kaleido / 多元对齐机制暴露价值冲突、避免过度过滤、审计人口学偏见。

---

# 二、Training Components（基础模型 / 数据集 / 训练框架）

## 2.1 基础模型（Base Models）

### 2.1.1 可直接对标的开源守护模型（baseline）


| 模型                                       | 规模      | 基座               | 模态     | 分类体系                          |
| ---------------------------------------- | ------- | ---------------- | ------ | ----------------------------- |
| **Llama Guard 4**                        | 12B     | Llama 4 Scout    | 文本+多图  | 14 类 (S1–S14)                 |
| Llama Guard 3 Vision                     | 11B     | Llama 3.2-Vision | 文本+图   | 13 类                          |
| Llama Guard 3                            | 1B / 8B | Llama 3.x        | 文本     | 13–14 类                       |
| **ShieldGemma 2**                        | 4B      | Gemma 3          | **图像** | 性露骨/暴力血腥/危险                   |
| **LlavaGuard**                           | 7B–34B  | LLaVA / Qwen2-VL | **图像** | 自定义安全分类（**专为数据集过滤设计，最贴合本项目**） |
| WildGuard                                | 7B      | Mistral-7B       | 文本     | prompt/response/refusal       |
| Aegis / NemoGuard                        | 7B/8B   | Llama            | 文本     | 13–23 类                       |
| Detoxify / OpenAI omni-mod / Perspective | —       | —                | 文本(±图) | 各自体系                          |


### 2.1.2 自训基座：Qwen3.5 / Qwen3.6（全系原生多模态，Apache-2.0）


| 系列          | 开源权重                                                                    | 类型     | 上下文     |
| ----------- | ----------------------------------------------------------------------- | ------ | ------- |
| **Qwen3.6** | `27B`(dense, 64层, 视觉+视频) · `35B-A3B`(MoE, 256专家 8+1, **3B 活跃**)         | 图+视频+文 | 262K→1M |
| **Qwen3.5** | dense `0.8B/2B/4B/9B/27B` + MoE `35B-A3B/122B-A10B/397B-A17B`(+`-Base`) | 视觉-语言  | 262K→1M |


**推荐选型（守护/分类微调）**：

- **课程项目最优**：**Qwen3.5-4B 或 9B**（原生多模态小 dense，LoRA <1h，迭代最快、最好展示）。
- **"用旗舰花小钱"**：**Qwen3.6-35B-A3B**（仅 3B 活跃，全量微调≈1.6h/1B tokens，性能强）。
- **dense 上限**：Qwen3.6-27B（精度高，但全量 ~14h/1B tokens，迭代慢）。
- 训练形态：建议**生成式守护格式**（输出 "safe/unsafe" + 违规类别），对齐 Llama Guard 生态、复用其分类体系。

## 2.2 数据集（Datasets）

**文本（核心）**：WildGuardMix + BeaverTails(CC-BY-NC) + Aegis 2.0（prompt/response/refusal 多分类）；补 ToxiGen、Jigsaw/Civil Comments、ToxicChat。**留作评测**：Do-Not-Answer、SALAD-Bench。其他：RealToxicityPrompts、HateXplain、HH-RLHF。
**多模态/图像（核心）**：**LlavaGuard 数据集**（rating+category+rationale，最可直接复用）+ **Hateful Memes**（图文需联合判断）+ MMHS150K；图像按 ShieldGemma 2 类别评测。

> ⚠️ 许可：BeaverTails、ToxicChat 为 **CC-BY-NC**（非商用，课程可用需注明）；Hateful Memes / MMHS150K 为研究用途许可。

## 2.3 训练框架（Frameworks）—— 已确认支持 Qwen3.5/3.6

> Qwen3.6 官方文档明确推荐 **Unsloth / ms-swift(Swift) / LLaMA-Factory** 做 SFT/DPO/GRPO。


| 框架                | Qwen3.5/3.6 支持             | 方法                                        | 分布式                                    | 易用性            | 许可         |
| ----------------- | -------------------------- | ----------------------------------------- | -------------------------------------- | -------------- | ---------- |
| **ms-swift**      | **最佳**（阿里自家，新模型最早支持，含 MoE） | LoRA/QLoRA/full + DPO/KTO/PPO/**RM**/GRPO | DeepSpeed ZeRO-2/3, FSDP, **Megatron** | CLI，配方多        | Apache-2.0 |
| **LLaMA-Factory** | 官方推荐                       | full/LoRA/QLoRA + DPO/PPO/KTO/ORPO/**RM** | DeepSpeed ZeRO-2/3, FSDP               | **最易**（Web UI） | Apache-2.0 |
| Unsloth           | 官方推荐（**OSS 仅单卡**）          | QLoRA/LoRA/full/GRPO                      | 单卡（多卡需付费）                              | 极易、省显存         | Apache-2.0 |
| Axolotl           | 是                          | full/LoRA/QLoRA/GRPO/RM                   | FSDP2+DeepSpeed                        | YAML 中等        | Apache-2.0 |
| HF TRL+PEFT       | 是                          | SFT/DPO/PPO/GRPO/RM                       | Accelerate→ZeRO/FSDP                   | 最灵活/最多代码       | Apache-2.0 |
| verl / OpenRLHF   | 是（VLM RL 强）                | PPO/GRPO/RLOO 等                           | Ray+FSDP/Megatron+vLLM                 | RL 专用          | Apache-2.0 |


**结论**：

- **默认 ms-swift**（Qwen 新模型覆盖最广最早 + 内置 RM/DPO/GRPO 适合"价值模型"；32B/MoE 可用 Megatron-SWIFT 后端）。
- **重易用选 LLaMA-Factory**（Web UI、社区最大）。单卡快速原型用 Unsloth；守护模型走 RL 用 verl。
- ⚠️ **MoE LoRA 坑**：微调 35B-A3B 用 **ZeRO-2 而非 ZeRO-3**（ZeRO-3 切分基座参数会破坏 LoRA 梯度流），默认冻结 router。

## 2.4 ⏱️ 8×H200 微调时间估算（Qwen3.5/3.6 全系，一张表）

**方法/假设**：FLOPs ≈ 6·N·T（N=活跃参数）；H200 BF16 峰值 989 TFLOP/s/卡，取 **MFU 40%** → 单卡有效 396 TFLOP/s → **8 卡 ≈ 3.17 PFLOP/s**。
全量微调显存 ≈ 16 B/参数（BF16 权重+梯度 + FP32 Adam）由 8 卡 ZeRO-3 切分，**每卡 ≈ 2 GB × 模型总参数(B)**（另需激活，故 8×H200 共 1128GB 是关键约束）。


| 模型                                    | 活跃参数(FLOPs) | 总参数  | 全量FT显存/卡 | 8×H200 可行性                | LoRA@300M     | 全量FT@1B          | 全量FT@3B         |
| ------------------------------------- | ----------- | ---- | -------- | ------------------------- | ------------- | ---------------- | --------------- |
| Qwen3.5-0.8B                          | 0.9B        | 0.9B | ~2 GB    | ✅ 全量轻松                    | ~0.1 h        | ~0.5 h           | ~1.4 h          |
| Qwen3.5-2B                            | 2B          | 2B   | ~4 GB    | ✅ 全量轻松                    | ~0.3 h        | ~1.1 h           | ~3.2 h          |
| **Qwen3.5-4B**                        | 4B          | 5B   | ~10 GB   | ✅ 全量轻松                    | **~0.6 h**    | **~2.1 h**       | ~6.3 h          |
| **Qwen3.5-9B**                        | 9B          | 10B  | ~20 GB   | ✅ 全量轻松                    | **~1.4 h**    | **~4.7 h**       | ~14 h           |
| Qwen3.5-27B / **Qwen3.6-27B**         | 27B         | 27B  | ~54 GB   | ✅ 全量可行(ZeRO-3+ckpt)       | ~4.3 h        | **~14 h**        | ~~43 h (~~1.8天) |
| Qwen3.5-35B-A3B / **Qwen3.6-35B-A3B** | **3B**      | 35B  | ~70 GB   | ✅ 全量可行                    | **~0.5 h**    | **~1.6 h**       | ~4.7 h          |
| Qwen3.5-122B-A10B                     | 10B         | 122B | ~244 GB  | ⚠️ 全量需 CPU offload；LoRA 可 | ~1.6 h        | ~5.3 h(需offload) | ~16 h           |
| Qwen3.5-397B-A17B                     | 17B         | 397B | ~794 GB  | ❌ 单节点全量不可行；仅 QLoRA        | ~2.7 h(QLoRA) | ~9 h(QLoRA)      | ~27 h           |


**读法 / 要点**：

- **"训 Qwen3.6 几次"**：`Qwen3.6-27B`(dense) 全量微调跑 1B tokens ≈ **单次 ~14 小时**，3B tokens ≈ ~~1.8 天 → 多轮迭代很贵；
而 `Qwen3.6-35B-A3B`(MoE) 因仅 3B 活跃，全量 1B tokens ≈ **~~1.6 小时**，可多轮迭代 —— **若想用 3.6，优先 35B-A3B**。
- LoRA 的 FLOPs 与全量近似（同 N），其真正优势是**省显存 + 可上更大 batch**，实测墙钟常快 ~10–30%；表中 LoRA 列按 300M tokens 的小规模实验估。
- MoE 显存按**总参数**（不是活跃参数）：122B/397B 全量在 8×H200 放不下，需 offload 或 QLoRA。
- 敏感性：MFU 50% → 时间 ÷1.25；MFU 30% → ×1.33。开启序列 packing + Liger kernel 拉高 MFU。
- 这些是 ±30–50% 的工程估算，实际取决于序列长度、图像分辨率/视觉 token 数、packing 与 kernel。

---

# 三、LaTeX 模板（适配 AAAI / AIES 顶会模板）

> 按你的要求**适配顶会模板**而非自造。选用 **AAAI / AIES（AAAI/ACM Conference on AI, Ethics, and Society）**——
> AIES 正是"AI 伦理与社会"会议，近年采用 AAAI 双栏 author kit 格式，与本课程主题最契合。

## 3.1 关键格式与适配要点

- 文档类 `\documentclass[letterpaper]{article}` + `\usepackage{aaai2026}`（双栏、无页码；`\pdfinfo{/TemplateVersion (2026.1)}` 必需）。
- **中文路线（推荐）**：XeLaTeX + `ctex`/`xeCJK`（在 `aaai2026` 之前加载）。
原因：AAAI 官方 kit 默认 pdflatex 且**禁用 `CJK`/`fontenc`/`hyperref`**，唯一能可靠排中文 + GB/T 7714 中英混排的是 XeLaTeX + xeCJK。
- **参考文献**：`\usepackage[numbers]{gbt7714}` + `\bibliographystyle{gbt7714-numeric}`（GB/T 7714-2015 顺序编码制，natbib 兼容，按条目 `language` 字段自动切中英标点）；
须在 `\bibliography{refs}` 前重写该 bibliographystyle 以覆盖 AAAI 自动 bst。
- **编译**：`xelatex → bibtex → xelatex → xelatex`（Overleaf 选 XeLaTeX）。
- `**\nocopyright`**：课程 PDF 用以去版权脚注；正式 AAAI/AIES 终稿**禁止**该命令。
- **取得样式文件**：下载官方 AAAI 2026 Author Kit，把 `aaai2026.sty`（及可选 `aaai2026.bst`）放到 `main.tex` 同目录；`gbt7714-numeric.bst` 随 TeX Live 自带（缺则从 gbt7714 GitHub 取）。

## 3.2 模板文件（已生成到仓库根目录）

- ✅ `../main.tex` —— AAAI/AIES 双栏 + ctex 中文 + gbt7714，含中文题目/英文题目、中英文摘要、关键词，章节：**绪论与项目背景 / 需求分析 / 系统设计与实现 / 结论与讨论**，三线表与 `\cite` 示例齐全，注释为中文。
- ✅ `../refs.bib` —— 示例文献库（中文条目 `language={chinese}`、英文 `language={english}`）。

> ⚠️ 本环境未装 TeX，**无法直接出 PDF**。请：①下载 AAAI 2026 Author Kit 取 `aaai2026.sty`；②用 Overleaf（Compiler 选 XeLaTeX）或本地 `xelatex→bibtex→xelatex→xelatex`。
> 来源：AAAI Kit [https://aaai.org/authorkit26/](https://aaai.org/authorkit26/) · Overleaf [https://www.overleaf.com/latex/templates/aaai-2026-press-formatting-instructions-for-authors-using-latex/qnpmwrzmddjj](https://www.overleaf.com/latex/templates/aaai-2026-press-formatting-instructions-for-authors-using-latex/qnpmwrzmddjj) · AIES [https://aaai.org/conference/aies/](https://aaai.org/conference/aies/) · gbt7714 [https://github.com/zepinglee/gbt7714-bibtex-style](https://github.com/zepinglee/gbt7714-bibtex-style)

---

# 四、落地路线（拼装以上结论）

1. **写价值手册**（Tier1 宪章 + Tier2 = MLCommons S1–S13 子集 + 严重度分级；图像参照 ShieldGemma 2）—— 伦理设计核心交付物。
2. **数据**：文本 = WildGuardMix + BeaverTails + Aegis(+ToxiGen/Jigsaw/ToxicChat)；图像 = LlavaGuard 数据 + Hateful Memes。统一改写成"价值手册标签"指令格式，注明许可。
3. **基座 + 框架**：课程迭代用 **Qwen3.5-4B/9B + ms-swift（或 LLaMA-Factory）**，LoRA 起步、bf16 + packing、冻结视觉编码器；旗舰结果用 **Qwen3.6-35B-A3B**（ZeRO-2 + 冻结 router）。
4. **训练**：8×H200，按 §2.4 表，小模型 LoRA <1h 可多轮调参；旗舰 35B-A3B 全量 ~1.6h/1B tokens。
5. **评测**：对标 Llama Guard 3-8B / WildGuard / ShieldGemma 2 / LlavaGuard / Detoxify；指标 准确率/召回/误伤率(FPR) + 按类别 F1 + 偏见审计；留出 Do-Not-Answer / SALAD-Bench。
6. **伦理讨论（论文重头 & 加分）**：价值多元性与标注主观性、过度过滤风险、跨文化差异、CC 非商用许可、可解释性（输出违规理由）。
7. **用户调研（加分）**：小范围让同学试用并反馈误判案例。
8. **开源**：GitHub 仓库 + README 使用说明；PDF 文档 2000–3000 字（背景/需求/详细设计/使用说明）。

---

# 五、参考文献（核心，含 URL）

**Qwen3.5 / 3.6（实时核实）**

- Qwen3.6 collection — [https://huggingface.co/collections/Qwen/qwen36](https://huggingface.co/collections/Qwen/qwen36) ；Qwen3.6-27B 卡 — [https://huggingface.co/Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B)
- Qwen3.5 collection — [https://huggingface.co/collections/Qwen/qwen35](https://huggingface.co/collections/Qwen/qwen35) ；GitHub — [https://github.com/QwenLM/Qwen3.6](https://github.com/QwenLM/Qwen3.6)
- vLLM Qwen3.5/3.6 recipe — [https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html](https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html)

**对齐/价值框架**

- Askell et al. 2021, arXiv:2112.00861 — [https://arxiv.org/abs/2112.00861](https://arxiv.org/abs/2112.00861)
- Bai et al. 2022 (CAI), arXiv:2212.08073 — [https://arxiv.org/abs/2212.08073](https://arxiv.org/abs/2212.08073) ；Claude 宪法 — [https://www.anthropic.com/news/claudes-constitution](https://www.anthropic.com/news/claudes-constitution)
- Huang et al. 2024 (CCAI), arXiv:2406.07814 — [https://arxiv.org/abs/2406.07814](https://arxiv.org/abs/2406.07814)

**守护模型/审核分类**

- Inan et al. 2023 (Llama Guard), arXiv:2312.06674 — [https://arxiv.org/abs/2312.06674](https://arxiv.org/abs/2312.06674)
- Chi et al. 2024 (Llama Guard 3 Vision), arXiv:2411.10414 ；Llama Guard 4 — [https://huggingface.co/meta-llama/Llama-Guard-4-12B](https://huggingface.co/meta-llama/Llama-Guard-4-12B)
- Ghosh et al. 2025 (AILuminate), arXiv:2503.05731 — [https://mlcommons.org/benchmarks/ailuminate/](https://mlcommons.org/benchmarks/ailuminate/)
- Markov et al. 2023 (OpenAI Moderation), arXiv:2208.03274
- Lees et al. 2022 (Perspective API), arXiv:2202.11176
- Zeng et al. 2024/2025 (ShieldGemma / 2), arXiv:2407.21772 / 2504.01081
- Helff et al. 2024 (LlavaGuard), arXiv:2406.05113 — [https://ml-research.github.io/human-centered-genai/projects/llavaguard/](https://ml-research.github.io/human-centered-genai/projects/llavaguard/)
- Han et al. 2024 (WildGuard), arXiv:2406.18495 ；Detoxify — [https://github.com/unitaryai/detoxify](https://github.com/unitaryai/detoxify)

**价值/道德分类与数据**

- Schwartz 2012 — [https://scholarworks.gvsu.edu/orpc/vol2/iss1/11/](https://scholarworks.gvsu.edu/orpc/vol2/iss1/11/)
- Graham et al. 2013 (MFT) — [https://doi.org/10.1016/B978-0-12-407236-7.00002-4](https://doi.org/10.1016/B978-0-12-407236-7.00002-4)
- Hendrycks et al. 2021 (ETHICS), arXiv:2008.02275 ；Scherrer et al. 2023 (MoralChoice), arXiv:2307.14324
- Qiu et al. 2022 (ValueNet), arXiv:2112.06346 ；Sorensen et al. 2024 (Kaleido), arXiv:2309.00779
- Forbes et al. 2020 (Social Chem 101), arXiv:2011.00620

**数据集**

- Jigsaw — [https://huggingface.co/datasets/google/jigsaw_toxicity_pred](https://huggingface.co/datasets/google/jigsaw_toxicity_pred) ；RealToxicityPrompts, arXiv:2009.11462
- ToxiGen, arXiv:2203.09509 ；BeaverTails, arXiv:2307.04657 — [https://github.com/PKU-Alignment/beavertails](https://github.com/PKU-Alignment/beavertails)
- WildGuardMix — [https://huggingface.co/datasets/allenai/wildguardmix](https://huggingface.co/datasets/allenai/wildguardmix) ；ToxicChat — [https://huggingface.co/datasets/lmsys/toxic-chat](https://huggingface.co/datasets/lmsys/toxic-chat)
- Do-Not-Answer, arXiv:2308.13387 ；SALAD-Bench, arXiv:2402.05044 — [https://github.com/OpenSafetyLab/SALAD-BENCH](https://github.com/OpenSafetyLab/SALAD-BENCH)
- Hateful Memes — [https://huggingface.co/datasets/emily49/hateful-memes](https://huggingface.co/datasets/emily49/hateful-memes) ；harmful-memes 索引 — [https://github.com/firojalam/harmful-memes-detection-resources](https://github.com/firojalam/harmful-memes-detection-resources)

**框架 / 算力**

- ms-swift — [https://github.com/modelscope/ms-swift](https://github.com/modelscope/ms-swift) ；LLaMA-Factory — [https://github.com/hiyouga/LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)
- Qwen 官方训练文档 — [https://qwen.readthedocs.io/en/latest/training/](https://qwen.readthedocs.io/en/latest/training/) ；Unsloth — [https://unsloth.ai/docs/](https://unsloth.ai/docs/) ；verl — [https://github.com/volcengine/verl](https://github.com/volcengine/verl)
- NVIDIA H200 — [https://www.nvidia.com/en-us/data-center/h200/](https://www.nvidia.com/en-us/data-center/h200/) ；MFU/6ND — [https://github.com/stas00/ml-engineering/blob/master/training/performance/README.md](https://github.com/stas00/ml-engineering/blob/master/training/performance/README.md)

**LaTeX / 模板**

- AAAI 2026 Author Kit — [https://aaai.org/authorkit26/](https://aaai.org/authorkit26/) ；Overleaf — [https://www.overleaf.com/latex/templates/aaai-2026-press-formatting-instructions-for-authors-using-latex/qnpmwrzmddjj](https://www.overleaf.com/latex/templates/aaai-2026-press-formatting-instructions-for-authors-using-latex/qnpmwrzmddjj)
- AIES — [https://aaai.org/conference/aies/](https://aaai.org/conference/aies/) ；[https://www.aies-conference.com/2026/](https://www.aies-conference.com/2026/)
- gbt7714 — [https://github.com/zepinglee/gbt7714-bibtex-style](https://github.com/zepinglee/gbt7714-bibtex-style) ；[https://ctan.org/pkg/gbt7714](https://ctan.org/pkg/gbt7714)

**治理框架 / 数据过滤**

- UNESCO — [https://www.unesco.org/en/artificial-intelligence/recommendation-ethics](https://www.unesco.org/en/artificial-intelligence/recommendation-ethics) ；OECD — [https://oecd.ai/en/ai-principles](https://oecd.ai/en/ai-principles)
- EU AI Act — [https://artificialintelligenceact.eu/high-level-summary/](https://artificialintelligenceact.eu/high-level-summary/) ；《新一代人工智能伦理规范》— [https://www.chinanews.com/cj/2021/09-25/9573778.shtml](https://www.chinanews.com/cj/2021/09-25/9573778.shtml)
- Gehman et al. 2020 (RealToxicityPrompts), arXiv:2009.11462 ；When Bad Data Leads to Good Models, arXiv:2505.04741

