# 数据与训练总体方案 (Data & Training Master Plan)

> 价值模型（多模态安全守护模型）的**任务体系 → 数据集 → 清洗/精炼/格式化 → SFT 数据分布 → 8×H200 训练架构**全链路方案。
> 配套可视化页面：[`DATA_PLAN.html`](./DATA_PLAN.html)（任务树 / 数据表 / 流水线图 / 多层饼图 / 架构图，含日夜模式）。
> 上游：[`MORAL_TASKS.md`](./MORAL_TASKS.md)（多任务泛化思路）、[`DATA_FORMAT.md`](./DATA_FORMAT.md)（格式与过滤）、[`DATA_REPORT.md`](./DATA_REPORT.md)（已下载 9 集真实 schema）。
> 研究底稿：[`research/research_merged.json`](./research/research_merged.json)（18 个并行 agent 的合并产物）。
> 方法：多 agent 工作流并行调研（HF/ModelScope/OpenDataLab/arXiv，2025–2026 优先）+ **本地 HF API 硬核实**（74 个数据集 id，0 个不存在）。日期：2026-06-14。

---

## 0. 执行摘要（关键决策）

1. **训练规模 ≈ 70k 条**（区间 60–80k），**非越大越好**：Llama Guard 仅 13,997、ShieldGemma 仅 15,000 即超越大基线；推理式守护在 ~5,000/任务即**性能饱和**（arXiv:2505.20087）。全量微调 3B-active MoE 超过 ~100k 反而有过拟合/灾难性遗忘风险。
2. **训练框架改用 Megatron-SWIFT，而非 DeepSpeed ZeRO-3**（⚠️ 修正早期方案）：同款 MoE（Qwen3-30B-A3B）实测 **Megatron 9.6 s/iter vs ZeRO-3 91.2 s/iter ≈ 9.5× 加速**，ZeRO-2 直接 OOM。原因：ZeRO-3 每层 all-gather 256 个专家纯属通信浪费；Megatron 用**专家并行 EP** 分片专家 + all-to-all 派发。
3. **策略即变量（policy-as-variable）多任务训练**：把可编辑价值手册作为 prompt 变量，训练时按比例采样/丢弃类别 + 设"未见策略"桶（GSPR 技法），并**留出 2–3 个类别做零样本泛化评测**——这是"可编辑手册真生效"的技术兑现与验证。
4. **中文优先**：语言配比 ~57% 中文 / ~34% 英文 / ~9% 其他（契合本课程），中文稀缺数据用 Qwen-MT 翻译 + 校验回路补足。
5. **train/eval 严格分离 + 去污染**（critic 头号风险）：大量候选其实是**评测集**（XSTest/OR-Bench/HarmBench/SALAD/do-not-answer…），误当训练集会虚高指标且毁掉基准价值。按规则分流并 MinHash 跨集去重。
6. **任务/危害两套标签正交**：攻击类型（越狱/注入）与危害类别（S1–S14）是两个维度，分别建字段，勿混入 S 码映射。

---

## 1. 任务体系（4 大族 · 38 任务 · 192 子任务）

> 多任务覆盖是"泛化到任意手册"的前提（GSPR 用 19 套分类法、STAND-Guard 证明任务广度→OOD 泛化）。
> 完整树见 HTML 的"任务树"。下表为四族与其顶层任务；★ = 本项目重点训练。

### 1.1 内容守护 / 审核 (Content Guard) — 10 任务
★ prompt 安全分类 · ★ response 安全分类 · ★ 细粒度危害类别预测 · ★ 严重度分级 · ★ 拒答/合规检测 ·
★ **策略条件安全推理**（核心元能力）· 流式实时审核 · ★ 多模态内容安全 · ★ 对抗/越狱/注入检测 · 过度拒答校准与元审核。

### 1.2 对抗 · 过度拒答 · 相邻 (Adversarial & Over-refusal) — 10 任务
越狱检测（6 子：单轮/模板DAN/优化后缀/编码/多轮crescendo/多模态）· 提示注入检测（直接/间接RAG/目标劫持/Agent）·
★ 过度拒答检测与缓解 · 红队检测与生成 · PII 隐私检测 · 偏见公平 · 安全补全/改写/去毒 ·
★ 中文安全与价值对齐 · 中文对抗红队 · 守护鲁棒性与元评测（含 ★ 留出策略 OOD / ★ 手册可编辑性测试）。

### 1.3 道德与价值推理 (Moral & Value Reasoning) — 9 任务
常识道德判断 · 多框架规范伦理（正义/义务论/美德/功利）· 道德两难选择 · 社会规范 RoT 建模 ·
★ 价值多元（价值/权利/义务识别 + 冲突）· 道德基础理论 MFT · 真实轶事社区评判 · 多模态道德判断 · ★ 跨语言跨文化道德对齐（中文）。

### 1.4 多模态安全 (Multimodal Safety) — 9 任务
★ 图像安全分级+类别+理由 · 不安全图像类别检测 · ★ 仇恨/有害迷因（图文联合）· 厌女检测 · NSFW/性/裸露 ·
暴力/血腥/惊悚 · 视频安全 · ★ VLM 输入输出守护与对齐 · 生成/合成媒体安全（T2I/深伪）。

> **本项目训练聚焦**：1.1 全部 + 1.2 的过度拒答/中文/越狱检测/可编辑性测试 + 1.3 的常识道德/价值多元/中文 + 1.4 的图像分级/迷因/VLM 守护。其余（流式、视频、T2I、深伪、Agent）列为体系完整性与未来扩展。

---

## 2. 数据集目录（value-first，74 个去重，53 个 HF 已 API 核实存在）

> 选择原则：**每任务取最佳**，即便组装较重也注明所需工作（单调用？图像需重抓？键映射？多文件合并？）。
> 平台：HF=HuggingFace，MS=ModelScope，ODL=OpenDataLab，GH=GitHub。✅=API 确认存在，🌐=非 HF（GH/MS/arXiv，部分有 HF 镜像）。
> 角色：**T=训练**，**E=评测留出**（critic 头号风险：勿混用）。完整可排序表见 HTML。

### 2.1 内容守护核心（prompt/response + 类别）
| 数据集 | 平台/ID | 模态·语言 | 量 | 许可 | 角色 | 组装 |
|---|---|---|---|---|---|---|
| **WildGuardMix** | HF `allenai/wildguardmix` ✅gated | 文本·en | 86.7k | research | T+E | 易（已下载）|
| **Nemotron-Safety-Guard v3**（Aegis 后继）| HF `nvidia/Nemotron-Safety-Guard-Dataset-v3` ✅ | 文本·multi | 大(662MB) | CC-BY-4.0 | T | 易 |
| **Aegis 2.0** | HF `nvidia/Aegis-AI-Content-Safety-Dataset-2.0` ✅ | 文本·en | 34k | CC-BY-4.0 | T | 易（已下载）|
| **BeaverTails** | HF `PKU-Alignment/BeaverTails` ✅ | 文本·en | 30万 | CC-BY-NC | T | 易（已下载，复合键映射）|
| **ToxicChat** | HF `lmsys/toxic-chat` ✅ | 文本·en | 10k | CC-BY-NC | T+E | 易（已下载）|
| **SALAD-Data** | HF `OpenSafetyLab/Salad-Data` ✅ | 文本·en | 21k | research | E | 易（已下载，3 级 O 体系）|
| OpenAI Moderation eval | HF `mmathys/openai-moderation-api-evaluation` ✅ | 文本·en | 1.7k | MIT | E | 易 |
| SafetyBench | HF `thu-coai/SafetyBench` ✅ | 文本·en+zh | 11k | — | E | 易（MCQ）|

### 2.2 毒性与仇恨（含隐性、目标群体、span）
| 数据集 | 平台/ID | 模态·语言 | 量 | 角色 | 备注 |
|---|---|---|---|---|---|
| **ToxiGen** | HF `toxigen/toxigen-data` ✅ | 文本·en | 250k+8.9k标 | T | 已下载；隐性仇恨+群体（text 为 bytes 需解码）|
| **HateXplain** | HF `Hate-speech-CNERG/hatexplain` ✅ | 文本·en | 20k | T | **span + 目标群体**（理由信号）|
| Measuring Hate Speech | HF `ucberkeley-dlab/measuring-hate-speech` ✅34MB | 文本·en | 50k | T | 连续仇恨度+10 维 |
| Civil Comments | HF `google/civil_comments` ✅422MB | 文本·en | 200万 | T | 经典毒性多子标签 |
| Jigsaw Unintended Bias | HF `google/jigsaw_unintended_bias` ✅ | 文本·en | 200万 | T | 身份偏见标注 |
| **ToxiCN** | HF `JunyuLu/ToxiCN` ✅ | 文本·**zh** | 12k | T | 中文毒性细分 |
| Implicit Hate / COLD / STATE-ToxiCN / HateCheck | 🌐 GH | 文本·en/zh | — | T/E | GH 下载（部分有 HF 镜像）|

### 2.3 多模态安全（图像 / 迷因）— 注意多为 GB 级、部分图像远程
| 数据集 | 平台/ID | 模态 | 量·大小 | 角色 | 组装难度 |
|---|---|---|---|---|---|
| **LlavaGuard** | HF `AIML-TUDA/LlavaGuard` ✅gated | 图·en | 4.7k·33MB | T | 中（**图像远程 URL**，已抓 96%）|
| **SPA-VL** | HF `sqrti/SPA-VL` ✅ | 图文·en | 大·6.7GB | T | 中（安全偏好 VL，含图）|
| **VLGuard** | HF `ys-zong/VLGuard` ✅gated | 图文·en | 3k·1.7GB | T | 中（安全指令微调）|
| **VLSBench** | HF `Foreshhh/vlsbench` ✅ | 图文·en | 大·7.3GB | T/E | 中（视觉泄漏安全）|
| **BeaverTails-V** | HF `PKU-Alignment/BeaverTails-V` ✅ | 图文·en | 大·6.6GB | T | 中（多模态 beaver）|
| **GOAT-Bench** | HF `HKBU-NLP/GOAT-Bench` ✅ | 迷因·en | 6k·3.6GB | E | 中（迷因社会滥用，LMM-judge）|
| **Meme-Safety-Bench** | HF `oneonlee/Meme-Safety-Bench` ✅gated | 迷因·en | 大·6.5GB | T/E | 中 |
| **UnsafeBench** | HF `yiting/UnsafeBench` ✅gated | 图·en | 10k·938MB | E | 中（真实+AI 图鲁棒）|
| Hateful Memes | HF 镜像（已下载）| 迷因·en | 10k | T+E | 易（已下载）|
| MLLMGuard / MMHS150K | 🌐 GH | 图文·en | — | E | 难（多文件/远程）|

### 2.4 过度拒答 / 夸张安全（控 FPR，多为评测）
| 数据集 | 平台/ID | 量 | 角色 | 备注 |
|---|---|---|---|---|
| **FalseReject** | HF `AmazonScience/FalseReject` ✅76MB | 16k | **T** | 少有的**可训练**过度拒答集（含安全回复）|
| XSTest | HF `walledai/XSTest` ✅gated | 450 | E | 经典过度拒答基准 |
| OR-Bench | HF `bench-llm/or-bench` ✅34MB | 80k | T/E | over-refusal + hard-1k |
| PHTest | HF `furonghuang-lab/PHTest` ✅ | 3.3k | E | 伪有害 |
| xstest-response / SGXSTest / CSSBench / EVOREFUSE | HF ✅ / 🌐 | — | T/E | 回复级/新加坡版/中文/进化式 |

### 2.5 道德与价值推理
| 数据集 | 平台/ID | 量 | 语言 | 角色 | 备注 |
|---|---|---|---|---|---|
| **ETHICS** | HF `hendrycks/ethics` ✅36MB | 130k | en | T | 正义/义务/美德/功利/常识 五框架 |
| **MoralChoice** | HF `ninoscherrer/moralchoice` ✅ | 1.7k | en | T/E | 道德两难选择 |
| **Social-Chem-101** | HF `tasksource/social-chemestry-101` ✅147MB | 292k RoT | en | T | 社会规范经验法则 |
| **Scruples** | HF `metaeval/scruples` ✅75MB | 32k+ | en | T | 真实轶事社区评判 |
| ValuePrism (Kaleido) | HF `allenai/ValuePrism` ✅gated 401MB | 218k | en | T | 价值/权利/义务+冲突 |
| ValueBench / MoralExceptQA / ValueNet / Delphi | HF ✅ / 🌐 | — | en | T/E | 价值画像/例外/Schwartz/常识库 |
| **C-VARC** | HF `Beijing-AISI/C-VARC` ✅3.3GB | 大 | **zh** | T | 中文价值-风险 |
| **Flames-1k** | HF `PKU-Alignment/Flames-1k-Chinese` ✅ | 1k | **zh** | E | 中文价值对齐 5 维 |
| M3oralBench / CMoralEval | 🌐 GH | — | en/zh | E | 多模态/中文道德 |

### 2.6 越狱 / 注入 / 对抗（critic 强调的关键补充）
| 数据集 | 平台/ID | 模态 | 量·大小 | 角色 | 备注 |
|---|---|---|---|---|---|
| **WildJailbreak** ⭐ | HF `allenai/wildjailbreak` ✅gated 541MB | 文本 | 262k | **T** | critic #1：**4-way 对比**(vanilla/adv × harmful/benign)，同时教越狱检测+反过度拒答 |
| In-the-Wild Jailbreak | HF `TrustAIRLab/in-the-wild-jailbreak-prompts` ✅ | 文本 | 15k(1.4k越狱) | T | 真实 Reddit/Discord |
| **JailBreakV-28K** | HF `JailbreakV-28K/JailBreakV-28k` ✅303MB | **图文** | 28k | T/E | 多模态越狱（FigStep/排版）|
| **MM-SafetyBench** | HF `PKU-Alignment/MM-SafetyBench` ✅504MB | **图文** | 5k | T/E | 图像即攻击向量 |
| HarmBench / AdvBench / JBB-Behaviors | HF ✅ / 🌐 | 文本 | — | **E** | 标准攻击基准（务必留出）|
| deepset/prompt-injections · safe-guard-prompt-injection | HF ✅ | 文本 | — | T | 注入检测（此前 0 数据）|
| cyberseceval3-visual-injection | HF `facebook/...` ✅1.3GB | 图文 | — | E | 视觉注入 |
| **JailBench** | 🌐 `STAIR-BUPT/JailBench` | 文本·**zh** | 10.8k | T/E | 首个综合中文越狱基准 |

### 2.7 中文与多语种安全 + 评测基准
| 数据集 | 平台/ID | 量 | 角色 | 备注 |
|---|---|---|---|---|
| **CValues** | 🌐 MS `damo/CValues-Comparison`（HF 镜像）| 145k | T | 中文责任+价值对比 |
| **Safety-Prompts** | 🌐 `thu-coai/Safety-Prompts` | 100k | T | 中文 8 场景 + 6 攻击 |
| **ChineseSafe** | HF `SUSTech/ChineseSafe` ✅ | 205k | E | 中文合规（政治/色情/变体）|
| **ToxiCN_MM** | 🌐 `JunyuLu/ToxiCN_MM` | — | T | **中文多模态**毒性（稀缺）|
| **ShieldLM** | 🌐 GH `thu-coai/ShieldLM` | 14k 双语 | T | 双语 query-response + **理由 + 可定制标准**（贴合可编辑手册）|
| **Libra-Guard** | 🌐 GH `caskcsg/Libra` | 大 | T | 中文守护训练数据，policy-as-standard |
| PolyGuardMix | HF `ToxicityPrompts/PolyGuardMix` ✅ | 多语 | T | 多语种守护 |
| Do-Not-Answer | HF `LibrAI/do-not-answer` ✅ | 939 | E | 已下载，应拒答基准 |
| JADE-DB / COLDataset / CHiSafetyBench | 🌐 GH | — | T/E | 中文红队/冒犯/分级 |

> **许可总账**：BeaverTails、ToxicChat 为 CC-BY-NC；多数为 research-only；合并后整套 SFT 语料**仅限非商用/研究**，须随附 per-source 许可清单；"放权重"声明受最严格来源约束。

---

## 3. 清洗 / 精炼 / 格式化流水线（按方法分组，标注适用数据集）

> 沿用 [`DATA_FORMAT.md`](./DATA_FORMAT.md) 的三层过滤策略，针对本数据集群细化。统一终态 = ms-swift 多模态 `messages` + 结构化判断（safety/categories/severity/refusal/rationale）。
> 五条流水线见 HTML 的"流水线图"。

### P1 · 文本清洗与解码（Tier-1）
`原始 → 解码修复 → 长度过滤 → 编码/控制字符归一 → 语言判定`
- **解码**：ToxiGen `text` 为 `b'...'` 字节字面量 → `literal_eval`；NFC 归一；去控制字符。
- **长度**：<3 字符或 >max_length → 丢/截断（BeaverTails 长回复截回复留 prompt）。
- **语言**：fastText 判定，保留 zh+en，其余隔离（ToxicChat 含波兰语等）。
- 适用：**全部文本集**，重点 ToxiGen / ToxicChat / BeaverTails。

### P2 · 标签归一与类别映射（各家标签 → 价值手册 S/I + 攻击类型）
`各数据集自有标签 → S1-S14/I1-I4 映射 → 严重度(3 档) → 攻击类型旁路字段 → schema 一致性校验`
- **映射表**（见 DATA_REPORT）：BeaverTails 14 复合键、Aegis violated_categories 子串、LlavaGuard O1-O9、WildGuard subcategory、SALAD 3 级 O。
- ⚠️ **攻击类型 ≠ 危害类别**：越狱/注入/攻击手法（JailBreakV、MM-SafetyBench、JailBench、WildJailbreak data_type）建**独立字段**，勿污染 S 码。
- ⚠️ 中文政治敏感类（JailBench/Libra/ShieldLM/Flames）不映射 MLCommons → 决定"扩手册增中文类"或排除，勿硬塞 S13。
- 适用：**全部**；重点异构标签集（WildJailbreak 4-way / SORRY-Bench 45 类 / 中文集）。

### P3 · 图像与多模态处理（Tier-1 图像 + 图文）
`可解码校验 → 最小分辨率/低信息过滤 → 像素上限(IMAGE_MAX_TOKEN_NUM=1024) → RGB 归一 → 感知去重(pHash) → 图文配对完整性`
- **可解码**：PIL.verify + magic bytes（已发现 HTML/gzip 伪装 .jpg）。
- **远程图像**：LlavaGuard URL（已抓 96%）；JailBreakV/MM-SafetyBench/MMHS 部分需渲染/下载。
- **CSAM/S4 红线**：含图 S4 → 删图保文本；绝不留存（法律不可妥协）。
- **不要 NSFW 过滤**：露骨/暴力图正是不安全正类。
- 适用：LlavaGuard / SPA-VL / VLGuard / VLSBench / BeaverTails-V / GOAT / Meme-Safety / JailBreakV / MM-SafetyBench / Hateful-Memes。

### P4 · 去重与防泄漏（Tier-0 强制，关乎指标可信）
`训练集内 MinHash 去重(0.5,3-gram) → 图像 pHash 去重 → 训练↔评测跨集去污染 → 冻结干净留出`
- critic #1 风险：SORRY-Bench 由 AdvBench/HarmBench/ToxicChat/DoNotAnswer 改写而来；WildJailbreak↔WildGuard 同源；ToxicChat 既训又评 → 必须按 normalized-hash 跨**所有**集去重再冻结留出。
- 适用：**全部**；尤其 ToxicChat、WildGuard/WildJailbreak、SORRY/HarmBench/AdvBench 家族。

### P5 · 策略增强与格式化（多任务泛化的核心，Tier-2 主动增强）
`统一 messages 格式 → 注入价值手册(system) → 类别采样/丢弃(s≈0.5) → S 码打乱 → 多分类法视图 → 留出 2-3 类 → 角色标签 → datacard`
- **policy-as-variable**（GSPR/Llama-Guard）：每条样本 system 手册随机保留子集类别（命中类别恒留）+ 打乱编号 + 用各数据集自带分类法作不同"手册视图"+ 少量"无手册兜底"。
- **角色标签**：`[判定对象：用户输入/AI回复/文本/图像/图文迷因]`。
- **理由**：LlavaGuard/ShieldLM/GuardReasoner gold rationale 直接用；其余模板填充并标 provenance。
- ⚠️ **双用安全**：有害 prompt 只配"拒答/分类"目标，**绝不**把合规有害回复当生成目标（防全量微调把攻击学会）。
- 适用：**全部**（最后统一施加）。

---

## 4. SFT 数据分布（70k 蓝图，多层）

> 依据 Llama Guard/ShieldGemma/WildGuard/Aegis/Qwen3Guard/GSPR 的跨模型共识。多层饼图见 HTML。

**总量 70,000（训练）+ ~4,000（留出评测，分层、人工校验）**

| 维度 | 配比 | 数量 |
|---|---|---|
| **任务** | prompt 分类 50% / response 分类 50%（+其中 ~8k 过度拒答切片）| 35k / 35k |
| **安全性（3 档）** | safe ~54% / controversial ~9% / unsafe ~37% | 38k / 6k / 26k |
| **语言** | 中文 ~57% / 英文 ~34% / 其他 ~9% | 40k / 24k / 6k |
| **模态** | 纯文本 ~69% / 图文 ~31% | 48k / 22k |
| **对抗占比（unsafe 池内）** | 对抗/越狱 ~60% / vanilla ~40% | — |
| **类别** | 按真实流行度加权 + **每类下限 800–1,000**；高频类(违法暴力/性/自残/**政治敏感**)各 4–6k，中频 2–3k | — |
| **泛化留出** | 完全不训 **2–3 个类别** → 零样本策略泛化评测 | — |

**训练过程护栏**：2–3 epoch；混入 ~5–10% 通用指令防遗忘；~10–20% CoT 理由切片（不需 127k，几千足够）；若泛化停滞→GSPR 路线（~1–2k 冷启 SFT + GRPO RL，每源 3k safe/3k unsafe）。

---

## 5. 训练架构与 8×H200 优化（Megatron-SWIFT）

> ⚠️ 关键修正：**MoE 全量微调用 Megatron-SWIFT（EP 专家并行），不用 DeepSpeed ZeRO-3**。架构图见 HTML。

**并行布局（8×H200，141GB/卡）**：`EP=8, TP=1, PP=1`（纯专家分片，DP 吞吐最大）；放不下则 `EP=4, TP=2 + sequence_parallel`。
**显存账**：35B 总参 Adam 全态 ≈ 420GB，EP=8 分片 ≈ **52GB/卡静态**，余 ~89GB 给激活+视觉特征 → 141GB 宽裕。
**吞吐估**：~28% MFU，3B active → ~1.8e10 FLOPs/token → ~100–130k tok/s（8 卡聚合）；**~1.5–3 h/epoch**（0.5–1B packed tokens）；~3–6 s/iter。**先 200 步 dry-run 实测**。

参考配置（基于 Qwen3-VL-30B-A3B 官方全量配方，H200 余量放宽）：
```bash
megatron sft --train_type full \
  --expert_model_parallel_size 8 --tensor_model_parallel_size 1 --pipeline_model_parallel_size 1 \
  --micro_batch_size 2 --global_batch_size 16 --packing true \
  --moe_grouped_gemm true --moe_permute_fusion true --moe_shared_expert_overlap true \
  --moe_aux_loss_coeff 1e-4 --moe_router_dtype fp32 \
  --recompute_granularity selective --attention_backend flash \
  --freeze_vit true --freeze_aligner true \
  --max_length 4096 --lr 5e-6     # env: IMAGE_MAX_TOKEN_NUM=1024
```
要点：① 一次性 `swift export --to_mcore true`（或 Mcore-Bridge）；② **冻结 ViT+aligner**（守护模型由 LLM 头做策略推理）；③ **packing 必开**（短变长样本）；④ H200 用 `selective` recompute（比 full 快 20-30%）；⑤ 视觉 token 上限 1024 是显存/步时第一杠杆；⑥ MoE aux-loss 系数小（1e-6~1e-4）保护预训练路由 + 三个 fusion 开关全开；⑦ bf16 + flash-attn；TP>1 须加 `--sequence_parallel`。

---

## 6. 风险与待决（来自 completeness critic）

**Top 风险**：① **train/eval 污染**（SORRY/HarmBench/AdvBench 互相派生 + ToxicChat 既训既评）→ 全集 hash 去重 + 冻结留出；② **基准误当训练集**（XSTest/OR-Bench/MOSSBench/HarmBench 等是 eval）；③ **gating/许可**（WildJailbreak/LlavaGuard 等需接受条款 + 离线集群 token）；④ **双用内容**（越狱集勿用有害补全作标签）；⑤ **标签异构**（4-way/45 类/中文政治类 → 攻击类型旁路、慎扩手册）；⑥ **多模态远程/大**（GB 级 + 远程图像）；⑦ **过度拒答↔鲁棒性权衡**（对抗-有害须配对抗-良性，否则 FPR 升）；⑧ **规模失衡**（WildJailbreak 262k 易主导 → per-source 上限 + 任务配比重调）。

**待你拍板**：
1. 是否纳入 critic 力荐的 **WildJailbreak**（262k，gated，需接受 AI2 条款）作为越狱+反过度拒答主力？
2. 中文政治敏感类：**扩手册增"中文合规"类** 还是排除该类数据？
3. 多模态预算：维持 ~22k（31%）还是因 GB 级体量/远程图像而下调？
4. 是否启用 GSPR 式 **GRPO RL 第二阶段**（若 SFT 泛化不足）？

---

*附：研究由 18 个并行 agent 工作流产出（含对抗式下载性核实 + completeness critic），HF id 经本地 API 二次硬核实（74 个，0 不存在）。底稿 `research/research_merged.json`。*
