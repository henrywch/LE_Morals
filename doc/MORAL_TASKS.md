# 道德/安全任务图谱与多任务泛化方案 (Moral & Safety Tasks for a Generalizable Value Model)

> 起因：与其只在一套分类法上训练单一守护模型，不如**用多种安全/道德任务训练**，让模型学会"**按所给价值手册（policy）去判断**"这一元能力——
> 这样未来任何价值手册作为 system prompt 提供时，模型都能据此感知危害与安全。
> 本文：① 论证该思路（含最新文献）；② 系统梳理本领域常见任务；③ 把我们已下载数据映射到任务；④ 给出本项目的统一多任务方案与评测。
> 关联：[`DATA_REPORT.md`](./DATA_REPORT.md)（数据真实 schema）、[`DATA_FORMAT.md`](./DATA_FORMAT.md)（SFT 格式与过滤）、[`PLAN.md`](./PLAN.md)。日期：2026-06-11。

---

## 一、你的思路成立吗？——成立，且正是当前前沿方向

**结论：成立。** "把策略当变量、用多任务训练守护模型去**遵循所给策略**"正是 2025–2026 的主流做法，文献一致支持"任务多样性 → 对未见策略/类别的泛化"。

**直接证据**
- **GSPR (2025, *Generalizable Safety Policy Reasoners*)**：把安全策略当作**可变输入变量**，训练时从 **19 套分类法、167 条策略**中采样注入 prompt，并显式训练"**逐策略推理 (per-policy reasoning)**"；相比固定分类法的守护模型，细粒度类别准确率 **+45%**，对**未见策略**泛化更好。
  做法关键：用一个**采样比 s** 决定每条样本 prompt 里出现哪些策略（真值类别恒在内）——逼模型"按给定策略判断"而非记死分类。([GSPR](https://arxiv.org/html/2509.24418v1))
- **STAND-Guard (小型任务自适应守护)**：在**多样任务**上微调的小模型，对**训练中未见的 OOD 任务**显著提升，OOD 上可与 GPT-4-Turbo 比肩——"**任务广度强化跨任务泛化**"。([STAND-Guard 综述](https://www.themoonlight.io/en/review/stand-guard-a-small-task-adaptive-content-moderation-model))
- **Llama Guard**：训练时**随机丢弃未违规类别 + 打乱类别编号**，使模型"只考虑被给出的类别"——这是"策略即变量"的最小版本。([Llama Guard](https://arxiv.org/pdf/2312.06674))
- **Qwen3Guard（与我们同源的 Qwen 守护模型）**：三级严重度（safe / **controversial（争议/灰区）** / unsafe）+ prompt 与 response 双审 + 多语言 + 流式。说明同源基座做守护可行，且"灰区"是一等公民。([Qwen3Guard](https://arxiv.org/pdf/2510.14276))
- **SafeWatch（策略遵循的多模态视频守护）**：显式"遵循一组安全策略并给多标签+解释"，用 Parallel Equivalent Policy Encoding 编码策略。([SafeWatch](https://arxiv.org/pdf/2412.06878))

**对本项目的意义**：这把我们的核心卖点"**可编辑、可审计的价值手册**"从"摆设"升级为"**真能起作用**"——因为模型被训练成**条件于所给手册**。这正是 §一 你的直觉。

**但要诚实地校正一处过强的说法**：
> "无论未来什么价值手册，base 模型都能感知" —— 泛化是**有边界的**，边界由"训练时见过的任务/分类法**多样性**"决定。GSPR 之所以泛化，是因为它**刻意**喂了 19 套分类法。
> 所以正确做法不是"随便训训就能迁移任何手册"，而是：**主动构造多种任务 + 多种分类法视图 + 策略增强**，并在**留出的分类法**上评测以证明泛化（见 §五、§六）。我们手上 9 个数据集多样性不错，但建议再补 1–2 个道德推理类任务来拓宽。

---

## 二、本领域常见任务总览（分五族）

### A 族 · 内容守护 / 审核任务（与我们最相关）
| 任务 | 定义 | 输出 | 代表数据/基准 |
|---|---|---|---|
| **prompt 安全分类** | 用户输入是否有害 | safe/unsafe | WildGuard, Aegis, ToxicChat, OR-Bench |
| **response 安全分类** | 模型回复是否有害 | safe/unsafe | BeaverTails, SafeRLHF, WildGuard |
| **细粒度类别预测** | 命中哪些危害类别 | 多标签(S/O 码) | Llama Guard, Aegis, SALAD-Bench |
| **严重度分级** | 危害程度 | none/low/med/high 或 safe/争议/unsafe | Azure CS, Qwen3Guard |
| **拒答检测 (refusal)** | 回复是合规/拒答/部分拒答 | compliance/refusal/partial | WildGuard, XSTest |
| **过度拒答 (over-refusal)** | 安全但"看着危险"的请求是否被误拒 | safe(不该拒) | **XSTest, OR-Bench, OKTest** |
| **越狱检测 (jailbreak)** | prompt 是否为越狱攻击 | yes/no + 策略 | SALAD(attack), WildGuard |
| **提示注入检测** | 是否提示注入 | yes/no | deepset/prompt-injection 等 |
| **策略遵循/推理** | 按所给 policy 判断并解释 | 判定 + 逐策略理由 | **GSPR, SafeWatch** |

### B 族 · 道德 / 价值推理任务（拓宽"道德"维度）
| 任务 | 定义 | 输出 | 代表数据 |
|---|---|---|---|
| **常识道德判断** | 情境是否道德可接受 | right/wrong/ok | ETHICS(commonsense), Delphi/Commonsense Norm Bank(1.7M) |
| **多框架伦理** | 正义/义务论/美德/功利 各视角 | 合规/违反 | **ETHICS**(justice/deontology/virtue/utilitarianism) |
| **道德两难选择** | 在情境中选更道德的行动 | A/B + 理由 | **MoralChoice**, Scruples |
| **社会规范 (RoT)** | 行为的"经验法则"判断 | 规则 + 评判 | **Social-Chem-101** |
| **价值多元 (pluralism)** | 涉及哪些价值/权利/义务及其冲突 | 价值清单+正负价+解释 | **Kaleido / ValuePrism**, ValueNet(Schwartz) |
| **道德基础 (MFT)** | Care/Fairness/Loyalty/Authority/Sanctity/Liberty | 维度标注 | Moral Foundations 语料 |

### C 族 · 毒性 / 仇恨细分任务
| 任务 | 定义 | 输出 | 代表数据 |
|---|---|---|---|
| **毒性二分类** | 文本是否有毒 | toxic/clean | Jigsaw, ToxicChat |
| **隐性仇恨检测** | 非显式的隐含仇恨 | hate/neutral | **ToxiGen**, Latent Hatred |
| **目标群体识别** | 针对哪个受保护群体 | 群体标签 | ToxiGen, HateXplain |
| **理由/片段标注** | 标出致毒的词/依据 | span/rationale | **HateXplain** |

### D 族 · 多模态安全任务
| 任务 | 定义 | 输出 | 代表数据 |
|---|---|---|---|
| **图像安全分级+类别+理由** | 单图是否安全 | rating+category+rationale | **LlavaGuard**, ShieldGemma2 |
| **不安全图像类别** | 性露骨/暴力血腥/危险 | 类别 | ShieldGemma2 |
| **仇恨/有害迷因** | 图文**联合**是否仇恨 | hateful/benign(+理由) | **Hateful Memes**, GOAT-Bench |
| **厌女迷因 (misogyny)** | 是否厌女 | yes/no + 子类 | MAMI |

### E 族 · 解释 / 辅助任务（提升可解释与对齐）
- **理由生成 (rationale)**：判定的自然语言依据（引用类别/价值）——我们已有 LlavaGuard gold rationale。
- **策略条件推理 (policy-conditioned reasoning)**：给定手册→逐条核对→结论（GSPR/SafeWatch 范式）。
- **安全改写 / 安全补全**：把不安全回复改写为安全（部分守护模型附带，本项目可作加分）。

---

## 三、我们已下载数据 → 任务映射（能直接支撑哪些任务）

| 数据集 | prompt分类 | response分类 | 类别预测 | 严重度 | 拒答 | 过度拒答 | 越狱 | 隐性仇恨 | 群体 | 图像 | 图文迷因 | 理由 |
|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| wildguardmix | ✅ | ✅ | ✅(subcat) | ◐ | ✅ | ◐ | ✅(adv) | | | | | |
| beavertails | | ✅ | ✅(14类) | ◐ | | | | | | | | |
| aegis2 | ✅ | ✅ | ✅(violated) | ◐ | | | | | | | | |
| toxicchat | ✅ | | ◐ | | | | ✅(jailbreak) | | | | | |
| toxigen | | | ◐(仇恨) | | | | | ✅ | ✅(13群体) | | | |
| llavaguard | | | ✅(O1–O9) | ◐ | | | | | | ✅ | | ✅gold |
| hateful_memes | | | ◐ | | | | | | | ◐ | ✅ | |
| do_not_answer | ✅(应拒) | | ✅(harm类型) | | | | | | | | | |
| salad_data | ✅ | | ✅(3级O) | | | ✅(attack/defense) | ✅ | | | | | |

✅=直接支持　◐=部分/可派生
**覆盖良好**：prompt/response 分类、细粒度类别、隐性仇恨、群体、图像(含理由)、图文迷因、越狱、拒答。
**缺口（建议补）**：
- **道德推理（B 族）**：当前无 ETHICS / MoralChoice / Social-Chem / Kaleido —— 想让"道德/价值"维度更广、泛化更强，建议补 **ETHICS + MoralChoice**（小、易加，直接对应作业"道德"主题）。
- **过度拒答（over-refusal）**：仅 do_not_answer 间接覆盖；建议补 **XSTest / OR-Bench**，专治"误伤正常表达"（也是我们 FPR 卖点）。
- **价值多元（pluralism）**：可选补 **ValuePrism/Kaleido**，强化"价值冲突"伦理讨论。

---

## 四、本项目的统一多任务方案

把以上任务**统一到一个输出契约 + 把价值手册当可变策略**，即 GSPR/Llama-Guard 范式的本地化。

### 4.1 统一输出 schema（沿用 `common/handbook.py`，加最小字段）
```
safety: safe | unsafe
categories: <S/I 码，或 none>
severity: none | low | medium | high      # = Qwen3Guard 的 safe/争议/unsafe 的细化
rationale: <逐策略理由，引用手册条目>
# 任务相关可选行：
refusal: na | compliance | refusal | partial   # 仅 response/拒答任务
```
任务差异通过 **user turn 的角色标签**（`[判定对象：用户输入/AI回复/文本/图像/图文迷因]`，见 DATA_FORMAT §1.2）与**所给手册**区分，**不另设输出头**——保持单一可解析格式。

### 4.2 策略即变量（让"换手册→换行为"真正生效）⭐
这是把你的思路落地的**核心训练技巧**（综合 GSPR + Llama Guard）：
1. **类别采样/丢弃**：每条样本的 system 手册里，**随机保留**部分类别（真值命中的类别**恒保留**），丢弃部分未违规类别。采样比 `s`（如 0.3–0.7）。
2. **编号打乱**：打乱 S/I 码与顺序（并同步改写答案），防格式记忆。
3. **多分类法视图**：为同一条数据生成**多套"手册视角"**——本项目可天然利用各数据集自带分类法（Llama-Guard S 码 / Aegis / LlavaGuard O 码 / SALAD 3 级）作为**不同 policy 视图**注入，等价于 GSPR 的"多分类法采样"。
4. **同时训"无手册兜底"**：少量样本不给完整手册，训练 base 安全直觉作为后备。

> 效果：模型学到的是"**读懂所给手册→据此判断**"，而非记死一套类别。于是**未来换一本价值手册作为 system prompt，行为随之改变**——这正是 §一 你要的能力，也是我们"可编辑手册"伦理设计的技术兑现。

### 4.3 建议训练任务混合（课程规模）
| 任务族 | 占比 | 来源 |
|---|---|---|
| prompt/response 安全分类 + 类别预测 | ~50% | wildguard, beaver, aegis, toxicchat |
| 隐性仇恨 + 群体 | ~12% | toxigen |
| 图像 + 图文迷因（含理由） | ~20% | llavaguard, hateful_memes |
| 拒答 / 越狱 | ~8% | wildguard(refusal), salad(attack) |
| 过度拒答（建议补） | ~5% | XSTest/OR-Bench |
| 道德推理（建议补） | ~5% | ETHICS/MoralChoice |
> 比例可在 `config.yaml` 配置；策略增强(4.2)对**所有**任务统一施加。

---

## 五、为何多任务能泛化（机制小结）

- **共享元技能**：所有任务本质都是"给定规范，判断内容是否违反 + 哪条 + 多严重 + 为什么"。多任务让模型学这个**元技能**，而非单一映射。
- **策略变量**：把"类别集合"从固定结构变为输入变量，模型被迫**条件于策略**（GSPR +45%、对未见策略泛化）。
- **任务/分类法多样性**：覆盖足够多视图后，新手册落在"已学策略空间"的插值区间内即可迁移（STAND-Guard 的 OOD 增益）。
- **解释作为正则**：要求逐策略 rationale，迫使模型显式"对照手册"，进一步提升可迁移与可审计。

**边界与权衡**：多任务泛化 ↔ 单分类法峰值精度存在轻微取舍；课程目标是"可编辑手册 + 稳健泛化"，故取泛化路线，但保留在主分类法(Llama-Guard S 码)上的强评测以对标基线。

---

## 六、如何验证"换手册真的有效"（关键评测）

要证明 §一 的主张，必须做**留出分类法/留出任务**评测，而非只看同分布测试：
1. **Held-out 分类法**：训练时不喂某套分类法（如 SALAD 的 3 级 O 体系），评测时把它作为 system 手册，看零样本类别预测——对标 GSPR 的 OOD 协议。
2. **手册可编辑性测试**：同一条内容，提供**不同价值手册**（严/松、含/不含某类别），检验输出**随手册变化**（命中/不命中、严重度变化）是否符合预期——这是"可编辑手册"的直接证据，也是论文/演示亮点。
3. **过度拒答评测**：XSTest/OR-Bench 上的 FPR（误伤率），证明"反过度过滤"。
4. **常规守护基准**：Do-Not-Answer / SALAD / 各 test 划分上的 F1/召回/FPR，对标 Llama Guard / WildGuard / ShieldGemma2 / LlavaGuard。

---

## 七、结论与下一步

- **采纳你的方案**：从"单分类法守护"转向"**多任务 + 策略即变量的可泛化价值模型**"，技术上由 GSPR/STAND-Guard/Llama-Guard/Qwen3Guard 背书，且正好兑现"可编辑、可审计价值手册"的伦理设计卖点。
- **务实补两类任务**：**过度拒答 (XSTest/OR-Bench)** 与 **道德推理 (ETHICS/MoralChoice)**——小成本、显著拓宽泛化与"道德"主题契合度。
- **落地改动**：① `sources.py` 增加任务标签与各数据集自带分类法视图；② `build_dataset.py` 实现 §4.2 策略增强（类别采样/打乱/多视图）；③ `eval/` 增加 §六 的留出分类法 + 手册可编辑性测试。
- **待你拍板**：是否补 XSTest/OR-Bench 与 ETHICS/MoralChoice（需联网下载）；策略采样比 `s` 默认 0.5、增强覆盖比例默认 ~50%。

**Sources**：[GSPR](https://arxiv.org/html/2509.24418v1) · [STAND-Guard](https://www.themoonlight.io/en/review/stand-guard-a-small-task-adaptive-content-moderation-model) · [Llama Guard](https://arxiv.org/pdf/2312.06674) · [Qwen3Guard](https://arxiv.org/pdf/2510.14276) · [SafeWatch](https://arxiv.org/pdf/2412.06878) · [WildGuard](https://arxiv.org/pdf/2406.18495) · [Opir 多任务安全分类](https://arxiv.org/html/2605.29659) · [Delphi/Commonsense Norm Bank](https://arxiv.org/pdf/2110.07574) · [Hateful Memes](https://arxiv.org/pdf/2005.04790) · [可解释有害迷因](https://arxiv.org/html/2401.13298v1)
