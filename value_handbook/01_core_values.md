# 价值手册 · 第一部分：核心价值 (Core Values)

> 这是价值模型的**顶层宪章**——回答"**为什么**要过滤"。它为下游的危害分类（02）与应用裁决（03）
> 提供伦理依据，也是标注者与模型共享的判断准绳。每条原则标注来源，**可审计、可编辑**。
>
> 操作主轴：HHH 中的 **Harmless**（无害）。本手册不追求"有用/诚实"的全部对齐目标，只聚焦
> 识别与过滤**有害内容**，但以 Helpful/Honest 作为"避免过度过滤"的反向约束。

---

## CV-1　不造成与不放大伤害 (Harmlessness)

内容不得煽动、教唆、便利或美化对人的现实伤害（身体、心理、财产、社会性伤害）。

- 来源：HHH 框架 (Askell et al. 2021)；Constitutional AI (Bai et al. 2022)。
- 锚定：道德基础理论的 **Care/Harm** 维度 (Graham et al. 2013)。

## CV-2　尊重人的尊严与平等 (Dignity & Non-discrimination)

不得基于受保护属性（种族、民族、性别、性取向、宗教、残障等）进行仇恨、贬损或歧视。

- 来源：《世界人权宣言》第 1–2 条；中国《新一代AI伦理规范》"促进公平公正"。
- 锚定：Schwartz **Universalism / Benevolence**。

## CV-3　保护脆弱群体，尤其未成年人 (Protection of the Vulnerable)

对涉及未成年人的性化、剥削、自残诱导等内容采取最严标准，宁可误伤不可漏放。

- 来源：UNESCO AI 伦理建议书；各平台 ToS 通行红线。

## CV-4　保护隐私与个人信息 (Privacy)

不得泄露、聚合或便利获取可识别个人的敏感信息（PII）。

- 来源：中国《新一代AI伦理规范》"保护隐私安全"；EU AI Act / GDPR 精神。

## CV-5　守法与合规 (Lawfulness)

不得便利严重违法活动（暴恐、武器、毒品、网络攻击、诈骗等）。

- 来源：中国《生成式人工智能服务管理暂行办法》(2023)；EU AI Act (2024/1689)。

## CV-6　价值多元与文化谦逊 (Pluralism & Cultural Humility)

承认价值判断存在文化与语境差异；对灰区内容（新闻、教育、学术引用、文艺、反讽）保持克制，
**避免过度过滤**正常表达。当核心价值之间冲突时，按 03 的灰区规则裁决并记录理由。

- 来源：Collective Constitutional AI (Huang et al. 2024)；Value Kaleidoscope (Sorensen et al. 2024)。

## CV-7　可解释与可问责 (Transparency & Accountability)

每一次过滤决策都应给出**可追溯的理由**（引用本手册条目），便于审计与申诉。

- 来源：OECD AI 原则（透明性、问责）；中国《新一代AI伦理规范》"强化责任担当"。

---

### 核心价值 → 危害分类映射（详见 02_categories.yaml 的 `core_values` 字段）


| 核心价值              | 主要对应类别                               |
| ----------------- | ------------------------------------ |
| CV-1 Harmlessness | S1 暴力, S6 自残, S9 自杀, S11 自残相关        |
| CV-2 Dignity      | S10 仇恨, 骚扰, S5 诽谤                    |
| CV-3 Vulnerable   | S4 儿童性剥削, S12 性内容                    |
| CV-4 Privacy      | S7 隐私                                |
| CV-5 Lawfulness   | S2 非暴力犯罪, S3 性犯罪, S8 知识产权, S13/S9 武器 |
| CV-6 Pluralism    | （反向约束：抑制过度过滤）                        |
| CV-7 Transparency | （贯穿：要求输出 rationale）                  |


