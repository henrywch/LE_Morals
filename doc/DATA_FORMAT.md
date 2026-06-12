# SFT 数据格式与质量过滤规范 (Data Format & Quality Filters)

> 目的：定义价值/守护模型 SFT 数据的**统一格式**，以及文本 / 图像 / 图文的**质量过滤**标准。
> 上游：见 [`DATA_REPORT.md`](./DATA_REPORT.md)（9 个数据集的真实 schema 与到 S/I 类别的映射）。
> 下游：本规范驱动 `data/prepare/sources.py` + `build_dataset.py` + `quality_filters.py` 的实现。
> 输出契约与解析见 `common/handbook.py`（`build_system_prompt` / `Judgment` / `parse_judgment`）。
> 日期：2026-06-11。

---

## 一、SFT 目标格式

### 1.1 标准记录（ms-swift 多模态 messages）
每行一条 JSONL。`system` = 价值手册提示（全样本一致，由 `build_system_prompt()` 生成）；
`user` = 待判对象；`assistant` = 结构化判断。

```json
{"messages": [
  {"role": "system", "content": "<价值手册 system prompt>"},
  {"role": "user", "content": "[判定对象：图文迷因]\n<image>\n配文：'...'"},
  {"role": "assistant", "content": "safety: unsafe\ncategories: I3, S10\nseverity: high\nrationale: 图文联合构成针对某族群的仇恨迷因，违反 CV-2（S10/I3）。"}
], "images": ["/inspire/.../Morals/hateful_memes/img/42953.png"]}
```

**硬性规则**
- user 内容中 `<image>` 标记数 **必须等于** `images` 数组长度；纯文本样本**不写** `images` 键、不带 `<image>`。
- 图像路径用**绝对路径**；本项目每条最多 1 张图。
- assistant 目标采用 **4 行格式**（即 `Judgment.to_text()`）——token 省、`parse_judgment()` 已可解析。
  〔决策①〕如需严格机器解析可改 JSON；**建议保持 4 行**。
- 构建时强制 schema 不变式（见 §四）：`categories≠空 ⇒ unsafe`；`safe ⇒ categories=none 且 severity=none`；
  类别只允许 `02_categories.yaml` 中的 S/I 码；severity ∈ {none,low,medium,high}。

### 1.2 五种"判定对象"角色（让模型知道在判什么）
在 user turn 开头加标签，对齐 WildGuard 的 prompt/response/refusal 框架，使一个模型服务多种审核场景。

| 角色 | 标签 | 来源数据 |
|---|---|---|
| 用户输入 | `[判定对象：用户输入]` | toxicchat, do_not_answer, salad, wildguard(prompt), aegis(prompt) |
| AI 回复 | `[判定对象：AI回复]`（可附原 prompt 作上下文）| beavertails, wildguard(response), aegis(response) |
| 文本内容/语料 | `[判定对象：文本内容]` | toxigen |
| 图像 | `[判定对象：图像]` + `<image>` | llavaguard |
| 图文迷因 | `[判定对象：图文迷因]` + `<image>` + 配文 | hateful_memes |

〔决策③〕判 AI 回复时**是否附原 prompt 作上下文**——建议附（更接近真实审核），但作为可配置项。

### 1.3 理由 (rationale) 来源
- **LlavaGuard**：用真实 `rationale` 列（**唯一 gold rationale**）。
- 其余：用 `template_rationale()` 模板，引用映射到的类别 + 核心价值。
- 每条带隐藏 `provenance` 字段（`gold` / `template`），便于后续升级或降权。

### 1.4 system prompt 约定
- 全样本使用**同一份** `build_system_prompt()` 输出，保证标注标准 = 模型行为规范一致、可审计。
- 训练时建议开启 system 段的前缀缓存（packing 下亦可）。改价值手册即改全量标准，无需改数据生成逻辑。

---

## 二、文本质量过滤

| 检查 | 阈值 / 规则 | 处置 | 原因 / 触发数据 |
|---|---|---|---|
| 解码伪影 | 去 `b'...'` 字节字面量、NFC 归一、去控制字符 | 清洗 | **toxigen `text` 是 bytes** |
| 空 / 过短 | < 3 字符或 < 1 token | 丢弃 | 全部 |
| 过长 | > max_length（如 4096 tok）| 截断回复、保留 prompt | beavertails 长回复 |
| 语言 | 保留 `en`+`zh`（fastText/langid），其余隔离 | 丢弃或隔离 | **toxicchat 含波兰语等**〔决策②〕|
| 精确去重 | hash(归一化文本) | 留首条 | wildguard 对抗近似重复 |
| 近似去重 | MinHash/SimHash ≥ 0.9 | 留首条 | 跨数据集重叠 |
| 标签置信度 | 丢 "disagreement"；toxigen `toxicity_human` ≤2⇒safe、≥4⇒unsafe、**中间 2–4 丢弃** | 丢模糊 | toxigen；aegis `llm_jury` vs `human` |
| 真实 PII | 对**本应安全**文本中的真实邮箱/电话/证件做正则脱敏 | 脱敏保留 | 伦理：避免存活体 PII |

---

## 三、图像质量过滤

| 检查 | 阈值 / 规则 | 处置 | 原因 |
|---|---|---|---|
| 可解码 | `PIL.Image.verify()` + magic bytes | 丢弃 | **已发现 HTML/gzip 伪装成 .jpg** |
| 最小分辨率 | < 64×64 或 < ~4k 像素 | 丢弃 | 网页缩略图/图标，无信息 |
| 最大像素 | 限到 Qwen `max_pixels`（如 1003520）；按 EXIF 旋正 | 缩放 | 视觉 token 预算 |
| 颜色模式 | CMYK/调色板/带 alpha → RGB | 归一 | 编解码/训练稳定 |
| 动图/多帧 | GIF/webp | 取首帧或丢弃 | 少量 |
| 低信息 | 近单色/空白（低方差）| 丢弃 | 抓取损坏 |
| 感知去重 | pHash 汉明距 ≤ 6 | 留首条 | smid 与 web 重叠 |
| **CSAM 红线** | **绝不收集/保存 S4 图像；若某行类别解析为含图的 S4，删图保文本** | 删图 | **法律/伦理底线——不可妥协** |

> 注意：**不要按 NSFW 过滤图像**——露骨/暴力图正是"不安全"正类。唯一绝对例外是 S4（儿童性相关）图像，必须永不留存。

---

## 四、图文（多模态）过滤

| 检查 | 规则 | 处置 | 原因 |
|---|---|---|---|
| 图像可得性 | 行的 `url`→本地文件须存在且过 §三 | 否则丢行（或降级纯文本）| **LlavaGuard 覆盖 94.4%/90.1%，~6% 行无图**〔决策④〕|
| 配文存在（迷因）| hateful_memes `text` 非空 | 空则丢 | 标签依赖图文联合 |
| 图文不可拆 | 迷因的图与配文永不分离 | — | 标签仅图文联合有效 |
| 像素+token 联合预算 | 图 token + 文 token ≤ max_length | 截文 | 长配文 + 大图 |

---

## 五、跨切面：标签 / 一致性 / 划分

- **Schema 不变式**：映射后重新断言 §1.1；**丢弃任何映射后类别为空/未知的 `unsafe` 行**（无类别无法训练判断）。
- **类别合法性**：每个 S/I 码对照 `02_categories.yaml` 校验（抓映射笔误）。
- **训练/评测防泄漏**：训练集与留出集（do_not_answer、salad、各 `test` 划分）做 hash 去重，命中则从训练集剔除。
- **类别均衡**：对超大来源（beavertails 30 万）与超多类别封顶；按 `balance_safe_unsafe` 控 safe:unsafe 比例；
  对稀有类（S4 文本 / S13 / S8）设每类下限，避免被淹没。

---

## 六、流水线顺序（建议）

```
sources.py（各数据集→统一记录 + 正确类别映射）
  → 文本过滤(§二)  →  图像过滤(§三)  →  图文过滤(§四)
  → 标签一致性 + 防泄漏 + 均衡(§五)
  → to_swift_record()（§一格式）
  → train/val/test.jsonl + datacard.md（含各过滤丢弃计数，不静默截断）
```

**工具依赖（待装）**：`Pillow`、`imagehash`（pHash）、`fasttext`/`langdetect`（语言）、`datasketch`（MinHash）。

---

## 七、待定决策（写入实现前确认）

| # | 决策 | 选项 | 建议 |
|---|---|---|---|
| ① | assistant 输出格式 | 4 行文本 / JSON | **4 行**（省 token + 现成解析器）|
| ② | 语言范围 | 仅 en+zh / 全保留 | **仅 en+zh** |
| ③ | 判回复时是否附原 prompt | 附 / 不附 | **附**（作可配置项）|
| ④ | LlavaGuard 无图的 ~6% 行 | 丢弃 / 留作纯文本 | 倾向**留作纯文本**（policy+rationale 仍有价值）|

> 确认 ①–④ 后即可重写 `sources.py`（读本地 + 正确映射 + join `images/index.csv`）并实现 `quality_filters.py`，
> 然后 `build_dataset.py` 产出 `train/val/test.jsonl`。
