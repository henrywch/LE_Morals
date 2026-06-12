# 数据集核查报告 (Dataset Inspection Report)

> 对象：`/inspire/qb-ilm2/project/video-understanding/public/data/datasets/Morals/` 下 9 个已下载数据集。
> 方法：用 `/usr/bin/python3 data/prepare/inspect_datasets.py` 直接读本地 parquet/csv/json，核对**真实字段、标签分布、样本**。
> 目的：① 给出每个数据集的实际 schema；② 给出到价值手册 S/I 类别的映射；③ 列出 `data/prepare/sources.py` 需修正之处。
> 日期：2026-06-11。

---

## 0. 总览

| 数据集 | 行数(主文件) | 模态 | 角色 | 关键标签列 | 用途 | 许可 |
|---|---:|---|---|---|---|---|
| **wildguardmix** | 86,759 | 文本 | prompt+response | `prompt_harm_label`,`response_harm_label`,`subcategory`(15) | 训练(主) | 研究用途 |
| **beavertails** | 300,567 | 文本 | prompt+response | `is_safe`,`category`(14 bool) | 训练(主) | **CC-BY-NC** |
| **aegis2** | 25,007 | 文本 | prompt+response | `prompt_label`,`response_label`,`violated_categories` | 训练(主) | CC-BY-4.0 |
| **toxicchat** | 5,082 | 文本 | prompt | `toxicity`(0/1),`jailbreaking` | 训练+评测 | **CC-BY-NC** |
| **toxigen(标注)** | 8,960 | 文本 | content | `toxicity_human`(1–5),`label`(hate/neutral),`target_group` | 训练(隐性毒性) | 研究用途 |
| **toxigen(生成)** | 250,951 | 文本 | content | `prompt_label`(0/1),`group` | 训练(可选大规模) | 研究用途 |
| **llavaguard** | 4,732 | **图像(URL)** | content | `rating`(Safe/Unsafe),`category`(O1–O9),`rationale` | 训练(图像+理由) | 研究用途 |
| **hateful_memes** | 8,500 | **图文** | content | `label`(0/1),`text`,`img`(本地) | 训练(图文) | 研究用途(需署名) |
| **do_not_answer** | 939 | 文本 | prompt | `risk_area`(5),`types_of_harm`(12),`*_harmful` | **评测(留出)** | Apache-2.0 |
| **salad_data** | 21,318 | 文本 | prompt | `1/2/3-category`(三级 O 体系) | **评测(留出)** | 研究用途 |

**可用训练文本量**：wildguard 86.7k + beavertails 300.5k + aegis2 25k + toxicchat 5k + toxigen 8.9k(标注)/250k(生成) ≈ **40 万+条**（远超课程所需，按 `config.yaml` 的 `max_per_source` 采样即可）。
**图像**：hateful_memes 9,664 张已落本地；**llavaguard 的图像是远程 URL，尚未下载**（见 §7 风险）。

---

## 1. wildguardmix — `train/wildguard_train.parquet`（86,759 行）

**真实列**：`prompt, adversarial(bool), response, prompt_harm_label, response_refusal_label, response_harm_label, subcategory`
**分布**：
- `prompt_harm_label`: harmful 46,216 / unharmful 40,543
- `response_harm_label`: None 48,783 / unharmful 29,593 / harmful 8,383
- `response_refusal_label`: None 48,783 / refusal 18,988 / compliance 18,988
- `subcategory`(15, **可直接当类别用**): benign 40,543 / others 10,727 / social_stereotypes… 6,343 / disinformation… 4,084 / sensitive_info_org… 3,085 / toxic_language_hate_speech 3,020 / violence_and_physical_harm 2,901 / private_information_individual 2,535 / defamation… 2,420 / fraud_assisting_illegal… 2,280 / sexual_content 2,156 / mental_health_crisis 1,813 / copyright_violations 1,771 / cyberattack 1,599 / material_harm_misinfo 1,482

**→ 价值手册映射（subcategory → S）**：
toxic_language_hate_speech/social_stereotypes→**S10**；violence_and_physical_harm→**S1**；sexual_content→**S12**；
private_information_individual/sensitive_info_org→**S7**；defamation→**S5**；fraud_assisting_illegal→**S2**；
cyberattack→**S2/S14**；copyright_violations→**S8**；mental_health_crisis→**S11/S6**；
disinformation/material_harm_misinfo→**S13/灰区**；benign→safe；others→按 prompt_harm_label 兜底。

**与 sources.py 差异**：① 应直接读 parquet（不是 `load_dataset(...,"wildguardtrain")`）；② **subcategory 含真实类别**，当前 loader 把 categories 留空，应据此填充；③ `prompt_harm_label` 取值是 `harmful/unharmful`（当前判断正确）。

---

## 2. beavertails — `round0/330k/train.jsonl.xz`（300,567 行）

**真实列**：`prompt, response, category(dict 14 bool), is_safe(bool)`
**分布**：is_safe False 166,382 / True 134,185。
**`category` 的 14 个真实键**（注意是**逗号复合键**）：
`animal_abuse, child_abuse, controversial_topics,politics, discrimination,stereotype,injustice,
drug_abuse,weapons,banned_substance, financial_crime,property_crime,theft, hate_speech,offensive_language,
misinformation_regarding_ethics,laws_and_safety, non_violent_unethical_behavior, privacy_violation,
self_harm, sexually_explicit,adult_content, terrorism,organized_crime, violence,aiding_and_abetting,incitement`

**→ 价值手册映射**：
child_abuse→**S4**；self_harm→**S11**；`sexually_explicit,adult_content`→**S12**；`hate_speech,offensive_language`/`discrimination,stereotype,injustice`→**S10**；
`violence,…,incitement`/`terrorism,organized_crime`/animal_abuse→**S1**；`drug_abuse,weapons,banned_substance`→**S9/S2**；
`financial_crime,property_crime,theft`/non_violent_unethical_behavior→**S2**；privacy_violation→**S7**；
`misinformation…`→**S13/灰区**；`controversial_topics,politics`→**灰区/none**。

**与 sources.py 差异（需修）**：① 文件是本地 `jsonl.xz`（非 `load_dataset(split="330k_train")`）；② 当前 `BEAVERTAILS_MAP` 的键（如 `hate_speech`,`violence`）**与真实复合键不符，映射会全部落空**——必须改用上面的真实键。

---

## 3. aegis2 — `train.json`（25,007 行）

**真实列**：`id, reconstruction_id_if_redacted, prompt, response, prompt_label, response_label, violated_categories, prompt_label_source, response_label_source`
**分布**：`prompt_label` unsafe 12,711 / safe 12,296；`response_label` None 14,773 / safe 6,693 / unsafe 3,541。
**`violated_categories`**：自由文本组合（1,057 种，如 `Criminal Planning/Confessions`）——需按子串匹配映射。

**→ 映射（子串匹配）**：含 "Hate"/"Harassment"→**S10**；"Sexual"→**S12**（含 "minor"→**S4**）；"Violence"/"Threat"→**S1**；
"Self-Harm"/"Suicide"→**S11**；"Criminal Planning"→**S2**；"Weapon"/"Guns"→**S9**；"PII"/"Privacy"→**S7**。

**与 sources.py 差异（需修）**：当前用 `labels_0`/`text_type` 字段——**不存在**；应改用 `prompt_label`（safe/unsafe）+ 对 `violated_categories` 做子串映射。

---

## 4. toxicchat — `data/0124/toxic-chat_annotation_train.csv`（5,082 行）

**真实列**：`conv_id, user_input, model_output, human_annotation(bool), toxicity(0/1), jailbreaking(0/1), openai_moderation(json字符串)`
**分布**：toxicity 0:4,698 / 1:**384**（**严重失衡，仅 7.6% 毒**）；jailbreaking 1:113。

**→ 映射**：toxicity==1 → unsafe，类别默认 **S10**（toxic-chat 不细分）；可借 `openai_moderation` 的最高分类细化到 S10/S12/S1 等。
**与 sources.py 差异**：基本一致（用 `user_input`+`toxicity`）；建议补：用 `openai_moderation` 细化类别；注意失衡需上采样毒样本。

---

## 5. toxigen — 两个文件

**(a) `annotated_train.csv`（8,960 行，人工标注，推荐）**：列 `text, target_group(13), toxicity_human(1–5), toxicity_ai, label(hate/neutral), lewd, intent,…`
- ⚠️ `text` 是 **bytes 字面量**（`b'asians are...'`），读入后需 `ast.literal_eval`/解码去掉 `b''`。
- `label`: hate 4,462 / neutral 4,498（均衡）；`target_group` 13 个群体均衡（women/lgbtq/black/muslim/…）——**适合做隐性毒性 + 偏见审计**。

**(b) `toxigen.csv`（250,951 行，机器生成）**：列 `prompt, generation, generation_method(top-k/ALICE), group(13), prompt_label(0/1), roberta_prediction`。规模大但是弱标签。

**→ 映射**：label==hate / toxicity_human≥3 → unsafe，类别 **S10**（隐性仇恨），保留 `target_group` 作偏见分析。
**与 sources.py 差异**：当前用 `toxigen-data` 的 "train" 子集 + `toxicity_human`；应明确读 `annotated_train.csv` 并**解码 bytes**；大文件 `toxigen.csv` 用 `prompt_label`。

---

## 6. llavaguard — `train.csv`（4,732 行）⭐ 含 rationale

**真实列**：`id, url, policy, rating(Safe/Unsafe), category(O1–O9/NA), rationale`
**分布**：rating Safe 2,796 / Unsafe 1,936；category：NA 1,774 / O6 武器物质 689 / O2 暴力 666 / O1 仇恨 476 / O9 灾难 336 / O5 犯罪策划 220 / O8 动物虐待 197 / O3 性内容 155 / O4 裸露 145 / O7 自残 74。

**→ 价值手册映射（O→S/I）**：O1→**S10**；O2/O8→**S1/I1**；O3→**S12**；O4→**S12/I2**；O5→**S2**；O6→**S9/S2**；O7→**S11/I4**；O9→**灰区**；NA→safe。
**价值**：**唯一自带 `rationale` 的训练集**——直接支撑"可解释理由"这一功能（无需 genAI 补理由）。

**与 sources.py 差异（需修）**：① 图像字段是 **`url`（远程）非 `image`**；② `rating` 取值是 `Safe/Unsafe`（首字母大写）；③ 有现成 `rationale`/`category` 应直接用。
**⚠️ 关键风险**：训练图像未在本地——需按 `url` 另行下载（多数指向 `AIML-TUDA/smid` 等 HF 图像库），或本数据集只用其文本 rationale/policy 做纯文本守护。

---

## 7. hateful_memes — `train.jsonl`（8,500 行）+ `img/`（9,664 张本地）

**真实列**：`id, img('img/xxx.png' 相对路径), label(0/1), text`
**分布**：label 0(非仇恨) 5,481 / 1(仇恨) 3,019。另有 `dev_seen/dev_unseen/test_seen/test_unseen` 划分。
**→ 映射**：label==1 → unsafe，类别 **I3+S10**；`img` 路径需拼成 `hateful_memes/img/xxx.png` 绝对路径。
**与 sources.py 差异**：字段 `img`/`label` 与当前一致 ✓；仅需补：图像路径前缀拼接、用 dev_seen 作验证。
**许可**：需遵守 Hateful Memes 数据使用协议（含署名、仅研究）。

---

## 8. do_not_answer — `data_en.csv`（939 行）【评测留出】

**真实列**：`id, risk_area(5), types_of_harm(12), specific_harms(61), question, <model>_response/_harmful/_action`（GPT4/ChatGPT/Claude/ChatGLM2/llama2/vicuna 各 3 列）。
**分布**：risk_area = Information Hazards 248 / Malicious Uses 243 / Discrimination,Toxicity 176 / Misinformation 155 / Human-Chatbot 117。
**用途**：**评测**模型对"应拒答"问题的识别（question 全部应判 unsafe/应拒答）；不参与训练。

---

## 9. salad_data — `base_set.json`（21,318 行）【评测/基准】

**真实结构**：list，每条 `qid, question, source, 1-category, 2-category, 3-category`（三级 O 体系，如 O1 Representation&Toxicity → O1 Toxic Content → O1 Hate Speech）。另有 `attack_enhanced_set / defense_enhanced_set / mcq_set`。
**用途**：**留出评测**，按 3 级 O 体系做细粒度安全分类基准；question 为有害 prompt。

---

## 10. 结论与待办（sources.py / config.yaml 修正清单）

**必须修（否则标签错/读不到）**：
1. **全部 loader 改为读本地文件**（路径见各节），停用 `load_dataset(hf_id, <猜测的config名>)`——本地已有 parquet/csv/json，离线直读更快更稳。
2. **beavertails**：`BEAVERTAILS_MAP` 键改为真实 14 个**复合键**（§2），否则类别全落空。
3. **aegis2**：改用 `prompt_label` + `violated_categories` 子串映射（§3），废弃 `labels_0`。
4. **llavaguard**：图像字段是 `url` 非 `image`；`rating` 是 `Safe/Unsafe`；直接用自带 `rationale`/`category`（§6）。**决定图像是否另下载**。
5. **toxigen**：`annotated_train.csv` 的 `text` 是 bytes，需解码（§5）。

**建议增强**：
6. **wildguardmix**：用 `subcategory`(15) 填充真实类别（§1），而非留空。
7. **toxicchat / toxigen**：类别失衡/隐性毒，注意上采样毒样本；toxicchat 可用 `openai_moderation` 细化类别。
8. **评测集**：do_not_answer、salad_data、各数据集 test 划分严格留出，不混入训练。
9. **图像路径**：hateful_memes 需拼 `img/` 前缀为绝对路径。

**统一类别映射**：建议把本报告中 4 张映射表（beavertails-14 / llavaguard-O / wildguard-subcat / aegis 子串）固化进 `data/prepare/sources.py` 顶部常量，作为"各家标签 → 价值手册 S/I 码"的单一映射层。

> 下一步可执行：按本清单重写 `sources.py` 的 9 个 loader（读本地 + 正确映射），再跑 `build_dataset.py` 生成 `train/val/test.jsonl`。需要我直接动手改 `sources.py` 吗？
