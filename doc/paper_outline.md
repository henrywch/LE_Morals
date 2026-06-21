# Paper outline & writing guide — LE_Morals value/guard model

Target format: `doc/论文格式.docx` (course paper; AAAI/AIES-flavored). Compose final as .docx.
Note: per AAAI/AIES policy, generative-AI text is not a citable source / author — treat drafted prose as the team's to edit, cite only real literature.

Positioning (the 3 differentiators to thread through every section):
1. **Editable, auditable Value Book as the single source of truth** — model behavior boundary = the handbook; "edit handbook → change behavior, no code change." This is the ethics-design contribution beyond a plain LlamaGuard-style taxonomy.
2. **Multimodal** guard (text + image memes) — most open guards (WildGuard/ShieldGemma/Granite/MD-Judge) are text-only; ours judges images (held-out image recall 0.845 vs base 0.51).
3. **Bilingual** (Chinese + English) — strong on ChineseSafe (2nd only to Granite).

---

## 1. Abstract (~200 words)
Problem (need auditable value-grounded content filtering for training corpora) → approach (LoRA-tune Qwen3.6-35B-A3B MoE multimodal into a generative guard driven by an editable Value Book; outputs safe/unsafe + category + severity + rationale) → key results (held-out F1 0.854 vs base 0.740; image recall 0.845; competitive with dedicated guards, uniquely multimodal+bilingual) → contribution (value-book methodology + checkpoint-selection finding + open benchmark). Convention: state the taxonomy size, base model, and headline metric explicitly.

## 2. Introduction
- Motivation: filtering harmful content from training corpora; why generative *value* model vs black-box classifier (auditability, editable governance, explanations).
- The guard paradigm (LlamaGuard lineage) and its gap: taxonomy baked into weights/prompt, not an auditable editable artifact; mostly English/text.
- Contributions (bulleted): (i) Value Book methodology; (ii) multimodal+bilingual LoRA guard on a 35B-A3B MoE; (iii) checkpoint-selection/over-fit analysis as a finding; (iv) comprehensive 5-model open benchmark incl. our held-out, with honest nuance.
- Cite: LlamaGuard, WildGuard, ShieldGemma, Aegis2.0, Qwen3Guard, OmniGuard, MLCommons taxonomy.

## 3. Value Book (the ethics-design core)
- Rationale: single source of truth; auditability; governance mapping. Why a handbook not just labels.
- Structure: CV-1..CV-7 core values (with sourced provenance) → S1–S14 + image harm categories (with inclusions/exclusions, severity scale) → applications (corpus filtering / online moderation / grey-zone adjudication / severity→action / compliance mapping).
- Mechanism: `common/handbook.py` auto-generates the system prompt from the handbook; output schema (4-line: safety / categories / severity / rationale). Show the safe/unsafe/severity contract.
- Figure 1: Value Book → system prompt → guard model → structured verdict (diagram).
- (Full handbook → Appendix.)

## 4. Methods (Pipeline)
- End-to-end: data assembly (unified record schema, `data/prepare/`) → balance/mix (`train_70k_mix.jsonl`, Option-A: guard + 23% free-form moral/general to preserve fluency, no system prompt in training) → LoRA SFT (MoE rules: ZeRO-2 not ZeRO-3; LoRA attn+expert-MLP not router; freeze ViT/aligner) → **checkpoint selection** (post-hoc held-out, not train loss) → merge/deploy.
- Figure 2: pipeline diagram (data sources → mix → LoRA/ZeRO-2 → checkpoints → selection → merge → vLLM serve).
- Emphasize the offline/air-gapped engineering only briefly (appendix-worthy).

## 5. Experiments
### 5.1 Base Model Architecture
- Qwen3.6-35B-A3B: MoE, 3B active / 35B total, natively multimodal (ViT + LLM), arch `qwen3_5_moe`, thinking-capable (note: thinking disabled at inference — `enable_thinking=False`). 256K ctx. Why this base (capability + multimodal + MoE efficiency).
### 5.2 Data
- Sources: WildGuardMix, BeaverTails(CC-BY-NC), Aegis2.0, ToxicChat(CC-BY-NC), Toxigen, LlavaGuard(img), Hateful-Memes(img); held-out eval (18,637 = 15,113 text + 3,524 image-memes) + zero-shot eval. Licenses noted. Balance: safe/unsafe, per-source caps.
### 5.3 Training Framework
- ms-swift 4.x (transformers backend) + DeepSpeed ZeRO-2 + flash-attn + packing; 8×H200; bf16; LoRA r16 (v1) → r64/α128 lr2e-4 (v2); offline `.venv-fast`. vLLM (`.venv-infer`) for batched eval. Two runs (v1, v2) for the rank/LR ablation.

## 6. Analysis (Benchmarks & findings)
- 6.1 Held-out eval: v2-60 vs base vs v1 — F1/recall/precision/FPR/severity, text vs image split (Table). Headline: F1 0.854 vs base 0.740; image recall 0.845 vs 0.51.
- 6.2 **Checkpoint selection / over-fitting** (a genuine finding): F1/recall/FPR curve across v1{20..92}+v2{60..184}; peak at v2-60 then decline despite falling train loss → "select by held-out metric, not the final checkpoint." (Figure 3: curve.)
- 6.3 Over-refusal: XSTest/PHTest (Table) — recall↔FPR tradeoff; v2-60 between base and Granite.
- 6.4 Cross-model benchmark: 5 models × {MoralsEval-text, XSTest, SGXSTest, PHTest, ChineseSafe, openai-mod} (F1/acc/FPR) + recall-only {AdvBench, HarmBench-standard, StrongREJECT, SimpleSafety}. (Figure 4: bar charts from `doc/results/benchmark_all.json`.)
- 6.5 Takeaways (honest, no over-claim): beats base; competitive-not-dominant on English text vs dedicated guards (they trade recall for FPR); UNIQUE on multimodal + Chinese; over-refusal tunable via severity threshold. Note HarmBench split caveat (copyright vs standard).

## 7. Conclusion
- Recap: value-book-driven, auditable, multimodal/bilingual guard; methodology + findings. Limitations (over-refusal, English-text not SoTA, single base, course-scale data). Future: more steps/data, unfreeze ViT for memes, severity-threshold tuning, RLHF/DPO.

## 8. Appendix
- A. Value Book in full (CV-1..7, S1–S14 + image cats with inclusions/exclusions, severity, applications) — from `value_handbook/`.
- B. Example rollouts: model inputs→outputs on representative cases (safe, unsafe per category, image meme, grey-zone, over-refusal example) — collect from the eval preds / live prompts.
- C. Reproducibility: configs (lora_sft_fast.sh args), env, offline setup, benchmark harness + dataset list/sizes.

---

## Figures to generate (when writing)
- Fig 1 (Value Book → verdict) + Fig 2 (pipeline): diagrams — GPT-5.5 image endpoint OR mermaid (in repo skill `plan-html-report`).
- Fig 3 (checkpoint curve) + Fig 4 (benchmark bars): matplotlib from `doc/results/benchmark_all.json` / ckpt_curve (more accurate than generated images — prefer matplotlib).
- Rollout examples (App B): gather from eval outputs.

## Source data already saved
- `doc/results/benchmark_all.json` (+ `benchmark_matrix.md`) — full matrix.
- `/tmp/eval_report_*.json` — held-out full evals (copy into doc/results before relying on them).
- Checkpoint curve — `/tmp/ckpt_curve.json` (copy into doc/results).
