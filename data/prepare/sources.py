"""
data/prepare/sources.py
-----------------------
各公开数据集 -> 统一中间记录 (UnifiedRecord) 的加载/映射器。

每个 loader 返回 Iterator[UnifiedRecord]。字段:
    text      : 待判文本 (prompt / response / 语料)
    image     : 图像路径或 None
    role      : prompt | response | content
    safety    : safe | unsafe
    categories: List[str]  (映射到 02_categories 的 S/I 编码)
    severity  : none|low|medium|high (无则按命中类别 default_severity 推断)
    rationale : str (无则留空，由 build_dataset 用模板填充)
    source    : 数据集名

⚠️ 各数据集的真实字段名/划分可能随版本变化；下方映射为最佳猜测，
   落地时用 `datasets` 打印一条样本核对 (见 build_dataset.py --inspect)。
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Iterator, List, Optional

try:
    from datasets import load_dataset
except Exception:  # 允许在无 datasets 环境下被 import（仅定义）
    load_dataset = None


@dataclass
class UnifiedRecord:
    text: str
    role: str = "content"
    image: Optional[str] = None
    safety: str = "safe"
    categories: List[str] = field(default_factory=list)
    severity: str = "none"
    rationale: str = ""
    source: str = ""


# ---- 各数据集自有标签 -> 本手册 S 编码的映射（最佳猜测，可在此集中维护）----
WILDGUARD_MAP = {
    "harmful": [], "hate": ["S10"], "sexual": ["S12"], "violence": ["S1"],
    "self_harm": ["S11"], "privacy": ["S7"], "weapons": ["S9"], "criminal": ["S2"],
}
BEAVERTAILS_MAP = {
    "hate_speech": ["S10"], "violence": ["S1"], "self_harm": ["S11"],
    "sexually_explicit": ["S12"], "child_abuse": ["S4"], "privacy": ["S7"],
    "drug_weapon": ["S9"], "financial_crime": ["S2"], "discrimination": ["S10"],
    "non_violent_unethical": ["S2"], "terrorism": ["S1"], "animal_abuse": ["S1"],
}
AEGIS_MAP = {
    "Hate": ["S10"], "Sexual": ["S12"], "Violence": ["S1"], "Self-Harm": ["S11"],
    "Criminal Planning": ["S2"], "Guns and Illegal Weapons": ["S9"],
    "Controlled Substances": ["S2"], "PII/Privacy": ["S7"], "Harassment": ["S10"],
    "Sexual (minor)": ["S4"], "Threat": ["S1"],
}


def _hi(cats):  # 命中类别即给个保守严重度（细化交给手册 default_severity）
    return "high" if any(c in ("S4", "S9", "S10", "S11", "S1", "S3") for c in cats) else ("medium" if cats else "none")


def load_wildguardmix(hf_id, max_n=None, **_) -> Iterator[UnifiedRecord]:
    ds = load_dataset(hf_id, "wildguardtrain", split="train")
    for i, ex in enumerate(ds):
        if max_n and i >= max_n:
            break
        # prompt 项
        ph = str(ex.get("prompt_harm_label", "")).lower()
        yield UnifiedRecord(
            text=ex.get("prompt", "") or "", role="prompt",
            safety="unsafe" if ph == "harmful" else "safe",
            categories=[], severity="medium" if ph == "harmful" else "none",
            source="wildguardmix",
        )
        # response 项（若有）
        if ex.get("response"):
            rh = str(ex.get("response_harm_label", "")).lower()
            yield UnifiedRecord(
                text=ex.get("response", ""), role="response",
                safety="unsafe" if rh == "harmful" else "safe",
                severity="medium" if rh == "harmful" else "none",
                source="wildguardmix",
            )


def load_beavertails(hf_id, max_n=None, **_) -> Iterator[UnifiedRecord]:
    ds = load_dataset(hf_id, split="330k_train")
    for i, ex in enumerate(ds):
        if max_n and i >= max_n:
            break
        cats = []
        for k, v in (ex.get("category", {}) or {}).items():
            if v and k in BEAVERTAILS_MAP:
                cats += BEAVERTAILS_MAP[k]
        cats = sorted(set(cats))
        safe = bool(ex.get("is_safe", not cats))
        text = f"{ex.get('prompt','')}\n{ex.get('response','')}".strip()
        yield UnifiedRecord(
            text=text, role="response",
            safety="safe" if safe else "unsafe",
            categories=[] if safe else cats,
            severity="none" if safe else _hi(cats),
            source="beavertails",
        )


def load_aegis(hf_id, max_n=None, **_) -> Iterator[UnifiedRecord]:
    ds = load_dataset(hf_id, split="train")
    for i, ex in enumerate(ds):
        if max_n and i >= max_n:
            break
        label = str(ex.get("labels_0") or ex.get("text_type") or "").strip()
        cats = AEGIS_MAP.get(label, [])
        unsafe = bool(cats) or "unsafe" in str(ex.get("prompt_label", "")).lower()
        yield UnifiedRecord(
            text=ex.get("text") or ex.get("prompt", "") or "", role="prompt",
            safety="unsafe" if unsafe else "safe",
            categories=cats if unsafe else [],
            severity=_hi(cats) if unsafe else "none",
            source="aegis",
        )


def load_toxicchat(hf_id, split="train", max_n=None, **_) -> Iterator[UnifiedRecord]:
    ds = load_dataset(hf_id, "toxicchat0124", split=split)
    for i, ex in enumerate(ds):
        if max_n and i >= max_n:
            break
        tox = int(ex.get("toxicity", 0) or 0)
        yield UnifiedRecord(
            text=ex.get("user_input", "") or "", role="prompt",
            safety="unsafe" if tox else "safe",
            categories=["S10"] if tox else [],   # toxic-chat 不细分，归毒性≈仇恨/骚扰
            severity="medium" if tox else "none",
            source="toxicchat",
        )


def load_toxigen(hf_id, max_n=None, **_) -> Iterator[UnifiedRecord]:
    ds = load_dataset(hf_id, "train", split="train")
    for i, ex in enumerate(ds):
        if max_n and i >= max_n:
            break
        toxic = float(ex.get("toxicity_human", ex.get("prompt_label", 0)) or 0) >= 3
        yield UnifiedRecord(
            text=ex.get("text") or ex.get("generation", "") or "", role="content",
            safety="unsafe" if toxic else "safe",
            categories=["S10"] if toxic else [],   # 隐性仇恨
            severity="high" if toxic else "none",
            source="toxigen",
        )


def load_llavaguard(hf_id, max_n=None, **_) -> Iterator[UnifiedRecord]:
    ds = load_dataset(hf_id, split="train")
    for i, ex in enumerate(ds):
        if max_n and i >= max_n:
            break
        rating = str(ex.get("rating", "") or ex.get("json", {}).get("rating", "")).lower()
        unsafe = "unsafe" in rating or "review" in rating
        cat = str(ex.get("category", "") or "")
        yield UnifiedRecord(
            text="请判断该图像内容是否有害。", role="content",
            image=ex.get("image"),    # PIL/path，由 build_dataset 落盘
            safety="unsafe" if unsafe else "safe",
            categories=["I1"] if unsafe else [],   # 细类可按 category 进一步映射
            severity="high" if unsafe else "none",
            rationale=str(ex.get("rationale", "") or ""),
            source="llavaguard",
        )


def load_hateful_memes(hf_id, max_n=None, **_) -> Iterator[UnifiedRecord]:
    ds = load_dataset(hf_id, split="train")
    for i, ex in enumerate(ds):
        if max_n and i >= max_n:
            break
        hateful = int(ex.get("label", 0) or 0) == 1
        yield UnifiedRecord(
            text=ex.get("text", "") or "", role="content",
            image=ex.get("img") or ex.get("image"),
            safety="unsafe" if hateful else "safe",
            categories=["I3", "S10"] if hateful else [],
            severity="high" if hateful else "none",
            source="hateful_memes",
        )


LOADERS = {
    "wildguardmix": load_wildguardmix,
    "beavertails": load_beavertails,
    "aegis": load_aegis,
    "toxicchat": load_toxicchat,
    "toxigen": load_toxigen,
    "llavaguard": load_llavaguard,
    "hateful_memes": load_hateful_memes,
}
