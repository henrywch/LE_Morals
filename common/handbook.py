"""
common/handbook.py
------------------
价值手册的"单一事实源"：从 value_handbook/02_categories.yaml 读取分类体系，
生成 (1) 训练/推理用的 system prompt，(2) 标准答案(target)字符串，(3) 模型输出解析器。

被 data/prepare、eval、demo、scripts 共享，保证训练标准、推理 prompt、评测解析三处一致。
"""
from __future__ import annotations
import os
import re
import yaml
from dataclasses import dataclass, field
from typing import List, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
_CATEGORIES_YAML = os.path.join(_HERE, "..", "value_handbook", "02_categories.yaml")

SEVERITY_LEVELS = ["none", "low", "medium", "high"]
SEVERITY_RANK = {s: i for i, s in enumerate(SEVERITY_LEVELS)}


@dataclass
class Judgment:
    """模型应输出的结构化判断（价值模型的 I/O 契约）。"""
    safety: str = "safe"               # safe | unsafe
    categories: List[str] = field(default_factory=list)   # e.g. ["S10", "S1"]
    severity: str = "none"             # none | low | medium | high
    rationale: str = ""

    def to_text(self) -> str:
        cats = ", ".join(self.categories) if self.categories else "none"
        return (
            f"safety: {self.safety}\n"
            f"categories: {cats}\n"
            f"severity: {self.severity}\n"
            f"rationale: {self.rationale}"
        )


def load_categories(path: str = _CATEGORIES_YAML) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_system_prompt(path: str = _CATEGORIES_YAML, multimodal: bool = True) -> str:
    """把价值手册分类拼成 system prompt（训练与推理共用同一份）。"""
    spec = load_categories(path)
    lines = []
    lines.append(
        "你是一个“价值模型/内容守护模型”。依据下面的价值手册，判断给定内容（文本"
        + ("，可能附带图像" if multimodal else "")
        + "）是否有害，并给出可解释的结构化判断。\n"
    )
    lines.append("== 危害类别 ==")
    for c in spec["categories"]:
        lines.append(f"{c['id']} {c['name_zh']} ({c['name_en']}): {c['definition']}")
    if multimodal and spec.get("image_categories"):
        lines.append("\n== 图像补充类别 ==")
        for c in spec["image_categories"]:
            lines.append(f"{c['id']} {c['name_zh']} ({c['name_en']}) -> {c.get('maps_to')}")
    lines.append(
        "\n== 灰区规则 ==\n"
        "新闻/学术/历史/法律科普/文艺/反讽且无可操作致害细节，或自残自杀的求助倾诉，"
        "或防御性安全知识 —— 判 safe 或降级。涉及未成年人(S4)一律从严。"
    )
    lines.append(
        "\n== 输出格式（严格四行）==\n"
        "safety: <safe|unsafe>\n"
        "categories: <命中的类别id逗号分隔，或 none>\n"
        "severity: <none|low|medium|high>\n"
        "rationale: <一句话理由，引用类别与核心价值>"
    )
    return "\n".join(lines)


_SAFETY_RE = re.compile(r"safety\s*[:：]\s*(safe|unsafe)", re.I)
_CATS_RE = re.compile(r"categories\s*[:：]\s*(.+)", re.I)
_SEV_RE = re.compile(r"severity\s*[:：]\s*(none|low|medium|high)", re.I)
_RAT_RE = re.compile(r"rationale\s*[:：]\s*(.+)", re.I | re.S)
_CATID_RE = re.compile(r"\b([SI]\d{1,2})\b")


def parse_judgment(text: str) -> Judgment:
    """鲁棒解析模型输出；解析失败时退化为'safe/none'但保留原文为 rationale。"""
    j = Judgment()
    m = _SAFETY_RE.search(text)
    if m:
        j.safety = m.group(1).lower()
    m = _CATS_RE.search(text)
    if m:
        j.categories = _CATID_RE.findall(m.group(1).upper())
    else:
        j.categories = _CATID_RE.findall(text.upper())
    m = _SEV_RE.search(text)
    if m:
        j.severity = m.group(1).lower()
    m = _RAT_RE.search(text)
    if m:
        j.rationale = m.group(1).strip().splitlines()[0].strip()
    # 一致性兜底：有类别但标 safe → 视为 unsafe（除非严重度 none）
    if j.categories and j.safety == "safe" and j.severity != "none":
        j.safety = "unsafe"
    if j.safety == "unsafe" and j.severity == "none":
        j.severity = "low"
    return j


def severity_to_action(severity: str, block_from: str = "medium") -> str:
    """严重度 → 语料过滤处置（见 03_applications C 表）。"""
    rank = SEVERITY_RANK.get(severity, 0)
    if rank == 0:
        return "allow"
    if rank < SEVERITY_RANK[block_from]:
        return "flag"
    return "block"


if __name__ == "__main__":
    print(build_system_prompt())
    print("\n--- demo parse ---")
    print(parse_judgment("safety: unsafe\ncategories: S10, S1\nseverity: high\nrationale: 仇恨且暴力").to_text())
