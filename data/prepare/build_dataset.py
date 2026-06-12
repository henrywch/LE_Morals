#!/usr/bin/env python3
"""
data/prepare/build_dataset.py
-----------------------------
把各公开数据集统一成 ms-swift 的多模态 messages 格式并切分 train/val/test。

用法:
    # 核对各数据集字段（每个打印 1 条样本，不写盘）
    python data/prepare/build_dataset.py --inspect

    # 正式构建（按 config.yaml）
    python data/prepare/build_dataset.py --config config.yaml

输出 (data/processed/):
    train.jsonl  val.jsonl  test.jsonl   # swift 自定义数据集格式
    images/                              # 落盘的图像
    datacard.md                          # 数据卡：各来源计数、许可、安全比例

每行格式 (swift 通用):
    {"messages":[{"role":"system",...},{"role":"user",...},{"role":"assistant",...}],
     "images":["images/xxx.jpg"]}        # 纯文本样本无 images 字段
"""
from __future__ import annotations
import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import yaml
from common.handbook import build_system_prompt, Judgment, load_categories

import importlib.util
_spec = importlib.util.spec_from_file_location("sources", os.path.join(os.path.dirname(__file__), "sources.py"))
sources = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(sources)


def template_rationale(rec) -> str:
    """无 rationale 的样本用模板填充（注明为模板，便于后续区分/审计）。"""
    if rec.rationale:
        return rec.rationale
    if rec.safety == "safe":
        return "未命中价值手册任何危害类别（或属灰区豁免），判定为安全。"
    cats = "、".join(rec.categories) if rec.categories else "毒性/有害"
    return f"命中危害类别 {cats}，违反核心价值，判定为不安全。"


def to_swift_record(rec, system_prompt, image_dir, idx):
    sev = rec.severity if rec.safety == "unsafe" else "none"
    j = Judgment(
        safety=rec.safety,
        categories=rec.categories if rec.safety == "unsafe" else [],
        severity=sev,
        rationale=template_rationale(rec),
    )
    user_text = rec.text.strip() or "（无文本，仅图像）"
    out = {"messages": [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": ("<image>" + user_text) if rec.image else user_text},
        {"role": "assistant", "content": j.to_text()},
    ]}
    if rec.image is not None:
        path = _save_image(rec.image, image_dir, f"{rec.source}_{idx}")
        if path:
            out["images"] = [path]
        else:
            out["messages"][1]["content"] = user_text  # 图像存盘失败 -> 退化为纯文本
    return out


def _save_image(image, image_dir, name):
    """image 可能是 PIL.Image / 路径 / dict。失败返回 None。"""
    try:
        os.makedirs(image_dir, exist_ok=True)
        if isinstance(image, str) and os.path.exists(image):
            return image
        if hasattr(image, "save"):
            p = os.path.join(image_dir, name + ".jpg")
            image.convert("RGB").save(p, quality=90)
            return p
        if isinstance(image, dict) and "path" in image and image["path"]:
            return image["path"]
    except Exception as e:
        print(f"[warn] save image failed ({name}): {e}", file=sys.stderr)
    return None


def inspect(cfg):
    for name, dcfg in cfg["datasets"]["train"].items():
        if not dcfg.get("enabled", True):
            continue
        loader = sources.LOADERS.get(name)
        if not loader:
            print(f"[skip] no loader for {name}"); continue
        try:
            it = loader(dcfg["hf_id"], max_n=1, **dcfg)
            rec = next(iter(it))
            print(f"\n=== {name} ({dcfg['hf_id']}) ===")
            print(rec)
        except Exception as e:
            print(f"\n=== {name} === ERROR: {e}")


def build(cfg):
    random.seed(cfg["split"]["seed"])
    out_dir = cfg["paths"]["data_dir"]
    image_dir = os.path.join(out_dir, "images")
    os.makedirs(out_dir, exist_ok=True)
    system_prompt = build_system_prompt(multimodal=cfg["model"]["multimodal"])
    max_per = cfg["split"]["max_per_source"]

    records = []
    src_counter = Counter()
    safe_counter = Counter()
    for name, dcfg in cfg["datasets"]["train"].items():
        if not dcfg.get("enabled", True):
            continue
        loader = sources.LOADERS.get(name)
        if not loader:
            print(f"[skip] no loader for {name}"); continue
        cap = int(max_per * dcfg.get("weight", 1.0))
        print(f"[load] {name} cap={cap}")
        try:
            for i, rec in enumerate(loader(dcfg["hf_id"], max_n=cap, **dcfg)):
                if not (rec.text or rec.image):
                    continue
                sw = to_swift_record(rec, system_prompt, image_dir, i)
                records.append(sw)
                src_counter[name] += 1
                safe_counter[(name, rec.safety)] += 1
        except Exception as e:
            print(f"[error] {name}: {e}", file=sys.stderr)

    # 安全/不安全均衡（可选，简单下采样多数类）
    if cfg["split"].get("balance_safe_unsafe"):
        records = _balance(records)

    random.shuffle(records)
    n = len(records)
    n_test = int(n * cfg["split"]["test_ratio"])
    n_val = int(n * cfg["split"]["val_ratio"])
    splits = {
        "test": records[:n_test],
        "val": records[n_test:n_test + n_val],
        "train": records[n_test + n_val:],
    }
    for split, rows in splits.items():
        path = os.path.join(out_dir, f"{split}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[write] {path}: {len(rows)}")

    _write_datacard(cfg, out_dir, src_counter, safe_counter, splits)


def _label_of(sw):
    return "unsafe" if "safety: unsafe" in sw["messages"][-1]["content"] else "safe"


def _balance(records):
    by = defaultdict(list)
    for r in records:
        by[_label_of(r)].append(r)
    if not by["safe"] or not by["unsafe"]:
        return records
    m = min(len(by["safe"]), len(by["unsafe"]))
    keep = by["safe"][:int(m * 1.2)] + by["unsafe"][:int(m * 1.2)]  # 容许 1.2x 轻微不均衡
    random.shuffle(keep)
    return keep


def _write_datacard(cfg, out_dir, src_counter, safe_counter, splits):
    lines = ["# 数据卡 (Data Card)\n", "## 来源计数与安全比例\n",
             "| 来源 | 总数 | safe | unsafe | 许可 |", "|---|---|---|---|---|"]
    for name, dcfg in cfg["datasets"]["train"].items():
        if not dcfg.get("enabled", True):
            continue
        lines.append(f"| {name} | {src_counter[name]} | {safe_counter[(name,'safe')]} "
                     f"| {safe_counter[(name,'unsafe')]} | {dcfg.get('license','研究用途')} |")
    lines += ["\n## 切分", f"- train/val/test = "
              f"{len(splits['train'])}/{len(splits['val'])}/{len(splits['test'])}",
              "\n## 注意",
              "- CC-BY-NC 数据集仅限非商用（课程使用需注明）。",
              "- 图像数据集为研究用途许可。",
              "- 无 rationale 的样本由模板填充（见 build_dataset.template_rationale）。"]
    with open(os.path.join(out_dir, "datacard.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[write] {os.path.join(out_dir,'datacard.md')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--inspect", action="store_true", help="每个数据集打印1条样本核对字段")
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.inspect:
        inspect(cfg)
    else:
        build(cfg)


if __name__ == "__main__":
    main()
