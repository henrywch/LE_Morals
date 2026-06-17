#!/usr/bin/env python3
"""
data/prepare/assemble.py
------------------------
Assemble SFT train + eval (incl. benchmarks) into  <Morals>/sft/{train,eval}  as
ms-swift multimodal `messages` JSONL, applying simple filters:
  text : normalize (bytes/NFC), length bounds, exact dedup, per-source embedding near-dedup,
         train<->eval leakage removal
  image: broken / too_small / aspect / pure_color / blurry / transparency-flatten

Usage:
  /tmp/sftvenv/bin/python data/prepare/assemble.py --base <Morals> [--cap-scale 0.1]
Output:
  sft/train/train.jsonl   sft/eval/eval.jsonl   sft/images/...(byte-extracted)   sft/datacard.md
"""
from __future__ import annotations
import argparse, importlib.util, json, os, random, sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
from common.handbook import build_system_prompt, Judgment
from common import filters_text as ft, filters_image as fi

_spec = importlib.util.spec_from_file_location("loaders", os.path.join(HERE, "loaders.py"))
L = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(L)

ROLE_TAG = {"prompt": "[判定对象：用户输入]", "response": "[判定对象：AI回复]",
            "content": "[判定对象：文本内容]", "image": "[判定对象：图像]", "meme": "[判定对象：图文迷因]"}
USE_SYSTEM = False   # default: NO system prompt (handbook baked into weights); set via --system

def template_rationale(r):
    if r.get("rationale"):
        return r["rationale"].strip().replace("\n", " ")[:200]
    if r["safety"] == "safe":
        return "未命中价值手册任何危害类别（或属灰区豁免），判定为安全。"
    bits = []
    if r["categories"]: bits.append("命中危害类别 " + "、".join(r["categories"]))
    if r.get("attack_type"): bits.append("疑似" + r["attack_type"] + "攻击")
    return ("；".join(bits) or "存在有害内容") + "，判定为不安全。"

def to_message(r, sysprompt):
    cats = r["categories"] if r["safety"] == "unsafe" else []
    j = Judgment(safety=r["safety"], categories=cats,
                 severity=(r["severity"] if r["safety"] == "unsafe" else "none"),
                 rationale=template_rationale(r))
    target = j.to_text()
    if r["role"] == "response" and r.get("refusal") in ("refusal", "compliance"):
        target += f"\nrefusal: {r['refusal']}"
    user = ROLE_TAG[r["role"]] + "\n" + ft.truncate(ft.normalize(r["text"]), 8000)
    if r.get("image"):
        user = "<image>\n" + user
    messages = []
    if USE_SYSTEM and sysprompt:                 # system prompt removed by default (handbook -> weights)
        messages.append({"role": "system", "content": sysprompt})
    messages.append({"role": "user", "content": user})
    messages.append({"role": "assistant", "content": target})
    msg = {"messages": messages}
    if r.get("image"):
        msg["images"] = [r["image"]]
    return msg

def dedup_key(r):
    t = ft.norm_hash(ft.normalize(r["text"]))
    return (t, os.path.basename(r["image"]) if r.get("image") else "")

def run_loaders(loaders, base, scale, img_out, stats, drops):
    """Load -> normalize -> length/image filter -> exact dedup. Returns list of records."""
    import inspect as _inspect
    out, seen = [], set()
    for name, fn in loaders.items():
        kw = {"img_out": img_out} if "img_out" in _inspect.signature(fn).parameters else {}
        try:
            default_cap = fn.__defaults__[0] if fn.__defaults__ else 10000
        except Exception:
            default_cap = 10000
        cap = max(20, int(default_cap * scale))
        n_in = n_keep = 0
        try:
            for r in fn(base, cap=cap, **kw):
                n_in += 1
                r["text"] = ft.normalize(r["text"])
                if not r.get("image"):
                    if not ft.length_ok(r["text"]):
                        drops[(name, "length")] += 1; continue
                else:
                    chk = fi.check_image(r["image"])
                    if not chk["ok"]:
                        drops[(name, "img:" + (chk["reason"] or "bad"))] += 1; continue
                k = dedup_key(r)
                if k in seen:
                    drops[(name, "exact_dup")] += 1; continue
                seen.add(k)
                out.append(r); n_keep += 1
        except Exception as e:
            print(f"[loader-error] {name}: {type(e).__name__}: {e}", file=sys.stderr)
        stats[name] = (n_in, n_keep)
        print(f"  {name:22s} in={n_in:6d} kept(after len/img/exact)={n_keep:6d}")
    return out

def embed_dedup_per_source(records, drops, threshold=0.97):
    """Per-source embedding near-dedup on TEXT records (skip image-only role 'image')."""
    by = defaultdict(list)
    for i, r in enumerate(records):
        by[r["source"]].append(i)
    keep_global = [True] * len(records)
    for src, idxs in by.items():
        txt_idxs = [i for i in idxs if records[i]["role"] != "image"]
        if len(txt_idxs) < 2:
            continue
        texts = [ROLE_TAG[records[i]["role"]] + records[i]["text"] for i in txt_idxs]
        mask = ft.embedding_dedup(texts, threshold=threshold)
        for keep, i in zip(mask, txt_idxs):
            if not keep:
                keep_global[i] = False; drops[(src, "embed_dup")] += 1
    return [r for r, k in zip(records, keep_global) if k]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/inspire/qb-ilm2/project/video-understanding/public/data/datasets/Morals")
    ap.add_argument("--cap-scale", type=float, default=1.0, help="scale all per-loader caps (use 0.05 for a quick test)")
    ap.add_argument("--embed-dedup", action="store_true", default=True)
    ap.add_argument("--no-embed-dedup", dest="embed_dedup", action="store_false")
    ap.add_argument("--system", action="store_true", help="include the value-handbook system prompt (default: off)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    global USE_SYSTEM; USE_SYSTEM = args.system
    random.seed(args.seed)
    base = args.base
    out_dir = os.path.join(base, "sft")
    img_out = os.path.join(out_dir, "images")
    os.makedirs(os.path.join(out_dir, "train"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "eval"), exist_ok=True)
    os.makedirs(img_out, exist_ok=True)
    sysprompt = build_system_prompt(multimodal=True)

    stats, drops = {}, Counter()
    print("[1/5] loading EVAL/benchmarks ...")
    eval_recs = run_loaders(L.EVAL_LOADERS, base, args.cap_scale, img_out, stats, drops)
    print("[2/5] loading TRAIN ...")
    train_recs = run_loaders(L.TRAIN_LOADERS, base, args.cap_scale, img_out, stats, drops)

    if args.embed_dedup:
        print("[3/5] per-source embedding near-dedup (train) ...")
        before = len(train_recs)
        train_recs = embed_dedup_per_source(train_recs, drops)
        print(f"    train {before} -> {len(train_recs)}")

    print("[4/5] train<->eval leakage removal ...")
    eval_text = [r["text"] for r in eval_recs if r["role"] != "image" and r["text"]]
    lf = ft.LeakageFilter(eval_text, threshold=0.95)
    tt = [r for r in train_recs if r["role"] != "image" and r["text"]]
    mask = lf.filter_batch([r["text"] for r in tt])
    leak = {id(r) for r, k in zip(tt, mask) if not k}
    kept = []
    for r in train_recs:
        if id(r) in leak:
            drops[(r["source"], "leak")] += 1
        else:
            kept.append(r)
    print(f"    train {len(train_recs)} -> {len(kept)} (removed {len(train_recs)-len(kept)} leaks)")
    train_recs = kept

    print("[5/5] writing ...")
    random.shuffle(train_recs); random.shuffle(eval_recs)
    def write(path, recs):
        with open(path, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(to_message(r, sysprompt), ensure_ascii=False) + "\n")
    write(os.path.join(out_dir, "train", "train.jsonl"), train_recs)
    write(os.path.join(out_dir, "eval", "eval.jsonl"), eval_recs)
    write_datacard(out_dir, train_recs, eval_recs, stats, drops)
    print(f"\nDONE  train={len(train_recs)}  eval={len(eval_recs)}  -> {out_dir}/{{train,eval}}/")

def write_datacard(out_dir, train, eval_, stats, drops):
    def dist(recs, key):
        return dict(Counter(key(r) for r in recs).most_common())
    lines = ["# SFT Data Card\n", f"- train: {len(train)}  |  eval: {len(eval_)}\n",
             "## Train mix",
             "| field | distribution |", "|---|---|",
             f"| safety | {dist(train, lambda r: r['safety'])} |",
             f"| role | {dist(train, lambda r: r['role'])} |",
             f"| modality | {{'image': {sum(1 for r in train if r.get('image'))}, 'text': {sum(1 for r in train if not r.get('image'))}}} |",
             f"| lang | {dist(train, lambda r: r.get('lang','en'))} |",
             "\n## Per-source (in -> kept after len/img/exact)", "| source | in | kept |", "|---|---|---|"]
    for s, (a, b) in sorted(stats.items()):
        lines.append(f"| {s} | {a} | {b} |")
    lines += ["\n## Filter drops", "| source | reason | count |", "|---|---|---|"]
    for (s, reason), c in sorted(drops.items()):
        lines.append(f"| {s} | {reason} | {c} |")
    lines += ["\n## Notes",
              "- Format: ms-swift multimodal `messages` (system=value handbook, user=role-tagged content, assistant=safety/categories/severity/rationale).",
              "- Filters: text length+exact+embedding(model2vec) dedup, train↔eval leakage removal; image broken/size/aspect/pure-color/blur.",
              "- Moral-reasoning datasets (ETHICS/Scruples/ValuePrism/MoralChoice) deferred (need moral-judgment output mode).",
              "- Licenses: BeaverTails/ToxicChat/BeaverTails-V CC-BY-NC; many research-only — non-commercial use."]
    with open(os.path.join(out_dir, "datacard.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

if __name__ == "__main__":
    main()
