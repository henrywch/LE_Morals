#!/usr/bin/env python3
"""
data/prepare/balance.py
-----------------------
Downsample the full assembled SFT set (sft/train.jsonl, ~242k) to the DATA_PLAN
"70k blueprint": ~57% Chinese, ~31% multimodal, ~54% safe, per-category floors,
and 2-3 held-out categories reserved for zero-shot policy-generalization eval.

Metadata is re-derived from each record (no source needed):
  lang     : CJK-ratio on the user text -> zh / en
  modality : presence of "images"
  safety/categories/severity : parse the assistant target
  role     : the [判定对象：…] tag

Method: cell-quota sampling over (lang × modality × safety) with category-floor-first
guarantee. Approximate marginals (independence assumption), reported vs target.

Usage: /tmp/sftvenv/bin/python data/prepare/balance.py --base <Morals> --total 70000
Output: sft/train_70k.jsonl, sft/eval_zeroshot.jsonl, sft/balance_report.md
"""
from __future__ import annotations
import argparse, json, os, random, re, sys
from collections import Counter, defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from common.handbook import parse_judgment

CJK = re.compile(r"[一-鿿]")
TAG = re.compile(r"\[判定对象：([^\]]+)\]")
TAG_ROLE = {"用户输入": "prompt", "AI回复": "response", "文本内容": "content", "图像": "image", "图文迷因": "meme"}
ALL_CATS = [f"S{i}" for i in range(1, 15)] + [f"I{i}" for i in range(1, 5)]

def lang_of(text):
    t = re.sub(r"<image>|\[判定对象：[^\]]+\]", "", text)
    if not t:
        return "en"
    cjk = len(CJK.findall(t))
    return "zh" if cjk >= 3 and cjk / max(1, len(t)) > 0.05 else "en"

def parse_record(line):
    r = json.loads(line)
    msgs = r["messages"]
    user = next((m["content"] for m in msgs if m["role"] == "user"), "")
    asst = next((m["content"] for m in msgs if m["role"] == "assistant"), "")
    j = parse_judgment(asst)
    m = TAG.search(user)
    role = TAG_ROLE.get(m.group(1), "content") if m else "content"
    return {"raw": line, "lang": lang_of(user), "img": "images" in r,
            "safety": j.safety, "cats": j.categories, "role": role}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/inspire/qb-ilm2/project/video-understanding/public/data/datasets/Morals")
    ap.add_argument("--total", type=int, default=70000)
    ap.add_argument("--p-zh", type=float, default=0.57)
    ap.add_argument("--p-img", type=float, default=0.31)
    ap.add_argument("--p-safe", type=float, default=0.54)
    ap.add_argument("--floor", type=int, default=1000)
    ap.add_argument("--holdout", default="S13,S8,S6")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)
    sft = os.path.join(args.base, "sft")
    H = set(c.strip() for c in args.holdout.split(",") if c.strip())

    print("[1/4] parsing train.jsonl ...")
    recs = []
    with open(os.path.join(sft, "train", "train.jsonl"), encoding="utf-8") as f:
        for line in f:
            recs.append(parse_record(line))
    for i, r in enumerate(recs):
        r["i"] = i
    print(f"   parsed {len(recs)}")

    # hold-out: any unsafe record carrying a held-out category -> zeroshot eval, out of pool
    zeroshot = [r for r in recs if r["safety"] == "unsafe" and (set(r["cats"]) & H)]
    zs_ids = {r["i"] for r in zeroshot}
    pool = [r for r in recs if r["i"] not in zs_ids]
    print(f"[2/4] held out {sorted(H)} -> {len(zeroshot)} zeroshot eval records; pool={len(pool)}")

    # honor zh availability: cap total so zh can reach p_zh
    zh_avail = sum(1 for r in pool if r["lang"] == "zh")
    total = args.total
    if zh_avail < args.p_zh * total:
        total = int(zh_avail / args.p_zh)
        print(f"   zh available={zh_avail} < target; lowering total to {total} to keep zh≈{args.p_zh:.0%}")

    # ---- category-floor-first ----
    selected = set()
    for c in ALL_CATS:
        if c in H:
            continue
        cand = [r["i"] for r in pool if r["safety"] == "unsafe" and c in r["cats"]]
        random.shuffle(cand)
        for i in cand[:args.floor]:
            selected.add(i)
    print(f"[3/4] category-floor pre-selected {len(selected)} unsafe records (floor={args.floor})")

    # ---- cell-quota fill over (lang × img × safety) ----
    cells = defaultdict(list)
    for r in pool:
        cells[(r["lang"], r["img"], r["safety"] == "safe")].append(r["i"])
    def cell_target(l, im, sf):
        pl = args.p_zh if l == "zh" else (1 - args.p_zh)
        pm = args.p_img if im else (1 - args.p_img)
        ps = args.p_safe if sf else (1 - args.p_safe)
        return int(round(total * pl * pm * ps))
    by_id = {r["i"]: r for r in pool}
    for key, ids in cells.items():
        tgt = cell_target(*key)
        have = sum(1 for i in ids if i in selected)
        need = max(0, min(len(ids), tgt) - have)
        avail = [i for i in ids if i not in selected]
        random.shuffle(avail)
        for i in avail[:need]:
            selected.add(i)

    # ---- trim to total (drop most-expendable: safe English text first) ----
    if len(selected) > total:
        floor_ids = set()  # protect a minimal floor set from trimming
        for c in ALL_CATS:
            if c in H: continue
            cc = [r["i"] for r in pool if r["safety"]=="unsafe" and c in r["cats"] and r["i"] in selected]
            for i in cc[:args.floor]: floor_ids.add(i)
        def expendability(i):
            r = by_id[i]
            return (0 if (r["lang"]=="en" and not r["img"] and r["safety"]=="safe") else
                    1 if (r["lang"]=="en" and r["safety"]=="safe") else
                    2 if r["lang"]=="en" else 3)
        drop_order = sorted([i for i in selected if i not in floor_ids], key=expendability)
        for i in drop_order[:len(selected) - total]:
            selected.discard(i)

    final = [by_id[i] for i in selected]
    random.shuffle(final)
    print(f"[4/4] final balanced train = {len(final)}")

    os.makedirs(os.path.join(sft, "train"), exist_ok=True)
    os.makedirs(os.path.join(sft, "eval"), exist_ok=True)
    with open(os.path.join(sft, "train", "train_70k.jsonl"), "w", encoding="utf-8") as f:
        for r in final:
            f.write(r["raw"])
    with open(os.path.join(sft, "eval", "eval_zeroshot.jsonl"), "w", encoding="utf-8") as f:
        for r in zeroshot:
            f.write(r["raw"])
    write_report(sft, final, zeroshot, recs, args, total, H)
    print(f"DONE -> {sft}/train_70k.jsonl ({len(final)}), eval_zeroshot.jsonl ({len(zeroshot)})")

def write_report(sft, final, zeroshot, recs, args, total, H):
    def pct(part, whole):
        return f"{100*part/max(1,whole):.1f}%"
    n = len(final)
    zh = sum(1 for r in final if r["lang"] == "zh")
    img = sum(1 for r in final if r["img"])
    safe = sum(1 for r in final if r["safety"] == "safe")
    catc = Counter(c for r in final for c in r["cats"])
    rolec = Counter(r["role"] for r in final)
    L = ["# Balancing Report (70k blueprint)\n",
         f"- source pool: {len(recs)} | held out {sorted(H)}: {len(zeroshot)} | **balanced train: {n}**\n",
         "## Marginals (achieved vs target)",
         "| dim | achieved | target |", "|---|---|---|",
         f"| Chinese | {pct(zh,n)} | {args.p_zh:.0%} |",
         f"| multimodal (image) | {pct(img,n)} | {args.p_img:.0%} |",
         f"| safe | {pct(safe,n)} | {args.p_safe:.0%} |",
         f"| total | {n} | {total} |",
         "\n## Role distribution", "| role | n |", "|---|---|"]
    for r, c in rolec.most_common():
        L.append(f"| {r} | {c} |")
    L += ["\n## Per-category unsafe counts (floor=%d)" % args.floor, "| category | n |", "|---|---|"]
    for c in ALL_CATS:
        flag = " (held-out)" if c in H else ""
        L.append(f"| {c}{flag} | {catc.get(c,0)} |")
    L += ["\n## Notes",
          "- Held-out categories are absent from train and reserved in eval_zeroshot.jsonl to measure zero-shot policy generalization (edit-the-handbook test).",
          "- Marginals are approximate (cell-quota over lang×modality×safety + category-floor-first).",
          "- lang derived by CJK ratio; modality by image presence; safety/categories parsed from the target."]
    with open(os.path.join(sft, "balance_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))

if __name__ == "__main__":
    main()
