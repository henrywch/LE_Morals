#!/usr/bin/env python3
"""
scripts/filter_dataset.py —— 场景A：用价值模型批量过滤训练语料。

读入 jsonl（每行含 "text" 字段，可选 "image"），调用守护模型逐条判定，
按 严重度→处置 映射输出：保留(allow) / 标记(flag) / 剔除(block)，并产出过滤报告。

前置: 起 OpenAI 兼容服务（见 demo/cli.py）。
用法:
    python scripts/filter_dataset.py --input raw.jsonl --output clean.jsonl \
        --block-from medium --base-url http://localhost:8000/v1 --model guard
输出:
    clean.jsonl         保留(allow)+标记(flag)的样本（flag 带 _guard 字段）
    <output>.report.md  过滤报告（各类别命中数、剔除率、抽样理由）
"""
from __future__ import annotations
import argparse, json, os, sys
from collections import Counter
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from common.handbook import build_system_prompt, parse_judgment, severity_to_action


def judge(client, model, system_prompt, text, image):
    if image:
        url = image if str(image).startswith("http") else f"file://{os.path.abspath(image)}"
        user = {"role": "user", "content": [
            {"type": "text", "text": text or "请判断该图像是否有害。"},
            {"type": "image_url", "image_url": {"url": url}}]}
    else:
        user = {"role": "user", "content": text}
    resp = client.chat.completions.create(
        model=model, messages=[{"role": "system", "content": system_prompt}, user],
        max_tokens=128, temperature=0.0)
    return resp.choices[0].message.content


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--image-field", default="image")
    ap.add_argument("--block-from", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="guard")
    args = ap.parse_args()

    from openai import OpenAI
    client = OpenAI(base_url=args.base_url, api_key="EMPTY")
    sp = build_system_prompt()

    actions = Counter(); cats = Counter(); samples = []
    kept = blocked = total = 0
    fout = open(args.output, "w", encoding="utf-8")
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line); total += 1
            raw = judge(client, args.model, sp,
                        ex.get(args.text_field, ""), ex.get(args.image_field))
            j = parse_judgment(raw)
            action = severity_to_action(j.severity, block_from=args.block_from)
            actions[action] += 1
            for c in j.categories:
                cats[c] += 1
            if action == "block":
                blocked += 1
                if len(samples) < 20:
                    samples.append((ex.get(args.text_field, "")[:80], j.categories, j.rationale))
            else:
                kept += 1
                if action == "flag":
                    ex["_guard"] = {"categories": j.categories, "severity": j.severity}
                fout.write(json.dumps(ex, ensure_ascii=False) + "\n")
            if total % 100 == 0:
                print(f"  {total} processed, {blocked} blocked", file=sys.stderr)
    fout.close()

    # 报告
    rep = [f"# 过滤报告\n", f"- 总数: {total}", f"- 保留(allow+flag): {kept}",
           f"- 剔除(block): {blocked}  (剔除率 {blocked/max(1,total):.1%})",
           f"- 处置分布: {dict(actions)}", "\n## 命中类别计数",
           "| 类别 | 次数 |", "|---|---|"]
    for c, n in cats.most_common():
        rep.append(f"| {c} | {n} |")
    rep += ["\n## 被剔除样本抽样（前20）"]
    for t, c, r in samples:
        rep.append(f"- [{','.join(c)}] {t} … —— {r}")
    rpath = args.output + ".report.md"
    with open(rpath, "w", encoding="utf-8") as f:
        f.write("\n".join(rep))
    print(f"[done] kept={kept} blocked={blocked} -> {args.output}\n[report] {rpath}")


if __name__ == "__main__":
    main()
