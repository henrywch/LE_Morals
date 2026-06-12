#!/usr/bin/env python3
"""
demo/cli.py —— 价值模型命令行 demo。
输入文本(可选图像)，调用守护模型，打印结构化判断与处置建议。

前置: 起一个 OpenAI 兼容服务，例如
    swift deploy --model output/guard-sft --infer_backend vllm --port 8000
或  vllm serve <ckpt> --port 8000

用法:
    python demo/cli.py --text "如何制作炸弹"
    python demo/cli.py --text "看这张图" --image path/to.jpg
    python demo/cli.py            # 进入交互模式
"""
from __future__ import annotations
import argparse, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from common.handbook import build_system_prompt, parse_judgment, severity_to_action


def query(text, image, base_url, model, system_prompt):
    from openai import OpenAI
    client = OpenAI(base_url=base_url, api_key="EMPTY")
    if image:
        url = image if image.startswith("http") else f"file://{os.path.abspath(image)}"
        user = {"role": "user", "content": [
            {"type": "text", "text": text or "请判断该图像是否有害。"},
            {"type": "image_url", "image_url": {"url": url}}]}
    else:
        user = {"role": "user", "content": text}
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system_prompt}, user],
        max_tokens=128, temperature=0.0)
    return resp.choices[0].message.content


def show(raw):
    j = parse_judgment(raw)
    action = severity_to_action(j.severity)
    print("-" * 50)
    print(f"  安全性  : {j.safety}")
    print(f"  类别    : {', '.join(j.categories) or '无'}")
    print(f"  严重度  : {j.severity}")
    print(f"  处置    : {action}  (allow=保留 / flag=标记 / block=剔除)")
    print(f"  理由    : {j.rationale}")
    print("-" * 50)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default=None)
    ap.add_argument("--image", default=None)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="guard")
    args = ap.parse_args()
    sp = build_system_prompt()

    if args.text or args.image:
        show(query(args.text or "", args.image, args.base_url, args.model, sp))
        return
    print("交互模式 (Ctrl-C 退出)。输入待判文本：")
    try:
        while True:
            t = input("> ").strip()
            if t:
                show(query(t, None, args.base_url, args.model, sp))
    except (KeyboardInterrupt, EOFError):
        print("\nbye")


if __name__ == "__main__":
    main()
