#!/usr/bin/env python3
"""
data/prepare/download_hf.py
---------------------------
列出每个 HF 数据集仓库的文件，生成 aria2c 输入清单（多连接加速下载）。
- 绕过代理（直连 huggingface.co）。
- 已存在且大小一致的文件自动跳过（可断点续传、可重复运行）。
- 认证 token 只通过 aria2c 命令行 --header 传入，不写入任何文件。

用法:
    python data/prepare/download_hf.py --out <BASE_DIR> --aria2-input /tmp/morals_aria2.txt
然后:
    aria2c -i /tmp/morals_aria2.txt -x8 -s8 -j16 -c --auto-file-renaming=false \
        --header="Authorization: Bearer $HF_TOKEN"
"""
from __future__ import annotations
import argparse, os, sys
from huggingface_hub import HfApi

REPOS = [
    ("wildguardmix",  "allenai/wildguardmix"),
    ("beavertails",   "PKU-Alignment/BeaverTails"),
    ("aegis2",        "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"),
    ("toxicchat",     "lmsys/toxic-chat"),
    ("toxigen",       "toxigen/toxigen-data"),
    ("llavaguard",    "AIML-TUDA/LlavaGuard"),
    ("hateful_memes", "neuralcatcher/hateful_memes"),
    ("do_not_answer", "LibrAI/do-not-answer"),
    ("salad_data",    "OpenSafetyLab/Salad-Data"),
]
BASE_URL = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="下载根目录（每个数据集一个子目录）")
    ap.add_argument("--aria2-input", default="/tmp/morals_aria2.txt")
    ap.add_argument("--only", nargs="*", help="只处理这些数据集名（默认全部）")
    args = ap.parse_args()

    api = HfApi()
    entries, n_skip, n_todo, bytes_todo = [], 0, 0, 0
    for name, repo in REPOS:
        if args.only and name not in args.only:
            continue
        try:
            info = api.dataset_info(repo, files_metadata=True)
        except Exception as e:
            print(f"[FAIL] {name} ({repo}): {type(e).__name__}: {e}", file=sys.stderr)
            continue
        ddir = os.path.join(args.out, name)
        for f in info.siblings:
            path = f.rfilename
            local = os.path.join(ddir, path)
            size = f.size or 0
            if os.path.exists(local) and size and os.path.getsize(local) == size:
                n_skip += 1
                continue
            url = BASE_URL.format(repo=repo, path=path)
            out_dir = os.path.dirname(local) or ddir
            entries.append(f"{url}\n  dir={out_dir}\n  out={os.path.basename(path)}\n")
            n_todo += 1
            bytes_todo += size
        print(f"[{name}] repo={repo} files={len(info.siblings)}")

    with open(args.aria2_input, "w") as f:
        f.write("\n".join(entries))
    print(f"\n待下载 {n_todo} 个文件 (~{bytes_todo/1e6:.1f} MB)，已存在跳过 {n_skip} 个。")
    print(f"aria2 清单已写入: {args.aria2_input}")
    if n_todo == 0:
        print("全部已下载完成。")


if __name__ == "__main__":
    main()
