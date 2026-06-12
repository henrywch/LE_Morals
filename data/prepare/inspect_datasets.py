#!/usr/bin/env python3
"""
data/prepare/inspect_datasets.py
--------------------------------
读取已下载到本地的每个数据集主文件，打印真实 schema / 样本 / 标签分布，
用于核对 sources.py 的字段映射并生成数据报告。

运行: /usr/bin/python3 data/prepare/inspect_datasets.py --base <Morals目录>
仅依赖 pandas + pyarrow（读本地 parquet/csv/json/jsonl(.xz/.gz)），不联网。
"""
from __future__ import annotations
import argparse, gzip, json, lzma, os, sys
import pandas as pd

pd.set_option("display.max_colwidth", 90)

# 每个数据集要查看的"主文件"（相对 base 的路径）
TARGETS = {
    "wildguardmix":  ["wildguardmix/train/wildguard_train.parquet"],
    "beavertails":   ["beavertails/round0/330k/train.jsonl.xz"],
    "aegis2":        ["aegis2/train.json"],
    "toxicchat":     ["toxicchat/data/0124/toxic-chat_annotation_train.csv"],
    "toxigen":       ["toxigen/annotated_train.csv", "toxigen/toxigen.csv"],
    "llavaguard":    ["llavaguard/train.csv"],
    "hateful_memes": ["hateful_memes/train.jsonl"],
    "do_not_answer": ["do_not_answer/data_en.csv"],
    "salad_data":    ["salad_data/base_set.json"],
}


def load(path: str) -> pd.DataFrame:
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    if path.endswith(".csv"):
        return pd.read_csv(path)
    if path.endswith(".jsonl"):
        return pd.read_json(path, lines=True)
    if path.endswith(".jsonl.xz"):
        with lzma.open(path, "rt", encoding="utf-8") as f:
            return pd.DataFrame(json.loads(l) for l in f)
    if path.endswith(".jsonl.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return pd.DataFrame(json.loads(l) for l in f)
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            # 取第一个 list 值，或把 dict 自身当作单条
            for v in data.values():
                if isinstance(v, list):
                    return pd.DataFrame(v)
            return pd.json_normalize(data)
        return pd.DataFrame(data)
    raise ValueError(f"unknown format: {path}")


def describe(name: str, df: pd.DataFrame):
    print(f"\n{'='*72}\n# {name}   rows={len(df):,}  cols={len(df.columns)}\n{'='*72}")
    print("columns & dtypes:")
    for c in df.columns:
        nun = df[c].nunique(dropna=True) if df[c].dtype != object or df[c].map(type).eq(str).all() else "?"
        print(f"  - {c:30s} {str(df[c].dtype):10s} nunique={nun}")
    # 标签分布：低基数列
    print("label-like distributions (nunique<=15):")
    for c in df.columns:
        try:
            nun = df[c].nunique(dropna=False)
        except TypeError:
            continue
        if 1 < nun <= 15:
            vc = df[c].value_counts(dropna=False).head(15)
            print(f"  [{c}] -> {dict(vc)}")
    # 样本
    print("sample row (truncated):")
    rec = df.iloc[0].to_dict()
    for k, v in rec.items():
        s = str(v).replace("\n", " ")
        print(f"  {k}: {s[:120]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    for name, paths in TARGETS.items():
        if args.only and name not in args.only:
            continue
        for rel in paths:
            p = os.path.join(args.base, rel)
            if not os.path.exists(p):
                print(f"\n[MISS] {name}: {rel} not found"); continue
            try:
                df = load(p)
                describe(f"{name}  ({rel})", df)
            except Exception as e:
                print(f"\n[ERR] {name} {rel}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
