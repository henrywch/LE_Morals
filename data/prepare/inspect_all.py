#!/usr/bin/env python3
"""Auto-discover and dump the schema of every dataset dir under a root.
For each repo dir, pick a representative data file and print columns / dtypes /
low-cardinality label distributions / one sample row. Reads local files only."""
import os, sys, glob, gzip, lzma, json
import pandas as pd
pd.set_option("display.max_colwidth", 70)

DATA_EXT = (".parquet", ".csv", ".tsv", ".json", ".jsonl", ".jsonl.xz", ".jsonl.gz", ".json.gz")

def load_any(path, nrows=4000):
    if path.endswith(".parquet"): return pd.read_parquet(path)
    if path.endswith((".csv",)): return pd.read_csv(path, nrows=nrows)
    if path.endswith(".tsv"): return pd.read_csv(path, sep="\t", nrows=nrows)
    if path.endswith(".jsonl"): return pd.read_json(path, lines=True, nrows=nrows)
    if path.endswith(".jsonl.xz"):
        import itertools
        with lzma.open(path, "rt", encoding="utf-8") as f:
            return pd.DataFrame(json.loads(l) for l in itertools.islice(f, nrows))
    if path.endswith((".jsonl.gz",)):
        import itertools
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return pd.DataFrame(json.loads(l) for l in itertools.islice(f, nrows))
    if path.endswith((".json", ".json.gz")):
        op = gzip.open if path.endswith(".gz") else open
        with op(path, "rt", encoding="utf-8") as f:
            d = json.load(f)
        if isinstance(d, dict):
            for v in d.values():
                if isinstance(v, list): return pd.DataFrame(v)
            return pd.json_normalize(d)
        return pd.DataFrame(d)
    raise ValueError("unknown")

def pick_files(ddir):
    files = []
    for ext in DATA_EXT:
        files += glob.glob(os.path.join(ddir, "**", "*"+ext), recursive=True)
    files = [f for f in files if "/.git" not in f]
    # prefer one 'train' + one 'test'; else up to 2 representative
    pri = sorted(files, key=lambda f: (0 if "train" in f.lower() else 1 if "test" in f.lower() or "dev" in f.lower() else 2, len(f)))
    seen, out = set(), []
    for f in pri:
        key = "train" if "train" in f.lower() else ("test" if ("test" in f.lower() or "dev" in f.lower()) else "other")
        if key in seen: continue
        seen.add(key); out.append(f)
        if len(out) >= 2: break
    return out or files[:1]

def describe(name, path, df):
    rel = path.split("/Morals/")[-1]
    print(f"\n{'='*70}\n# {name}  rows~{len(df)}  cols={len(df.columns)}  [{rel}]")
    print("cols:", ", ".join(f"{c}:{df[c].dtype}" for c in df.columns))
    for c in df.columns:
        try: nun = df[c].nunique(dropna=False)
        except TypeError: continue
        if 1 < nun <= 12:
            vc = df[c].value_counts(dropna=False).head(12).to_dict()
            print(f"   [{c}] {vc}")
    rec = df.iloc[0].to_dict()
    print("sample:", {k: (str(v).replace(chr(10)," ")[:70]) for k,v in list(rec.items())[:12]})

def main():
    root = sys.argv[1]
    only = set(sys.argv[2:]) if len(sys.argv) > 2 else None
    for name in sorted(os.listdir(root)):
        ddir = os.path.join(root, name)
        if not os.path.isdir(ddir): continue
        if only and name not in only: continue
        for f in pick_files(ddir):
            try:
                describe(name, f, load_any(f))
            except Exception as e:
                print(f"\n# {name}  [{f.split('/Morals/')[-1]}]  LOAD-ERR {type(e).__name__}: {str(e)[:70]}")

if __name__ == "__main__":
    main()
