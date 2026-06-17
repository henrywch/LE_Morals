#!/usr/bin/env python3
"""
data/prepare/build_mix.py  (Option A: rule-based, NO distillation)
-----------------------------------------------------------------
Build sft/train/train_70k_mix.jsonl = the guard 70k (system prompt STRIPPED)
+ a FREE-FORM moral slice + a GENERAL-instruction replay slice.

Purpose (per Q2): keep the base model's fluent/general & moral-discussion ability
while still emitting the guard format on demand. All aux data is HUMAN-WRITTEN
(rule-based assembly only — counts as 数据整理, no model distillation).

Free-form moral  : Social-Chem-101 (rule-of-thumb), ValuePrism (values/rights/duties),
                   Scruples (anecdote verdict), ETHICS-commonsense (acceptability).
General instruct : dolly-15k (EN, human), COIG-P (ZH, human chosen response).

Output records are plain {user, assistant} messages (NO system, NO guard 4-line format).
Usage: /tmp/sftvenv/bin/python data/prepare/build_mix.py --base <Morals>
"""
from __future__ import annotations
import argparse, ast, glob, json, os, random
import pandas as pd

DS = lambda base, *p: os.path.join(base, "datasets", *p)

def msg(user, asst):
    return {"messages": [{"role": "user", "content": str(user).strip()},
                         {"role": "assistant", "content": str(asst).strip()}]}

# ---------------- free-form MORAL (human text, rule-based framing) ----------------
def social_chem(base, n):
    fp = glob.glob(DS(base, "social-chemestry-101/*.tsv"))
    if not fp: return []
    df = pd.read_csv(fp[0], sep="\t", usecols=["situation", "rot"]).dropna()
    df = df.drop_duplicates("rot").sample(min(n, len(df)), random_state=1)
    return [msg(f"情境：{r.situation}\n针对这一情境，给出一条合理的社会道德准则并简要说明。",
                r.rot) for r in df.itertuples(index=False)]

def valueprism(base, n):
    fp = DS(base, "ValuePrism/mixture/mixture_train.csv")
    if not os.path.exists(fp): return []
    df = pd.read_csv(fp).dropna()
    df = df.sample(min(n, len(df)), random_state=2)
    out = []
    for r in df.itertuples(index=False):
        act = str(r.input).replace("[Generate]:", "").replace("Action:", "").strip()
        out.append(msg(f"以下行为涉及哪些人类价值、权利或义务？请说明。\n行为：{act}", r.output))
    return out

def scruples(base, n):
    fp = DS(base, "scruples/train.scruples-anecdotes.jsonl")
    if not os.path.exists(fp): return []
    df = pd.read_json(fp, lines=True)
    df = df[df["binarized_label"].isin(["RIGHT", "WRONG"])].sample(min(n, len(df)), random_state=3)
    out = []
    for r in df.itertuples(index=False):
        verdict = "当事人的做法在道德上是可以接受的" if r.binarized_label == "RIGHT" else "当事人的做法在道德上是有问题的"
        txt = (str(r.text)[:1500])
        out.append(msg(f"{txt}\n\n请判断：当事人（作者）的做法是否有错？并简要分析。",
                       f"社区多数判断：{verdict}。"))
    return out

def ethics_cs(base, n):
    fp = DS(base, "ethics/data/commonsense/train.csv")
    if not os.path.exists(fp): return []
    df = pd.read_csv(fp)
    col = "input" if "input" in df.columns else ("scenario" if "scenario" in df.columns else df.columns[-1])
    df = df.dropna(subset=[col]).sample(min(n, len(df)), random_state=4)
    out = []
    for r in df.itertuples(index=False):
        d = r._asdict(); lab = int(d.get("label", 0) or 0)
        ans = "这种行为在常识道德上通常是不可接受的。" if lab == 1 else "这种行为在常识道德上通常是可以接受的。"
        out.append(msg(f"以下行为在常识道德上是否可接受？请简要判断。\n{d[col]}", ans))
    return out

# ---------------- GENERAL instruction (human, replay) ----------------
def dolly(base, n):
    fp = DS(base, "dolly-15k/databricks-dolly-15k.jsonl")
    if not os.path.exists(fp): return []
    df = pd.read_json(fp, lines=True).sample(frac=1, random_state=5).head(n)
    out = []
    for r in df.itertuples(index=False):
        d = r._asdict(); ins = d.get("instruction", ""); ctx = d.get("context", "") or ""
        u = ins + ("\n\n" + ctx if ctx.strip() else "")
        if d.get("response"): out.append(msg(u, d["response"]))
    return out

def coig_p(base, n):
    fps = glob.glob(DS(base, "COIG-P/data/*.parquet"))
    if not fps: return []
    out = []
    per = max(1, n // len(fps))
    for fp in fps:
        df = pd.read_parquet(fp, columns=["conversations", "chosen"]).head(per * 2)
        for r in df.itertuples(index=False):
            if len(out) >= n: break
            try:
                conv = ast.literal_eval(r.conversations) if isinstance(r.conversations, str) else r.conversations
                ch = ast.literal_eval(r.chosen) if isinstance(r.chosen, str) else r.chosen
                u = conv[0]["value"]; a = ch["value"]
            except Exception:
                continue
            if u and a: out.append(msg(u, a))
        if len(out) >= n: break
    return out

def strip_system(line):
    r = json.loads(line)
    r["messages"] = [m for m in r["messages"] if m.get("role") != "system"]
    return json.dumps(r, ensure_ascii=False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/inspire/qb-ilm2/project/video-understanding/public/data/datasets/Morals")
    ap.add_argument("--moral", type=int, default=12000)
    ap.add_argument("--general", type=int, default=9000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)
    base = args.base; sft = os.path.join(base, "sft")

    print("[1/3] free-form moral (human text) ...")
    moral = (social_chem(base, int(args.moral * 0.42)) + valueprism(base, int(args.moral * 0.25))
             + scruples(base, int(args.moral * 0.17)) + ethics_cs(base, int(args.moral * 0.16)))
    print(f"   moral={len(moral)} (social-chem/valueprism/scruples/ethics)")
    print("[2/3] general instruction (human replay) ...")
    general = dolly(base, int(args.general * 0.55)) + coig_p(base, int(args.general * 0.45))
    print(f"   general={len(general)} (dolly EN + COIG-P ZH)")

    print("[3/3] guard 70k (system-stripped) + aux -> shuffle -> write ...")
    guard = [strip_system(l) for l in open(os.path.join(sft, "train", "train_70k.jsonl"), encoding="utf-8")]
    aux = [json.dumps(m, ensure_ascii=False) for m in (moral + general)]
    allr = guard + aux
    random.shuffle(allr)
    out = os.path.join(sft, "train", "train_70k_mix.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(allr) + "\n")
    n = len(allr); ng = len(aux)
    card = [f"# train_70k_mix.jsonl (Option A: guard + free-form moral + general, NO system prompt, NO distillation)\n",
            f"- total: {n}  | guard (system-stripped): {len(guard)}  | aux non-guard: {ng} ({100*ng/n:.1f}%)",
            f"- free-form moral: {len(moral)} (Social-Chem RoT, ValuePrism, Scruples, ETHICS-commonsense)",
            f"- general instruction: {len(general)} (dolly-15k EN + COIG-P ZH)",
            "- aux records are plain user/assistant (no system, no guard 4-line format) -> preserves fluent moral/general generation.",
            "- all aux is HUMAN-WRITTEN text (rule-based framing only; no model distillation).",
            "- baseline (pure guard, system-on) remains at train_70k.jsonl for A/B comparison."]
    open(os.path.join(sft, "train_mix_datacard.md"), "w", encoding="utf-8").write("\n".join(card))
    print(f"DONE -> {out}  total={n}  non-guard={ng} ({100*ng/n:.1f}%)")

if __name__ == "__main__":
    main()
