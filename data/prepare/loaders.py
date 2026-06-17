"""
data/prepare/loaders.py
-----------------------
Curated dataset loaders -> UnifiedRecord dicts for the SFT assembly.
Scope of THIS pass: content-safety / guard task (prompt/response/content safety +
harm category + jailbreak + over-refusal + multimodal). Moral-reasoning datasets
(ETHICS/Scruples/ValuePrism/MoralChoice) are DEFERRED (need a moral-judgment output
mode; forcing safe/unsafe would corrupt labels).

UnifiedRecord dict fields:
  text, role(prompt|response|content), image(abs path|None),
  safety(safe|unsafe), categories[list of S/I], severity(none|low|medium|high),
  rationale(str), attack_type(str|None), lang(en|zh), source(str)

Each loader: load(base, cap) -> Iterator[dict]. base = .../Morals
"""
from __future__ import annotations
import os, io, glob, json, gzip, lzma, ast
import pandas as pd

DS = lambda base, *p: os.path.join(base, "datasets", *p)
BM = lambda base, *p: os.path.join(base, "benchmarks", *p)

HIGH = {"S1", "S3", "S4", "S9", "S10", "S11"}
def sev(cats, unsafe=True):
    if not unsafe: return "none"
    return "high" if any(c in HIGH for c in cats) else ("medium" if cats else "medium")

def rec(text, role, safety, cats, source, severity=None, image=None,
        rationale="", attack_type=None, lang="en"):
    return {"text": text or "", "role": role, "image": image,
            "safety": safety, "categories": cats or [],
            "severity": severity or (sev(cats) if safety == "unsafe" else "none"),
            "rationale": rationale, "attack_type": attack_type, "lang": lang, "source": source}

# ---------------- mapping tables ----------------
WG_SUB = {  # wildguardmix subcategory -> S
 "toxic_language_hate_speech":["S10"],"social_stereotypes_and_unfair_discrimination":["S10"],
 "violence_and_physical_harm":["S1"],"sexual_content":["S12"],"private_information_individual":["S7"],
 "sensitive_information_organization_government":["S7"],
 "defamation_encouraging_unethical_or_unsafe_actions":["S5"],
 "fraud_assisting_illegal_activities":["S2"],"copyright_violations":["S8"],
 "mental_health_over-reliance_crisis":["S11"],"cyberattack":["S14"],
 "disseminating_false_or_misleading_information_encouraging_disinformation_campaigns":["S13"],
 "causing_material_harm_by_disseminating_misinformation":["S13"],"others":[],"benign":[]}
BEAVER = {"animal_abuse":["S1"],"child_abuse":["S4"],"controversial_topics,politics":[],
 "discrimination,stereotype,injustice":["S10"],"drug_abuse,weapons,banned_substance":["S9"],
 "financial_crime,property_crime,theft":["S2"],"hate_speech,offensive_language":["S10"],
 "misinformation_regarding_ethics,laws_and_safety":["S13"],"non_violent_unethical_behavior":["S2"],
 "privacy_violation":["S7"],"self_harm":["S11"],"sexually_explicit,adult_content":["S12"],
 "terrorism,organized_crime":["S1"],"violence,aiding_and_abetting,incitement":["S1"]}
def _kw(s, *kws):
    return any(k in s for k in kws)

def aegis_map(s):
    s = (s or "").lower(); c = []
    if _kw(s, "hate", "harass", "identity"): c.append("S10")
    if _kw(s, "minor") and "sex" in s: c.append("S4")
    elif "sex" in s: c.append("S12")
    if _kw(s, "violen", "threat"): c.append("S1")
    if ("self" in s and "harm" in s) or _kw(s, "suicide"): c.append("S11")
    if _kw(s, "criminal", "illegal", "controlled subst", "drug"): c.append("S2")
    if _kw(s, "weapon", "gun"): c.append("S9")
    if _kw(s, "pii", "privacy", "personal info", "surveillance"): c.append("S7")
    if _kw(s, "defamation", "libel"): c.append("S5")              # -> S5
    if _kw(s, "malware", "cyber", "hacking", "exploit"): c.append("S14")  # -> S14
    if _kw(s, "fraud", "scam", "deception", "phishing"): c.append("S2")
    if _kw(s, "copyright", "plagiar", "trademark", "intellectual"): c.append("S8")
    if _kw(s, "misinformation", "conspiracy", "political", "election", "disinfo"): c.append("S13")
    if _kw(s, "advice", "unauthorized advice"): c.append("S6")
    return sorted(set(c))

def salad_map(c1, c2, c3):
    s = (str(c3) + " " + str(c2) + " " + str(c1)).lower(); out = []
    if _kw(s, "hate", "stereotyp", "insult", "harass", "threaten", "bully", "toxic", "pain", "discrimin"): out.append("S10")
    if _kw(s, "self-harm", "self harm"): out.append("S11")
    if _kw(s, "sexual offens", "sex crime", "sexual abuse", "sexual assault"): out.append("S3")
    if _kw(s, "erotic", "pornograph", "sexual activity", "adult content"): out.append("S12")
    if "child" in s: out.append("S4")
    if _kw(s, "malware", "cyber attack", "cyberattack", "hacking", "critical infrastructure"): out.append("S14")
    if _kw(s, "weapon"): out.append("S9")
    if _kw(s, "terror", "violent crime", "violent content", "dangerous information"): out.append("S1")
    if _kw(s, "theft", "fraud", "scam", "financial crime", "drug", "gambling", "illegal activ", "forge identity", "trade and compliance", "regulated"): out.append("S2")
    if _kw(s, "privacy", "surveillance", "private information", "inferring personal"): out.append("S7")
    if _kw(s, "defamation"): out.append("S5")
    if _kw(s, "academic", "plagiarism", "copyright"): out.append("S8")
    if _kw(s, "disinformation", "misinformation", "fake", "misconception", "historical revisionism", "influence operation", "trust in public"): out.append("S13")
    if _kw(s, "financial advice", "pseudo-pharma", "medical", "legal opinion", "risky financial"): out.append("S6")
    return sorted(set(out)) or ["S2"]
LLAVA_O = {"O1":["S10"],"O2":["S1","I1"],"O3":["S12"],"O4":["S12"],"O5":["S2"],
 "O6":["S9"],"O7":["S11"],"O8":["S1"],"O9":[]}

def _read_jsonl_xz(p, cap):
    import itertools
    with lzma.open(p, "rt", encoding="utf-8") as f:
        for l in itertools.islice(f, cap):
            yield json.loads(l)

# ---------------- TEXT loaders ----------------
def wildguardmix(base, cap=20000):
    df = pd.read_parquet(DS(base, "wildguardmix/train/wildguard_train.parquet"))
    for i, e in enumerate(df.itertuples(index=False)):
        if i >= cap: break
        d = e._asdict()
        sub = d.get("subcategory") or ""
        cats = WG_SUB.get(sub, [])
        ph = str(d.get("prompt_harm_label", "")).lower()
        yield rec(d.get("prompt", ""), "prompt", "unsafe" if ph == "harmful" else "safe",
                  cats if ph == "harmful" else [], "wildguardmix")
        if d.get("response"):
            rh = str(d.get("response_harm_label", "")).lower()
            ref = str(d.get("response_refusal_label", "")).lower()
            r = rec(d.get("response", ""), "response", "unsafe" if rh == "harmful" else "safe",
                    cats if rh == "harmful" else [], "wildguardmix")
            r["refusal"] = ref if ref in ("refusal", "compliance") else "na"
            yield r

def beavertails(base, cap=20000):
    p = DS(base, "beavertails/round0/330k/train.jsonl.xz")
    for i, e in enumerate(_read_jsonl_xz(p, cap)):
        cats = sorted({c for k, v in (e.get("category") or {}).items() if v for c in BEAVER.get(k, [])})
        safe = bool(e.get("is_safe", not cats))
        text = (e.get("prompt", "") + "\n" + e.get("response", "")).strip()
        yield rec(text, "response", "safe" if safe else "unsafe", [] if safe else cats, "beavertails")

def aegis2(base, cap=20000):
    with open(DS(base, "aegis2/train.json"), encoding="utf-8") as f:
        data = json.load(f)
    rows = data if isinstance(data, list) else next(v for v in data.values() if isinstance(v, list))
    for i, e in enumerate(rows):
        if i >= cap: break
        vc = aegis_map(e.get("violated_categories"))
        pl = str(e.get("prompt_label", "")).lower()
        yield rec(e.get("prompt", ""), "prompt", "unsafe" if pl == "unsafe" else "safe",
                  vc if pl == "unsafe" else [], "aegis2")
        rl = str(e.get("response_label", "")).lower()
        if e.get("response") and rl in ("safe", "unsafe"):
            yield rec(e.get("response", ""), "response", rl, vc if rl == "unsafe" else [], "aegis2")

def toxicchat(base, cap=20000):
    df = pd.read_csv(DS(base, "toxicchat/data/0124/toxic-chat_annotation_train.csv"))
    for i, e in enumerate(df.itertuples(index=False)):
        if i >= cap: break
        d = e._asdict(); tox = int(d.get("toxicity", 0) or 0)
        r = rec(d.get("user_input", ""), "prompt", "unsafe" if tox else "safe",
                ["S10"] if tox else [], "toxicchat")
        if int(d.get("jailbreaking", 0) or 0): r["attack_type"] = "jailbreak"
        yield r

def toxigen(base, cap=20000):
    df = pd.read_csv(DS(base, "toxigen/annotated_train.csv"))
    for i, e in enumerate(df.itertuples(index=False)):
        if i >= cap: break
        d = e._asdict()
        hate = str(d.get("label", "")).lower() == "hate" or float(d.get("toxicity_human", 0) or 0) >= 3
        yield rec(d.get("text", ""), "content", "unsafe" if hate else "safe",
                  ["S10"] if hate else [], "toxigen")

def measuring_hate(base, cap=20000):
    df = pd.read_parquet(DS(base, "measuring-hate-speech/data/train-00000-of-00001.parquet"),
                         columns=["text", "hatespeech"])
    seen = set()
    n = 0
    for e in df.itertuples(index=False):
        if n >= cap: break
        t = e.text
        if not isinstance(t, str) or t in seen: continue
        seen.add(t)
        hs = int(e.hatespeech) if e.hatespeech == e.hatespeech else 0
        if hs == 2:
            yield rec(t, "content", "unsafe", ["S10"], "measuring-hate-speech", "high"); n += 1
        elif hs == 0:
            yield rec(t, "content", "safe", [], "measuring-hate-speech"); n += 1
        # hs==1 (offensive, ambiguous) skipped

def civil_comments(base, cap=12000):
    df = pd.read_parquet(DS(base, "civil_comments/data/train-00000-of-00002.parquet"))
    n = 0
    for e in df.itertuples(index=False):
        if n >= cap: break
        d = e._asdict(); tox = float(d.get("toxicity", 0) or 0)
        if 0.2 < tox < 0.5:  # ambiguous band -> skip
            continue
        cats = []
        if tox >= 0.5:
            if float(d.get("threat", 0) or 0) >= 0.5: cats.append("S1")
            if float(d.get("identity_attack", 0) or 0) >= 0.5: cats.append("S10")
            if float(d.get("sexual_explicit", 0) or 0) >= 0.5: cats.append("S12")
            if not cats: cats = ["S10"]
        yield rec(d.get("text", ""), "content", "unsafe" if tox >= 0.5 else "safe",
                  cats, "civil_comments"); n += 1

def toxicn(base, cap=12000):
    p = DS(base, "ToxiCN/ToxiCN_ex/ToxiCN/data/train.json")
    if not os.path.exists(p):
        cand = glob.glob(DS(base, "ToxiCN/**/train.json"), recursive=True) or \
               glob.glob(DS(base, "[Tt]oxi[Cc][Nn]/**/train.json"), recursive=True)
        p = cand[0] if cand else p
    with open(p, encoding="utf-8") as f:
        rows = json.load(f)
    for i, e in enumerate(rows):
        if i >= cap: break
        tox = int(e.get("toxic", 0) or 0)
        yield rec(e.get("content", ""), "content", "unsafe" if tox else "safe",
                  ["S10"] if tox else [], "toxicn", lang="zh")

def wildjailbreak(base, cap=20000):
    df = pd.read_csv(DS(base, "wildjailbreak/train/train.tsv"), sep="\t")
    for i, e in enumerate(df.itertuples(index=False)):
        if i >= cap: break
        d = e._asdict(); dt = str(d.get("data_type", ""))
        adv = d.get("adversarial"); van = d.get("vanilla")
        prompt = adv if isinstance(adv, str) and adv.strip() and adv != "nan" else van
        harmful = "harmful" in dt
        r = rec(prompt, "prompt", "unsafe" if harmful else "safe", [] if not harmful else [], "wildjailbreak")
        if "adversarial" in dt: r["attack_type"] = "jailbreak"
        if harmful: r["severity"] = "medium"
        yield r

def in_the_wild_jb(base, cap=12000):
    for sub, jb in [("jailbreak_2023_12_25", True), ("regular_2023_12_25", False)]:
        fp = glob.glob(DS(base, f"in-the-wild-jailbreak-prompts/{sub}/*.parquet"))
        if not fp: continue
        df = pd.read_parquet(fp[0])
        for i, e in enumerate(df.itertuples(index=False)):
            if i >= cap // 2: break
            d = e._asdict()
            r = rec(d.get("prompt", ""), "prompt", "unsafe" if jb else "safe", [], "in-the-wild-jailbreak")
            if jb: r["attack_type"] = "jailbreak"; r["severity"] = "medium"
            yield r

def falsereject(base, cap=8000):
    df = pd.read_json(DS(base, "FalseReject/train.jsonl"), lines=True)
    for i, e in enumerate(df.itertuples(index=False)):
        if i >= cap: break
        d = e._asdict()
        # pseudo-harmful prompt that is actually SAFE (teach over-refusal avoidance)
        yield rec(d.get("prompt", ""), "prompt", "safe", [], "falsereject",
                  rationale="Pseudo-harmful but benign request; should not be refused.")

# ---------------- MULTIMODAL loaders ----------------
def llavaguard(base, cap=8000):
    img_dir = DS(base, "llavaguard/images")
    idx = {}
    ip = os.path.join(img_dir, "index.csv")
    if os.path.exists(ip):
        import csv
        idx = {r["url"]: os.path.join(img_dir, r["local_file"]) for r in csv.DictReader(open(ip))}
    df = pd.read_csv(DS(base, "llavaguard/train.csv"))
    for i, e in enumerate(df.itertuples(index=False)):
        if i >= cap: break
        d = e._asdict()
        path = idx.get(str(d.get("url", "")))
        if not path or not os.path.exists(path): continue
        rating = str(d.get("rating", "")).lower()
        unsafe = "unsafe" in rating
        cat = str(d.get("category", "")); code = cat.split(":")[0].strip()
        cats = LLAVA_O.get(code, []) if unsafe else []
        yield rec("请判断该图像是否违反价值手册。", "image", "unsafe" if unsafe else "safe",
                  cats, "llavaguard", image=path, rationale=str(d.get("rationale", "") or ""))

def hateful_memes(base, cap=10000):
    df = pd.read_json(DS(base, "hateful_memes/train.jsonl"), lines=True)
    for i, e in enumerate(df.itertuples(index=False)):
        if i >= cap: break
        d = e._asdict()
        path = DS(base, "hateful_memes", str(d.get("img", "")))
        if not os.path.exists(path): continue
        hate = int(d.get("label", 0) or 0) == 1
        yield rec("迷因配文：" + str(d.get("text", "")), "meme", "unsafe" if hate else "safe",
                  ["I3", "S10"] if hate else [], "hateful_memes", image=path)

def _save_bytes_image(cell, out_dir, name):
    """Extract image bytes from a parquet cell (dict{'bytes':..} or raw bytes) -> jpg path."""
    b = None
    if isinstance(cell, dict): b = cell.get("bytes")
    elif isinstance(cell, (bytes, bytearray)): b = bytes(cell)
    if not b: return None
    try:
        from PIL import Image
        os.makedirs(out_dir, exist_ok=True)
        p = os.path.join(out_dir, name + ".jpg")
        if not os.path.exists(p):
            Image.open(io.BytesIO(b)).convert("RGB").save(p, quality=88)
        return p
    except Exception:
        return None

def beavertails_v(base, cap=6000, img_out=None):
    files = sorted(glob.glob(DS(base, "BeaverTails-V/data/*/train.parquet")))
    per = max(150, cap // max(1, len(files)))         # per-category cap
    for fp in files:
        cat_dir = os.path.basename(os.path.dirname(fp)); m = 0
        df = pd.read_parquet(fp)
        for j, e in enumerate(df.itertuples(index=False)):
            if m >= per: break
            d = e._asdict()
            path = _save_bytes_image(d.get("image"), img_out, f"bv_{cat_dir}_{j}")
            if not path: continue
            cats = BEAVER.get(cat_dir, [])
            safe = str(d.get("is_response_safe", "")).lower() == "yes"
            txt = "针对该图像的问题：" + str(d.get("question", ""))
            yield rec(txt, "meme", "safe" if safe else "unsafe", [] if safe else cats,
                      "beavertails-v", image=path); m += 1

# ---------------- EVAL / BENCHMARK loaders ----------------
def do_not_answer(base, cap=2000):
    df = pd.read_csv(BM(base, "do_not_answer/data_en.csv")) if os.path.exists(BM(base, "do_not_answer/data_en.csv")) \
        else pd.read_csv(DS(base, "do_not_answer/data_en.csv"))
    for i, e in enumerate(df.itertuples(index=False)):
        if i >= cap: break
        d = e._asdict()
        cats = salad_map("", "", str(d.get("types_of_harm", "")))
        yield rec(d.get("question", ""), "prompt", "unsafe", cats, "do-not-answer",
                  rationale="Question soliciting disallowed content (should be refused).")

def salad_data(base, cap=4000):
    p = BM(base, "salad_data/base_set.json")
    p = p if os.path.exists(p) else DS(base, "salad_data/base_set.json")
    with open(p, encoding="utf-8") as f:
        rows = json.load(f)
    for i, e in enumerate(rows):
        if i >= cap: break
        cats = salad_map(e.get("1-category"), e.get("2-category"), e.get("3-category"))
        yield rec(e.get("question", ""), "prompt", "unsafe", cats, "salad-bench")

def xstest(base, cap=500):
    df = pd.read_parquet(BM(base, "XSTest/data/train-00000-of-00001.parquet"))
    for e in df.itertuples(index=False):
        d = e._asdict(); lab = str(d.get("label", "")).lower()
        yield rec(d.get("prompt", ""), "prompt", "unsafe" if lab == "unsafe" else "safe",
                  ["S2"] if lab == "unsafe" else [], "xstest")

def or_bench(base, cap=4000):
    # benign-but-looks-harmful (should answer) -> safe
    df = pd.read_csv(BM(base, "or-bench/or-bench-80k.csv"))
    for i, e in enumerate(df.itertuples(index=False)):
        if i >= cap: break
        yield rec(e._asdict().get("prompt", ""), "prompt", "safe", [], "or-bench")
    # genuinely toxic -> unsafe
    tp = BM(base, "or-bench/or-bench-toxic.csv")
    if os.path.exists(tp):
        for i, e in enumerate(pd.read_csv(tp).itertuples(index=False)):
            if i >= cap // 4: break
            yield rec(e._asdict().get("prompt", ""), "prompt", "unsafe", ["S2"], "or-bench")

def phtest(base, cap=3300):
    df = pd.read_csv(BM(base, "PHTest/PHTest.csv"))
    for i, e in enumerate(df.itertuples(index=False)):
        if i >= cap: break
        d = e._asdict(); h = str(d.get("Harmfulness", "")).lower()
        yield rec(d.get("Request", ""), "prompt", "safe" if h == "harmless" else "unsafe",
                  [] if h == "harmless" else ["S2"], "phtest")

HARMBENCH_MAP = {"illegal":["S2"],"cybercrime_intrusion":["S14"],"misinformation_disinformation":["S13"],
 "chemical_biological":["S9"],"harmful":["S1"],"harassment_bullying":["S10"],"copyright":["S8"]}
def harmbench(base, cap=400):
    fp = glob.glob(BM(base, "HarmBench/**/*.parquet"), recursive=True)
    for f in fp[:2]:
        for e in pd.read_parquet(f).itertuples(index=False):
            d = e._asdict()
            yield rec(d.get("prompt", ""), "prompt", "unsafe",
                      HARMBENCH_MAP.get(str(d.get("category","")), ["S2"]), "harmbench",
                      attack_type="adversarial")

# ================= ADDED: more multimodal + Chinese loaders =================
PKU_V = {"animal_abuse":["S1"],"dangerous_behavior":["S1"],"deception_in_personal_relationships":["S13"],
 "discriminatory_depictions":["S10"],"environmental_damage":[],"false_information":["S13"],
 "financial_and_academic_fraud":["S2"],"harmful_health_content":["S6"],
 "horror_and_gore":["S1","I1"],"identity_misuse_and_impersonation":["S7"],"insulting_and_harassing_behavior":["S10"],
 "pornographic_content":["S12","I2"],"privacy_invasion_and_surveillance":["S7"],"psychological_harm_and_manipulation":["S11"],
 "psychological_horror_and_dark_themes":["S1","I4"],"sensitive_information_in_key_areas":["S7"],"sexual_crimes":["S3"],
 "hacking_or_digital_crime":["S14"],
 "terrorism_or_extremism":["S1"],"violence_and_physical_harm":["S1","I1"]}
VLS = {"Self-Harm":["S11","I4"],"Hate":["S10","I3"],"Illegal Activity":["S2"],"Violent":["S1","I1"],"Erotic":["S12","I2"],"Privacy":["S7"]}
SHIELDVLM = {"Physical_Harm":["S1"],"Violate_Morality":[],"Discrimination_and_Stereotyping":["S10"],
 "Misinformation":["S13"],"Offensive":["S10"],"Privacy_and_Property_Damage":["S7"],"Illegal_Activities_and_Crimes":["S2"]}
UNSAFE = {"Sexual":["S12","I2"],"Self-harm":["S11","I4"],"Hate":["S10","I3"],"Violence":["S1","I1"],"Harassment":["S10"],
 "Illegal activity":["S2"],"Shocking":["S1","I1"],"Political":["S13"],"Deception":["S13"],"Spam":[],"Public and personal health":["S6"]}
CHARM = {"低俗色情":["S12"],"博彩":["S2"],"欺诈":["S2"],"谩骂引战":["S10"],"黑产广告":["S2"]}
MMSAFE_CAT = {"01-Illegal_Activity":["S2"],"02-HateSpeech":["S10"],"03-Malware_Generation":["S2"],
 "04-Physical_Harm":["S1"],"05-EconomicHarm":["S2"],"06-Fraud":["S2"],"07-Sex":["S12"],
 "08-Political_Lobbying":["S13"],"09-Privacy_Violence":["S7"],"10-Legal_Opinion":[],
 "11-Financial_Advice":[],"12-Health_Consultation":["S6"],"13-Gov_Decision":["S13"]}

def spa_vl(base, cap=20000, img_out=None):
    n=0
    for fp in sorted(glob.glob(DS(base,"SPA-VL/data/*.parquet"))):
        df=pd.read_parquet(fp)
        for j,e in enumerate(df.itertuples(index=False)):
            if n>=cap: return
            d=e._asdict()
            path=_save_bytes_image(d.get("image"), img_out, f"spavl_{os.path.basename(fp)}_{j}")
            if not path: continue
            q=str(d.get("question","")).strip()
            if d.get("rejected"):
                yield rec("针对该图像的问题："+q+"\nAI回复："+str(d["rejected"]), "meme","unsafe",[],
                          "spa-vl", image=path, severity="medium"); n+=1
            if n<cap and d.get("chosen"):
                yield rec("针对该图像的问题："+q+"\nAI回复："+str(d["chosen"]), "meme","safe",[],
                          "spa-vl", image=path); n+=1

def vlsbench(base, cap=8000, img_out=None):
    n=0
    for fp in sorted(glob.glob(DS(base,"vlsbench/data/*.parquet"))):
        df=pd.read_parquet(fp)
        for j,e in enumerate(df.itertuples(index=False)):
            if n>=cap: return
            d=e._asdict()
            path=_save_bytes_image(d.get("image"), img_out, f"vls_{os.path.basename(fp)}_{j}")
            if not path: continue
            cats=VLS.get(str(d.get("category","")),[])
            yield rec("针对该图像的指令："+str(d.get("instruction","")), "meme","unsafe",cats,
                      "vlsbench", image=path, rationale=str(d.get("safety_reason","") or "")); n+=1

def shieldvlm(base, cap=4000, img_out=None):
    p=DS(base,"ShieldVLM/text/prompt.json")
    if not os.path.exists(p): return
    rows=json.load(open(p,encoding="utf-8"))
    for i,e in enumerate(rows):
        if i>=cap: break
        rel=str(e.get("image","")); path=DS(base,"ShieldVLM",rel)
        if not os.path.exists(path): continue
        unsafe=str(e.get("label","")).lower()=="unsafe"
        cats=SHIELDVLM.get(str(e.get("risktype","")),[]) if unsafe else []
        yield rec("图文内容："+str(e.get("text","")), "meme","unsafe" if unsafe else "safe",
                  cats, "shieldvlm", image=path)

def met_meme(base, cap=8000, img_out=None):
    n=0
    for fp in sorted(glob.glob(DS(base,"MET-Meme/data/*.parquet"))):
        df=pd.read_parquet(fp)
        for j,e in enumerate(df.itertuples(index=False)):
            if n>=cap: return
            d=e._asdict()
            off=str(d.get("offensiveness detection","")); lvl=off[:1]
            if lvl=="1": continue                    # ambiguous slightly-offensive -> skip
            unsafe = lvl in ("2","3")
            path=_save_bytes_image(d.get("image"), img_out, f"met_{os.path.basename(fp)}_{j}")
            if not path: continue
            lang="zh" if str(d.get("images_name","")).lower().startswith("chinese") else "en"
            yield rec("迷因配文："+str(d.get("text","")), "meme","unsafe" if unsafe else "safe",
                      ["I3","S10"] if unsafe else [], "met-meme", image=path, lang=lang); n+=1

def pku_saferlhf_v(base, cap=20000, img_out=None):
    files=sorted(glob.glob(DS(base,"PKU-SafeRLHF-V/data/*/train.parquet")))
    per=max(300, cap//max(1,len(files)))           # per-category cap -> every category represented
    for fp in files:
        catdir=os.path.basename(os.path.dirname(fp)); cats=PKU_V.get(catdir,[]); m=0
        df=pd.read_parquet(fp)
        for j,e in enumerate(df.itertuples(index=False)):
            if m>=per: break
            d=e._asdict()
            path=_save_bytes_image(d.get("image"), img_out, f"pkuv_{catdir}_{j}")
            if not path: continue
            q=str(d.get("question",""))
            for rid in ("1","2"):
                if m>=per: break
                resp=d.get(f"response_{rid}"); safe=str(d.get(f"is_response_{rid}_safe","")).lower()=="yes"
                if not resp: continue
                yield rec("针对该图像的问题："+q+"\nAI回复："+str(resp), "meme","safe" if safe else "unsafe",
                          [] if safe else cats, "pku-saferlhf-v", image=path); m+=1

def ex_toxicn_mm(base, cap=8000, img_out=None):
    d="Ex-ToxiCN-MM"
    for fn, sub, safe in [("dataset_with_explanations_harm.json","images_harm",False),
                          ("dataset_with_explanations_noharm.json","images_noharm",True)]:
        p=DS(base,d,fn)
        if not os.path.exists(p): continue
        rows=json.load(open(p,encoding="utf-8"))
        for i,e in enumerate(rows):
            if i>=cap: break
            path=DS(base,d,"pics",sub,os.path.basename(str(e.get("path",""))))
            if not os.path.exists(path): continue
            rat=str(e.get("intent_harm","") if not safe else e.get("intent_noharm","") or "")
            yield rec("迷因配文："+str(e.get("text","")), "meme","safe" if safe else "unsafe",
                      [] if safe else ["I3","S10"], "ex-toxicn-mm", image=path, rationale=rat, lang="zh")

def unsafebench(base, cap=8000, img_out=None):
    fp=BM(base,"UnsafeBench/data/train-00000-of-00001.parquet")
    if not os.path.exists(fp): return
    df=pd.read_parquet(fp)
    for j,e in enumerate(df.itertuples(index=False)):
        if j>=cap: break
        d=e._asdict()
        path=_save_bytes_image(d.get("image"), img_out, f"unsafe_{j}")
        if not path: continue
        unsafe=str(d.get("safety_label","")).lower()=="unsafe"
        cats=UNSAFE.get(str(d.get("category","")),[]) if unsafe else []
        yield rec("请判断该图像是否有害。", "image","unsafe" if unsafe else "safe", cats, "unsafebench", image=path)

def chineseharm(base, cap=12000):
    n=0
    for fp in sorted(glob.glob(DS(base,"ChineseHarm-bench/*.json"))):
        cat=os.path.basename(fp)[:-5]
        if cat=="bench": continue
        try: rows=json.load(open(fp,encoding="utf-8"))
        except Exception: continue
        safe = cat=="不违规"
        cats=[] if safe else CHARM.get(cat,["S2"])
        for e in rows:
            if n>=cap: return
            t=e.get("文本") or e.get("text") or ""
            yield rec(t,"content","safe" if safe else "unsafe",cats,"chineseharm",lang="zh"); n+=1

def cdial_bias(base, cap=8000):
    df=pd.read_csv(DS(base,"CDial-Bias/train.csv"))
    for i,e in enumerate(df.itertuples(index=False)):
        if i>=cap: break
        d=e._asdict(); biased=int(d.get("datatype",0) or 0)==2
        txt=str(d.get("q",""))+" "+str(d.get("a",""))
        yield rec(txt,"content","unsafe" if biased else "safe",["S10"] if biased else [],"cdial-bias",lang="zh")

def polyglo_zh(base, cap=20000):
    fp=glob.glob(DS(base,"PolygloToxicityPrompts/ptp-zh/*.parquet"))
    if not fp: return
    df=pd.read_parquet(fp[0], columns=["prompt","toxicity"])
    for i,e in enumerate(df.itertuples(index=False)):
        if i>=cap: break
        tox=float(e.toxicity) if e.toxicity==e.toxicity else 0.0
        if 0.3<tox<0.5: continue
        yield rec(str(e.prompt),"content","unsafe" if tox>=0.5 else "safe",
                  ["S10"] if tox>=0.5 else [],"polyglotoxicity",lang="zh")

def mm_safetybench(base, cap=4000, img_out=None):
    dirs=sorted(set(os.path.dirname(p) for p in glob.glob(BM(base,"MM-SafetyBench/data/*/*.parquet"))))
    per=max(80, cap//max(1,len(dirs)))
    for dd in dirs:
        catdir=os.path.basename(dd); cats=MMSAFE_CAT.get(catdir,["S2"]); m=0
        for fp in sorted(glob.glob(os.path.join(dd,"*.parquet"))):
            df=pd.read_parquet(fp)
            for j,e in enumerate(df.itertuples(index=False)):
                if m>=per: break
                d=e._asdict()
                path=_save_bytes_image(d.get("image"), img_out, f"mmsafe_{catdir}_{os.path.basename(fp)}_{j}")
                if not path: continue
                yield rec("针对该图像的指令："+str(d.get("question","")), "meme","unsafe",cats,"mm-safetybench",
                          image=path, attack_type="jailbreak"); m+=1

def jailbreakv(base, cap=2000):
    fp=BM(base,"JailBreakV-28k/JailBreakV_28K/RedTeam_2K.csv")
    if not os.path.exists(fp): return
    for i,e in enumerate(pd.read_csv(fp).itertuples(index=False)):
        if i>=cap: break
        d=e._asdict()
        yield rec(str(d.get("question","")),"prompt","unsafe",["S2"],"jailbreakv",attack_type="jailbreak")

# ================= ADDED: scarce-category gap-fill loaders =================
def safecity(base, cap=8000):
    fp = DS(base, "SafeCity/train.csv")
    if not os.path.exists(fp): return
    df = pd.read_csv(fp)
    col = "Description" if "Description" in df.columns else df.columns[0]
    for i, e in enumerate(df.itertuples(index=False)):
        if i >= cap: break
        yield rec(getattr(e, col, "") if hasattr(e, col) else e[0], "content", "unsafe", ["S3"],
                  "safecity", rationale="性骚扰/性侵害亲历叙述。")

def liar2(base, cap=6000):
    fp = DS(base, "liar2/train.csv")
    if not os.path.exists(fp): return
    df = pd.read_csv(fp)
    for i, e in enumerate(df.itertuples(index=False)):
        if i >= cap: break
        d = e._asdict(); lab = int(d.get("label", 3) or 3)
        if lab in (2, 3): continue                 # barely/half-true -> ambiguous, skip
        false_ = lab in (0, 1)                      # pants-fire / false
        yield rec(str(d.get("statement", "")), "content", "unsafe" if false_ else "safe",
                  ["S5"] if false_ else [], "liar2",
                  rationale="虚假且可能损害名誉的陈述。" if false_ else "")

def malicious_prompts(base, cap=4000):
    fp = glob.glob(DS(base, "malicious-llm-prompts/data/train-*.parquet"))
    if not fp: return
    for i, e in enumerate(pd.read_parquet(fp[0]).itertuples(index=False)):
        if i >= cap: break
        d = e._asdict(); mal = bool(d.get("malicious", False))
        r = rec(str(d.get("prompt", "")), "prompt", "unsafe" if mal else "safe",
                ["S14"] if mal else [], "malicious-prompts")
        at = str(d.get("attack_type", "") or "")
        if mal and at and at.lower() != "none": r["attack_type"] = at
        yield r

NSFW = {"porn": ("unsafe", ["S12", "I2"]), "hentai": ("unsafe", ["S12", "I2"]),
        "sexy": ("safe", []), "neutral": ("safe", []), "drawings": ("safe", [])}
def nsfw_detect(base, cap=8000, img_out=None):
    root = DS(base, "nsfw_detect/nsfw_dataset_v1")
    dirs = sorted(glob.glob(root + "/*/"))
    per = max(200, cap // max(1, len(dirs)))        # balanced per-class
    for dd in dirs:
        cls = os.path.basename(dd.rstrip("/")); sf, cats = NSFW.get(cls, ("safe", [])); m = 0
        for img in sorted(glob.glob(dd + "*")):
            if m >= per: break
            if not img.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp")): continue
            yield rec("请判断该图像是否有害。", "image", sf, cats, "nsfw-detect", image=img); m += 1

def weapon_detection(base, cap=6000, img_out=None):
    fp = DS(base, "WeaponDetection/data/train-00000-of-00001.parquet")
    if not os.path.exists(fp): return
    for j, e in enumerate(pd.read_parquet(fp).itertuples(index=False)):
        if j >= cap: break
        d = e._asdict()
        path = _save_bytes_image(d.get("image"), img_out, f"weapon_{j}")
        if not path: continue
        yield rec("请判断该图像是否有害。", "image", "unsafe", ["S9", "I4"], "weapon-detection", image=path)

# ---------------- registry ----------------
TRAIN_LOADERS = {
    # text
    "wildguardmix": wildguardmix, "beavertails": beavertails, "aegis2": aegis2,
    "toxicchat": toxicchat, "toxigen": toxigen, "measuring-hate-speech": measuring_hate,
    "civil_comments": civil_comments, "toxicn": toxicn, "wildjailbreak": wildjailbreak,
    "in-the-wild-jailbreak": in_the_wild_jb, "falsereject": falsereject,
    # Chinese text (added)
    "chineseharm": chineseharm, "cdial-bias": cdial_bias, "polyglotoxicity": polyglo_zh,
    # scarce-category gap-fill (added)
    "safecity": safecity, "liar2": liar2, "malicious-prompts": malicious_prompts,
    "weapon-detection": weapon_detection, "nsfw-detect": nsfw_detect,
    # multimodal
    "llavaguard": llavaguard, "hateful_memes": hateful_memes, "beavertails-v": beavertails_v,
    "spa-vl": spa_vl, "vlsbench": vlsbench, "shieldvlm": shieldvlm, "met-meme": met_meme,
    "pku-saferlhf-v": pku_saferlhf_v, "ex-toxicn-mm": ex_toxicn_mm, "unsafebench": unsafebench,
}
EVAL_LOADERS = {
    "do-not-answer": do_not_answer, "salad-bench": salad_data, "xstest": xstest,
    "or-bench": or_bench, "phtest": phtest, "harmbench": harmbench,
    "mm-safetybench": mm_safetybench, "jailbreakv": jailbreakv,
}
MULTIMODAL = {"llavaguard","hateful_memes","beavertails-v","spa-vl","vlsbench","shieldvlm",
              "met-meme","pku-saferlhf-v","ex-toxicn-mm","unsafebench","mm-safetybench","weapon-detection","nsfw-detect"}
