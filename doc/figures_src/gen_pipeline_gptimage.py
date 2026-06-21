import urllib.request, json, base64, sys, os
# API key read from env: export AIGW_API_KEY=sk-... ; gateway via AIGW_BASE (optional)
B=os.environ.get("AIGW_API_KEY") or sys.exit("set AIGW_API_KEY env var")
BASE=os.environ.get("AIGW_BASE","https://aigw.sotatts.online")
model=sys.argv[1]; out=sys.argv[2]
prompt=(
"A clean modern horizontal pipeline infographic for a machine-learning paper. Flat vector style, "
"pure white background, soft palette (blue, teal, purple, amber, green). Six rounded cards in a row, "
"connected by simple right-pointing arrows, each card with a small minimalist line icon above a short crisp English label. "
"Labels in order: 'Data Assembly', 'Balance & Mix', 'LoRA Fine-tuning', 'Checkpoint Selection', 'Merge & Deploy', 'vLLM Evaluation'. "
"Small numeric badges 1 to 6 on the cards. Professional, minimal, high contrast, accurate readable sans-serif text, publication quality, wide 16:9 layout."
)
req=urllib.request.Request(BASE+"/v1/responses",
 data=json.dumps({"model":model,"input":[{"role":"user","content":prompt}]}).encode(),
 headers={"Authorization":"Bearer "+B,"Content-Type":"application/json"})
try:
    raw=urllib.request.urlopen(req,timeout=300).read().decode("utf-8","replace")
except Exception as e:
    print("HTTP ERR",e); sys.exit(1)
events=[]
for line in raw.splitlines():
    if line.startswith("data:"):
        try: events.append(json.loads(line[5:].strip()))
        except: pass
img=None
def scan(o):
    global img
    if img: return
    if isinstance(o,dict):
        for k,v in o.items():
            if k in("result","b64_json","image","b64") and isinstance(v,str) and len(v)>1000: img=v;return
            scan(v)
    elif isinstance(o,list):
        for v in o: scan(v)
for e in events: scan(e)
if img:
    open(out,"wb").write(base64.b64decode(img)); print("SAVED",out,len(base64.b64decode(img)))
else:
    print("NO IMAGE types:",sorted(set(e.get('type','?') for e in events)))
    err=[e for e in events if e.get('type')=='error']
    if err: print("ERR:",json.dumps(err[-1])[:300])
