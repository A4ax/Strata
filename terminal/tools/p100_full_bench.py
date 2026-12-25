import json, os, time, random, re, urllib.request, sys
from pathlib import Path

D = (
    os.environ.get("P100_DATA_DIR")
    or os.environ.get("DATA_DIR")
    or os.path.join(os.path.expanduser("~"), "strata-data", "qwen4-35b-q4kxl")
)
KEY = open(D + "/api-key.txt").read().strip()
LOG = D + "/qwen4-35b-q4kxl.log"
CORPUS = Path("/tmp/p100_bench_corpus.txt").read_text().split()
OUT = Path("/tmp/full_bench_contexts_results.json")

def post(payload, timeout=900):
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:8081/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY},
    )
    before = len(open(LOG, errors="ignore").read().splitlines())
    t0 = time.time()
    data = json.load(urllib.request.urlopen(req, timeout=timeout))
    wall = time.time() - t0
    time.sleep(0.4)
    lines = open(LOG, errors="ignore").read().splitlines()[before:]
    serve = ""
    for line in lines:
        if "strata serve: prompt " in line:
            serve = line
    return data, wall, serve

def parse_serve(line):
    m = re.search(
        r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), "
        r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+), (\d+) checkpoints",
        line,
    )
    if not m:
        return {"raw": line}
    g = m.groups()
    return {
        "prompt_tokens": int(g[0]),
        "reused_tokens": int(g[1]),
        "read_tokens": int(g[2]),
        "prefill_ms": int(g[3]),
        "prefill_tok_s": float(g[4]),
        "generated_tokens": int(g[5]),
        "decode_ms": int(g[6]),
        "decode_tok_s": float(g[7]),
        "draft_accepted": int(g[8]),
        "draft_total": int(g[9]),
        "checkpoints": int(g[10]),
    }

def make_prompt(target_tokens, ratio, index, code):
    words_n = max(64, int(round(target_tokens / ratio)))
    start = (index * 23011) % max(1, len(CORPUS) - min(len(CORPUS), words_n) - 1)
    if start + words_n > len(CORPUS):
        start = 0
    ws = CORPUS[start:start + words_n]
    needle = f"The benchmark identifier is {code}."
    ins = len(ws) // 2
    words = ws[:ins] + [needle] + ws[ins:]
    text = " ".join(words)
    text += ("\n\nQuestion: The passage contains a synthetic benchmark identifier. What is it? "
             "Start your answer with that identifier exactly, then explain in detail how a modern CPU cache hierarchy works. "
             "Write at least 200 words.")
    return text

def chat(text, max_tokens):
    payload = {
        "model": "Misia",
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "reasoning_effort": "off",
    }
    return post(payload)

# Calibrate words -> server prompt tokens with a small fresh sample.
sample = " ".join(CORPUS[5000:5600])
d, w, s = post({"model": "Misia", "messages": [{"role": "user", "content": sample}], "max_tokens": 4,
                "temperature": 0, "reasoning_effort": "off"}, timeout=120)
cal = parse_serve(s)
ratio = 2.20
print(f"CALIBRATION prompt_tokens={cal.get('prompt_tokens')} ratio={ratio:.4f}", flush=True)

results = []
for idx, target in enumerate((1024, 32768, 65536, 131072)):
    code = ["COBALT-HARBOR-5529", "AMBER-LANTERN-3147", "IRON-MEADOW-6621", "SILVER-ORIOLE-8842"][idx]
    prompt = make_prompt(target, ratio, idx + 1, code)
    try:
        d, wall, serve = chat(prompt, 256)
        content = d["choices"][0]["message"].get("content") or ""
        rec = {
            "target_context": target,
            "needle": code,
            "needle_hit": code in content,
            "wall_s": round(wall, 3),
            "chars": len(prompt),
            "answer_head": content[:120].replace("\n", " "),
            **parse_serve(serve),
        }
    except Exception as e:
        rec = {"target_context": target, "needle": code, "error": repr(e)}
    results.append(rec)
    OUT.write_text(json.dumps(results, indent=2))
    print(json.dumps(rec), flush=True)
    sys.stdout.flush()
print("DONE", flush=True)
