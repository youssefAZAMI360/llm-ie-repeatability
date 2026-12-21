"""
Batch-composition probe, first run: 20 English documents, three runs alone and three in a batch
of two, in one session. Writes batching.jsonl.
"""
DRIVE_ROOT   = "/content/drive/MyDrive/llm_instability"
DATA_DIR     = DRIVE_ROOT + "/data"
MODEL_ID     = "Qwen/Qwen2.5-7B-Instruct"

N_DOCS       = 20        # English documents
N_REPLICATES = 3
N_SHOTS      = 5
MAX_TOKENS   = 256       # ONE budget for both regimes, recorded in every record
SYNC_EVERY   = 10
DRY_RUN      = True
# ----------------------------------------------------------------------------

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import subprocess, sys, json, time, random, re, gc, shutil
from itertools import combinations
from collections import defaultdict
import numpy as np
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers>=4.44", "accelerate", "bitsandbytes"], check=False)
import torch
from google.colab import drive
if not os.path.ismount("/content/drive"):
    drive.mount("/content/drive")

if not torch.cuda.is_available():
    raise SystemExit("No GPU. Runtime > Change runtime type > GPU.")
free, total = torch.cuda.mem_get_info()
print(f"GPU: {torch.cuda.get_device_name(0)}   {free/1e9:.1f} GB free of {total/1e9:.1f}")
if free < 12e9:
    raise SystemExit(
        f"Only {free/1e9:.1f} GB free; a model is already resident.\n"
        "Runtime > Restart session, then run this cell first.")

LOCAL = "/content/batching.jsonl"          # real writes land here
REMOTE = os.path.join(DRIVE_ROOT, "batching.jsonl")
if os.path.exists(REMOTE) and not os.path.exists(LOCAL):
    shutil.copy(REMOTE, LOCAL)             # resume from whatever survived

def load_jsonl(p):
    out = []
    if os.path.exists(p):
        for l in open(p, encoding="utf-8"):
            try: out.append(json.loads(l))
            except Exception: pass
    return out

tp = os.path.join(DATA_DIR, "e3c_test_en.jsonl")
rp = os.path.join(DATA_DIR, "e3c_train_en.jsonl")
if not (os.path.exists(tp) and os.path.exists(rp)):
    raise SystemExit(f"English corpus not found in {DATA_DIR}")
TEST = load_jsonl(tp)[:N_DOCS]
POOL = load_jsonl(rp)
print(f"e3c/en: {len(TEST)} documents, {len(POOL)} in the demonstration pool")

SCHEMA = '{"entities": [{"text": "<exact span from the text>"}]}'
P1 = (f"Extract all clinical entities from the following clinical text. "
      f"Respond only with JSON matching this schema: {SCHEMA}")

def sample_shots(seed=0, k=N_SHOTS):
    rng = random.Random(seed)
    r = sorted(POOL, key=lambda d: len(d["text"]))
    if len(r) <= k: return list(r)
    b = max(1, len(r)//k); out = []
    for i in range(k):
        lo = i*b; hi = len(r) if i == k-1 else min(len(r), (i+1)*b)
        if lo < len(r): out.append(r[rng.randrange(lo, hi)])
    rng.shuffle(out); return out
SHOTS = sample_shots()

n_target = len(TEST) * N_REPLICATES * 2
print(f"\ntarget: {n_target} generations "
      f"({len(TEST)} docs x {N_REPLICATES} replicates x 2 regimes)")
print(f"token budget {MAX_TOKENS} for BOTH regimes, recorded in every record")
print(f"writing to {LOCAL}, copied to Drive every {SYNC_EVERY}")

if DRY_RUN:
    print("\nDRY RUN. Set DRY_RUN = False to run.")
    raise SystemExit

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
cap = torch.cuda.get_device_capability(0)
print("\nloading model ...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, device_map="auto",
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if cap[0] >= 8 else torch.float16,
        bnb_4bit_use_double_quant=True))
model.eval()
free, _ = torch.cuda.mem_get_info()
print(f"{free/1e9:.1f} GB free after load")

def build(text):
    m = [{"role": "system", "content": P1}]
    for sh in SHOTS:
        g = {"entities": [{"text": e["text"]} for e in sh.get("entities", [])]}
        m += [{"role": "user", "content": sh["text"]},
              {"role": "assistant", "content": json.dumps(g, ensure_ascii=False)}]
    m.append({"role": "user", "content": text})
    return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)

@torch.no_grad()
def run_batch(prompts):
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    out = model.generate(**enc, max_new_tokens=MAX_TOKENS, do_sample=False,
                         pad_token_id=tok.pad_token_id)
    n = enc["input_ids"].shape[1]
    r = [tok.decode(o[n:], skip_special_tokens=True) for o in out]
    del enc, out
    return r

_F = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.MULTILINE)
def bounded(text, surf, start=0):
    if not surf: return -1
    n, m = len(text), len(surf)
    lead, tail = surf[0].isalnum(), surf[-1].isalnum()
    i = text.find(surf, start)
    while i != -1:
        if (not (lead and i > 0 and text[i-1].isalnum())
            and not (tail and i+m < n and text[i+m].isalnum())): return i
        i = text.find(surf, i+1)
    return -1

def parse(raw, doc_text):
    t = _F.sub("", raw or "").strip()
    try: obj = json.loads(t)
    except json.JSONDecodeError: return False, [], 0
    if not isinstance(obj, dict) or not isinstance(obj.get("entities"), list):
        return False, [], 0
    out, unres, cur = [], 0, {}
    for e in obj["entities"]:
        s_ = e if isinstance(e, str) else (e or {}).get("text")
        if not isinstance(s_, str): return False, [], 0
        i = bounded(doc_text, s_, cur.get(s_, 0))
        if i == -1: unres += 1; continue
        cur[s_] = i + max(1, len(s_))
        out.append({"start": i, "end": i+len(s_), "label": "CLINENTITY", "text": s_})
    return True, out, unres

done = {r["run_id"] for r in load_jsonl(LOCAL)}
print(f"{len(done)} generations already present\n")

BG = [d["text"] for d in POOL]
sink = open(LOCAL, "a", encoding="utf-8")
t0 = time.time(); n = 0

def sync():
    sink.flush(); os.fsync(sink.fileno())
    shutil.copy(LOCAL, REMOTE)

for regime in ("A", "B"):
    print(f"=== regime {regime}: "
          + ("document alone in the batch" if regime == "A"
             else "document sharing a batch with one other, shuffled"))
    for rep in range(N_REPLICATES):
        for doc in TEST:
            rid = f"e3c::en::{doc['doc_id']}::{regime}_r{rep}"
            if rid in done: continue
            prompt = build(doc["text"])
            t1 = time.perf_counter(); err = None
            try:
                if regime == "A":
                    raw = run_batch([prompt])[0]
                else:
                    batch = [(0, prompt), (1, build(random.choice(BG)))]
                    random.shuffle(batch)
                    outs = run_batch([p for _, p in batch])
                    raw = outs[next(i for i, (t, _) in enumerate(batch) if t == 0)]
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); raw = ""; err = "OOM"
                print(f"  OOM on {doc['doc_id']} in regime {regime}")
            dt = time.perf_counter() - t1
            ok, ents, unres = parse(raw, doc["text"])
            sink.write(json.dumps({
                "run_id": rid, "corpus": "e3c", "lang": "en",
                "doc_id": doc["doc_id"], "regime": regime,
                "batch_size": 1 if regime == "A" else 2, "replicate": rep,
                "generation_error": err,
                "config": {"model_key": f"qwen2.5-7b-nf4-{regime}",
                           "temperature": 0.0, "prompt_id": "P1", "shot_seed": 0,
                           "replicate": rep, "axis": "batching", "n_shots": N_SHOTS},
                "config_id": f"{regime}_r{rep}", "schema_valid": ok,
                "n_unresolved_spans": unres, "pred_entities": ents,
                "gold_entities": doc.get("entities", []), "raw_output": raw,
                "seconds": dt, "max_new_tokens": MAX_TOKENS,
                "offsets_word_bounded": True, "strict_duplicates": True,
                "timestamp": time.time()}, ensure_ascii=False) + "\n")
            n += 1
            if n % SYNC_EVERY == 0:
                sync()
                r = (time.time()-t0)/n
                print(f"  {n}/{n_target-len(done)} | {r:.1f}s/gen | "
                      f"~{(n_target-len(done)-n)*r/60:.0f} min left | synced")
sink.close()
shutil.copy(LOCAL, REMOTE)
print(f"\n{n} generations written and synced to {REMOTE}")

# ------------------------------- verdict ------------------------------------
rows = load_jsonl(LOCAL)
def sp(r): return {(e["start"], e["end"], e["label"]) for e in r["pred_entities"]}
def pf1(a, b):
    if not a and not b: return 1.0
    if not a or not b:  return 0.0
    return 2*len(a & b)/(len(a)+len(b))
RNG = np.random.default_rng(20260908)
def boot(v):
    v = np.array([x for x in v if not np.isnan(x)])
    if v.size == 0: return (float("nan"),)*3
    b = v[RNG.integers(0, len(v), size=(1000, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.percentile(b,2.5)), float(np.percentile(b,97.5))

print("\n" + "=" * 78)
print(f"SAME WEIGHTS, SAME {MAX_TOKENS}-TOKEN BUDGET, SAME DOCUMENTS, ONE SESSION")
print("=" * 78)
res = {}
for regime, label in (("A", "alone in the batch"), ("B", "batch of two, shuffled")):
    g = defaultdict(list)
    for r in rows:
        if r["regime"] == regime and r["schema_valid"]: g[r["doc_id"]].append(r)
    vals, nz = [], 0
    for v in g.values():
        if len(v) < 2: continue
        prs = list(combinations([sp(x) for x in v], 2))
        i = 1.0 - float(np.mean([pf1(a, b) for a, b in prs]))
        vals.append(i)
        if i > 1e-9: nz += 1
    if not vals:
        print(f"  {label:26s} no document has two valid runs"); continue
    B = boot(vals); res[regime] = (B, nz, len(vals))
    print(f"  {label:26s} {B[0]:.4f} [{B[1]:.4f}, {B[2]:.4f}]   "
          f"{nz}/{len(vals)} documents differ")
