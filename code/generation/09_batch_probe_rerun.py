"""
Batch-composition probe, confirmatory rerun on all 48 English test documents (288 generations).
Writes the records released as batching_rerun_final.jsonl.
"""
DRIVE_ROOT   = "/content/drive/MyDrive/llm_instability"
DATA_DIR     = DRIVE_ROOT + "/data"
MODEL_ID     = "Qwen/Qwen2.5-7B-Instruct"
OUT_NAME     = "batching_rerun.jsonl"
N_FIRST      = 20          # documents used by the first probe (the first 20)
N_REPLICATES = 3
N_SHOTS      = 5
MAX_TOKENS   = 256
SYNC_EVERY   = 10
SEED         = 20261214
REQUIRE_T4   = True        # the first probe ran on a T4; keep the hardware the same
# ----------------------------------------------------------------------------

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import subprocess, sys, json, time, random, re, shutil, platform
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers>=4.44", "accelerate", "bitsandbytes"], check=False)
import numpy as np, torch
from google.colab import drive
if not os.path.ismount("/content/drive"):
    drive.mount("/content/drive")

if not torch.cuda.is_available():
    raise SystemExit("No GPU. Runtime > Change runtime type > T4 GPU.")
GPU = torch.cuda.get_device_name(0)
if REQUIRE_T4 and "T4" not in GPU:
    raise SystemExit(f"This session has a {GPU}, not a T4. Runtime > Change runtime type > T4 GPU.")
free, total = torch.cuda.mem_get_info()
print(f"GPU: {GPU}   {free/1e9:.1f} GB free of {total/1e9:.1f}")
if free < 12e9:
    raise SystemExit("A model is already loaded. Runtime > Restart session, then run this cell.")

import transformers, bitsandbytes
ENV = {"gpu": GPU, "torch": torch.__version__, "cuda": torch.version.cuda,
       "transformers": transformers.__version__, "bitsandbytes": bitsandbytes.__version__,
       "python": platform.python_version()}
print(ENV)

LOCAL  = "/content/" + OUT_NAME
REMOTE = os.path.join(DRIVE_ROOT, OUT_NAME)
if os.path.exists(REMOTE) and not os.path.exists(LOCAL):
    shutil.copy(REMOTE, LOCAL)             # resume
# The runs already saved must have come from the same software; stop if Colab changed it.
_prev = {json.dumps(json.loads(l).get("env"), sort_keys=True) for l in open(LOCAL, encoding="utf-8")} if os.path.exists(LOCAL) else set()
if _prev and _prev != {json.dumps(ENV, sort_keys=True)}:
    raise SystemExit("Colab's software has changed since the earlier runs:\n  before: "
                     + " | ".join(_prev) + "\n  now:    " + json.dumps(ENV, sort_keys=True)
                     + "\nNothing was generated.")

def load_jsonl(p):
    out = []
    if os.path.exists(p):
        for l in open(p, encoding="utf-8"):
            try: out.append(json.loads(l))
            except Exception: pass
    return out

TEST = load_jsonl(os.path.join(DATA_DIR, "e3c_test_en.jsonl"))
POOL = load_jsonl(os.path.join(DATA_DIR, "e3c_train_en.jsonl"))
if len(TEST) != 48 or not POOL:
    raise SystemExit(f"Expected 48 English test documents in {DATA_DIR}, found {len(TEST)}.")
FIRST = {d["doc_id"] for d in TEST[:N_FIRST]}
print(f"{len(TEST)} documents ({N_FIRST} from the first probe, {len(TEST)-N_FIRST} new); "
      f"{len(POOL)} in the demonstration pool")

SCHEMA = '{"entities": [{"text": "<exact span from the text>"}]}'
P1 = (f"Extract all clinical entities from the following clinical text. "
      f"Respond only with JSON matching this schema: {SCHEMA}")

def sample_shots(seed=0, k=N_SHOTS):        # identical to the main study
    rng = random.Random(seed)
    r = sorted(POOL, key=lambda d: len(d["text"]))
    if len(r) <= k: return list(r)
    b = max(1, len(r)//k); out = []
    for i in range(k):
        lo = i*b; hi = len(r) if i == k-1 else min(len(r), (i+1)*b)
        if lo < len(r): out.append(r[rng.randrange(lo, hi)])
    rng.shuffle(out); return out
SHOTS = sample_shots()

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
cap = torch.cuda.get_device_capability(0)
print("loading model ...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, device_map="auto",
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if cap[0] >= 8 else torch.float16,
        bnb_4bit_use_double_quant=True))
model.eval()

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

rows_done = load_jsonl(LOCAL)
done = {r["run_id"] for r in rows_done}
n_target = len(TEST) * N_REPLICATES * 2
print(f"{len(done)} of {n_target} generations already present")

# Partner draws are fixed in advance from SEED, so a resumed run uses the same ones.
prng = random.Random(SEED)
PLAN = {}
for rep in range(N_REPLICATES):
    for d in TEST:
        PLAN[(d["doc_id"], rep)] = (prng.randrange(len(POOL)), prng.random() < 0.5)

sink = open(LOCAL, "a", encoding="utf-8")
def sync():
    sink.flush(); os.fsync(sink.fileno()); shutil.copy(LOCAL, REMOTE)

t0 = time.time(); n = 0
for regime in ("A", "B"):
    print(f"=== regime {regime}: " + ("alone" if regime == "A" else "batch of two"))
    for rep in range(N_REPLICATES):
        for doc in TEST:
            rid = f"e3c::en::{doc['doc_id']}::{regime}_r{rep}"
            if rid in done: continue
            prompt = build(doc["text"]); err = None; partner = None; first = None
            t1 = time.perf_counter()
            try:
                if regime == "A":
                    raw = run_batch([prompt])[0]
                else:
                    pi, first = PLAN[(doc["doc_id"], rep)]
                    partner = POOL[pi]["doc_id"] if "doc_id" in POOL[pi] else pi
                    other = build(POOL[pi]["text"])
                    outs = run_batch([prompt, other] if first else [other, prompt])
                    raw = outs[0] if first else outs[1]
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); raw = ""; err = "OOM"
                print(f"  OOM on {doc['doc_id']} in regime {regime}")
            sink.write(json.dumps({
                "run_id": rid, "doc_id": doc["doc_id"], "regime": regime,
                "replicate": rep, "batch_size": 1 if regime == "A" else 2,
                "in_first_probe": doc["doc_id"] in FIRST,
                "partner": partner, "target_first": first,
                "generation_error": err, "raw_output": raw,
                "seconds": time.perf_counter() - t1, "max_new_tokens": MAX_TOKENS,
                "env": ENV, "timestamp": time.time()}, ensure_ascii=False) + "\n")
            n += 1
            if n % SYNC_EVERY == 0:
                sync(); r = (time.time() - t0) / n
                left = n_target - len(done) - n
                print(f"  {len(done)+n}/{n_target} | {r:.0f} s each | about {left*r/60:.0f} min left | saved to Drive")
sink.close(); shutil.copy(LOCAL, REMOTE)
print(f"\nAll generations saved to {REMOTE}")

# --------------------------- the analysis fixed in advance ------------------
from scipy.stats import fisher_exact
rows = load_jsonl(LOCAL)
def changed(regime, ids):
    out = {}
    for d in ids:
        rr = [r for r in rows if r["doc_id"] == d and r["regime"] == regime]
        if len(rr) < N_REPLICATES or any(r["generation_error"] for r in rr):
            continue                                    # incomplete or OOM: excluded, counted below
        out[d] = len({r["raw_output"] for r in rr}) > 1
    return out

ALL = [d["doc_id"] for d in TEST]
SETS = [("all 48 documents (primary)", ALL),
        ("28 new documents", [d for d in ALL if d not in FIRST]),
        ("20 documents of the first probe", [d for d in ALL if d in FIRST])]
print("\n" + "=" * 74)
print("Documents whose three raw responses were NOT all identical")
print("=" * 74)
for name, ids in SETS:
    a, b = changed("A", ids), changed("B", ids)
    keep = [d for d in ids if d in a and d in b]
    ka, kb = sum(a[d] for d in keep), sum(b[d] for d in keep)
    k = len(keep)
    p = fisher_exact([[ka, k - ka], [kb, k - kb]])[1] if k else float("nan")
    print(f"{name:34s} alone {ka:2d}/{k}   batched {kb:2d}/{k}   Fisher p = {p:.4f}"
          + (f"   ({len(ids)-k} excluded: OOM or incomplete)" if k < len(ids) else ""))
print("\nWhen it has finished, the file is in Drive as", REMOTE)
