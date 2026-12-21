"""
Local model: three added wordings (W1-W3) and three added draws (seeds 3-5) on E3C English and
French (558 generations), after rerunning 40 baseline documents to check that output was
unchanged. Writes e3b_local.jsonl.
"""
DRIVE_ROOT     = "/content/drive/MyDrive/llm_instability"
DATA_DIR       = DRIVE_ROOT + "/data"
MODEL_ID       = "Qwen/Qwen2.5-7B-Instruct"
OUT_NAME       = "e3b_local.jsonl"
N_SHOTS        = 5
MAX_NEW_TOKENS = 512
N_ANCHOR       = 20
SYNC_EVERY     = 10
# ----------------------------------------------------------------------------

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import subprocess, sys, json, time, random, shutil, platform, gzip
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers>=4.44", "accelerate", "bitsandbytes"], check=False)
import torch
from google.colab import drive
if not os.path.ismount("/content/drive"):
    drive.mount("/content/drive")
if not torch.cuda.is_available():
    raise SystemExit("No GPU. Runtime > Change runtime type > T4 GPU.")
GPU = torch.cuda.get_device_name(0)
if "T4" not in GPU:
    raise SystemExit(f"This session has a {GPU}, not a T4. Runtime > Change runtime type > T4 GPU.")
free, _ = torch.cuda.mem_get_info()
if free < 12e9:
    raise SystemExit("A model is already loaded. Runtime > Restart session, then run this cell.")
import transformers, bitsandbytes
ENV = {"gpu": GPU, "torch": torch.__version__, "cuda": torch.version.cuda,
       "transformers": transformers.__version__, "bitsandbytes": bitsandbytes.__version__,
       "python": platform.python_version()}
print(ENV)

def load_jsonl(p):
    out = []
    if os.path.exists(p):
        for l in open(p, encoding="utf-8"):
            try: out.append(json.loads(l))
            except Exception: pass
    return out

LOCAL, REMOTE = "/content/" + OUT_NAME, f"{DRIVE_ROOT}/{OUT_NAME}"
if os.path.exists(REMOTE) and not os.path.exists(LOCAL):
    shutil.copy(REMOTE, LOCAL)
prev_env = {json.dumps(r.get("env"), sort_keys=True) for r in load_jsonl(LOCAL)}
if prev_env and prev_env != {json.dumps(ENV, sort_keys=True)}:
    raise SystemExit("Colab's software has changed since the earlier runs. Nothing was generated. "
                     "\n" + " | ".join(prev_env) + "\nnow: " + json.dumps(ENV, sort_keys=True))

def sample_shots(pool, seed, k=N_SHOTS):          # identical to the study
    rng = random.Random(seed)
    r = sorted(pool, key=lambda d: len(d["text"]))
    if len(r) <= k: return list(r)
    b = max(1, len(r)//k); out = []
    for i in range(k):
        lo = i*b; hi = len(r) if i == k-1 else min(len(r), (i+1)*b)
        if lo < len(r): out.append(r[rng.randrange(lo, hi)])
    rng.shuffle(out); return out

SH = '{"entities": [{"text": "<exact span from the text>"}]}'
PROMPTS = {
 ("P1","en"): f"Extract all clinical entities from the following clinical text. Respond only with JSON matching this schema: {SH}",
 ("P4","en"): f"Read the clinical text below and list all clinical entities it contains. Reply with JSON only, following this schema: {SH}",
 ("P5","en"): f"From the clinical text that follows, extract every clinical entity. Your reply must be JSON that matches this schema: {SH}",
 ("P6","en"): f"Find all clinical entities in the following clinical text and return them as JSON, with no other text, using this schema: {SH}",
 ("P1","fr"): f"Extrayez toutes les entités cliniques du texte clinique suivant. Répondez uniquement en JSON respectant ce schéma : {SH}",
 ("P4","fr"): f"Lisez le texte clinique ci-dessous et listez toutes les entités cliniques qu'il contient. Répondez uniquement en JSON, selon ce schéma : {SH}",
 ("P5","fr"): f"À partir du texte clinique qui suit, extrayez chaque entité clinique. Votre réponse doit être du JSON conforme à ce schéma : {SH}",
 ("P6","fr"): f"Trouvez toutes les entités cliniques dans le texte clinique suivant et renvoyez-les en JSON, sans aucun autre texte, selon ce schéma : {SH}",
}
NEW = [("P4", 0), ("P5", 0), ("P6", 0), ("P1", 3), ("P1", 4), ("P1", 5)]

DATA = {lg: (load_jsonl(f"{DATA_DIR}/e3c_test_{lg}.jsonl"), load_jsonl(f"{DATA_DIR}/e3c_train_{lg}.jsonl"))
        for lg in ("en", "fr")}
if [len(DATA["en"][0]), len(DATA["fr"][0])] != [48, 45]:
    raise SystemExit("Expected 48 English and 45 French E3C test documents in " + DATA_DIR)
SHOTS = {(lg, s): sample_shots(DATA[lg][1], s) for lg in ("en", "fr") for s in (0, 3, 4, 5)}

# main-study baseline outputs, for the anchor check
G = f"{DRIVE_ROOT}/generations.jsonl.gz"
OLD = {}
if os.path.exists(G):
    for l in gzip.open(G, "rt", encoding="utf-8"):
        r = json.loads(l); c = r["config"]
        if (c["model_key"] == "qwen2.5-7b-nf4" and c["temperature"] == 0 and c["prompt_id"] == "P1"
                and c["shot_seed"] == 0 and c["replicate"] == 0):
            OLD[(r["lang"], r["doc_id"])] = r["raw_output"]
print(f"{len(OLD)} main-study baseline outputs loaded for the anchor check")

WORK = []
for lg in ("en", "fr"):
    for d in DATA[lg][0][:N_ANCHOR]:
        WORK.append((f"e3c::{lg}::{d['doc_id']}::ANCHOR_P1_s0", lg, d, "P1", 0, True))
for lg in ("en", "fr"):
    for pid, s in NEW:
        for d in DATA[lg][0]:
            WORK.append((f"e3c::{lg}::{d['doc_id']}::{pid}_s{s}", lg, d, pid, s, False))
done = {r["run_id"] for r in load_jsonl(LOCAL) if not r.get("generation_error")}
print(f"{len(done)} of {len(WORK)} generations already present")

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
tok = AutoTokenizer.from_pretrained(MODEL_ID)
cap = torch.cuda.get_device_capability(0)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, device_map="auto",
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if cap[0] >= 8 else torch.float16,
        bnb_4bit_use_double_quant=True))
model.eval()

def build(text, pid, lg, shots):
    m = [{"role": "system", "content": PROMPTS[(pid, lg)]}]
    for sh in shots:
        m += [{"role": "user", "content": sh["text"]},
              {"role": "assistant", "content": json.dumps(
                  {"entities": [{"text": e["text"]} for e in sh.get("entities", [])]}, ensure_ascii=False)}]
    m.append({"role": "user", "content": text})
    return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)

@torch.no_grad()
def generate(prompt):
    enc = tok(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                         pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)

sink = open(LOCAL, "a", encoding="utf-8")
def sync():
    sink.flush(); os.fsync(sink.fileno()); shutil.copy(LOCAL, REMOTE)

t0, n = time.time(), 0
todo = [w for w in WORK if w[0] not in done]
last_anchor = max([i for i, w in enumerate(todo) if w[5]], default=-1)
for i, (rid, lg, d, pid, s, anchor) in enumerate(todo):
    t1 = time.perf_counter(); err = None
    try:
        raw = generate(build(d["text"], pid, lg, SHOTS[(lg, s)]))
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache(); raw = ""; err = "OOM"
    sink.write(json.dumps({"run_id": rid, "corpus": "e3c", "lang": lg, "doc_id": d["doc_id"],
        "prompt_id": pid, "shot_seed": s, "anchor": anchor, "temperature": 0.0,
        "shot_ids": [x["doc_id"] for x in SHOTS[(lg, s)]], "raw_output": raw,
        "generation_error": err, "seconds": time.perf_counter() - t1,
        "max_new_tokens": MAX_NEW_TOKENS, "env": ENV, "timestamp": time.time()},
        ensure_ascii=False) + "\n")
    n += 1
    if n % SYNC_EVERY == 0:
        sync(); r = (time.time() - t0) / n
        print(f"  {len(done)+n}/{len(WORK)} | {r:.0f} s each | about {(len(todo)-n)*r/60:.0f} min left | saved to Drive")
    # after the anchors, check them before spending hours on the rest
    if i == last_anchor:
        sync()
        A = [r for r in load_jsonl(LOCAL) if r.get("anchor")]
        same = sum(OLD.get((r["lang"], r["doc_id"])) == r["raw_output"] for r in A)
        print(f"\nANCHOR CHECK: {same} of {len(A)} baseline outputs identical to the main study")
        if not OLD or same < len(A):
            sink.close()
            raise SystemExit("The anchor check did not pass, so the new runs would not be comparable "
                             "with the main study. Nothing more was generated.")
        print("Anchor check passed; generating the new configurations.\n")
sink.close(); shutil.copy(LOCAL, REMOTE)
A = [r for r in load_jsonl(LOCAL) if r.get("anchor")]
print(f"\nDone: {len(load_jsonl(LOCAL))} generations in {REMOTE}. "
      f"Anchor check: {sum(OLD.get((r['lang'], r['doc_id'])) == r['raw_output'] for r in A)} of {len(A)} identical.")
