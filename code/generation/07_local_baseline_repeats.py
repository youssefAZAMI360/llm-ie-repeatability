"""
Script that produced batching_control.jsonl: identical baseline runs of the local model at batch
size one for the 93 E3C test documents. Only its batch-size-one regime was used.
"""
DRIVE_ROOT   = "/content/drive/MyDrive/llm_instability"
DATA_DIR     = DRIVE_ROOT + "/data"
MODEL_ID     = "Qwen/Qwen2.5-7B-Instruct"
N_DOCS       = None        # None = all 93; set 20 for a pilot
N_REPLICATES = 3           # runs per document per regime; 3 gives 3 pairs each
N_SHOTS      = 5
MAX_TOKENS   = 384         # lower than the main run: batching multiplies memory
BATCH_LOAD   = 1           # documents batched alongside the target in regime B.
                           # Batch of 2 is enough to test the mechanism: what matters
                           # is that the reduction spans more than one sequence, not
                           # that the batch is large. A 5-shot prompt is ~3-4k tokens
                           # and attention scales with batch x length^2, so a T4 with
                           # 4-bit weights resident cannot hold much more than this.
DRY_RUN      = True        # audit first
RESET_B      = True        # clear regime B records before running (see note below)
# ----------------------------------------------------------------------------

import subprocess, sys, os, json, time, random, hashlib, re, gc
from itertools import combinations
from collections import defaultdict
import numpy as np

# No vLLM. Batch composition is varied directly through transformers, so regime A
# runs the identical code path that produced the 0.000 in the main experiment and
# the only thing that changes between regimes is what else is in the batch.
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers>=4.44", "accelerate", "bitsandbytes"], check=False)

import os as _os
# fragmentation is the difference between fitting and not on a 16 GB card
_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from google.colab import drive
if not os.path.ismount("/content/drive"):
    drive.mount("/content/drive")

if not torch.cuda.is_available():
    raise SystemExit("No GPU. Runtime > Change runtime type > GPU.")
_p = torch.cuda.get_device_properties(0)
print(f"GPU: {_p.name}  {_p.total_memory/1e9:.0f} GB")

OUT = os.path.join(DRIVE_ROOT, "batching_control.jsonl")

def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

DATA = {}
for lang in ("en", "fr"):
    tp = os.path.join(DATA_DIR, f"e3c_test_{lang}.jsonl")
    rp = os.path.join(DATA_DIR, f"e3c_train_{lang}.jsonl")
    if os.path.exists(tp) and os.path.exists(rp):
        test = load_jsonl(tp)
        if N_DOCS: test = test[:N_DOCS]
        DATA[lang] = {"test": test, "pool": load_jsonl(rp)}
        print(f"e3c/{lang}: {len(test)} documents")
if not DATA:
    raise SystemExit(f"No corpora in {DATA_DIR}")

# ---- the baseline prompt, verbatim from the main experiment -----------------
SCHEMA = '{"entities": [{"text": "<exact span from the text>"}]}'
P1 = {
 "en": f"Extract all clinical entities from the following clinical text. "
       f"Respond only with JSON matching this schema: {SCHEMA}",
 "fr": f"Extrayez toutes les entités cliniques du texte clinique suivant. "
       f"Répondez uniquement en JSON respectant ce schéma : {SCHEMA}",
}

def sample_shots(pool, seed=0, k=N_SHOTS):
    rng = random.Random(seed)
    ranked = sorted(pool, key=lambda d: len(d["text"]))
    if len(ranked) <= k: return list(ranked)
    b = max(1, len(ranked)//k); out = []
    for i in range(k):
        lo = i*b; hi = len(ranked) if i == k-1 else min(len(ranked), (i+1)*b)
        if lo < len(ranked): out.append(ranked[rng.randrange(lo, hi)])
    rng.shuffle(out); return out

SHOTS = {lg: sample_shots(DATA[lg]["pool"]) for lg in DATA}

def build_prompt(tok, text, lang):
    m = [{"role": "system", "content": P1[lang]}]
    for sh in SHOTS[lang]:
        gold = {"entities": [{"text": e["text"]} for e in sh.get("entities", [])]}
        m += [{"role": "user", "content": sh["text"]},
              {"role": "assistant", "content": json.dumps(gold, ensure_ascii=False)}]
    m.append({"role": "user", "content": text})
    return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.MULTILINE)
def find_bounded(text, surface, start=0):
    if not surface: return -1
    n, m = len(text), len(surface)
    lead = surface[0].isalnum(); tail = surface[-1].isalnum()
    i = text.find(surface, start)
    while i != -1:
        if (not (lead and i > 0 and text[i-1].isalnum())
            and not (tail and i+m < n and text[i+m].isalnum())): return i
        i = text.find(surface, i+1)
    return -1

def parse(raw, doc_text):
    txt = _FENCE.sub("", raw or "").strip()
    try: obj = json.loads(txt)
    except json.JSONDecodeError: return False, [], 0
    if not isinstance(obj, dict) or not isinstance(obj.get("entities"), list):
        return False, [], 0
    out, unres, cur = [], 0, {}
    for e in obj["entities"]:
        s_ = e if isinstance(e, str) else (e or {}).get("text")
        if not isinstance(s_, str): return False, [], 0
        i = find_bounded(doc_text, s_, cur.get(s_, 0))
        if i == -1: unres += 1; continue
        cur[s_] = i + max(1, len(s_))
        out.append({"start": i, "end": i+len(s_), "label": "CLINENTITY", "text": s_})
    return True, out, unres

n_target = sum(len(DATA[lg]["test"]) for lg in DATA) * N_REPLICATES * 2
print(f"\ntarget generations: {n_target}"
      f"  ({sum(len(DATA[lg]['test']) for lg in DATA)} docs"
      f" x {N_REPLICATES} replicates x 2 regimes)")

if DRY_RUN:
    print("\n--- regime A: batch size 1, requests strictly sequential")
    print(f"--- regime B: the target document batched with {BATCH_LOAD} other(s),")
    print("    shuffled so its position in the batch differs between replicates")
    print(f"\n    batch size {BATCH_LOAD + 1}, max_new_tokens {MAX_TOKENS}")
    print("    both are recorded per generation, so a resume cannot mix conditions")
    print("\nBoth regimes use identical weights, quantization, hardware, prompt,")
    print("demonstrations, temperature 0.0 and seed 0. The only difference is how")
    print("requests reach the scheduler.")
    print("\nDRY RUN. Set DRY_RUN = False to run.")
    raise SystemExit

# ============================== generation ==================================
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.padding_side = "left"          # required for correct decoder-only batching
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

# If this cell has already been run in this session an earlier copy of the model
# is still resident and a second load will not fit. Free it before proceeding.
for _name in ("model", "llm"):
    if _name in dir():
        try:
            exec(f"del {_name}")
        except Exception:
            pass
gc.collect(); torch.cuda.empty_cache()
_free, _total = torch.cuda.mem_get_info()
print(f"\nGPU memory before load: {_free/1e9:.1f} GB free of {_total/1e9:.1f} GB")
if _free < 7e9:
    raise SystemExit(
        "Less than 7 GB free: a previous model is still resident in this session.\n"
        "Runtime > Restart session, then run this cell once. Progress on Drive is safe.")
print("loading model (4-bit NF4, identical to the main experiment) ...")
cap = torch.cuda.get_device_capability(0)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, device_map="auto",
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if cap[0] >= 8 else torch.float16,
        bnb_4bit_use_double_quant=True))
model.eval()

@torch.no_grad()
def run_batch(prompts):
    """Generate for a list of prompts in a single forward pass.

    The batch is padded to a common length and processed together, so every
    sequence shares the same reduction over the batch dimension. A prompt's
    position in the batch, and the lengths of its neighbours, therefore affect
    the floating-point reduction order for its own logits. This is the
    mechanism the batch-invariance literature describes."""
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    out = model.generate(**enc, max_new_tokens=MAX_TOKENS, do_sample=False,
                         pad_token_id=tok.pad_token_id)
    n_in = enc["input_ids"].shape[1]
    return [tok.decode(o[n_in:], skip_special_tokens=True) for o in out]

# Regime A does not depend on BATCH_LOAD, so its records survive a change to it.
# Regime B records made at a different batch size must not be mixed with new ones.
if RESET_B and os.path.exists(OUT):
    kept = []
    for l in open(OUT, encoding="utf-8"):
        try: r = json.loads(l)
        except Exception: continue
        if r.get("regime") == "A" or r.get("batch_size") == BATCH_LOAD + 1:
            kept.append(l if l.endswith("\n") else l + "\n")
    n_before = sum(1 for _ in open(OUT, encoding="utf-8"))
    with open(OUT, "w", encoding="utf-8") as f:
        f.writelines(kept)
    print(f"regime B reset: {n_before} -> {len(kept)} records kept "
          f"(regime A, and any regime B already at batch size {BATCH_LOAD + 1})")

_free, _ = torch.cuda.mem_get_info()
print(f"GPU memory after load: {_free/1e9:.1f} GB free")
if _free < 2.0e9:
    print("  WARNING: under 2 GB free. Batching will very likely fail; consider")
    print("  MAX_TOKENS = 256, or a card with more memory.")

sink = open(OUT, "a", encoding="utf-8")
done = set()
if os.path.exists(OUT):
    for l in open(OUT, encoding="utf-8"):
        try: done.add(json.loads(l)["run_id"])
        except Exception: pass
print(f"{len(done)} generations already present\n")

BG = [d["text"] for lg in DATA for d in DATA[lg]["pool"]]

def emit(rid, lang, doc, regime, rep, raw, secs, batch_size):
    ok, ents, unres = parse(raw, doc["text"])
    sink.write(json.dumps({
        "run_id": rid, "corpus": "e3c", "lang": lang, "doc_id": doc["doc_id"],
        "regime": regime, "replicate": rep,
        "config": {"model_key": ("qwen2.5-7b-nf4-A" if regime == "A"
                              else f"qwen2.5-7b-nf4-Bb{batch_size}"), "temperature": 0.0,
                   "prompt_id": "P1", "shot_seed": 0, "replicate": rep,
                   "axis": "batching", "n_shots": N_SHOTS},
        "config_id": (f"A_r{rep}" if regime == "A" else f"Bb{batch_size}_r{rep}"),
        "schema_valid": ok,
        "n_unresolved_spans": unres, "pred_entities": ents,
        "gold_entities": doc.get("entities", []), "raw_output": raw,
        "seconds": secs, "batch_size": batch_size,
        "offsets_word_bounded": True, "strict_duplicates": True,
        "timestamp": time.time()}, ensure_ascii=False) + "\n")
    sink.flush()

t0 = time.time(); n = 0
for regime in ("A", "B"):
    print(f"=== regime {regime}: "
          + ("batch of one" if regime == "A"
             else f"continuous batching with {BATCH_LOAD} concurrent background requests"))
    for rep in range(N_REPLICATES):
        for lang in DATA:
            for doc in DATA[lang]["test"]:
                bs = (BATCH_LOAD + 1) if regime == "B" else 1
                # regime A is always batch of one, so its id carries no size and
                # stays compatible with records made before the size was tracked
                rid = (f"e3c::{lang}::{doc['doc_id']}::A_r{rep}" if regime == "A"
                       else f"e3c::{lang}::{doc['doc_id']}::Bb{bs}_r{rep}")
                if rid in done: continue
                prompt = build_prompt(tok, doc["text"], lang)
                t1 = time.perf_counter()
                if regime == "A":
                    # batch of one: nothing else in the reduction
                    raw = run_batch([prompt])[0]
                else:
                    # target request submitted alongside background traffic, so the
                    # batch it lands in differs between replicates
                    # the target is placed among BATCH_LOAD other documents, at a
                    # position that differs between replicates. Same weights, same
                    # prompt, same greedy decoding: only the batch differs.
                    bg = random.sample(BG, min(BATCH_LOAD, len(BG)))
                    batch = [(0, prompt)] + [(i + 1, build_prompt(tok, b, lang))
                                             for i, b in enumerate(bg)]
                    random.shuffle(batch)
                    try:
                        outs = run_batch([p for _, p in batch])
                    except torch.cuda.OutOfMemoryError:
                        # halve the batch and retry once, keeping the target in it.
                        # If this fires the run is no longer at a single batch size,
                        # so it is recorded per generation and reported at the end.
                        torch.cuda.empty_cache()
                        batch = batch[:max(2, len(batch)//2)]
                        if not any(t == 0 for t, _ in batch):
                            batch[0] = (0, prompt)
                        bs = len(batch)
                        outs = run_batch([p for _, p in batch])
                    pos = next(i for i, (tag, _) in enumerate(batch) if tag == 0)
                    raw = outs[pos]
                emit(rid, lang, doc, regime, rep, raw, time.perf_counter()-t1, bs)
                n += 1
                if n % 25 == 0:
                    r = (time.time()-t0)/n
                    print(f"  {n}/{n_target - len(done)} | {r:.1f}s/gen | "
                          f"~{(n_target-len(done)-n)*r/60:.0f} min left")
sink.close()
print(f"\n{n} generations written to {OUT}")

# ============================== analysis ====================================
rows = load_jsonl(OUT)
def sp(r): return {(e["start"], e["end"], e["label"]) for e in r["pred_entities"]}
def pf1(a, b):
    if not a and not b: return 1.0
    if not a or not b:  return 0.0
    return 2*len(a & b)/(len(a)+len(b))
RNG = np.random.default_rng(20260908)
def boot(v):
    v = np.array([x for x in v if not np.isnan(x)])
    if v.size == 0: return (float("nan"),)*3
    bs = v[RNG.integers(0, len(v), size=(1000, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.percentile(bs,2.5)), float(np.percentile(bs,97.5))

print("\n" + "=" * 84)
print("SAME WEIGHTS, TWO SERVING REGIMES")
print("=" * 84)
print(f"  {'regime':38s} {'instability':>20s} {'docs differing':>16s}")
res = {}
sizes = sorted({r.get("batch_size", 1) for r in rows if r["regime"] == "B"})
if len(sizes) > 1:
    print(f"  WARNING: regime B contains mixed batch sizes {sizes}. Results below")
    print("  are grouped by size; do not pool them.\n")
for regime, label in ([("A", "batch of one")] +
                      [("B", f"batch of {z}, shuffled") for z in sizes]):
    for lang in sorted({r["lang"] for r in rows}):
        g = defaultdict(list)
        for r in rows:
            if (r["regime"] == regime and r["lang"] == lang and r["schema_valid"]
                    and (regime == "A" or r.get("batch_size", 1) == int(label.split()[2].rstrip(",")))):
                g[r["doc_id"]].append(r)
        vals, nz = [], 0
        for v in g.values():
            if len(v) < 2: continue
            prs = list(combinations([sp(x) for x in v], 2))
            i = 1.0 - float(np.mean([pf1(a, b) for a, b in prs]))
            vals.append(i)
            if i > 1e-9: nz += 1
        if not vals: continue
        B = boot(vals); res[(regime, lang, label)] = B
        print(f"  {label[:28]+' '+lang:38s} {B[0]:.4f} [{B[1]:.4f},{B[2]:.4f}] "
              f"{nz:>10d}/{len(vals)}")
