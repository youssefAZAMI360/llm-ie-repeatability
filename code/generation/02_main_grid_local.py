"""
Generation grid for Qwen2.5-7B-Instruct served locally (4-bit NF4, batch size one, T4 GPU)
on E3C English and French. Writes one record per generation to generations.jsonl and resumes
after interruption.
"""
DRIVE_ROOT   = "/content/drive/MyDrive/llm_instability"
DATA_DIR     = "/content/drive/MyDrive/llm_instability/data"

MODELS_TO_RUN = ["qwen2.5-7b-nf4"]        # add "llama3.1-8b-nf4", "qwen2.5-7b-bf16"
RUN_ENCODER   = True                       # deterministic reference track
N_SHOTS       = 5
MAX_NEW_TOKENS = 512                       # lower = faster; raise if outputs truncate
I2B2_TEST_SUBSAMPLE = 50                   # None = use all
HF_TOKEN      = ""                         # needed only for gated Llama
ENCODER_MODEL = "FacebookAI/xlm-roberta-base"   # -large if you have the VRAM
ENCODER_SEEDS = [0, 1, 2, 3, 4]
ENCODER_EPOCHS = 10
SYNC_EVERY    = 20                         # push to Drive every N generations
# -----------------------------------------------------------------------------

import subprocess, sys
print("Installing dependencies (1-2 min)...")
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers>=4.44", "accelerate", "bitsandbytes", "sentencepiece"],
               check=False)

import os, json, time, math, shutil, hashlib, random, re, gc
from collections import defaultdict
from itertools import combinations
from dataclasses import dataclass, asdict

import numpy as np
import torch

from google.colab import drive
if not os.path.ismount("/content/drive"):
    drive.mount("/content/drive")

os.makedirs(DRIVE_ROOT, exist_ok=True)
LOCAL = "/content/work"; os.makedirs(LOCAL, exist_ok=True)

GEN_DRIVE = os.path.join(DRIVE_ROOT, "generations.jsonl")
ENC_DRIVE = os.path.join(DRIVE_ROOT, "encoder.jsonl")
GEN_LOCAL = os.path.join(LOCAL, "generations.jsonl")
ENC_LOCAL = os.path.join(LOCAL, "encoder.jsonl")

# pull any previous progress down from Drive so we resume rather than restart
for d, l in ((GEN_DRIVE, GEN_LOCAL), (ENC_DRIVE, ENC_LOCAL)):
    if os.path.exists(d) and not os.path.exists(l):
        shutil.copy(d, l); print(f"resumed {os.path.basename(d)} from Drive")

if torch.cuda.is_available():
    _p = torch.cuda.get_device_properties(0)
    VRAM_GB = _p.total_memory / 1e9
    _cap = torch.cuda.get_device_capability(0)
    print(f"GPU: {_p.name}  ({VRAM_GB:.0f} GB, SM{_cap[0]}{_cap[1]}, "
          f"{'bf16' if _cap[0] >= 8 else 'fp16'} compute)")
    if _cap[0] < 8:
        print("  NOTE: pre-Ampere GPU. Expect ~20-40 s per generation, so a full\n"
              "  single-model E3C grid is roughly 8-16 h. The run resumes across\n"
              "  sessions, so disconnects are safe.")
else:
    VRAM_GB = 0; print("WARNING: no GPU detected — this will be unusably slow.")

# ============================== CORPORA ======================================
# E3C Layer 1 annotates a single clinical-entity span type normalised to UMLS.
# i2b2/VA 2010 annotates three coarse types. The prompt and the schema
# validator therefore differ per corpus.
CORPORA = {
    "e3c": {
        "labels": ["CLINENTITY"],
        "single_type": True,
        "langs": ["en", "fr"],
        "test": "e3c_test_{lang}.jsonl",
        "train": "e3c_train_{lang}.jsonl",
        "subsample": None,
    },
    "i2b2": {
        "labels": ["PROBLEM", "TEST", "TREATMENT"],
        "single_type": False,
        "langs": ["en"],
        "test": "i2b2_test_{lang}.jsonl",
        "train": "i2b2_train_{lang}.jsonl",
        "subsample": I2B2_TEST_SUBSAMPLE,
    },
}

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

DATASETS = {}
for cname, cfg in CORPORA.items():
    for lang in cfg["langs"]:
        tp = os.path.join(DATA_DIR, cfg["test"].format(lang=lang))
        rp = os.path.join(DATA_DIR, cfg["train"].format(lang=lang))
        if not (os.path.exists(tp) and os.path.exists(rp)):
            print(f"skip {cname}/{lang}: files not found")
            continue
        test, train = load_jsonl(tp), load_jsonl(rp)
        if cfg["subsample"] and len(test) > cfg["subsample"]:
            test = sorted(test, key=lambda d: d["doc_id"])[:cfg["subsample"]]
        DATASETS[(cname, lang)] = {"test": test, "pool": train, "cfg": cfg}
        n_ent = sum(len(d.get("entities", [])) for d in test)
        print(f"{cname}/{lang}: {len(test)} test docs ({n_ent} entities), "
              f"{len(train)} pool docs")

if not DATASETS:
    raise SystemExit(f"No corpora found in {DATA_DIR}. Check DATA_DIR and filenames.")

# ============================== PROMPTS ======================================
def schema_hint(cfg):
    if cfg["single_type"]:
        return '{"entities": [{"text": "<exact span from the text>"}]}'
    return ('{"entities": [{"text": "<exact span>", "label": "<one of: %s>"}]}'
            % ", ".join(cfg["labels"]))

def prompt_text(pid, lang, cfg):
    what = ("all clinical entities" if cfg["single_type"]
            else "all medical problems, tests and treatments")
    what_fr = ("toutes les entités cliniques" if cfg["single_type"]
               else "tous les problèmes médicaux, examens et traitements")
    sh = schema_hint(cfg)
    T = {
        ("P1", "en"): f"Extract {what} from the following clinical text. "
                      f"Respond only with JSON matching this schema: {sh}",
        ("P2", "en"): f"Identify every one of {what} mentioned in the clinical text below. "
                      f"Return your answer as JSON only, in this format: {sh}",
        ("P3", "en"): f"Your task is to find {what} in the clinical text provided. "
                      f"Output JSON and nothing else, using this structure: {sh}",
        ("P1", "fr"): f"Extrayez {what_fr} du texte clinique suivant. "
                      f"Répondez uniquement en JSON respectant ce schéma : {sh}",
        ("P2", "fr"): f"Identifiez chacune de {what_fr} mentionnées dans le texte clinique "
                      f"ci-dessous. Renvoyez uniquement du JSON, au format : {sh}",
        ("P3", "fr"): f"Votre tâche consiste à trouver {what_fr} dans le texte clinique "
                      f"fourni. Produisez du JSON et rien d'autre, selon cette structure : {sh}",
    }
    return T[(pid, lang)]

def build_messages(doc_text, pid, lang, shots, cfg):
    msgs = [{"role": "system", "content": prompt_text(pid, lang, cfg)}]
    for sh in shots:
        if cfg["single_type"]:
            gold = {"entities": [{"text": e["text"]} for e in sh.get("entities", [])]}
        else:
            gold = {"entities": [{"text": e["text"], "label": e["label"]}
                                 for e in sh.get("entities", [])]}
        msgs.append({"role": "user", "content": sh["text"]})
        msgs.append({"role": "assistant", "content": json.dumps(gold, ensure_ascii=False)})
    msgs.append({"role": "user", "content": doc_text})
    return msgs

def sample_shots(pool, seed, k):
    """Length-stratified draw: keeps prompt composition comparable across seeds,
    so seed-to-seed variation reflects example identity, not prompt length."""
    rng = random.Random(seed)
    ranked = sorted(pool, key=lambda d: len(d["text"]))
    if len(ranked) <= k:
        return list(ranked)
    bucket = max(1, len(ranked) // k)
    shots = []
    for i in range(k):
        lo = i * bucket
        hi = len(ranked) if i == k - 1 else min(len(ranked), (i + 1) * bucket)
        if lo < len(ranked):
            shots.append(ranked[rng.randrange(lo, hi)])
    rng.shuffle(shots)
    return shots

# ============================== GRID =========================================
@dataclass(frozen=True)
class Cfg:
    model_key: str; temperature: float; prompt_id: str
    shot_seed: int; replicate: int; axis: str; n_shots: int = N_SHOTS
    @property
    def cid(self):
        raw = (f"{self.model_key}|T{self.temperature}|{self.prompt_id}"
               f"|s{self.shot_seed}|r{self.replicate}|k{self.n_shots}")
        return hashlib.sha1(raw.encode()).hexdigest()[:12]

def build_grid(mk):
    """16 configurations per document.
    baseline (T0/P1/s0) is shared by all three arms, hence 12+3+3-2 = 16.
    The T=0.0 replicate pair is the control: identical settings repeated, so any
    disagreement between them is engine nondeterminism, not sampling."""
    c = [Cfg(mk, 0.0, "P1", 0, 0, "baseline"), Cfg(mk, 0.0, "P1", 0, 1, "temp")]
    c += [Cfg(mk, 0.3, "P1", 0, r, "temp") for r in range(5)]
    c += [Cfg(mk, 0.7, "P1", 0, r, "temp") for r in range(5)]
    c += [Cfg(mk, 0.0, p, 0, 0, "prompt") for p in ("P2", "P3")]
    c += [Cfg(mk, 0.0, "P1", s, 0, "shot") for s in (1, 2)]
    assert len(c) == 16
    return c

MODEL_REGISTRY = {
    "qwen2.5-7b-nf4":  {"hf": "Qwen/Qwen2.5-7B-Instruct",        "quant": "nf4"},
    "qwen2.5-7b-bf16": {"hf": "Qwen/Qwen2.5-7B-Instruct",        "quant": "bf16"},
    "llama3.1-8b-nf4": {"hf": "meta-llama/Llama-3.1-8B-Instruct", "quant": "nf4"},
    "mistral-7b-nf4":  {"hf": "mistralai/Mistral-7B-Instruct-v0.3", "quant": "nf4"},
}

# ========================= PARSE + OFFSET RESOLUTION =========================
_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.MULTILINE)

def parse_and_resolve(raw, doc_text, cfg):
    """Parse JSON output and resolve surface strings to character offsets.
    Left-to-right cursor consumption so repeated mentions get distinct spans."""
    txt = _FENCE.sub("", raw).strip()
    try:
        obj = json.loads(txt)
    except json.JSONDecodeError:
        return False, "json_decode", [], 0
    if not isinstance(obj, dict):
        return False, "not_object", [], 0
    if "entities" not in obj or not isinstance(obj["entities"], list):
        return False, "missing_key", [], 0

    out, unresolved, cursor = [], 0, {}
    for ent in obj["entities"]:
        if isinstance(ent, str):
            surface, label = ent, cfg["labels"][0]
        elif isinstance(ent, dict) and "text" in ent:
            surface = str(ent["text"])
            label = (cfg["labels"][0] if cfg["single_type"]
                     else str(ent.get("label", "")).upper().strip())
            if not cfg["single_type"] and label not in cfg["labels"]:
                label = label or "UNSPECIFIED"
        else:
            return False, "bad_entity", [], 0

        start_from = cursor.get(surface, 0)
        i = doc_text.find(surface, start_from)
        if i == -1:
            i = doc_text.find(surface)
        if i == -1:
            unresolved += 1
            continue
        cursor[surface] = i + max(1, len(surface))
        out.append({"start": i, "end": i + len(surface), "label": label, "text": surface})
    return True, None, out, unresolved

# ============================== GENERATION ===================================
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          AutoModelForTokenClassification, Trainer, TrainingArguments,
                          set_seed)

def load_llm(spec):
    kw = {"device_map": "auto"}
    if HF_TOKEN:
        kw["token"] = HF_TOKEN
    # Ampere (SM80) and newer support bfloat16 natively; Turing (T4, SM75) does
    # not, and forcing bf16 there is slow or fails outright. Pick per GPU.
    cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    dt = torch.bfloat16 if cap[0] >= 8 else torch.float16
    if spec["quant"] == "nf4":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dt, bnb_4bit_use_double_quant=True)
    else:
        kw["torch_dtype"] = dt
    tok = AutoTokenizer.from_pretrained(spec["hf"], token=HF_TOKEN or None)
    model = AutoModelForCausalLM.from_pretrained(spec["hf"], **kw)
    model.eval()
    return model, tok

@torch.no_grad()
def generate_one(model, tok, messages, temperature):
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    in_len = inputs["input_ids"].shape[1]
    do_sample = temperature > 0.0
    t0 = time.perf_counter()
    out = model.generate(
        **inputs, max_new_tokens=MAX_NEW_TOKENS,
        do_sample=do_sample,
        temperature=temperature if do_sample else None,
        top_p=1.0 if do_sample else None,
        pad_token_id=tok.pad_token_id or tok.eos_token_id,
        return_dict_in_generate=True, output_scores=True)
    dt = time.perf_counter() - t0
    new = out.sequences[0][in_len:]
    text = tok.decode(new, skip_special_tokens=True)
    try:
        sc = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)[0]
        lp = [float(x) for x in sc.cpu().tolist() if math.isfinite(x)]
    except Exception:
        lp = []
    return {"raw_output": text, "token_logprobs": lp, "n_input_tokens": int(in_len),
            "n_output_tokens": int(len(new)), "seconds": dt}

def done_ids(path, key="run_id"):
    if not os.path.exists(path):
        return set()
    s = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                s.add(json.loads(line)[key])
            except Exception:
                continue          # truncated final line: that item is simply redone
    return s

def sync(local, drive_path):
    try:
        shutil.copy(local, drive_path)
    except Exception as e:
        print(f"  (Drive sync failed: {e})")

# ---- build the full work list -------------------------------------------------
completed = done_ids(GEN_LOCAL)
work = []
for mk in MODELS_TO_RUN:
    if mk not in MODEL_REGISTRY:
        print(f"unknown model {mk}, skipping"); continue
    if MODEL_REGISTRY[mk]["quant"] == "bf16" and VRAM_GB < 20:
        print(f"skip {mk}: needs ~16 GB VRAM, only {VRAM_GB:.0f} GB available"); continue
    for cfg in build_grid(mk):
        for (cname, lang), ds in DATASETS.items():
            for doc in ds["test"]:
                rid = f"{cname}::{lang}::{doc['doc_id']}::{cfg.cid}"
                if rid not in completed:
                    work.append((rid, cname, lang, doc, cfg))

print(f"\n{len(completed)} generations already done, {len(work)} pending")

by_model = defaultdict(list)
for item in work:
    by_model[item[4].model_key].append(item)

sink = open(GEN_LOCAL, "a", encoding="utf-8")
t_start = time.time()
n_done = 0

for mk, items in by_model.items():
    print(f"\n=== {mk}: loading ({len(items)} generations) ===")
    try:
        model, tok = load_llm(MODEL_REGISTRY[mk])
    except Exception as e:
        print(f"could not load {mk}: {e}\n(gated model? set HF_TOKEN)"); continue

    shot_cache = {}
    for i, (rid, cname, lang, doc, cfg) in enumerate(items, 1):
        ds = DATASETS[(cname, lang)]; ccfg = ds["cfg"]
        ck = (cname, lang, cfg.shot_seed)
        if ck not in shot_cache:
            shot_cache[ck] = sample_shots(ds["pool"], cfg.shot_seed, cfg.n_shots)
        shots = shot_cache[ck]

        # inert at T=0 by design: residual disagreement between the two T=0
        # replicates is engine nondeterminism, which is exactly what we measure
        torch.manual_seed(1000 * cfg.replicate + cfg.shot_seed)

        try:
            gen = generate_one(model, tok,
                               build_messages(doc["text"], cfg.prompt_id, lang, shots, ccfg),
                               cfg.temperature)
            err = None
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            gen = {"raw_output": "", "token_logprobs": [], "n_input_tokens": 0,
                   "n_output_tokens": 0, "seconds": 0.0}; err = f"OOM: {e}"
        except Exception as e:
            gen = {"raw_output": "", "token_logprobs": [], "n_input_tokens": 0,
                   "n_output_tokens": 0, "seconds": 0.0}; err = f"{type(e).__name__}: {e}"

        ok, mode, ents, unres = parse_and_resolve(gen["raw_output"], doc["text"], ccfg)
        sink.write(json.dumps({
            "run_id": rid, "corpus": cname, "lang": lang, "doc_id": doc["doc_id"],
            "config": asdict(cfg), "config_id": cfg.cid,
            "shot_ids": [s["doc_id"] for s in shots], "generation_error": err,
            **gen, "schema_valid": ok, "schema_failure_mode": mode,
            "n_unresolved_spans": unres, "pred_entities": ents,
            "gold_entities": doc.get("entities", []), "timestamp": time.time(),
        }, ensure_ascii=False) + "\n")
        sink.flush(); n_done += 1

        if n_done % SYNC_EVERY == 0:
            sync(GEN_LOCAL, GEN_DRIVE)
            rate = (time.time() - t_start) / n_done
            left = (len(work) - n_done) * rate
            print(f"  {i}/{len(items)} | {rate:.1f}s/gen | "
                  f"~{left/3600:.1f}h remaining | synced")

    del model; gc.collect(); torch.cuda.empty_cache()

sink.close(); sync(GEN_LOCAL, GEN_DRIVE)
print(f"\nGenerations complete. {n_done} new this session.")

# ========================== ENCODER BASELINE =================================
if RUN_ENCODER:
    print("\n=== encoder reference track ===")
    enc_done = done_ids(ENC_LOCAL)
    esink = open(ENC_LOCAL, "a", encoding="utf-8")

    for (cname, lang), ds in DATASETS.items():
        labels = ds["cfg"]["labels"]
        BIO = ["O"] + [f"{p}-{l}" for l in labels for p in ("B", "I")]
        L2I = {l: i for i, l in enumerate(BIO)}

        def encode(doc, tok):
            e = tok(doc["text"], truncation=True, max_length=512,
                    return_offsets_mapping=True)
            lab = [0] * len(e["input_ids"])
            for ent in doc.get("entities", []):
                first = True
                for i, (a, b) in enumerate(e["offset_mapping"]):
                    if a == b: continue
                    if a >= ent["start"] and b <= ent["end"]:
                        tag = f"{'B' if first else 'I'}-{ent['label']}"
                        lab[i] = L2I.get(tag, 0); first = False
            for i, (a, b) in enumerate(e["offset_mapping"]):
                if a == b: lab[i] = -100
            e.pop("offset_mapping"); e["labels"] = lab
            return e

        def decode_spans(pred, offsets):
            spans, cur = [], None
            for pid, (a, b) in zip(pred, offsets):
                if a == b: continue
                tag = BIO[pid] if 0 <= pid < len(BIO) else "O"
                if tag.startswith("B-"):
                    if cur: spans.append(cur)
                    cur = {"start": a, "end": b, "label": tag[2:]}
                elif tag.startswith("I-") and cur and cur["label"] == tag[2:]:
                    cur["end"] = b
                else:
                    if cur: spans.append(cur)
                    cur = None
            if cur: spans.append(cur)
            return spans

        etok = AutoTokenizer.from_pretrained(ENCODER_MODEL)

        class DS(torch.utils.data.Dataset):
            def __init__(self, docs): self.items = [encode(d, etok) for d in docs]
            def __len__(self): return len(self.items)
            def __getitem__(self, i): return self.items[i]

        for seed in ENCODER_SEEDS:
            probe = f"{cname}::{lang}::{ds['test'][0]['doc_id']}::enc_s{seed}_r0"
            if probe in enc_done:
                print(f"  {cname}/{lang} seed {seed}: already done"); continue
            print(f"  {cname}/{lang} seed {seed}: training...")
            set_seed(seed)
            emodel = AutoModelForTokenClassification.from_pretrained(
                ENCODER_MODEL, num_labels=len(BIO),
                id2label={i: l for l, i in L2I.items()}, label2id=L2I)
            Trainer(model=emodel,
                    args=TrainingArguments(output_dir=f"/content/enc_{cname}_{lang}_{seed}",
                        num_train_epochs=ENCODER_EPOCHS, per_device_train_batch_size=8,
                        learning_rate=2e-5, warmup_ratio=0.1, seed=seed,
                        save_strategy="no", logging_steps=50, report_to=[]),
                    train_dataset=DS(ds["pool"]), tokenizer=etok).train()
            emodel.eval()

            # two identical passes: demonstrates determinism rather than asserting it
            for rep in (0, 1):
                for doc in ds["test"]:
                    enc = etok(doc["text"], truncation=True, max_length=512,
                               return_offsets_mapping=True, return_tensors="pt")
                    offs = enc.pop("offset_mapping")[0].tolist()
                    enc = {k: v.to(emodel.device) for k, v in enc.items()}
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        logits = emodel(**enc).logits[0]
                    dt = time.perf_counter() - t0
                    conf, pred = torch.softmax(logits, -1).max(-1)
                    spans = decode_spans(pred.cpu().tolist(), offs)
                    esink.write(json.dumps({
                        "run_id": f"{cname}::{lang}::{doc['doc_id']}::enc_s{seed}_r{rep}",
                        "corpus": cname, "lang": lang, "doc_id": doc["doc_id"],
                        "config": {"model_key": f"encoder-{ENCODER_MODEL.split('/')[-1]}",
                                   "temperature": 0.0, "prompt_id": "NA",
                                   "shot_seed": seed, "replicate": rep,
                                   "axis": "baseline", "n_shots": 0},
                        "config_id": f"enc_s{seed}_r{rep}",
                        "schema_valid": True, "schema_failure_mode": None,
                        "n_unresolved_spans": 0,
                        "token_logprobs": torch.log(conf).cpu().tolist(),
                        "pred_entities": [dict(s, text=doc["text"][s["start"]:s["end"]])
                                          for s in spans],
                        "gold_entities": doc.get("entities", []),
                        "seconds": dt, "n_output_tokens": len(offs),
                    }, ensure_ascii=False) + "\n")
            esink.flush(); sync(ENC_LOCAL, ENC_DRIVE)
            del emodel; gc.collect(); torch.cuda.empty_cache()

    esink.close(); sync(ENC_LOCAL, ENC_DRIVE)

# ============================== ANALYSIS =====================================
print("\n=== analysis ===")
RNG = np.random.default_rng(20260822)
BOOT = 1000

rows = []
for p in (GEN_LOCAL, ENC_LOCAL):
    if os.path.exists(p):
        rows += load_jsonl(p)
print(f"{len(rows)} records loaded")

def spans_of(ents, typed=True):
    return ({(e["start"], e["end"], e["label"]) for e in ents} if typed
            else {(e["start"], e["end"], "_") for e in ents})

def pairf1(a, b):
    if not a and not b: return 1.0
    if not a or not b:  return 0.0
    return 2 * len(a & b) / (len(a) + len(b))

def instability(runs, typed=True):
    sets = [spans_of(r["pred_entities"], typed) for r in runs]
    prs = list(combinations(sets, 2))
    return float("nan") if not prs else 1.0 - float(np.mean([pairf1(a, b) for a, b in prs]))

def by_doc(rs, axis=None):
    g = defaultdict(list)
    for r in rs:
        ax = r["config"]["axis"]
        if axis is None or ax == axis or ax == "baseline":
            g[r["doc_id"]].append(r)
    return g

def boot(per_doc):
    v = np.array([x for x in per_doc.values() if not np.isnan(x)])
    if v.size == 0: return (float("nan"),) * 3
    bs = v[RNG.integers(0, len(v), size=(BOOT, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

def ent_conf(runs):
    k = len(runs); c = defaultdict(int)
    for r in runs:
        for sp in spans_of(r["pred_entities"]): c[sp] += 1
    return {s: n / k for s, n in c.items()}

def coverage_curve(rs):
    scored, tot = [], 0
    for _, runs in by_doc(rs).items():
        gold = spans_of(runs[0]["gold_entities"]); tot += len(gold)
        for sp, cf in ent_conf(runs).items(): scored.append((cf, sp in gold))
    curve = []
    for t in np.linspace(0, 1, 21):
        kept = [(c, ok) for c, ok in scored if c >= t]
        if not kept:
            curve.append({"t": float(t), "coverage": 0.0, "precision": None,
                          "recall": 0.0, "f1": 0.0}); continue
        tp = sum(ok for _, ok in kept)
        pr = tp / len(kept); rc = tp / tot if tot else 0.0
        curve.append({"t": float(t), "coverage": len(kept) / len(scored),
                      "precision": pr, "recall": rc,
                      "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0})
    return curve

def ece(rs, nb=10):
    cs, ok = [], []
    for _, runs in by_doc(rs).items():
        gold = spans_of(runs[0]["gold_entities"])
        for sp, cf in ent_conf(runs).items():
            cs.append(cf); ok.append(sp in gold)
    if not cs: return float("nan")
    cs, ok = np.array(cs), np.array(ok, float)
    edges = np.linspace(0, 1, nb + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (cs > lo) & (cs <= hi)
        if m.sum(): e += m.mean() * abs(ok[m].mean() - cs[m].mean())
    return float(e)

report = {"cells": [], "generated": time.strftime("%Y-%m-%d %H:%M")}
keys = sorted({(r["corpus"], r["lang"], r["config"]["model_key"]) for r in rows})

for cname, lang, mk in keys:
    sel = [r for r in rows if r["corpus"] == cname and r["lang"] == lang
           and r["config"]["model_key"] == mk]
    if len(sel) < 2: continue
    cell = {"corpus": cname, "lang": lang, "model": mk, "n_records": len(sel)}

    # Floor = identical-settings repeats. For the LLM that is the T=0/P1/seed-0
    # replicate pair; for the encoder it is the two passes within a single
    # training seed. Grouping on the full config (minus replicate) handles both,
    # and keeps encoder training-seed variance OUT of the inference floor.
    fgroups = defaultdict(list)
    for r in sel:
        c = r["config"]
        fgroups[(r["doc_id"], c["temperature"], c["prompt_id"], c["shot_seed"])].append(r)
    per_doc_floor = defaultdict(list)
    for (docid, *_), grp in fgroups.items():
        if len(grp) >= 2:
            per_doc_floor[docid].append(instability(grp))
    fl = {d: float(np.nanmean(v)) for d, v in per_doc_floor.items() if v}
    cell["greedy_floor"] = boot(fl)

    for ax in ("temp", "prompt", "shot"):
        pd_ = {d: instability(rs) for d, rs in by_doc(sel, ax).items() if len(rs) >= 2}
        cell[ax] = boot(pd_)

    allg = by_doc(sel)
    cell["instability_typed"]    = boot({d: instability(rs) for d, rs in allg.items()})
    cell["instability_boundary"] = boot({d: instability(rs, False) for d, rs in allg.items()})
    cell["schema_valid_rate"]    = float(np.mean([r["schema_valid"] for r in sel]))
    secs = [r["seconds"] for r in sel if r["seconds"] > 0]
    cell["median_seconds"] = float(np.median(secs)) if secs else None
    cell["gpu_hours"]      = float(np.sum(secs) / 3600) if secs else 0.0
    cell["ece"]            = ece(sel)
    cell["coverage_curve"] = coverage_curve(sel)
    report["cells"].append(cell)

    print(f"\n[{cname}/{lang}/{mk}]  n={len(sel)}")
    print(f"  greedy floor    {cell['greedy_floor'][0]:.4f} "
          f"[{cell['greedy_floor'][1]:.4f}, {cell['greedy_floor'][2]:.4f}]")
    for ax in ("temp", "prompt", "shot"):
        print(f"  {ax:<15} {cell[ax][0]:.4f} [{cell[ax][1]:.4f}, {cell[ax][2]:.4f}]")
    print(f"  schema valid    {cell['schema_valid_rate']:.3f}   "
          f"ECE {cell['ece']:.4f}   GPU {cell['gpu_hours']:.2f} h")

with open(os.path.join(DRIVE_ROOT, "report.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

import csv
with open(os.path.join(DRIVE_ROOT, "summary.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["corpus", "lang", "model", "n", "greedy_floor", "gf_lo", "gf_hi",
                "temp", "prompt", "shot", "typed", "boundary",
                "schema_valid", "ece", "median_s", "gpu_h"])
    for c in report["cells"]:
        w.writerow([c["corpus"], c["lang"], c["model"], c["n_records"],
                    *[f"{x:.4f}" for x in c["greedy_floor"]],
                    f"{c['temp'][0]:.4f}", f"{c['prompt'][0]:.4f}", f"{c['shot'][0]:.4f}",
                    f"{c['instability_typed'][0]:.4f}", f"{c['instability_boundary'][0]:.4f}",
                    f"{c['schema_valid_rate']:.3f}", f"{c['ece']:.4f}",
                    c["median_seconds"], f"{c['gpu_hours']:.2f}"])

print(f"\nSaved to {DRIVE_ROOT}:")
for fn in ("generations.jsonl", "encoder.jsonl", "report.json", "summary.csv"):
    p = os.path.join(DRIVE_ROOT, fn)
    if os.path.exists(p):
        print(f"  {fn}  ({os.path.getsize(p)/1e6:.1f} MB)")
print("\nDone. Re-run this cell any time to resume or extend.")
