"""
The same 8-configuration grid for GPT-4o-mini (gpt-4o-mini-2024-07-18) through the OpenAI API
on E3C English and French. Appends to generations.jsonl.
"""
OPENAI_API_KEY = ""          # <-- paste your key here
MODEL          = "gpt-4o-mini"
MODEL_KEY      = "gpt-4o-mini-api"     # how it appears in the results file

MAX_SPEND_USD  = 2.00        # hard stop; set below your actual balance
PRICE_IN_PER_1M  = 0.15      # verify current rates on OpenAI's pricing page
PRICE_OUT_PER_1M = 0.60

DRIVE_ROOT     = "/content/drive/MyDrive/llm_instability"
DATA_DIR       = DRIVE_ROOT + "/data"
N_SHOTS        = 5
MAX_TOKENS     = 768
CONCURRENCY    = 6           # lower this if you hit rate limits
PROGRESS_EVERY = 25
# ----------------------------------------------------------------------------

import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "openai"], check=False)

import os, json, time, random, hashlib, re, threading
from dataclasses import dataclass, asdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict
from itertools import combinations
import numpy as np

from google.colab import drive
if not os.path.ismount("/content/drive"):
    drive.mount("/content/drive")

if not OPENAI_API_KEY.strip():
    raise SystemExit("Paste your API key into OPENAI_API_KEY first.")

from openai import OpenAI
client = OpenAI(api_key=OPENAI_API_KEY)

GEN = os.path.join(DRIVE_ROOT, "generations.jsonl")

def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

CORPORA = {"e3c":  {"labels": ["CLINENTITY"], "single_type": True, "langs": ["en", "fr"]},
           "i2b2": {"labels": ["PROBLEM", "TEST", "TREATMENT"],
                    "single_type": False, "langs": ["en"]}}
DATASETS = {}
for cn, cfg in CORPORA.items():
    for lang in cfg["langs"]:
        tp = os.path.join(DATA_DIR, f"{cn}_test_{lang}.jsonl")
        rp = os.path.join(DATA_DIR, f"{cn}_train_{lang}.jsonl")
        if os.path.exists(tp) and os.path.exists(rp):
            DATASETS[(cn, lang)] = {"test": load_jsonl(tp), "pool": load_jsonl(rp),
                                    "cfg": cfg}
            print(f"{cn}/{lang}: {len(DATASETS[(cn,lang)]['test'])} test docs")
if not DATASETS:
    raise SystemExit(f"No corpora in {DATA_DIR}")

# -------------------- prompts (identical wording to the local runs) ----------
def schema_hint(cfg):
    return ('{"entities": [{"text": "<exact span from the text>"}]}'
            if cfg["single_type"] else
            '{"entities": [{"text": "<exact span>", "label": "<one of: %s>"}]}'
            % ", ".join(cfg["labels"]))

def prompt_text(pid, lang, cfg):
    what = "all clinical entities" if cfg["single_type"] else \
           "all medical problems, tests and treatments"
    what_fr = "toutes les entités cliniques" if cfg["single_type"] else \
              "tous les problèmes médicaux, examens et traitements"
    sh = schema_hint(cfg)
    return {
      ("P1","en"): f"Extract {what} from the following clinical text. "
                   f"Respond only with JSON matching this schema: {sh}",
      ("P2","en"): f"Identify every one of {what} mentioned in the clinical text below. "
                   f"Return your answer as JSON only, in this format: {sh}",
      ("P3","en"): f"Your task is to find {what} in the clinical text provided. "
                   f"Output JSON and nothing else, using this structure: {sh}",
      ("P1","fr"): f"Extrayez {what_fr} du texte clinique suivant. "
                   f"Répondez uniquement en JSON respectant ce schéma : {sh}",
      ("P2","fr"): f"Identifiez chacune de {what_fr} mentionnées dans le texte clinique "
                   f"ci-dessous. Renvoyez uniquement du JSON, au format : {sh}",
      ("P3","fr"): f"Votre tâche consiste à trouver {what_fr} dans le texte clinique "
                   f"fourni. Produisez du JSON et rien d'autre, selon cette structure : {sh}",
    }[(pid, lang)]

def build_messages(txt, pid, lang, shots, cfg):
    m = [{"role": "system", "content": prompt_text(pid, lang, cfg)}]
    for sh in shots:
        gold = ({"entities": [{"text": e["text"]} for e in sh.get("entities", [])]}
                if cfg["single_type"] else
                {"entities": [{"text": e["text"], "label": e["label"]}
                              for e in sh.get("entities", [])]})
        m += [{"role": "user", "content": sh["text"]},
              {"role": "assistant", "content": json.dumps(gold, ensure_ascii=False)}]
    m.append({"role": "user", "content": txt})
    return m

def sample_shots(pool, seed, k):
    rng = random.Random(seed)
    ranked = sorted(pool, key=lambda d: len(d["text"]))
    if len(ranked) <= k: return list(ranked)
    b = max(1, len(ranked)//k); out = []
    for i in range(k):
        lo = i*b; hi = len(ranked) if i == k-1 else min(len(ranked), (i+1)*b)
        if lo < len(ranked): out.append(ranked[rng.randrange(lo, hi)])
    rng.shuffle(out); return out

@dataclass(frozen=True)
class Cfg:
    model_key: str; temperature: float; prompt_id: str
    shot_seed: int; replicate: int; axis: str; n_shots: int = N_SHOTS
    @property
    def cid(self):
        return hashlib.sha1((f"{self.model_key}|T{self.temperature}|{self.prompt_id}"
                             f"|s{self.shot_seed}|r{self.replicate}"
                             f"|k{self.n_shots}").encode()).hexdigest()[:12]

def reduced_grid(mk):
    """Same 8 configs as the Llama job: floor pair, prompt arm, few-shot arm,
    temperature arm, all sharing one baseline."""
    c  = [Cfg(mk,0.0,"P1",0,0,"baseline"), Cfg(mk,0.0,"P1",0,1,"temp")]
    c += [Cfg(mk,0.0,p,0,0,"prompt") for p in ("P2","P3")]
    c += [Cfg(mk,0.0,"P1",s,0,"shot") for s in (1,2)]
    c += [Cfg(mk,0.7,"P1",0,r,"temp") for r in range(2)]
    assert len(c) == 8
    return c

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.MULTILINE)
def parse_and_resolve(raw, doc_text, cfg):
    txt = _FENCE.sub("", raw).strip()
    try: obj = json.loads(txt)
    except json.JSONDecodeError: return False, "json_decode", [], 0
    if not isinstance(obj, dict): return False, "not_object", [], 0
    if "entities" not in obj or not isinstance(obj["entities"], list):
        return False, "missing_key", [], 0
    out, unres, cur = [], 0, {}
    for ent in obj["entities"]:
        if isinstance(ent, str): surface, label = ent, cfg["labels"][0]
        elif isinstance(ent, dict) and "text" in ent:
            surface = str(ent["text"])
            label = (cfg["labels"][0] if cfg["single_type"]
                     else str(ent.get("label","")).upper().strip() or "UNSPECIFIED")
        else: return False, "bad_entity", [], 0
        i = doc_text.find(surface, cur.get(surface, 0))
        if i == -1: i = doc_text.find(surface)
        if i == -1: unres += 1; continue
        cur[surface] = i + max(1, len(surface))
        out.append({"start": i, "end": i+len(surface), "label": label, "text": surface})
    return True, None, out, unres

# ------------------------------ work list ------------------------------------
def done_ids(p):
    if not os.path.exists(p): return set()
    s = set()
    for l in open(p, encoding="utf-8"):
        try: s.add(json.loads(l)["run_id"])
        except Exception: pass
    return s

completed = done_ids(GEN)
work, shot_cache = [], {}
for lang in ("en", "fr"):
    for cfg in reduced_grid(MODEL_KEY):
        for (cn, lg), ds in DATASETS.items():
            if lg != lang: continue
            ck = (cn, lg, cfg.shot_seed)
            if ck not in shot_cache:
                shot_cache[ck] = sample_shots(ds["pool"], cfg.shot_seed, N_SHOTS)
            for doc in ds["test"]:
                rid = f"{cn}::{lg}::{doc['doc_id']}::{cfg.cid}"
                if rid not in completed:
                    work.append((rid, cn, lg, doc, cfg))
print(f"\n{len(work)} generations pending for {MODEL_KEY}")

est = len(work) * (3500 * PRICE_IN_PER_1M + 400 * PRICE_OUT_PER_1M) / 1e6
print(f"rough cost estimate: ${est:.2f}   (hard cap ${MAX_SPEND_USD:.2f})")
if not work:
    raise SystemExit("Nothing to do.")

# ------------------------------ API call -------------------------------------
lock = threading.Lock()
spend = {"usd": 0.0, "in": 0, "out": 0}
stop_flag = threading.Event()

def call_one(item):
    rid, cn, lg, doc, cfg = item
    if stop_flag.is_set():
        return None
    ds = DATASETS[(cn, lg)]; ccfg = ds["cfg"]
    shots = shot_cache[(cn, lg, cfg.shot_seed)]
    msgs = build_messages(doc["text"], cfg.prompt_id, lg, shots, ccfg)

    # Identical settings must mean an identical request. At T=0 both replicates
    # use the same seed, so any difference between them is server-side
    # nondeterminism.
    seed = 0 if cfg.temperature == 0.0 else cfg.replicate

    raw, err, lp, n_in, n_out = "", None, [], 0, 0
    t0 = time.perf_counter()
    for attempt in range(5):
        try:
            r = client.chat.completions.create(
                model=MODEL, messages=msgs, temperature=cfg.temperature,
                max_tokens=MAX_TOKENS, seed=seed, logprobs=True)
            raw = r.choices[0].message.content or ""
            try:
                lp = [t.logprob for t in r.choices[0].logprobs.content]
            except Exception:
                lp = []
            n_in, n_out = r.usage.prompt_tokens, r.usage.completion_tokens
            err = None
            break
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            if attempt < 4:
                time.sleep(2 ** attempt)      # backoff on rate limits
    dt = time.perf_counter() - t0

    ok, mode, ents, unres = parse_and_resolve(raw, doc["text"], ccfg)
    rec = {"run_id": rid, "corpus": cn, "lang": lg, "doc_id": doc["doc_id"],
           "config": asdict(cfg), "config_id": cfg.cid,
           "shot_ids": [s["doc_id"] for s in shots], "generation_error": err,
           "raw_output": raw, "token_logprobs": lp,
           "n_input_tokens": n_in, "n_output_tokens": n_out, "seconds": dt,
           "schema_valid": ok, "schema_failure_mode": mode,
           "n_unresolved_spans": unres, "pred_entities": ents,
           "gold_entities": doc.get("entities", []),
           "max_new_tokens": MAX_TOKENS, "api_seed": seed,
           "api_model": MODEL, "timestamp": time.time()}
    cost = (n_in * PRICE_IN_PER_1M + n_out * PRICE_OUT_PER_1M) / 1e6
    return rec, cost

sink = open(GEN, "a", encoding="utf-8")
n_done, t_start = 0, time.time()
with ThreadPoolExecutor(max_workers=CONCURRENCY) as ex:
    futures = {ex.submit(call_one, it): it for it in work}
    for fut in as_completed(futures):
        res = fut.result()
        if res is None:
            continue
        rec, cost = res
        with lock:
            sink.write(json.dumps(rec, ensure_ascii=False) + "\n"); sink.flush()
            spend["usd"] += cost
            spend["in"] += rec["n_input_tokens"]; spend["out"] += rec["n_output_tokens"]
            n_done += 1
            if spend["usd"] >= MAX_SPEND_USD and not stop_flag.is_set():
                stop_flag.set()
                print(f"\nSPEND CAP REACHED at ${spend['usd']:.2f} — "
                      f"stopping. Re-run with a higher cap to continue.")
            if n_done % PROGRESS_EVERY == 0:
                rate = (time.time() - t_start) / n_done
                print(f"  {n_done}/{len(work)} | ${spend['usd']:.3f} spent | "
                      f"{rate:.1f}s/gen | ~{(len(work)-n_done)*rate/60:.0f} min left")
sink.close()

print(f"\n{n_done} generations done")
print(f"actual cost: ${spend['usd']:.3f}  "
      f"({spend['in']:,} input + {spend['out']:,} output tokens)")

# ---------------------- per-model summary (models kept separate) -------------
rows = load_jsonl(GEN)
def spans(r): return {(e["start"], e["end"], e["label"]) for e in r["pred_entities"]}
def pf1(a, b):
    if not a and not b: return 1.0
    if not a or not b:  return 0.0
    return 2*len(a & b)/(len(a)+len(b))
def inst(g):
    prs = list(combinations([spans(r) for r in g], 2))
    return float("nan") if not prs else 1.0 - float(np.mean([pf1(a,b) for a,b in prs]))

print("\n" + "=" * 70)
print("PER-MODEL SUMMARY  (each model measured separately)")
print("=" * 70)
for mk in sorted({r["config"]["model_key"] for r in rows}):
    if mk.startswith("encoder"): continue
    for lang in sorted({r["lang"] for r in rows}):
        sel = [r for r in rows
               if r["config"]["model_key"] == mk and r["lang"] == lang]
        if len(sel) < 10: continue
        def arm(f):
            g = defaultdict(list)
            for r in sel:
                if f(r["config"]): g[r["doc_id"]].append(r)
            v = [inst(x) for x in g.values() if len(x) >= 2]
            return float(np.nanmean(v)) if v else float("nan")
        floor  = arm(lambda c: c["temperature"] == 0.0 and c["prompt_id"] == "P1"
                     and c["shot_seed"] == 0)
        prompt = arm(lambda c: c["temperature"] == 0.0 and c["shot_seed"] == 0
                     and c["replicate"] == 0)
        shot   = arm(lambda c: c["temperature"] == 0.0 and c["prompt_id"] == "P1"
                     and c["replicate"] == 0)
        t7     = arm(lambda c: c["temperature"] == 0.7)
        valid  = np.mean([r["schema_valid"] for r in sel])
        print(f"  {mk:20s} {lang}  n={len(sel):4d}  valid {valid:.3f} | "
              f"floor {floor:.3f} | prompt {prompt:.3f} | "
              f"few-shot {shot:.3f} | T0.7 {t7:.3f}")

print("""
NOTE: if the hosted model's floor is non-zero while the local model's was
exactly zero, that is a finding in its own right — identical requests to a
hosted endpoint do not return identical answers, which local weights do.""")
