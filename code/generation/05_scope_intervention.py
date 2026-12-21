"""
Scope intervention (Section 3.6): scoped instruction P4 and its two rewordings as control,
prompt and demonstration arms for GPT-4o-mini on E3C. Appends to generations.jsonl.
"""
OPENAI_API_KEY = ""
DRY_RUN        = True          # audit + cost first; flip to False to generate

MODEL       = "gpt-4o-mini"
MODEL_KEY   = "gpt-4o-mini-api"
DRIVE_ROOT  = "/content/drive/MyDrive/llm_instability"
DATA_DIR    = DRIVE_ROOT + "/data"
N_SHOTS     = 5
MAX_TOKENS  = 768
CONCURRENCY = 6
MAX_SPEND_USD = 1.00
PRICE_IN_PER_1M, PRICE_OUT_PER_1M = 0.15, 0.60
# ----------------------------------------------------------------------------

import os, re, json, time, random, hashlib, threading, shutil, subprocess, sys
from dataclasses import dataclass, asdict
from collections import defaultdict
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np

from google.colab import drive
if not os.path.ismount("/content/drive"):
    drive.mount("/content/drive")

GEN = os.path.join(DRIVE_ROOT, "generations.jsonl")

def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

DATASETS = {}
for lang in ("en", "fr"):
    tp = os.path.join(DATA_DIR, f"e3c_test_{lang}.jsonl")
    rp = os.path.join(DATA_DIR, f"e3c_train_{lang}.jsonl")
    if os.path.exists(tp) and os.path.exists(rp):
        DATASETS[lang] = {"test": load_jsonl(tp), "pool": load_jsonl(rp)}
        print(f"e3c/{lang}: {len(DATASETS[lang]['test'])} test docs")

# ---- three scoped instructions ----------------------------------------------
# P4 is the wording already used. P4b and P4c state the SAME scope in different
# surface forms, so the prompt arm isolates rewording exactly as P1/P2/P3 do in
# the main grid. The category lists are identical across all three.
SCHEMA_EN = '{"entities": [{"text": "<exact span from the text>"}]}'
SCHEMA_FR = '{"entities": [{"text": "<segment exact>"}]}'

IN_EN  = ("a disease, disorder, symptom, sign, or pathological finding affecting "
          "the patient (for example: fever, hypertension, shortness of breath). "
          "Abbreviations of such conditions count.")
OUT_EN = ("body parts or anatomical locations; procedures, surgeries or "
          "interventions; laboratory tests, imaging studies or measurements; "
          "medications or substances; dates, durations or other temporal "
          "expressions; people, roles or departments")
IN_FR  = ("une maladie, un trouble, un sympt\u00f4me, un signe ou un r\u00e9sultat "
          "pathologique affectant le patient (par exemple : fi\u00e8vre, hypertension, "
          "essoufflement). Les abr\u00e9viations de ces affections comptent.")
OUT_FR = ("les parties du corps ou localisations anatomiques ; les proc\u00e9dures, "
          "chirurgies ou interventions ; les examens de laboratoire, examens "
          "d'imagerie ou mesures ; les m\u00e9dicaments ou substances ; les dates, "
          "dur\u00e9es ou autres expressions temporelles ; les personnes, r\u00f4les "
          "ou services")

PROMPTS = {
 ("P4", "en"):
   f"Extract clinical entities from the following clinical text.\n"
   f"A clinical entity is {IN_EN}\n"
   f"Do NOT extract: {OUT_EN}.\n"
   f"Copy each span exactly as it appears in the text. Respond only with JSON "
   f"matching this schema: {SCHEMA_EN}",
 ("P4b", "en"):
   f"Identify every clinical entity mentioned in the clinical text below.\n"
   f"Count as a clinical entity {IN_EN}\n"
   f"Exclude the following: {OUT_EN}.\n"
   f"Reproduce each span verbatim from the text. Return your answer as JSON only, "
   f"in this format: {SCHEMA_EN}",
 ("P4c", "en"):
   f"Your task is to find the clinical entities in the clinical text provided.\n"
   f"By clinical entity we mean {IN_EN}\n"
   f"The following are out of scope and must not be returned: {OUT_EN}.\n"
   f"Each span must appear exactly as written in the text. Output JSON and nothing "
   f"else, using this structure: {SCHEMA_EN}",
 ("P4", "fr"):
   f"Extrayez les entit\u00e9s cliniques du texte clinique suivant.\n"
   f"Une entit\u00e9 clinique est {IN_FR}\n"
   f"N'extrayez PAS : {OUT_FR}.\n"
   f"Copiez chaque segment exactement tel qu'il appara\u00eet dans le texte. "
   f"R\u00e9pondez uniquement en JSON respectant ce sch\u00e9ma : {SCHEMA_FR}",
 ("P4b", "fr"):
   f"Identifiez chaque entit\u00e9 clinique mentionn\u00e9e dans le texte clinique "
   f"ci-dessous.\nEst consid\u00e9r\u00e9 comme entit\u00e9 clinique {IN_FR}\n"
   f"Excluez ce qui suit : {OUT_FR}.\n"
   f"Reproduisez chaque segment mot pour mot depuis le texte. Renvoyez uniquement "
   f"du JSON, au format : {SCHEMA_FR}",
 ("P4c", "fr"):
   f"Votre t\u00e2che consiste \u00e0 trouver les entit\u00e9s cliniques dans le texte "
   f"clinique fourni.\nPar entit\u00e9 clinique, nous entendons {IN_FR}\n"
   f"Les \u00e9l\u00e9ments suivants sont hors p\u00e9rim\u00e8tre et ne doivent pas "
   f"\u00eatre renvoy\u00e9s : {OUT_FR}.\n"
   f"Chaque segment doit appara\u00eetre exactement tel qu'\u00e9crit dans le texte. "
   f"Produisez du JSON et rien d'autre, selon cette structure : {SCHEMA_FR}",
}

def sample_shots(pool, seed, k=N_SHOTS):
    rng = random.Random(seed)
    ranked = sorted(pool, key=lambda d: len(d["text"]))
    if len(ranked) <= k: return list(ranked)
    b = max(1, len(ranked)//k); out = []
    for i in range(k):
        lo = i*b; hi = len(ranked) if i == k-1 else min(len(ranked), (i+1)*b)
        if lo < len(ranked): out.append(ranked[rng.randrange(lo, hi)])
    rng.shuffle(out); return out

SHOTS = {(lg, s): sample_shots(DATASETS[lg]["pool"], s)
         for lg in DATASETS for s in (0, 1, 2)}

def build_messages(txt, pid, lang, shots):
    m = [{"role": "system", "content": PROMPTS[(pid, lang)]}]
    for sh in shots:
        gold = {"entities": [{"text": e["text"]} for e in sh.get("entities", [])]}
        m += [{"role": "user", "content": sh["text"]},
              {"role": "assistant", "content": json.dumps(gold, ensure_ascii=False)}]
    m.append({"role": "user", "content": txt}); return m

@dataclass(frozen=True)
class Cfg:
    model_key: str; temperature: float; prompt_id: str
    shot_seed: int; replicate: int; axis: str; n_shots: int = N_SHOTS
    @property
    def cid(self):
        return hashlib.sha1((f"{self.model_key}|T{self.temperature}|{self.prompt_id}"
                             f"|s{self.shot_seed}|r{self.replicate}"
                             f"|k{self.n_shots}").encode()).hexdigest()[:12]

# the five NEW configurations; (P4, s0, r0) already exists
GRID = [
    Cfg(MODEL_KEY, 0.0, "P4",  0, 1, "scope"),   # control: identical repeat
    Cfg(MODEL_KEY, 0.0, "P4b", 0, 0, "scope"),   # prompt arm
    Cfg(MODEL_KEY, 0.0, "P4c", 0, 0, "scope"),   # prompt arm
    Cfg(MODEL_KEY, 0.0, "P4",  1, 0, "scope"),   # few-shot arm
    Cfg(MODEL_KEY, 0.0, "P4",  2, 0, "scope"),   # few-shot arm
]

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.MULTILINE)
def find_bounded(text, surface, start_at=0):
    if not surface: return -1
    n, m = len(text), len(surface)
    lead = surface[0].isalnum() or surface[0] == "_"
    tail = surface[-1].isalnum() or surface[-1] == "_"
    i = text.find(surface, start_at)
    while i != -1:
        if (not (lead and i > 0 and (text[i-1].isalnum() or text[i-1] == "_"))
            and not (tail and i+m < n and (text[i+m].isalnum() or text[i+m] == "_"))):
            return i
        i = text.find(surface, i+1)
    return -1

def parse_and_resolve(raw, doc_text):
    txt = _FENCE.sub("", (raw or "")).strip()
    try: obj = json.loads(txt)
    except json.JSONDecodeError: return False, "json_decode", [], 0
    if not isinstance(obj, dict) or not isinstance(obj.get("entities"), list):
        return False, "missing_key", [], 0
    out, unres, cur = [], 0, {}
    for ent in obj["entities"]:
        surface = ent if isinstance(ent, str) else (ent or {}).get("text")
        if not isinstance(surface, str): return False, "bad_entity", [], 0
        i = find_bounded(doc_text, surface, cur.get(surface, 0))
        if i == -1: unres += 1; continue
        cur[surface] = i + max(1, len(surface))
        out.append({"start": i, "end": i+len(surface),
                    "label": "CLINENTITY", "text": surface})
    return True, None, out, unres

# ------------------------------ audit ----------------------------------------
have = set()
if os.path.exists(GEN):
    for l in open(GEN, encoding="utf-8"):
        try: have.add(json.loads(l)["run_id"])
        except Exception: pass

work = [(f"e3c::{lg}::{d['doc_id']}::{c.cid}", lg, d, c)
        for c in GRID for lg in DATASETS for d in DATASETS[lg]["test"]
        if f"e3c::{lg}::{d['doc_id']}::{c.cid}" not in have]

print(f"\nnew configurations: {len(GRID)}")
for c in GRID:
    n = sum(1 for w in work if w[3].cid == c.cid)
    print(f"   {c.prompt_id:4s} seed {c.shot_seed} rep {c.replicate}   {n} pending")
est = len(work) * (4200*PRICE_IN_PER_1M + 400*PRICE_OUT_PER_1M) / 1e6
print(f"\ntotal pending: {len(work)}   estimated cost: ${est:.2f}  (cap ${MAX_SPEND_USD:.2f})")

if DRY_RUN:
    print("\n--- P4 (English), already run ---")
    print(PROMPTS[("P4","en")][:400], "...")
    print("\n--- P4b (English), same scope reworded ---")
    print(PROMPTS[("P4b","en")][:400], "...")
    print("\nDRY RUN. Set DRY_RUN = False to generate.")
    raise SystemExit

if not OPENAI_API_KEY.strip(): raise SystemExit("Set OPENAI_API_KEY.")
if not work: raise SystemExit("Nothing pending.")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "openai"], check=False)
from openai import OpenAI
client = OpenAI(api_key=OPENAI_API_KEY)
shutil.copy(GEN, GEN + ".prescopearms.bak")

lock = threading.Lock(); spend = {"usd": 0.0}; stop = threading.Event()

def call_one(item):
    rid, lg, doc, cfg = item
    if stop.is_set(): return None
    msgs = build_messages(doc["text"], cfg.prompt_id, lg, SHOTS[(lg, cfg.shot_seed)])
    raw, err, lp, n_in, n_out = "", None, [], 0, 0
    t0 = time.perf_counter()
    for a in range(5):
        try:
            r = client.chat.completions.create(
                model=MODEL, messages=msgs, temperature=0.0,
                max_tokens=MAX_TOKENS, seed=0, logprobs=True)
            raw = r.choices[0].message.content or ""
            try: lp = [t.logprob for t in r.choices[0].logprobs.content]
            except Exception: lp = []
            n_in, n_out = r.usage.prompt_tokens, r.usage.completion_tokens
            err = None; break
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            if a < 4: time.sleep(2 ** a)
    dt = time.perf_counter() - t0
    ok, mode, ents, unres = parse_and_resolve(raw, doc["text"])
    return ({"run_id": rid, "corpus": "e3c", "lang": lg, "doc_id": doc["doc_id"],
             "config": asdict(cfg), "config_id": cfg.cid,
             "shot_ids": [s["doc_id"] for s in SHOTS[(lg, cfg.shot_seed)]],
             "generation_error": err, "raw_output": raw, "token_logprobs": lp,
             "n_input_tokens": n_in, "n_output_tokens": n_out, "seconds": dt,
             "schema_valid": ok, "schema_failure_mode": mode,
             "n_unresolved_spans": unres, "pred_entities": ents,
             "gold_entities": doc.get("entities", []),
             "max_new_tokens": MAX_TOKENS, "api_seed": 0, "api_model": MODEL,
             "scope_test": True, "offsets_word_bounded": True,
             "strict_duplicates": True, "timestamp": time.time()},
            (n_in*PRICE_IN_PER_1M + n_out*PRICE_OUT_PER_1M)/1e6)

sink = open(GEN, "a", encoding="utf-8"); n = 0; t0 = time.time()
with ThreadPoolExecutor(max_workers=CONCURRENCY) as ex:
    for fut in as_completed([ex.submit(call_one, it) for it in work]):
        res = fut.result()
        if res is None: continue
        rec, cost = res
        with lock:
            sink.write(json.dumps(rec, ensure_ascii=False) + "\n"); sink.flush()
            spend["usd"] += cost; n += 1
            if spend["usd"] >= MAX_SPEND_USD and not stop.is_set():
                stop.set(); print(f"\nSPEND CAP at ${spend['usd']:.2f}")
            if n % 50 == 0:
                r = (time.time()-t0)/n
                print(f"  {n}/{len(work)} | ${spend['usd']:.3f} | "
                      f"~{(len(work)-n)*r/60:.0f} min left")
sink.close()
print(f"\n{n} generations, ${spend['usd']:.3f}")

# ------------------- does scoping reduce instability? ------------------------
rows = [json.loads(l) for l in open(GEN, encoding="utf-8") if l.strip()]
def sp(r): return {(e["start"], e["end"], e["label"]) for e in r["pred_entities"]}
def pf1(a, b):
    if not a and not b: return 1.0
    if not a or not b:  return 0.0
    return 2*len(a & b)/(len(a)+len(b))
def inst(g):
    pr = list(combinations([sp(r) for r in g], 2))
    return float("nan") if not pr else 1.0-float(np.mean([pf1(a,b) for a,b in pr]))
RNG = np.random.default_rng(20260904)
def boot(v):
    v = np.array([x for x in v if not np.isnan(x)])
    if v.size == 0: return (float("nan"),)*3
    bs = v[RNG.integers(0, len(v), size=(1000, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.percentile(bs,2.5)), float(np.percentile(bs,97.5))

def arm(lang, filt):
    g = defaultdict(list)
    for r in rows:
        if (r.get("corpus") == "e3c" and r["lang"] == lang
                and r["config"]["model_key"] == MODEL_KEY and filt(r["config"])):
            g[r["doc_id"]].append(r)
    return boot([inst(v) for v in g.values() if len(v) >= 2])

print("\n" + "="*78)
print("INSTABILITY: baseline specification vs. explicit scope   (GPT-4o-mini, E3C)")
print("="*78)
print(f"  {'lang':5s} {'arm':10s} {'baseline (P1-P3)':>24s} {'scoped (P4-P4c)':>24s}")
BASE = {
 "control":  lambda c: c["temperature"]==0.0 and c["prompt_id"]=="P1" and c["shot_seed"]==0,
 "prompt":   lambda c: c["temperature"]==0.0 and c["shot_seed"]==0 and c["replicate"]==0
                       and c["prompt_id"] in ("P1","P2","P3"),
 "few-shot": lambda c: c["temperature"]==0.0 and c["prompt_id"]=="P1" and c["replicate"]==0,
}
SCOPED = {
 "control":  lambda c: c["temperature"]==0.0 and c["prompt_id"]=="P4" and c["shot_seed"]==0,
 "prompt":   lambda c: c["temperature"]==0.0 and c["shot_seed"]==0 and c["replicate"]==0
                       and c["prompt_id"] in ("P4","P4b","P4c"),
 "few-shot": lambda c: c["temperature"]==0.0 and c["prompt_id"]=="P4" and c["replicate"]==0,
}
out = {}
for lang in sorted(DATASETS):
    for name in ("control", "prompt", "few-shot"):
        b = arm(lang, BASE[name]); s_ = arm(lang, SCOPED[name])
        out[(lang, name)] = (b, s_)
        f = lambda t: (f"{t[0]:.3f} [{t[1]:.3f},{t[2]:.3f}]"
                       if not np.isnan(t[0]) else "--")
        print(f"  {lang:5s} {name:10s} {f(b):>24s} {f(s_):>24s}"
              + (f"   {s_[0]-b[0]:+.3f}" if not (np.isnan(b[0]) or np.isnan(s_[0])) else ""))

print("""
Reading this: if the scoped arms are lower, stating what is out of scope
reduces instability as well as raising precision, and specification becomes an
intervention on reliability. If they are unchanged, instability is independent
of task specification -- a cleaner claim, since it shows the phenomenon is not
an artifact of the prompt used in the main grid. Either way, report it.

Next: re-run full_analysis_v5.py, which will pick these up automatically.""")
