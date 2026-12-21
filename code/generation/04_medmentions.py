"""
Download MedMentions ST21pv (CC0), convert it to the same JSONL format as E3C, and run
GPT-4o-mini over the 8-configuration grid. Appends to generations.jsonl.
"""
OPENAI_API_KEY = ""
DRY_RUN        = True        # audit + cost first; flip to False to generate

DRIVE_ROOT   = "/content/drive/MyDrive/llm_instability"
DATA_DIR     = DRIVE_ROOT + "/data"
MODEL        = "gpt-4o-mini"
MODEL_KEY    = "gpt-4o-mini-api"
N_TEST       = 50            # subsample of the official test split
N_POOL       = 36            # demonstration pool, matching E3C
N_SHOTS      = 5
MAX_TOKENS   = 768
CONCURRENCY  = 6
MAX_SPEND_USD = 1.50
PRICE_IN_PER_1M, PRICE_OUT_PER_1M = 0.15, 0.60
# ----------------------------------------------------------------------------

import os, re, json, gzip, time, random, hashlib, threading, subprocess, sys, urllib.request
from dataclasses import dataclass, asdict
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

from google.colab import drive
if not os.path.ismount("/content/drive"):
    drive.mount("/content/drive")
os.makedirs(DATA_DIR, exist_ok=True)

# ---- the 21 ST21pv semantic types, with readable names ----------------------
TUI2NAME = {
    "T005": "Virus", "T007": "Bacterium", "T017": "AnatomicalStructure",
    "T022": "BodySystem", "T031": "BodySubstance", "T033": "Finding",
    "T037": "InjuryOrPoisoning", "T038": "BiologicFunction",
    "T058": "HealthCareActivity", "T062": "ResearchActivity",
    "T074": "MedicalDevice", "T082": "SpatialConcept",
    "T091": "BiomedicalOccupation", "T092": "Organization",
    "T097": "ProfessionalGroup", "T098": "PopulationGroup", "T103": "Chemical",
    "T168": "Food", "T170": "IntellectualProduct", "T201": "ClinicalAttribute",
    "T204": "Eukaryote",
}
LABELS = sorted(TUI2NAME.values())

# ============================ 1. BUILD THE CORPUS ============================
TEST_P = os.path.join(DATA_DIR, "medmentions_test_en.jsonl")
POOL_P = os.path.join(DATA_DIR, "medmentions_train_en.jsonl")

if not (os.path.exists(TEST_P) and os.path.exists(POOL_P)):
    print("Downloading MedMentions ST21pv (CC0)...")
    base = "https://raw.githubusercontent.com/chanzuckerberg/MedMentions/master"
    raw = urllib.request.urlopen(f"{base}/st21pv/data/corpus_pubtator.txt.gz").read()
    text = gzip.decompress(raw).decode("utf-8")
    def pmids(name):
        u = f"{base}/full/data/corpus_pubtator_pmids_{name}.txt"
        return {l.strip() for l in urllib.request.urlopen(u).read()
                .decode("utf-8").splitlines() if l.strip()}
    trng, test_ids = pmids("trng"), pmids("test")

    # PubTator: "PMID|t|title", "PMID|a|abstract",
    #           "PMID \t start \t end \t text \t semantic_type \t UMLS:CUI"
    docs = {}
    for block in text.strip().split("\n\n"):
        title = abstract = None; ents = []; pmid = None
        for line in block.splitlines():
            if "|t|" in line:
                pmid, _, title = line.split("|", 2)
            elif "|a|" in line:
                _, _, abstract = line.split("|", 2)
            else:
                f = line.split("\t")
                if len(f) >= 6:
                    ents.append({"start": int(f[1]), "end": int(f[2]),
                                 "label": TUI2NAME.get(f[4], f[4]),
                                 "cui": f[5].replace("UMLS:", ""),
                                 "_surface": f[3]})
        if not pmid or title is None:
            continue
        # offsets in PubTator are into "title + \n + abstract"
        full = title + "\n" + (abstract or "")
        keep, seen = [], set()
        for e in sorted(ents, key=lambda x: (x["start"], x["end"])):
            if full[e["start"]:e["end"]] != e["_surface"]:
                continue                       # offset mismatch: drop, don't guess
            k = (e["start"], e["end"])
            if k in seen:
                continue
            seen.add(k)
            keep.append({"start": e["start"], "end": e["end"],
                         "label": e["label"], "cui": e["cui"],
                         "text": e["_surface"]})
        docs[pmid] = {"doc_id": pmid, "text": full, "entities": keep}

    rng = random.Random(0)
    test_docs = sorted([d for p, d in docs.items() if p in test_ids],
                       key=lambda d: d["doc_id"])
    pool_docs = sorted([d for p, d in docs.items() if p in trng],
                       key=lambda d: d["doc_id"])
    test_docs = rng.sample(test_docs, min(N_TEST, len(test_docs)))
    pool_docs = rng.sample(pool_docs, min(N_POOL, len(pool_docs)))
    for path, ds in ((TEST_P, test_docs), (POOL_P, pool_docs)):
        with open(path, "w", encoding="utf-8") as f:
            for d in ds:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"parsed {len(docs)} documents total")

def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

TEST, POOL = load(TEST_P), load(POOL_P)
ne = sum(len(d["entities"]) for d in TEST)
print(f"medmentions test: {len(TEST)} docs, {ne} entities "
      f"({ne/len(TEST):.1f}/doc), {len({e['label'] for d in TEST for e in d['entities']})} types present")
print(f"medmentions pool: {len(POOL)} docs")
print("top types:", Counter(e["label"] for d in TEST for e in d["entities"]).most_common(6))

# ============================ 2. PROMPTS + GRID ==============================
SCHEMA = ('{"entities": [{"text": "<exact span>", "label": "<one of the types above>"}]}')
TYPES = ", ".join(LABELS)
PROMPTS = {
 "P1": f"Extract all biomedical entities from the following text. Use these types: "
       f"{TYPES}. Respond only with JSON matching this schema: {SCHEMA}",
 "P2": f"Identify every biomedical entity mentioned in the text below, assigning "
       f"each one of these types: {TYPES}. Return your answer as JSON only, in "
       f"this format: {SCHEMA}",
 "P3": f"Your task is to find the biomedical entities in the text provided and "
       f"label each with one of these types: {TYPES}. Output JSON and nothing "
       f"else, using this structure: {SCHEMA}",
}

def sample_shots(seed, k=N_SHOTS):
    rng = random.Random(seed)
    ranked = sorted(POOL, key=lambda d: len(d["text"]))
    if len(ranked) <= k: return list(ranked)
    b = max(1, len(ranked)//k); out = []
    for i in range(k):
        lo = i*b; hi = len(ranked) if i == k-1 else min(len(ranked), (i+1)*b)
        if lo < len(ranked): out.append(ranked[rng.randrange(lo, hi)])
    rng.shuffle(out); return out

SHOTS = {s: sample_shots(s) for s in (0, 1, 2)}

def build_messages(txt, pid, shots):
    m = [{"role": "system", "content": PROMPTS[pid]}]
    for sh in shots:
        gold = {"entities": [{"text": e["text"], "label": e["label"]}
                             for e in sh["entities"]]}
        m += [{"role": "user", "content": sh["text"]},
              {"role": "assistant", "content": json.dumps(gold, ensure_ascii=False)}]
    m.append({"role": "user", "content": txt}); return m

@dataclass(frozen=True)
class Cfg:
    model_key: str; temperature: float; prompt_id: str
    shot_seed: int; replicate: int; axis: str; n_shots: int = N_SHOTS
    @property
    def cid(self):
        return hashlib.sha1((f"{self.model_key}|mm|T{self.temperature}|{self.prompt_id}"
                             f"|s{self.shot_seed}|r{self.replicate}"
                             f"|k{self.n_shots}").encode()).hexdigest()[:12]

GRID = ([Cfg(MODEL_KEY,0.0,"P1",0,0,"baseline"), Cfg(MODEL_KEY,0.0,"P1",0,1,"temp")]
        + [Cfg(MODEL_KEY,0.0,p,0,0,"prompt") for p in ("P2","P3")]
        + [Cfg(MODEL_KEY,0.0,"P1",s,0,"shot") for s in (1,2)]
        + [Cfg(MODEL_KEY,0.7,"P1",0,r,"temp") for r in range(2)])
assert len(GRID) == 8

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.MULTILINE)
def parse_and_resolve(raw, doc_text):
    txt = _FENCE.sub("", raw).strip()
    try: obj = json.loads(txt)
    except json.JSONDecodeError: return False, "json_decode", [], 0
    if not isinstance(obj, dict) or not isinstance(obj.get("entities"), list):
        return False, "missing_key", [], 0
    out, unres, cur = [], 0, {}
    for ent in obj["entities"]:
        if isinstance(ent, str): surface, label = ent, "UNSPECIFIED"
        elif isinstance(ent, dict) and "text" in ent:
            surface = str(ent["text"])
            label = str(ent.get("label", "")).strip() or "UNSPECIFIED"
            if label not in LABELS:
                m = [l for l in LABELS if l.lower() == label.lower()]
                label = m[0] if m else "UNSPECIFIED"
        else: return False, "bad_entity", [], 0
        i = doc_text.find(surface, cur.get(surface, 0))
        if i == -1: i = doc_text.find(surface)
        if i == -1: unres += 1; continue
        cur[surface] = i + max(1, len(surface))
        out.append({"start": i, "end": i+len(surface), "label": label,
                    "text": surface})
    return True, None, out, unres

# ============================ 3. AUDIT / RUN =================================
GEN = os.path.join(DRIVE_ROOT, "generations.jsonl")
have = set()
if os.path.exists(GEN):
    for l in open(GEN, encoding="utf-8"):
        try: have.add(json.loads(l)["run_id"])
        except Exception: pass

work = [(f"medmentions::en::{d['doc_id']}::{c.cid}", d, c)
        for c in GRID for d in TEST
        if f"medmentions::en::{d['doc_id']}::{c.cid}" not in have]
avg_in = 3000 + N_SHOTS * 900
est = len(work) * (avg_in*PRICE_IN_PER_1M + 500*PRICE_OUT_PER_1M) / 1e6
print(f"\npending: {len(work)}  (8 configs x {len(TEST)} docs)")
print(f"estimated cost: ${est:.2f}   (cap ${MAX_SPEND_USD:.2f})")

if DRY_RUN:
    print("\nSample document:")
    d = TEST[0]
    print(" ", d["text"][:150].replace("\n", " "), "...")
    for e in d["entities"][:5]:
        print(f"   [{e['start']}:{e['end']}] {e['text']!r}  {e['label']}  {e['cui']}")
    print("\nDRY RUN — data built, nothing generated. Set DRY_RUN = False to run.")
    raise SystemExit

if not OPENAI_API_KEY.strip(): raise SystemExit("Set OPENAI_API_KEY.")
if not work: raise SystemExit("Nothing pending.")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "openai"], check=False)
from openai import OpenAI
client = OpenAI(api_key=OPENAI_API_KEY)

lock = threading.Lock(); spend = {"usd": 0.0}; stop = threading.Event()

def call_one(item):
    rid, doc, cfg = item
    if stop.is_set(): return None
    msgs = build_messages(doc["text"], cfg.prompt_id, SHOTS[cfg.shot_seed])
    seed = 0 if cfg.temperature == 0.0 else cfg.replicate
    raw, err, lp, n_in, n_out = "", None, [], 0, 0
    t0 = time.perf_counter()
    for a in range(5):
        try:
            r = client.chat.completions.create(
                model=MODEL, messages=msgs, temperature=cfg.temperature,
                max_tokens=MAX_TOKENS, seed=seed, logprobs=True)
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
    return ({"run_id": rid, "corpus": "medmentions", "lang": "en",
             "doc_id": doc["doc_id"], "config": asdict(cfg), "config_id": cfg.cid,
             "shot_ids": [s["doc_id"] for s in SHOTS[cfg.shot_seed]],
             "generation_error": err, "raw_output": raw, "token_logprobs": lp,
             "n_input_tokens": n_in, "n_output_tokens": n_out, "seconds": dt,
             "schema_valid": ok, "schema_failure_mode": mode,
             "n_unresolved_spans": unres, "pred_entities": ents,
             "gold_entities": doc["entities"], "max_new_tokens": MAX_TOKENS,
             "api_seed": seed, "api_model": MODEL, "timestamp": time.time()},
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
            if n % 25 == 0:
                r = (time.time()-t0)/n
                print(f"  {n}/{len(work)} | ${spend['usd']:.3f} | "
                      f"~{(len(work)-n)*r/60:.0f} min left")
sink.close()
print(f"\n{n} generations, ${spend['usd']:.3f}")

# quick check: does the ordering replicate, and is typed != untyped here?
from itertools import combinations
from collections import defaultdict
import numpy as np
rows = [json.loads(l) for l in open(GEN, encoding="utf-8") if l.strip()]
sel = [r for r in rows if r.get("corpus") == "medmentions"]
def sp(r, typed=True):
    return ({(e["start"],e["end"],e["label"]) for e in r["pred_entities"]} if typed
            else {(e["start"],e["end"]) for e in r["pred_entities"]})
def pf1(a,b):
    if not a and not b: return 1.0
    if not a or not b: return 0.0
    return 2*len(a&b)/(len(a)+len(b))
def inst(g, typed=True):
    pr = list(combinations([sp(r,typed) for r in g], 2))
    return float("nan") if not pr else 1.0-float(np.mean([pf1(a,b) for a,b in pr]))
def arm(f, typed=True):
    g = defaultdict(list)
    for r in sel:
        if f(r["config"]): g[r["doc_id"]].append(r)
    v = [inst(x, typed) for x in g.values() if len(x) >= 2]
    return float(np.nanmean(v)) if v else float("nan")

print("\n" + "="*62)
print("MEDMENTIONS quick check")
print("="*62)
print(f"  floor    {arm(lambda c: c['temperature']==0 and c['prompt_id']=='P1' and c['shot_seed']==0):.3f}")
print(f"  prompt   {arm(lambda c: c['temperature']==0 and c['shot_seed']==0 and c['replicate']==0):.3f}")
print(f"  few-shot {arm(lambda c: c['temperature']==0 and c['prompt_id']=='P1' and c['replicate']==0):.3f}")
print(f"  T 0.7    {arm(lambda c: c['temperature']==0.7):.3f}")
allf = lambda c: True
print(f"\n  typed (span+label)  {arm(allf, True):.3f}")
print(f"  untyped (span only) {arm(allf, False):.3f}")
print("  -> the gap is label disagreement, which E3C could not show at all.")
print(f"\n  schema valid {np.mean([r['schema_valid'] for r in sel]):.3f}")
print("\nRe-run full_analysis_v3.py to fold this into report.json.")
