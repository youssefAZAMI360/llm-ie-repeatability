"""
Hosted model: five added instruction wordings (W1-W5) and five added demonstration draws
(seeds 3-7) on all three corpora (1,430 requests). Writes e3a_hosted.jsonl.
The API key is read at run time and never stored.
"""
STEP          = "trial"      # then "full"
MAX_SPEND_USD = 1.50
MODEL         = "gpt-4o-mini"
DRIVE_ROOT    = "/content/drive/MyDrive/llm_instability"
DATA_DIR      = DRIVE_ROOT + "/data"
OUT_NAME      = "e3a_hosted.jsonl"
N_SHOTS, MAX_TOKENS, WORKERS = 5, 768, 4
PRICE_IN, PRICE_CACHED, PRICE_OUT = 0.15, 0.075, 0.60   # US$ per 1M tokens
# ----------------------------------------------------------------------------

import os, sys, json, time, random, shutil, subprocess, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "openai"], check=False)
from openai import OpenAI
from google.colab import drive, userdata
if not os.path.ismount("/content/drive"):
    drive.mount("/content/drive")
try:
    _key = userdata.get("OPENAI_API_KEY")
except Exception:
    from getpass import getpass
    _key = getpass("Paste your OpenAI API key here and press Enter: ").strip()
if not _key.startswith("sk-"):
    raise SystemExit("That does not look like an OpenAI key (it should start with sk-). Run the cell again.")
client = OpenAI(api_key=_key); del _key
try:                                   # free check that the key works, before any request
    client.models.retrieve(MODEL)
except Exception as e:
    raise SystemExit(f"OpenAI rejected this key ({type(e).__name__}). Nothing was sent or paid. "
                     "Copy a valid key from platform.openai.com > API keys and run the cell again.")

def load_jsonl(p):
    out = []
    if os.path.exists(p):
        for l in open(p, encoding="utf-8"):
            try: out.append(json.loads(l))
            except Exception: pass
    return out

def sample_shots(pool, seed, k=N_SHOTS):          # identical to the study
    rng = random.Random(seed)
    r = sorted(pool, key=lambda d: len(d["text"]))
    if len(r) <= k: return list(r)
    b = max(1, len(r)//k); out = []
    for i in range(k):
        lo = i*b; hi = len(r) if i == k-1 else min(len(r), (i+1)*b)
        if lo < len(r): out.append(r[rng.randrange(lo, hi)])
    rng.shuffle(out); return out

# ---- instructions: P1 as in the study; P4-P8 new, written before any run ----
SH = '{"entities": [{"text": "<exact span from the text>"}]}'
E3C = {
 ("P1","en"): f"Extract all clinical entities from the following clinical text. Respond only with JSON matching this schema: {SH}",
 ("P4","en"): f"Read the clinical text below and list all clinical entities it contains. Reply with JSON only, following this schema: {SH}",
 ("P5","en"): f"From the clinical text that follows, extract every clinical entity. Your reply must be JSON that matches this schema: {SH}",
 ("P6","en"): f"Find all clinical entities in the following clinical text and return them as JSON, with no other text, using this schema: {SH}",
 ("P7","en"): f"List all clinical entities mentioned in the clinical text below. Answer only in JSON, in this format: {SH}",
 ("P8","en"): f"Extract all clinical entities from the clinical text provided. Output nothing but JSON matching this schema: {SH}",
 ("P1","fr"): f"Extrayez toutes les entités cliniques du texte clinique suivant. Répondez uniquement en JSON respectant ce schéma : {SH}",
 ("P4","fr"): f"Lisez le texte clinique ci-dessous et listez toutes les entités cliniques qu'il contient. Répondez uniquement en JSON, selon ce schéma : {SH}",
 ("P5","fr"): f"À partir du texte clinique qui suit, extrayez chaque entité clinique. Votre réponse doit être du JSON conforme à ce schéma : {SH}",
 ("P6","fr"): f"Trouvez toutes les entités cliniques dans le texte clinique suivant et renvoyez-les en JSON, sans aucun autre texte, selon ce schéma : {SH}",
 ("P7","fr"): f"Listez toutes les entités cliniques mentionnées dans le texte clinique ci-dessous. Répondez uniquement en JSON, dans ce format : {SH}",
 ("P8","fr"): f"Extrayez toutes les entités cliniques du texte clinique fourni. Ne produisez rien d'autre que du JSON conforme à ce schéma : {SH}",
}
TYPES = ", ".join(sorted([
    "Virus", "Bacterium", "AnatomicalStructure", "BodySystem", "BodySubstance", "Finding",
    "InjuryOrPoisoning", "BiologicFunction", "HealthCareActivity", "ResearchActivity",
    "MedicalDevice", "SpatialConcept", "BiomedicalOccupation", "Organization",
    "ProfessionalGroup", "PopulationGroup", "Chemical", "Food", "IntellectualProduct",
    "ClinicalAttribute", "Eukaryote"]))
MSH = '{"entities": [{"text": "<exact span>", "label": "<one of the types above>"}]}'
MM = {
 "P1": f"Extract all biomedical entities from the following text. Use these types: {TYPES}. Respond only with JSON matching this schema: {MSH}",
 "P4": f"Read the text below and list all biomedical entities it contains, giving each one of these types: {TYPES}. Reply with JSON only, following this schema: {MSH}",
 "P5": f"From the text that follows, extract every biomedical entity and label it with one of these types: {TYPES}. Your reply must be JSON that matches this schema: {MSH}",
 "P6": f"Find all biomedical entities in the following text, using these types: {TYPES}. Return them as JSON, with no other text, using this schema: {MSH}",
 "P7": f"List all biomedical entities mentioned in the text below, each with one of these types: {TYPES}. Answer only in JSON, in this format: {MSH}",
 "P8": f"Extract all biomedical entities from the text provided, typing each as one of: {TYPES}. Output nothing but JSON matching this schema: {MSH}",
}
CONFIGS = [(p, 0) for p in ("P4", "P5", "P6", "P7", "P8")] + [("P1", s) for s in (3, 4, 5, 6, 7)]

def messages(system, shots, text, typed):
    m = [{"role": "system", "content": system}]
    for sh in shots:
        ents = [{"text": e["text"], "label": e["label"]} if typed else {"text": e["text"]}
                for e in sh.get("entities", [])]
        m += [{"role": "user", "content": sh["text"]},
              {"role": "assistant", "content": json.dumps({"entities": ents}, ensure_ascii=False)}]
    m.append({"role": "user", "content": text}); return m

SETS = []
for lang in ("en", "fr"):
    SETS.append(("e3c", lang, load_jsonl(f"{DATA_DIR}/e3c_test_{lang}.jsonl"),
                 load_jsonl(f"{DATA_DIR}/e3c_train_{lang}.jsonl"), False))
SETS.append(("medmentions", "en", load_jsonl(f"{DATA_DIR}/medmentions_test_en.jsonl"),
             load_jsonl(f"{DATA_DIR}/medmentions_train_en.jsonl"), True))
if [len(s[2]) for s in SETS] != [48, 45, 50]:
    raise SystemExit("Expected 48, 45 and 50 documents in " + DATA_DIR)

WORK = []
for cn, lg, test, pool, typed in SETS:
    shots = {s: sample_shots(pool, s) for s in (0, 3, 4, 5, 6, 7)}
    docs = test[:1] if STEP == "trial" else test
    for doc in docs:
        for pid, seed in CONFIGS:
            system = MM[pid] if typed else E3C[(pid, lg)]
            WORK.append((f"{cn}::{lg}::{doc['doc_id']}::{pid}_s{seed}", cn, lg, doc["doc_id"], pid, seed,
                         messages(system, shots[seed], doc["text"], typed), [d["doc_id"] for d in shots[seed]]))
    if STEP == "trial": break

LOCAL, REMOTE = "/content/" + OUT_NAME, f"{DRIVE_ROOT}/{OUT_NAME}"
if os.path.exists(REMOTE) and not os.path.exists(LOCAL):
    shutil.copy(REMOTE, LOCAL)
rows = load_jsonl(LOCAL)
done = {r["run_id"] for r in rows if not r.get("error")}
spent = sum(r.get("usd", 0) for r in rows)
todo = [w for w in WORK if w[0] not in done]
print(f"{STEP}: {len(todo)} requests to send ({len(done)} already done, ${spent:.3f} spent so far)")

lock, stop = threading.Lock(), threading.Event()
sink = open(LOCAL, "a", encoding="utf-8")
def call(w):
    rid, cn, lg, doc_id, pid, seed, msgs, shot_ids = w
    if stop.is_set(): return None
    rec = {"run_id": rid, "corpus": cn, "lang": lg, "doc_id": doc_id, "prompt_id": pid,
           "shot_seed": seed, "shot_ids": shot_ids, "temperature": 0.0, "api_seed": 0}
    for attempt in range(5):
        try:
            r = client.chat.completions.create(model=MODEL, messages=msgs, temperature=0.0,
                                               seed=0, max_tokens=MAX_TOKENS)
            u = r.usage
            cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
            rec.update({"raw_output": r.choices[0].message.content or "",
                        "finish_reason": r.choices[0].finish_reason,
                        "system_fingerprint": r.system_fingerprint, "response_model": r.model,
                        "prompt_tokens": u.prompt_tokens, "cached_tokens": cached,
                        "completion_tokens": u.completion_tokens, "timestamp": time.time(),
                        "usd": ((u.prompt_tokens - cached) * PRICE_IN + cached * PRICE_CACHED
                                + u.completion_tokens * PRICE_OUT) / 1e6, "error": None})
            return rec
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
            if "invalid_api_key" in rec["error"] or "AuthenticationError" in rec["error"]:
                stop.set(); print("OpenAI rejected the key; stopping. Nothing was paid."); return rec
            if "insufficient_quota" in rec["error"]:
                stop.set(); print("Your OpenAI credit has run out. Add credit and run again; it resumes."); return rec
            time.sleep(2 ** attempt)
    return rec

n = 0
with ThreadPoolExecutor(max_workers=WORKERS) as ex:
    futs = [ex.submit(call, w) for w in todo]
    for f in as_completed(futs):
        rec = f.result()
        if rec is None: continue
        with lock:
            sink.write(json.dumps(rec, ensure_ascii=False) + "\n"); sink.flush()
            spent += rec.get("usd", 0) or 0; n += 1
            if spent >= MAX_SPEND_USD and not stop.is_set():
                stop.set(); print(f"Spending cap reached (${spent:.2f}); stopping.")
            if n % 50 == 0:
                shutil.copy(LOCAL, REMOTE); print(f"  {n}/{len(todo)} | ${spent:.3f}")
sink.close(); shutil.copy(LOCAL, REMOTE)

rows = [r for r in load_jsonl(LOCAL) if not r.get("error")]
print(f"\n{len(rows)} successful requests saved to {REMOTE}; total ${sum(r['usd'] for r in rows):.3f}")
if STEP == "trial":
    per = sum(r["usd"] for r in rows) / max(1, len(rows))
    # in the study, French and MedMentions requests were longer than English ones
    print(f"Projected total for all 1,430 requests: about ${per*1430*1.37:.2f}. Hard stop: ${MAX_SPEND_USD:.2f}.")
    print('If this looks right, set STEP = "full" and run the cell again.')
else:
    print("When it has finished,.")
