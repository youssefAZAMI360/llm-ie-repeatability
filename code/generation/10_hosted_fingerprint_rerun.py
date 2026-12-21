"""
Hosted baseline sent five times per document (715 requests), recording system_fingerprint,
returned model version, timestamps and prompt-cache use. Writes e2_fingerprint.jsonl.
The API key is read at run time and never stored.
"""
STEP          = "trial"            # "trial": 5 requests for ONE document, prints the real cost
                                   # and the projected total, then stops. If it looks right,
                                   # change to "full" and run again (the trial is not repeated).
MODEL         = "gpt-4o-mini"      # the name used in the study
MAX_SPEND_USD = 0.80               # hard stop; expected total about US$0.40-0.60
N_REPEATS     = 5
DRIVE_ROOT    = "/content/drive/MyDrive/llm_instability"
DATA_DIR      = DRIVE_ROOT + "/data"
OUT_NAME      = "e2_fingerprint.jsonl"
N_SHOTS, MAX_TOKENS = 5, 768
PRICE_IN, PRICE_CACHED, PRICE_OUT = 0.15, 0.075, 0.60   # US$ per 1M tokens
# ----------------------------------------------------------------------------

import os, sys, json, time, random, shutil, subprocess, itertools
from collections import Counter, defaultdict
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "openai"], check=False)
from openai import OpenAI
from google.colab import drive, userdata
if not os.path.ismount("/content/drive"):
    drive.mount("/content/drive")
# DO NOT TYPE YOUR KEY ANYWHERE IN THIS CODE.
# When you run the cell, a box appears below it: paste your key there and press Enter.
# (If you saved it as a Colab secret named OPENAI_API_KEY, it is used instead.)
try:
    _key = userdata.get("OPENAI_API_KEY")
except Exception:
    from getpass import getpass
    _key = getpass("Paste your OpenAI API key here and press Enter: ").strip()
if not _key.startswith("sk-"):
    raise SystemExit("That does not look like an OpenAI key (it should start with sk-). Run the cell again.")
client = OpenAI(api_key=_key)
del _key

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

# ---- prompts: P1, exactly as in the study ----------------------------------
E3C_SCHEMA = '{"entities": [{"text": "<exact span from the text>"}]}'
P1 = {
 "en": f"Extract all clinical entities from the following clinical text. "
       f"Respond only with JSON matching this schema: {E3C_SCHEMA}",
 "fr": f"Extrayez toutes les entités cliniques du texte clinique suivant. "
       f"Répondez uniquement en JSON respectant ce schéma : {E3C_SCHEMA}",
}
MM_TYPES = ", ".join(sorted([
    "Virus", "Bacterium", "AnatomicalStructure", "BodySystem", "BodySubstance", "Finding",
    "InjuryOrPoisoning", "BiologicFunction", "HealthCareActivity", "ResearchActivity",
    "MedicalDevice", "SpatialConcept", "BiomedicalOccupation", "Organization",
    "ProfessionalGroup", "PopulationGroup", "Chemical", "Food", "IntellectualProduct",
    "ClinicalAttribute", "Eukaryote"]))
MM_SCHEMA = '{"entities": [{"text": "<exact span>", "label": "<one of the types above>"}]}'
P1_MM = (f"Extract all biomedical entities from the following text. Use these types: "
         f"{MM_TYPES}. Respond only with JSON matching this schema: {MM_SCHEMA}")

def messages(system, shots, text, typed):
    m = [{"role": "system", "content": system}]
    for sh in shots:
        ents = [{"text": e["text"], "label": e["label"]} if typed else {"text": e["text"]}
                for e in sh.get("entities", [])]
        m += [{"role": "user", "content": sh["text"]},
              {"role": "assistant", "content": json.dumps({"entities": ents}, ensure_ascii=False)}]
    m.append({"role": "user", "content": text})
    return m

SETS = []   # (corpus, lang, system prompt, typed, test docs, shots)
for lang in ("en", "fr"):
    test = load_jsonl(f"{DATA_DIR}/e3c_test_{lang}.jsonl")
    pool = load_jsonl(f"{DATA_DIR}/e3c_train_{lang}.jsonl")
    SETS.append(("e3c", lang, P1[lang], False, test, sample_shots(pool, 0)))
test = load_jsonl(f"{DATA_DIR}/medmentions_test_en.jsonl")
pool = load_jsonl(f"{DATA_DIR}/medmentions_train_en.jsonl")
SETS.append(("medmentions", "en", P1_MM, True, test, sample_shots(pool, 0)))
for cn, lg, _, _, t, s in SETS:
    print(f"{cn}/{lg}: {len(t)} documents, demonstrations {[d['doc_id'] for d in s]}")
if [len(s[4]) for s in SETS] != [48, 45, 50]:
    raise SystemExit("Expected 48, 45 and 50 documents in " + DATA_DIR)

LOCAL, REMOTE = "/content/" + OUT_NAME, f"{DRIVE_ROOT}/{OUT_NAME}"
if os.path.exists(REMOTE) and not os.path.exists(LOCAL):
    shutil.copy(REMOTE, LOCAL)
rows = load_jsonl(LOCAL)
done = {r["run_id"] for r in rows if not r.get("error")}
spent = sum(r.get("usd", 0) for r in rows)
print(f"{len(done)} of {N_REPEATS*sum(len(s[4]) for s in SETS)} requests already done; ${spent:.3f} spent so far")

if STEP == "trial":
    SETS = [(SETS[0][0], SETS[0][1], SETS[0][2], SETS[0][3], SETS[0][4][:1], SETS[0][5])]
sink = open(LOCAL, "a", encoding="utf-8")
stop = False
for cn, lg, system, typed, test, shots in SETS:
    for doc in test:
        msgs = messages(system, shots, doc["text"], typed)
        for k in range(N_REPEATS):
            rid = f"{cn}::{lg}::{doc['doc_id']}::rep{k}"
            if rid in done: continue
            if spent >= MAX_SPEND_USD:
                stop = True; break
            rec = {"run_id": rid, "corpus": cn, "lang": lg, "doc_id": doc["doc_id"], "repeat": k}
            for attempt in range(5):
                t_sent = time.time()
                try:
                    r = client.chat.completions.create(model=MODEL, messages=msgs, temperature=0.0,
                                                       seed=0, max_tokens=MAX_TOKENS, logprobs=True)
                    t_recv = time.time()
                    u = r.usage
                    cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
                    usd = ((u.prompt_tokens - cached) * PRICE_IN + cached * PRICE_CACHED
                           + u.completion_tokens * PRICE_OUT) / 1e6
                    try: lp = [t.logprob for t in r.choices[0].logprobs.content]
                    except Exception: lp = []
                    rec.update({"raw_output": r.choices[0].message.content or "",
                                "finish_reason": r.choices[0].finish_reason,
                                "system_fingerprint": r.system_fingerprint,
                                "response_id": r.id, "response_model": r.model, "created": r.created,
                                "t_sent": t_sent, "t_received": t_recv,
                                "prompt_tokens": u.prompt_tokens, "cached_tokens": cached,
                                "completion_tokens": u.completion_tokens, "usd": usd,
                                "token_logprobs": lp, "error": None})
                    spent += usd
                    break
                except Exception as e:
                    msg = f"{type(e).__name__}: {e}"
                    rec["error"] = msg
                    if "insufficient_quota" in msg:
                        print("Your OpenAI credit has run out. Add credit, then run this cell again; it resumes.")
                        stop = True; break
                    time.sleep(2 ** attempt)
            sink.write(json.dumps(rec, ensure_ascii=False) + "\n"); sink.flush()
            shutil.copy(LOCAL, REMOTE)
            if stop: break
        if stop: break
        n = sum(1 for _ in open(LOCAL))
        print(f"  {cn}/{lg} {doc['doc_id']} done | {n} requests | ${spent:.3f}")
    if stop: break
sink.close(); shutil.copy(LOCAL, REMOTE)
if spent >= MAX_SPEND_USD:
    print(f"\nStopped at the spending cap (${spent:.2f}). Raise MAX_SPEND_USD and run again to continue.")
if STEP == "trial":
    tr = [r for r in load_jsonl(LOCAL) if not r.get("error")]
    if tr:
        per = sum(r["usd"] for r in tr) / len(tr)
        print(f"\nTRIAL: {len(tr)} requests cost ${sum(r['usd'] for r in tr):.4f} "
              f"(${per:.5f} each, {tr[-1]['cached_tokens']} of {tr[-1]['prompt_tokens']} prompt tokens cached on the last one).")
        print(f"system_fingerprint: {sorted({r['system_fingerprint'] for r in tr})}")
        # in the study, French and MedMentions requests were longer than English ones:
        # all 715 cost as much as about 983 English requests
        print(f"Projected total for all 715 requests: about ${per*983:.2f}. Hard stop: ${MAX_SPEND_USD:.2f}.")
        print('If this looks right, set STEP = "full" and run the cell again.')
    raise SystemExit

# --------------------------- the analysis fixed in advance ------------------
rows = [r for r in load_jsonl(LOCAL) if not r.get("error")]
print("\n" + "=" * 74)
print(f"{len(rows)} successful requests; models returned: {dict(Counter(r['response_model'] for r in rows))}")
print(f"distinct system_fingerprint values: {dict(Counter(r['system_fingerprint'] for r in rows))}")
print("=" * 74)
g = defaultdict(list)
for r in rows: g[(r["corpus"], r["lang"], r["doc_id"])].append(r)
for cn, lg in (("e3c", "en"), ("e3c", "fr"), ("medmentions", "en")):
    docs = [v for (c, l, _), v in g.items() if c == cn and l == lg and len(v) == N_REPEATS]
    ch = sum(len({x["raw_output"] for x in v}) > 1 for v in docs)
    fp = sum(len({x["system_fingerprint"] for x in v}) > 1 for v in docs)
    same_fp = diff_out = 0
    for v in docs:
        for a, b in itertools.combinations(v, 2):
            if a["system_fingerprint"] == b["system_fingerprint"]:
                same_fp += 1; diff_out += a["raw_output"] != b["raw_output"]
    print(f"{cn}/{lg}: {ch}/{len(docs)} documents changed across {N_REPEATS} identical requests; "
          f"{fp} saw more than one fingerprint; "
          f"{diff_out}/{same_fp} pairs with the same fingerprint gave different output")
print("\nWhen it has finished, the file is in Drive as", REMOTE)
