"""
Word-bounded resolution of predicted entity strings to character offsets, used for every
entity set in the analysis.
"""
DRIVE_ROOT = "/content/drive/MyDrive/llm_instability"
APPLY      = False        # False = report only. Set True to rewrite the file.
STRICT_DUPLICATES = True  # A predicted mention must map to its OWN word-bounded
                          # occurrence. If the model predicts a surface more
                          # times than the document contains it, the excess is
                          # counted as unresolved rather than re-pointed at a
                          # position already used (or at a match inside a longer
                          # word). Set False to keep the looser behaviour.
# ----------------------------------------------------------------------------

import os, re, json, shutil
from collections import Counter, defaultdict

try:
    from google.colab import drive
    if not os.path.ismount("/content/drive"):
        drive.mount("/content/drive")
except Exception:
    pass

GEN = os.path.join(DRIVE_ROOT, "generations.jsonl")

# ---- document texts, needed because records store offsets, not source text ---
DOCTEXT = {}
for cn, fn in (("e3c", "e3c_test_en.jsonl"), ("e3c", "e3c_test_fr.jsonl"),
               ("medmentions", "medmentions_test_en.jsonl")):
    fp = os.path.join(DRIVE_ROOT, "data", fn)
    if not os.path.exists(fp):
        continue
    lang = "fr" if "_fr" in fn else "en"
    for l in open(fp, encoding="utf-8"):
        d = json.loads(l)
        DOCTEXT[(cn, lang, d["doc_id"])] = d["text"]
print(f"{len(DOCTEXT)} document texts loaded")

LABELS_MM = {"Virus","Bacterium","AnatomicalStructure","BodySystem","BodySubstance",
             "Finding","InjuryOrPoisoning","BiologicFunction","HealthCareActivity",
             "ResearchActivity","MedicalDevice","SpatialConcept",
             "BiomedicalOccupation","Organization","ProfessionalGroup",
             "PopulationGroup","Chemical","Food","IntellectualProduct",
             "ClinicalAttribute","Eukaryote"}

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.MULTILINE)

def find_bounded(text, surface, start_at=0):
    """str.find, but the match may not begin or end mid-word.

    A word character adjacent to the match on either side means the surface is
    a fragment of a longer token ("EP" inside "SEP"), which the model did not
    predict. Falls back to an unbounded search only if no bounded match exists
    anywhere, so genuinely sub-token predictions are still located rather than
    silently dropped.
    """
    if not surface:
        return -1, False
    n, m = len(text), len(surface)
    lead_w = surface[0].isalnum() or surface[0] == "_"
    tail_w = surface[-1].isalnum() or surface[-1] == "_"
    i = text.find(surface, start_at)
    while i != -1:
        before_ok = not (lead_w and i > 0
                         and (text[i-1].isalnum() or text[i-1] == "_"))
        after_ok = not (tail_w and i + m < n
                        and (text[i+m].isalnum() or text[i+m] == "_"))
        if before_ok and after_ok:
            return i, True
        i = text.find(surface, i + 1)
    # no bounded occurrence anywhere in the document
    j = text.find(surface)
    return (j, False) if j != -1 else (-1, False)

def reresolve(raw, text, corpus):
    """Re-parse a raw generation and resolve spans with word boundaries."""
    txt = _FENCE.sub("", (raw or "")).strip()
    try:
        obj = json.loads(txt)
    except json.JSONDecodeError:
        return False, "json_decode", [], 0
    if not isinstance(obj, dict) or not isinstance(obj.get("entities"), list):
        return False, "missing_key", [], 0
    single = corpus == "e3c"
    out, unres, cursor = [], 0, {}
    for ent in obj["entities"]:
        if isinstance(ent, str):
            surface = ent
            label = "CLINENTITY" if single else "UNSPECIFIED"
        elif isinstance(ent, dict) and "text" in ent:
            surface = str(ent["text"])
            if single:
                label = "CLINENTITY"
            else:
                lab = str(ent.get("label", "")).strip()
                if lab not in LABELS_MM:
                    hit = [l for l in LABELS_MM if l.lower() == lab.lower()]
                    lab = hit[0] if hit else "UNSPECIFIED"
                label = lab
        else:
            return False, "bad_entity", [], 0
        i, bounded = find_bounded(text, surface, cursor.get(surface, 0))
        if STRICT_DUPLICATES:
            # no bounded occurrence left for this mention: the model claimed an
            # occurrence the document does not contain
            if i == -1 or not bounded:
                unres += 1
                continue
        else:
            if i == -1:
                i, bounded = find_bounded(text, surface, 0)
            if i == -1:
                unres += 1
                continue
        cursor[surface] = i + max(1, len(surface))
        out.append({"start": i, "end": i + len(surface),
                    "label": label, "text": surface})
    return True, None, out, unres

# ------------------------------- scan ----------------------------------------
rows = []
with open(GEN, encoding="utf-8") as f:
    for line in f:
        try: rows.append(json.loads(line))
        except Exception: pass
print(f"{len(rows)} records\n")

changed_recs = 0
d_ent = Counter()          # net change in entity count per record
moved_spans = 0
total_old = total_new = 0
unres_old = unres_new = 0
no_text = 0
examples = []
per_corpus = defaultdict(lambda: [0, 0])   # corpus -> [records, changed]
new_records = []

for r in rows:
    key = (r.get("corpus"), r.get("lang"), r.get("doc_id"))
    text = DOCTEXT.get(key)
    if r["config"]["model_key"].startswith("encoder") or text is None:
        if text is None and not r["config"]["model_key"].startswith("encoder"):
            no_text += 1
        new_records.append(r)
        continue

    per_corpus[r["corpus"]][0] += 1
    old = r.get("pred_entities", [])
    ok, mode, new, unres = reresolve(r.get("raw_output", ""), text, r["corpus"])
    total_old += len(old); total_new += len(new)
    unres_old += r.get("n_unresolved_spans", 0); unres_new += unres

    old_key = [(e["start"], e["end"], e["label"]) for e in old]
    new_key = [(e["start"], e["end"], e["label"]) for e in new]
    if old_key != new_key:
        changed_recs += 1
        per_corpus[r["corpus"]][1] += 1
        d_ent[len(new) - len(old)] += 1
        oldset, newset = set(old_key), set(new_key)
        moved_spans += len(oldset ^ newset)
        if len(examples) < 12 and len(old) != len(new):
            surf = Counter(e["text"] for e in old) - Counter(e["text"] for e in new)
            if surf:
                s = surf.most_common(1)[0][0]
                i = text.find(s)
                ctx = text[max(0, i-40):i+len(s)+40].replace("\n", " ") if i >= 0 else ""
                examples.append((r["corpus"], r["doc_id"], s,
                                 sum(1 for e in old if e["text"] == s),
                                 sum(1 for e in new if e["text"] == s), ctx))
    r2 = dict(r)
    r2["pred_entities"] = new
    r2["schema_valid"] = ok
    r2["schema_failure_mode"] = mode
    r2["n_unresolved_spans"] = unres
    r2["offsets_word_bounded"] = True
    r2["strict_duplicates"] = bool(STRICT_DUPLICATES)
    new_records.append(r2)

print("=" * 78)
print("RE-RESOLUTION REPORT")
print("=" * 78)
print(f"  records re-resolved      : {sum(v[0] for v in per_corpus.values())}")
print(f"  records whose spans moved: {changed_recs} "
      f"({changed_recs/max(1,sum(v[0] for v in per_corpus.values())):.1%})")
print(f"  span-set edits (symmetric difference): {moved_spans}")
print(f"  mode                     : "
      f"{'strict (excess mentions -> unresolved)' if STRICT_DUPLICATES else 'loose'}")
print(f"  total predicted entities : {total_old} -> {total_new} "
      f"({total_new-total_old:+d}, {(total_new-total_old)/max(1,total_old):+.2%})")
print(f"  unresolved spans         : {unres_old} -> {unres_new} "
      f"({unres_new-unres_old:+d})")
if no_text:
    print(f"  WARNING: {no_text} records had no matching document text and were "
          f"left untouched")
print("\n  by corpus:")
for cn, (n, ch) in sorted(per_corpus.items()):
    print(f"    {cn:14s} {ch}/{n} records changed ({ch/max(1,n):.1%})")

print("\n  change in entity count per record (most common):")
for delta, n in d_ent.most_common(7):
    print(f"    {delta:+3d} entities : {n} records")

if examples:
    print("\n  examples of phantom occurrences removed:")
    for cn, doc, surf, o, nn, ctx in examples[:8]:
        print(f"    {cn}/{doc}  {surf!r}  x{o} -> x{nn}")
        if ctx: print(f"       ...{ctx}...")

# ------------------------------- apply ---------------------------------------
if not APPLY:
    print("\n" + "=" * 78)
    print("REPORT ONLY — nothing written. Review the numbers above, then set")
    print("APPLY = True and re-run. The original file is backed up before any write.")
else:
    bak = GEN + ".preboundary.bak"
    if not os.path.exists(bak):
        shutil.copy(GEN, bak)
        print(f"\nbacked up original to {bak}")
    with open(GEN, "w", encoding="utf-8") as f:
        for r in new_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"rewrote {GEN} with {len(new_records)} records")
    print("\nNext: re-run full_analysis_v5.py, then taxonomy.py, then figure2.")
    print("Every downstream number is derived from pred_entities, so all of them")
    print("will shift slightly. Use the new ones consistently and do not mix.")
