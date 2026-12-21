"""
Download E3C Layer 1 from its official repository and write the train/test JSONL files
used by every script (English 36/48 documents, French 36/45).
"""
DRIVE_ROOT = "/content/drive/MyDrive/llm_instability"
DATA_DIR   = DRIVE_ROOT + "/data"
LANGS      = {"en": "English", "fr": "French"}   # add "it": "Italian", "es": "Spanish"
DEDUP_IDENTICAL_SPANS = True   # collapse duplicate annotations on the same offsets

import os, re, json, glob, subprocess, shutil, collections
import xml.etree.ElementTree as ET

from google.colab import drive
if not os.path.ismount("/content/drive"):
    drive.mount("/content/drive")
os.makedirs(DATA_DIR, exist_ok=True)

# ---- fetch only what we need: 20 MB, not the full 924 MB repo -----------------
REPO = "/content/E3C-Corpus"
if not os.path.isdir(REPO):
    print("Fetching E3C (sparse checkout, ~20 MB)...")
    subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none",
                    "--sparse", "--quiet",
                    "https://github.com/hltfbk/E3C-Corpus.git", REPO], check=True)
    paths = [f"data_annotation/{f}/layer1" for f in LANGS.values()] + ["documentation"]
    subprocess.run(["git", "sparse-checkout", "set"] + paths, cwd=REPO, check=True)
    print("done")
else:
    print("E3C already present")

# ---- official split: the file lists TRAINING ids; everything else is test -----
def parse_split(path):
    txt = open(path, encoding="utf-8", errors="replace").read()
    out, cur = {}, None
    for line in txt.splitlines():
        u = line.strip().upper()
        if u in ("ENGLISH", "FRENCH", "ITALIAN", "SPANISH", "BASQUE"):
            cur = u; out[cur] = []
        elif cur and "'" in line:
            out[cur] += re.findall(r"'([A-Z]{2}\d+)'", line)
    return out

SPLIT = parse_split(os.path.join(REPO, "documentation", "train_test_split.txt"))

# ---- XMI -> text + CLINENTITY spans ------------------------------------------
def parse_xmi(path):
    """E3C ships UIMA CAS XMI: the document text lives in cas:Sofa/@sofaString and
    annotations are standoff (begin/end offsets into that string)."""
    root = ET.parse(path).getroot()
    text, ents = None, []
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag == "Sofa" and el.get("sofaString") is not None:
            text = el.get("sofaString")
        elif tag == "CLINENTITY":
            b, e = el.get("begin"), el.get("end")
            if b is not None and e is not None:
                ents.append({"start": int(b), "end": int(e), "label": "CLINENTITY",
                             "cui": el.get("entityID") or "CUI-LESS"})
    if text is None:
        return None, []
    for en in ents:
        en["text"] = text[en["start"]:en["end"]]
    if DEDUP_IDENTICAL_SPANS:
        seen, keep = set(), []
        for en in sorted(ents, key=lambda x: (x["start"], x["end"])):
            k = (en["start"], en["end"])
            if k not in seen:
                seen.add(k); keep.append(en)
        ents = keep
    ents.sort(key=lambda x: (x["start"], x["end"]))
    return text, ents

# ---- convert ------------------------------------------------------------------
report = {}
for lang, folder in LANGS.items():
    files = sorted(glob.glob(os.path.join(REPO, "data_annotation", folder,
                                          "layer1", "*.xml")))
    if not files:
        print(f"no files for {folder}; skipping"); continue
    train_ids = set(SPLIT.get(folder.upper(), []))

    docs, nested, mismatch = [], 0, 0
    for f in files:
        did = os.path.splitext(os.path.basename(f))[0]
        text, ents = parse_xmi(f)
        if text is None or not text.strip():
            continue
        for e in ents:
            if text[e["start"]:e["end"]] != e["text"]:
                mismatch += 1
        srt = sorted(ents, key=lambda x: (x["start"], x["end"]))
        nested += sum(1 for i in range(1, len(srt))
                      if srt[i]["start"] < srt[i - 1]["end"])
        docs.append({"doc_id": did, "text": text, "entities": ents,
                     "_split": "train" if did in train_ids else "test"})

    for part in ("train", "test"):
        subset = [d for d in docs if d["_split"] == part]
        out = os.path.join(DATA_DIR, f"e3c_{part}_{lang}.jsonl")
        with open(out, "w", encoding="utf-8") as fh:
            for d in subset:
                fh.write(json.dumps({"doc_id": d["doc_id"], "text": d["text"],
                                     "entities": d["entities"]},
                                    ensure_ascii=False) + "\n")

    lens = sorted(len(d["text"].split()) for d in docs)
    report[lang] = {
        "documents": len(docs),
        "train": sum(1 for d in docs if d["_split"] == "train"),
        "test": sum(1 for d in docs if d["_split"] == "test"),
        "entities": sum(len(d["entities"]) for d in docs),
        "test_entities": sum(len(d["entities"]) for d in docs if d["_split"] == "test"),
        "cui_less": sum(1 for d in docs for e in d["entities"]
                        if e["cui"] == "CUI-LESS"),
        "nested_or_discontinuous": nested,
        "offset_mismatches": mismatch,
        "words_min_median_max": [lens[0], lens[len(lens) // 2], lens[-1]],
    }

print("\n" + "=" * 62)
print(json.dumps(report, indent=2))
print("=" * 62)

# ---- sanity check against the corpus's own published counts -------------------
EXPECTED = {"en": (84, 36, 48, 1024), "fr": (81, 36, 45, 1327)}
ok = True
for lang, (nd, ntr, nte, nent) in EXPECTED.items():
    if lang not in report:
        continue
    r = report[lang]
    struct_ok = (r["documents"], r["train"], r["test"]) == (nd, ntr, nte)
    dupes = nent - r["entities"]
    if not struct_ok:
        ok = False
        print(f"{lang}: MISMATCH — expected {(nd, ntr, nte)} docs/train/test, "
              f"got {(r['documents'], r['train'], r['test'])}")
    elif dupes == 0:
        print(f"{lang}: matches published Layer 1 counts "
              f"({nd} docs, {ntr}/{nte} split, {nent} CLINENTITY)")
    elif DEDUP_IDENTICAL_SPANS and 0 < dupes <= 5:
        print(f"{lang}: {nd} docs, {ntr}/{nte} split, {r['entities']} CLINENTITY "
              f"({dupes} duplicate annotation(s) on identical offsets removed; "
              f"published raw count is {nent})")
    else:
        ok = False
        print(f"{lang}: entity count off by {dupes} "
              f"(expected {nent}, got {r['entities']}) — investigate")
    if r["offset_mismatches"]:
        ok = False
        print(f"   WARNING: {r['offset_mismatches']} span/offset mismatches")

print("\nFiles written to", DATA_DIR)
for f in sorted(os.listdir(DATA_DIR)):
    p = os.path.join(DATA_DIR, f)
    print(f"  {f}  ({sum(1 for _ in open(p, encoding='utf-8'))} docs)")

ex = json.loads(open(os.path.join(DATA_DIR, "e3c_test_en.jsonl"),
                     encoding="utf-8").readline())
print(f"\nExample — {ex['doc_id']}, {len(ex['entities'])} entities")
print("  text:", ex["text"][:120].replace("\n", " "), "...")
for e in ex["entities"][:3]:
    print(f"  [{e['start']}:{e['end']}] {e['text']!r}  {e['cui']}")

print("\nNOTE for your Methods section: E3C encodes a discontinuous entity as a")
print("single span covering the gap (e.g. 'enlarged liver and spleen' for")
print("splenomegaly), and layer 1 contains genuinely nested entities. This")
print("converter keeps every annotation as a contiguous span, which is the")
print("standard simplification — state it as a limitation.")
print("\nReady. Now run the main cell." if ok else
      "\nCounts did not match — check the report above before proceeding.")
