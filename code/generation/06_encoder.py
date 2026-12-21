"""
Encoder reference: XLM-RoBERTa token classifier fine-tuned on the E3C training split with five
seeds; repeated inference passes. Writes encoder.jsonl.
"""
DRIVE_ROOT     = "/content/drive/MyDrive/llm_instability"
DATA_DIR       = DRIVE_ROOT + "/data"
ENCODER_MODEL  = "FacebookAI/xlm-roberta-base"
ENCODER_SEEDS  = [0, 1, 2, 3, 4]

EPOCHS      = 200        # tiny dataset: many passes are cheap and necessary
BATCH_SIZE  = 4          # more optimizer steps from the same 36 documents
LR          = 3e-5
MAX_LEN     = 512
O_WEIGHT    = 0.15       # down-weight the majority class
MIN_F1      = 0.10       # below this, treat the seed as a failed run
RESET       = True       # discard the degenerate previous encoder.jsonl
# ----------------------------------------------------------------------------

import os, json, time, random, shutil
from collections import defaultdict, Counter
from itertools import combinations
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from google.colab import drive
if not os.path.ismount("/content/drive"):
    drive.mount("/content/drive")

from transformers import AutoTokenizer, AutoModelForTokenClassification

if not torch.cuda.is_available():
    raise SystemExit("No GPU. Runtime > Change runtime type > T4 GPU.")
DEV = "cuda"
print(f"GPU: {torch.cuda.get_device_name(0)}")

ENC = os.path.join(DRIVE_ROOT, "encoder.jsonl")
if RESET and os.path.exists(ENC):
    shutil.move(ENC, ENC + ".degenerate.bak")
    print("previous encoder.jsonl set aside as .degenerate.bak")

def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

CORPORA = {"e3c":  {"labels": ["CLINENTITY"], "langs": ["en", "fr"]},
           "i2b2": {"labels": ["PROBLEM", "TEST", "TREATMENT"], "langs": ["en"]}}
DATASETS = {}
for cn, cfg in CORPORA.items():
    for lang in cfg["langs"]:
        tp = os.path.join(DATA_DIR, f"{cn}_test_{lang}.jsonl")
        rp = os.path.join(DATA_DIR, f"{cn}_train_{lang}.jsonl")
        if os.path.exists(tp) and os.path.exists(rp):
            DATASETS[(cn, lang)] = {"test": load_jsonl(tp), "pool": load_jsonl(rp),
                                    "labels": cfg["labels"]}
            print(f"{cn}/{lang}: {len(DATASETS[(cn,lang)]['pool'])} train, "
                  f"{len(DATASETS[(cn,lang)]['test'])} test")

sink = open(ENC, "a", encoding="utf-8")
results = {}

for (cn, lang), ds in DATASETS.items():
    labels = ds["labels"]
    BIO = ["O"] + [f"{p}-{l}" for l in labels for p in ("B", "I")]
    L2I = {l: i for i, l in enumerate(BIO)}
    tok = AutoTokenizer.from_pretrained(ENCODER_MODEL)

    def encode(doc, with_labels=True):
        e = tok(doc["text"], truncation=True, max_length=MAX_LEN,
                padding="max_length", return_offsets_mapping=True)
        offs = e["offset_mapping"]
        if not with_labels:
            return e, offs
        lab = [0] * len(e["input_ids"])
        for ent in doc.get("entities", []):
            first = True
            for i, (a, b) in enumerate(offs):
                if a == b: continue
                if a >= ent["start"] and b <= ent["end"]:
                    lab[i] = L2I.get(f"{'B' if first else 'I'}-{ent['label']}", 0)
                    first = False
        for i, (a, b) in enumerate(offs):
            if a == b: lab[i] = -100
        e["labels"] = lab
        return e, offs

    class TrainDS(Dataset):
        def __init__(self, docs): self.items = [encode(d)[0] for d in docs]
        def __len__(self): return len(self.items)
        def __getitem__(self, i):
            it = self.items[i]
            return {"input_ids": torch.tensor(it["input_ids"]),
                    "attention_mask": torch.tensor(it["attention_mask"]),
                    "labels": torch.tensor(it["labels"])}

    train_ds = TrainDS(ds["pool"])

    # how imbalanced is this actually?
    cnt = Counter()
    for it in train_ds.items:
        for l in it["labels"]:
            if l != -100: cnt[l] += 1
    tot = sum(cnt.values())
    print(f"\n{cn}/{lang} token label distribution "
          f"(O = {cnt[0]/tot:.1%} of {tot:,} real tokens)")

    w = torch.ones(len(BIO), device=DEV)
    w[0] = O_WEIGHT
    loss_fn = nn.CrossEntropyLoss(weight=w, ignore_index=-100)

    def decode_spans(pred, offsets):
        out, cur = [], None
        for pid, (a, b) in zip(pred, offsets):
            if a == b: continue
            tag = BIO[pid] if 0 <= pid < len(BIO) else "O"
            if tag.startswith("B-"):
                if cur: out.append(cur)
                cur = {"start": a, "end": b, "label": tag[2:]}
            elif tag.startswith("I-") and cur and cur["label"] == tag[2:]:
                cur["end"] = b
            else:
                if cur: out.append(cur)
                cur = None
        if cur: out.append(cur)
        return out

    for seed in ENCODER_SEEDS:
        random.seed(seed); np.random.seed(seed)
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

        model = AutoModelForTokenClassification.from_pretrained(
            ENCODER_MODEL, num_labels=len(BIO),
            id2label={i: l for l, i in L2I.items()}, label2id=L2I).to(DEV)
        loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                            generator=torch.Generator().manual_seed(seed))
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
        total = EPOCHS * len(loader); warm = max(1, int(0.06 * total))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: s/warm if s < warm else max(0.0, (total-s)/max(1, total-warm)))
        scaler = torch.amp.GradScaler("cuda")

        print(f"  {cn}/{lang} seed {seed}: {total} steps ...", end="", flush=True)
        model.train(); t0 = time.time(); last = 0.0
        for ep in range(EPOCHS):
            tot_loss = 0.0
            for batch in loader:
                batch = {k: v.to(DEV) for k, v in batch.items()}
                opt.zero_grad()
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(input_ids=batch["input_ids"],
                                attention_mask=batch["attention_mask"])
                    loss = loss_fn(out.logits.view(-1, len(BIO)),
                                   batch["labels"].view(-1))
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update()
                if not scaler.is_enabled() or scaler.get_scale() >= 1.0:
                    sched.step()
                tot_loss += loss.item()
            last = tot_loss / len(loader)
        print(f" {time.time()-t0:.0f}s  loss {last:.4f}", end="")

        # two identical inference passes
        model.eval()
        tp = fp = fn = 0
        for rep in (0, 1):
            for doc in ds["test"]:
                e, offs = encode(doc, with_labels=False)
                ids = torch.tensor([e["input_ids"]]).to(DEV)
                am = torch.tensor([e["attention_mask"]]).to(DEV)
                t1 = time.perf_counter()
                with torch.no_grad():
                    logits = model(input_ids=ids, attention_mask=am).logits[0]
                dt = time.perf_counter() - t1
                conf, pred = torch.softmax(logits.float(), -1).max(-1)
                sp = decode_spans(pred.cpu().tolist(), offs)
                if rep == 0:
                    P = {(s["start"], s["end"], s["label"]) for s in sp}
                    G = {(g["start"], g["end"], g["label"])
                         for g in doc.get("entities", [])}
                    tp += len(P & G); fp += len(P - G); fn += len(G - P)
                sink.write(json.dumps({
                    "run_id": f"{cn}::{lang}::{doc['doc_id']}::enc_s{seed}_r{rep}",
                    "corpus": cn, "lang": lang, "doc_id": doc["doc_id"],
                    "config": {"model_key": f"encoder-{ENCODER_MODEL.split('/')[-1]}",
                               "temperature": 0.0, "prompt_id": "NA",
                               "shot_seed": seed, "replicate": rep,
                               "axis": "baseline", "n_shots": 0},
                    "config_id": f"enc_s{seed}_r{rep}", "schema_valid": True,
                    "schema_failure_mode": None, "n_unresolved_spans": 0,
                    "token_logprobs": torch.log(conf).cpu().tolist(),
                    "pred_entities": [dict(s, text=doc["text"][s["start"]:s["end"]])
                                      for s in sp],
                    "gold_entities": doc.get("entities", []),
                    "seconds": dt, "n_output_tokens": len(offs),
                    "max_new_tokens": None}, ensure_ascii=False) + "\n")
        sink.flush()
        prec = tp/(tp+fp) if tp+fp else 0.0
        rec  = tp/(tp+fn) if tp+fn else 0.0
        f1   = 2*prec*rec/(prec+rec) if prec+rec else 0.0
        results[(cn, lang, seed)] = f1
        flag = "" if f1 >= MIN_F1 else "   <-- COLLAPSED, not usable"
        print(f" | P {prec:.3f} R {rec:.3f} F1 {f1:.3f}{flag}")
        del model, opt, sched, scaler; gc = None
        torch.cuda.empty_cache()

sink.close()

# ------------------------------ verdict --------------------------------------
print("\n" + "="*66)
f1s = list(results.values())
print(f"entity-level F1 across seeds: mean {np.mean(f1s):.3f}, "
      f"min {np.min(f1s):.3f}, max {np.max(f1s):.3f}")
if np.mean(f1s) < MIN_F1:
    print("\nSTILL COLLAPSING. Next things to try, in order:")
    print("  - O_WEIGHT down to 0.05")
    print("  - LR up to 5e-5")
    print("  - ENCODER_MODEL = 'FacebookAI/xlm-roberta-large'")
    print("Do not report a determinism result from a model at F1 ~ 0.")
else:
    rows = load_jsonl(ENC)
    g = defaultdict(list)
    for r in rows:
        g[(r["lang"], r["config"]["shot_seed"], r["doc_id"])].append(r)
    def sp_of(r): return {(e["start"], e["end"], e["label"]) for e in r["pred_entities"]}
    def pf1(a, b):
        if not a and not b: return 1.0
        if not a or not b:  return 0.0
        return 2*len(a & b)/(len(a)+len(b))
    infer = [1.0 - pf1(sp_of(a), sp_of(b))
             for v in g.values() if len(v) >= 2 for a, b in combinations(v, 2)]
    print(f"\ninference instability (same seed, 2 passes): "
          f"{np.mean(infer):.6f} over {len(infer)} pairs")

    gs = defaultdict(list)
    for r in rows:
        if r["config"]["replicate"] == 0:
            gs[(r["lang"], r["doc_id"])].append(r)
    train_var = [1.0 - np.mean([pf1(sp_of(a), sp_of(b))
                                for a, b in combinations(v, 2)])
                 for v in gs.values() if len(v) >= 2]
    print(f"training-seed variance (across {len(ENCODER_SEEDS)} seeds): "
          f"{np.mean(train_var):.4f}")
    print("\n  -> inference variance is paid per document, forever.")
    print("     training variance is paid once, then frozen by shipping a checkpoint.")
    print("     That distinction is the argument for the encoder as a comparator.")
