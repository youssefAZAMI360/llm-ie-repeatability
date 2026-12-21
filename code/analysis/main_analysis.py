"""
Main analysis: computes the reported quantities of the main study from generations.jsonl and
encoder.jsonl and writes them to manifest.json and manifest.csv.
"""
DRIVE_ROOT = "/content/drive/MyDrive/llm_instability"
SEED       = 20260908
BOOTSTRAP  = 1000
# ----------------------------------------------------------------------------

import os, json, csv, math
from collections import defaultdict, Counter
from itertools import combinations
import numpy as np

try:
    from google.colab import drive
    if not os.path.ismount("/content/drive"):
        drive.mount("/content/drive")
except Exception:
    pass

RNG = np.random.default_rng(SEED)
M   = {"_seed": SEED, "_bootstrap": BOOTSTRAP}       # the manifest itself

def put(key, value):
    M[key] = value
    return value

# ============================ 0. PROVENANCE =================================
raw = {}
for fn in ("generations.jsonl", "encoder.jsonl"):
    p = os.path.join(DRIVE_ROOT, fn)
    raw[fn] = []
    if os.path.exists(p):
        for l in open(p, encoding="utf-8"):
            try: raw[fn].append(json.loads(l))
            except Exception: pass

allrows = raw["generations.jsonl"] + raw["encoder.jsonl"]
scope   = [r for r in allrows if r["config"].get("axis") == "scope"]
main    = [r for r in allrows if r["config"].get("axis") != "scope"]
llm     = [r for r in main if not r["config"]["model_key"].startswith("encoder")]
encoder = [r for r in main if r["config"]["model_key"].startswith("encoder")]

print("=" * 96)
print("0. PROVENANCE AND RECONCILIATION")
print("=" * 96)
put("n_records_generations_jsonl", len(raw["generations.jsonl"]))
put("n_records_encoder_jsonl", len(raw["encoder.jsonl"]))
put("n_records_total", len(allrows))
put("n_main_grid_llm", len(llm))
put("n_scope_arms", len(scope))
put("n_encoder_passes", len(encoder))
print(f"  generations.jsonl              {M['n_records_generations_jsonl']:>6d}")
print(f"  encoder.jsonl                  {M['n_records_encoder_jsonl']:>6d}")
print(f"  ------------------------------------")
print(f"  main grid, language models     {M['n_main_grid_llm']:>6d}")
print(f"  scope arms                     {M['n_scope_arms']:>6d}")
print(f"  encoder passes                 {M['n_encoder_passes']:>6d}")
print(f"  TOTAL                          {M['n_records_total']:>6d}")
print(f"\n  The paper must state {M['n_records_total']} and no other number.")
print(f"  Language-model generations = {M['n_main_grid_llm']} + {M['n_scope_arms']} "
      f"= {M['n_main_grid_llm']+M['n_scope_arms']}")

dupes = len(allrows) - len({r.get("run_id") for r in allrows})
put("n_duplicate_run_ids", dupes)
if dupes: print(f"  WARNING: {dupes} duplicate run_ids")

flags = {"offsets_word_bounded": sum(1 for r in allrows if r.get("offsets_word_bounded")),
         "strict_duplicates": sum(1 for r in allrows if r.get("strict_duplicates"))}
put("n_records_word_bounded", flags["offsets_word_bounded"])
print(f"  records with word-bounded offsets: {flags['offsets_word_bounded']}"
      f"/{len(allrows)}")

CELLS = sorted({(r["corpus"], r["lang"], r["config"]["model_key"]) for r in main})
put("cells", [list(c) for c in CELLS])

# ============================ helpers ========================================
def sp(r, typed=True):
    return ({(e["start"], e["end"], e["label"]) for e in r["pred_entities"]} if typed
            else {(e["start"], e["end"]) for e in r["pred_entities"]})
def gd(r, typed=True):
    return ({(e["start"], e["end"], e["label"]) for e in r["gold_entities"]} if typed
            else {(e["start"], e["end"]) for e in r["gold_entities"]})
def pf1(a, b):
    if not a and not b: return 1.0
    if not a or not b:  return 0.0
    return 2*len(a & b)/(len(a)+len(b))
def boot(v):
    v = np.array([x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))])
    if v.size == 0: return [float("nan")]*3 + [0]
    bs = v[RNG.integers(0, len(v), size=(BOOTSTRAP, len(v)))].mean(axis=1)
    return [float(v.mean()), float(np.percentile(bs, 2.5)),
            float(np.percentile(bs, 97.5)), int(v.size)]
def fmt(t):
    if not t or (isinstance(t[0], float) and np.isnan(t[0])): return "     --        "
    return f"{t[0]:.3f} [{t[1]:.3f},{t[2]:.3f}]"

def in_subgrid(c):
    """The 8 configurations common to the full and reduced grids."""
    T, p, s, r = c["temperature"], c["prompt_id"], c["shot_seed"], c["replicate"]
    if T == 0.0 and p == "P1" and s == 0 and r in (0, 1): return True
    if T == 0.0 and p in ("P2", "P3") and s == 0 and r == 0: return True
    if T == 0.0 and p == "P1" and s in (1, 2) and r == 0: return True
    if T == 0.7 and p == "P1" and s == 0 and r in (0, 1): return True
    return False

ARMS = {
 "control":  lambda c: c["temperature"] == 0.0 and c["prompt_id"] in ("P1","NA")
                       and c["shot_seed"] == 0,
 "prompt":   lambda c: c["temperature"] == 0.0 and c["shot_seed"] == 0
                       and c["replicate"] == 0 and c["prompt_id"] in ("P1","P2","P3"),
 "fewshot":  lambda c: c["temperature"] == 0.0 and c["prompt_id"] == "P1"
                       and c["replicate"] == 0,
 "temp03":   lambda c: c["temperature"] == 0.3,
 "temp07":   lambda c: c["temperature"] == 0.7,
}

def cell_rows(cn, lang, mk, subgrid=False):
    out = [r for r in main if r["corpus"] == cn and r["lang"] == lang
           and r["config"]["model_key"] == mk]
    return [r for r in out if in_subgrid(r["config"])] if subgrid else out

def inst_by_doc(rs, filt=None, valid_only=True, typed=True):
    g = defaultdict(list)
    for r in rs:
        if filt is None or filt(r["config"]): g[r["doc_id"]].append(r)
    out = {}
    for d, v in g.items():
        vv = [x for x in v if x["schema_valid"]] if valid_only else v
        prs = list(combinations([sp(x, typed) for x in vv], 2))
        out[d] = 1.0 - float(np.mean([pf1(a, b) for a, b in prs])) if prs else float("nan")
    return out

# ================= 1. MATCHED SUBGRID + 2. INSTABILITY BY ARM ================
print("\n" + "=" * 96)
print("1-2. INSTABILITY   (extraction = both runs parsed; uncorrected = all pairs)")
print("     Cross-system claims must use the matched 8-configuration subgrid.")
print("=" * 96)
print(f"  {'cell':32s} {'arm':8s} {'extraction':>17s} {'uncorrected':>17s} {'valid':>6s} {'grid':>5s}")

for cn, lang, mk in CELLS:
    full = cell_rows(cn, lang, mk)
    sub  = cell_rows(cn, lang, mk, subgrid=True)
    if len(full) < 4: continue
    is_enc = mk.startswith("encoder")
    tag = f"{cn}-{lang}|{mk}"
    put(f"n_cfg_full|{tag}", len({r['config_id'] for r in full}))
    put(f"n_cfg_matched|{tag}", len({r['config_id'] for r in sub}))
    print(f"\n  {mk[:18]+' '+cn+'-'+lang:32s}"
          f"   full grid = {M[f'n_cfg_full|{tag}']} configurations")
    for arm, filt in ARMS.items():
        for scopeName, rs in (("full", full), ("matched", sub)):
            if is_enc and scopeName == "matched": continue
            ex = boot(list(inst_by_doc(rs, filt, True).values()))
            un = boot(list(inst_by_doc(rs, filt, False).values()))
            flat = [r for r in rs if filt(r["config"])]
            val = float(np.mean([r["schema_valid"] for r in flat])) if flat else float("nan")
            put(f"inst_extraction|{tag}|{arm}|{scopeName}", ex)
            put(f"inst_uncorrected|{tag}|{arm}|{scopeName}", un)
            put(f"validity|{tag}|{arm}|{scopeName}", val)
            if scopeName == "matched" or is_enc:
                print(f"  {'':32s} {arm:8s} {fmt(ex):>17s} {fmt(un):>17s} "
                      f"{val:6.3f} {scopeName:>5s}")
    pooled_ex = boot(list(inst_by_doc(sub if not is_enc else full, None, True).values()))
    put(f"inst_pooled_matched|{tag}", pooled_ex)
    print(f"  {'':32s} {'POOLED':8s} {fmt(pooled_ex):>17s}"
          f"   (matched subgrid)" if not is_enc else
          f"  {'':32s} {'POOLED':8s} {fmt(pooled_ex):>17s}")

# ======================= 3. SCHEMA COMPLIANCE BY ARM ========================
print("\n" + "=" * 96)
print("3. SCHEMA COMPLIANCE BY ARM   (matched subgrid)")
print("=" * 96)
print(f"  {'cell':32s} " + "".join(f"{a:>10s}" for a in ARMS) + f"{'spread':>9s}")
for cn, lang, mk in CELLS:
    if mk.startswith("encoder"): continue
    tag = f"{cn}-{lang}|{mk}"
    vs = []
    line = f"  {mk[:18]+' '+cn+'-'+lang:32s} "
    for arm in ARMS:
        v = M.get(f"validity|{tag}|{arm}|matched", float("nan"))
        line += f"{v:10.3f}" if not np.isnan(v) else f"{'--':>10s}"
        if not np.isnan(v): vs.append(v)
    spread = max(vs)-min(vs) if len(vs) >= 2 else float("nan")
    put(f"validity_spread|{tag}", spread)
    print(line + (f"{spread:9.3f}" if not np.isnan(spread) else f"{'--':>9s}"))

# ============ 4. SPAN VS LABEL: THREE NAMED, DISTINCT STATISTICS =============
print("\n" + "=" * 96)
print("4. SPAN VS LABEL DISAGREEMENT")
print("   Three different quantities. The paper must name which it reports.")
print("=" * 96)
print(f"  {'cell':32s} {'A mean-of-ratios':>20s} {'B ratio-of-means':>18s} {'C event share':>15s}")
for cn, lang, mk in CELLS:
    if mk.startswith("encoder"): continue
    tag = f"{cn}-{lang}|{mk}"
    sub = cell_rows(cn, lang, mk, subgrid=True)
    typed   = inst_by_doc(sub, None, True, typed=True)
    untyped = inst_by_doc(sub, None, True, typed=False)
    common = [d for d in typed if d in untyped
              and not np.isnan(typed[d]) and not np.isnan(untyped[d])]
    n_types = len({e["label"] for r in sub for e in r["gold_entities"]})
    put(f"n_label_types|{tag}", n_types)
    # A: mean over documents of (typed-untyped)/typed, documents with typed>0
    a_vals = [(typed[d]-untyped[d])/typed[d] for d in common if typed[d] > 1e-9]
    A = boot(a_vals)
    # B: ratio of the two means
    mt, mu = float(np.mean([typed[d] for d in common])), float(np.mean([untyped[d] for d in common]))
    B = (mt-mu)/mt if mt > 1e-9 else float("nan")
    # C: share of disagreement EVENTS that are label substitutions
    ev_lab = ev_tot = 0
    g = defaultdict(list)
    for r in sub:
        if r["schema_valid"]: g[r["doc_id"]].append(r)
    for v in g.values():
        for x, y in combinations(v, 2):
            ax, ay = sp(x), sp(y)
            px = {(s, e) for s, e, _ in ax}; py = {(s, e) for s, e, _ in ay}
            diff = ax ^ ay
            for (s, e, l) in diff:
                ev_tot += 1
                if (s, e) in px and (s, e) in py: ev_lab += 1
    C = ev_lab/ev_tot if ev_tot else float("nan")
    put(f"labelshare_A_mean_of_ratios|{tag}", A)
    put(f"labelshare_B_ratio_of_means|{tag}", B)
    put(f"labelshare_C_event_share|{tag}", C)
    put(f"inst_typed_matched|{tag}", boot([typed[d] for d in common]))
    put(f"inst_untyped_matched|{tag}", boot([untyped[d] for d in common]))
    print(f"  {mk[:18]+' '+cn+'-'+lang:32s} {fmt(A):>20s} {B:18.3f} {C:15.3f}"
          + ("   (1 label type: 0 by construction)" if n_types <= 1 else ""))
print("\n  A  mean over documents of (typed - untyped) / typed")
print("  B  (mean typed - mean untyped) / mean typed")
print("  C  proportion of differing spans that share offsets but differ in label")
print("  These are not interchangeable. Report one, name it, and use it everywhere.")

# =========================== 5. ACCURACY ====================================
def run_f1(rs):
    acc = defaultdict(lambda: [0, 0, 0])
    for r in rs:
        if not r["schema_valid"]: continue
        P, G = sp(r), gd(r)
        a = acc[r["config_id"]]
        a[0] += len(P & G); a[1] += len(P - G); a[2] += len(G - P)
    out = {}
    for cid, (tp, fp, fn) in acc.items():
        p = tp/(tp+fp) if tp+fp else 0.0
        rc = tp/(tp+fn) if tp+fn else 0.0
        out[cid] = (p, rc, 2*p*rc/(p+rc) if p+rc else 0.0, tp, fp, fn)
    return out

print("\n" + "=" * 96)
print("5. ACCURACY PER CONFIGURATION   (matched subgrid)")
print("=" * 96)
print(f"  {'cell':32s} {'runs':>5s} {'P':>7s} {'R':>7s} {'F1 mean':>8s} {'SD':>7s} {'span':>7s}")
for cn, lang, mk in CELLS:
    rs = cell_rows(cn, lang, mk, subgrid=not mk.startswith("encoder"))
    f = run_f1(rs)
    if len(f) < 2: continue
    tag = f"{cn}-{lang}|{mk}"
    arr = np.array([[v[0], v[1], v[2]] for v in f.values()])
    put(f"f1_mean|{tag}", float(arr[:,2].mean()))
    put(f"f1_sd|{tag}", float(arr[:,2].std()))
    put(f"f1_span|{tag}", float(arr[:,2].max()-arr[:,2].min()))
    put(f"precision|{tag}", float(arr[:,0].mean()))
    put(f"recall|{tag}", float(arr[:,1].mean()))
    put(f"n_runs|{tag}", len(f))
    print(f"  {mk[:18]+' '+cn+'-'+lang:32s} {len(f):5d} {arr[:,0].mean():7.3f} "
          f"{arr[:,1].mean():7.3f} {arr[:,2].mean():8.3f} {arr[:,2].std():7.3f} "
          f"{arr[:,2].max()-arr[:,2].min():7.3f}")

# ===================== 6. CANCELLATION, PAIR-MATCHED ========================
print("\n" + "=" * 96)
print("6. CANCELLATION   net corpus change / gross entity change, per run pair")
print("=" * 96)
print("  For each pair of runs: gross = entity decisions that differ, summed over")
print("  documents; net = |dTP| + |dFP| + |dFN| in the corpus counts. Both are means")
print("  over the SAME set of pairs, so the ratio is interpretable and does not")
print("  depend on grid size. Low values mean disagreement cancels in aggregation.\n")
print(f"  {'cell':32s} {'pairs':>6s} {'net/gross':>18s} {'|dF1| per pair':>16s} {'perturbation':>22s}")
for cn, lang, mk in CELLS:
    is_enc = mk.startswith("encoder")
    if is_enc:
        rs = [r for r in cell_rows(cn, lang, mk) if r["config"]["replicate"] == 0]
        note = "training seed"
    else:
        rs = cell_rows(cn, lang, mk, subgrid=True)
        note = "configuration"
    by_cfg = defaultdict(dict)
    for r in rs:
        if r["schema_valid"]: by_cfg[r["config_id"]][r["doc_id"]] = r
    cfgs = sorted(by_cfg)
    if len(cfgs) < 2: continue
    ratios, dF1s = [], []
    for ca, cb in combinations(cfgs, 2):
        A, B = by_cfg[ca], by_cfg[cb]
        docs = set(A) & set(B)
        if not docs: continue
        gross = 0
        tpA = fpA = fnA = tpB = fpB = fnB = 0
        for d in docs:
            a, b = sp(A[d]), sp(B[d]); G = gd(A[d])
            gross += len(a ^ b)
            tpA += len(a & G); fpA += len(a - G); fnA += len(G - a)
            tpB += len(b & G); fpB += len(b - G); fnB += len(G - b)
        if gross == 0: continue
        net = abs(tpA-tpB) + abs(fpA-fpB) + abs(fnA-fnB)
        ratios.append(net/gross)
        f1 = lambda tp, fp, fn: (0.0 if not (tp+fp) or not (tp+fn) else
             2*(tp/(tp+fp))*(tp/(tp+fn))/((tp/(tp+fp))+(tp/(tp+fn)))
             if (tp/(tp+fp))+(tp/(tp+fn)) else 0.0)
        dF1s.append(abs(f1(tpA,fpA,fnA) - f1(tpB,fpB,fnB)))
    if not ratios: continue
    tag = f"{cn}-{lang}|{mk}"
    R = boot(ratios); D = boot(dF1s)
    put(f"cancellation_net_over_gross|{tag}", R)
    put(f"mean_abs_dF1_per_pair|{tag}", D)
    put(f"n_pairs|{tag}", len(ratios))
    print(f"  {mk[:18]+' '+cn+'-'+lang:32s} {len(ratios):6d} {fmt(R):>18s} "
          f"{D[0]:16.4f} {note:>22s}")

encv = [M[f"cancellation_net_over_gross|{c[0]}-{c[1]}|{c[2]}"][0] for c in CELLS
        if c[2].startswith("encoder") and f"cancellation_net_over_gross|{c[0]}-{c[1]}|{c[2]}" in M]
llmv = [M[f"cancellation_net_over_gross|{c[0]}-{c[1]}|{c[2]}"][0] for c in CELLS
        if not c[2].startswith("encoder") and f"cancellation_net_over_gross|{c[0]}-{c[1]}|{c[2]}" in M]
if encv and llmv:
    print(f"\n  encoder (training seed) : {', '.join(f'{x:.3f}' for x in sorted(encv))}")
    print(f"  prompted (configuration): {', '.join(f'{x:.3f}' for x in sorted(llmv))}")
    if max(llmv) < min(encv):
        print("\n  Prompted models cancel MORE than the encoder: their disagreements are")
        print("  more idiosyncratic per document, while training seeds produce")
        print("  systematically different models. This is specific to prompting and")
        print("  survives the aggregation-arithmetic objection.")
    elif min(llmv) > max(encv):
        print("\n  Prompted models cancel LESS than the encoder.")
    else:
        print("\n  Ranges overlap: no clean separation between perturbation types.")
        print("  Aggregation cancels disagreement in both; report it as a property of")
        print("  the metric in the Discussion, not as a finding about prompting.")

# ======================= 7. SCOPE INTERVENTION ==============================
if scope:
    print("\n" + "=" * 96)
    print("7. SCOPE INTERVENTION")
    print("=" * 96)
    sc_corpus = scope[0]["corpus"]; mk = scope[0]["config"]["model_key"]
    for lang in sorted({r["lang"] for r in scope}):
        base = [r for r in main if r["corpus"] == sc_corpus and r["lang"] == lang
                and r["config"]["model_key"] == mk and r["config"]["prompt_id"] == "P1"
                and r["config"]["temperature"] == 0.0 and r["config"]["shot_seed"] == 0
                and r["config"]["replicate"] == 0]
        tght = [r for r in scope if r["lang"] == lang and r["corpus"] == sc_corpus]
        def agg(rs):
            tp = fp = fn = pred = ok = 0
            for r in rs:
                if not r["schema_valid"]: continue
                ok += 1
                P = {(e["start"], e["end"]) for e in r["pred_entities"]}
                G = {(e["start"], e["end"]) for e in r["gold_entities"]}
                tp += len(P & G); fp += len(P - G); fn += len(G - P); pred += len(P)
            p = tp/(tp+fp) if tp+fp else 0.0
            rc = tp/(tp+fn) if tp+fn else 0.0
            return {"P": p, "R": rc, "F1": 2*p*rc/(p+rc) if p+rc else 0.0,
                    "pred_per_doc": pred/max(1, ok), "n": ok}
        b, t = agg(base), agg(tght)
        put(f"scope_baseline|{lang}", b); put(f"scope_scoped|{lang}", t)
        print(f"  {lang}: P {b['P']:.3f} -> {t['P']:.3f} ({t['P']-b['P']:+.3f})   "
              f"R {b['R']:.3f} -> {t['R']:.3f} ({t['R']-b['R']:+.3f})   "
              f"pred/doc {b['pred_per_doc']:.1f} -> {t['pred_per_doc']:.1f}")
        for arm in ("prompt", "fewshot"):
            f_base = ARMS[arm]
            bb = boot(list(inst_by_doc(
                [r for r in main if r["corpus"] == sc_corpus and r["lang"] == lang
                 and r["config"]["model_key"] == mk], f_base, True).values()))
            if arm == "prompt":
                f_sc = lambda c: c["temperature"] == 0.0 and c["shot_seed"] == 0 \
                                 and c["replicate"] == 0 and c["prompt_id"] in ("P4","P4b","P4c")
            else:
                f_sc = lambda c: c["temperature"] == 0.0 and c["prompt_id"] == "P4" \
                                 and c["replicate"] == 0
            pool = [r for r in scope if r["lang"] == lang] + \
                   [r for r in main if r["corpus"] == sc_corpus and r["lang"] == lang
                    and r["config"]["model_key"] == mk]
            ss = boot(list(inst_by_doc(pool, f_sc, True).values()))
            put(f"scope_inst_baseline|{lang}|{arm}", bb)
            put(f"scope_inst_scoped|{lang}|{arm}", ss)
            print(f"       {arm:8s} instability {fmt(bb)} -> {fmt(ss)}")

# ========================= 8. OPERATIONAL ===================================
print("\n" + "=" * 96)
print("8. OPERATIONAL")
print("=" * 96)
for cn, lang, mk in CELLS:
    rs = cell_rows(cn, lang, mk)
    secs = [r["seconds"] for r in rs if r.get("seconds", 0) > 0]
    tag = f"{cn}-{lang}|{mk}"
    put(f"median_seconds|{tag}", float(np.median(secs)) if secs else None)
    put(f"total_seconds|{tag}", float(np.sum(secs)) if secs else 0.0)
    put(f"schema_valid_overall|{tag}", float(np.mean([r["schema_valid"] for r in rs])))
    print(f"  {mk[:18]+' '+cn+'-'+lang:32s} median {M[f'median_seconds|{tag}'] or 0:6.2f} s"
          f"   total {M[f'total_seconds|{tag}']/3600:6.2f} h"
          f"   valid {M[f'schema_valid_overall|{tag}']:.3f}")

# ============================== WRITE =======================================
with open(os.path.join(DRIVE_ROOT, "manifest.json"), "w", encoding="utf-8") as f:
    json.dump(M, f, indent=1, ensure_ascii=False, default=float)
with open(os.path.join(DRIVE_ROOT, "manifest.csv"), "w", newline="",
          encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["key", "value"])
    for k, v in sorted(M.items()):
        w.writerow([k, json.dumps(v, default=float) if isinstance(v, (list, dict)) else v])

print(f"\nwrote manifest.json ({len(M)} keys) and manifest.csv to {DRIVE_ROOT}")
print(f"seed {SEED} used for every bootstrap in this script")
print("""
Every number in the manuscript should now be traceable to a manifest key. Where
a quantity has more than one defensible definition (section 4), the manifest
holds all of them under distinct names and the paper must state which it uses.""")
