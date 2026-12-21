"""
Analyses added for the revision, in the order in which they were run: retention and
failure modes, paired tests with Holm correction, token-level agreement, the batch-composition
probe, the fingerprint rerun, and the added wordings and draws. Set DATA_DIR to the folder
that holds the released records (default: data/records). Each block re-reads its inputs.
"""
import os
DATA = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "data", "records"))
C = DATA




# ---- block 1 ----
import os, json, shutil, collections
C = DATA
print(sorted(os.listdir(C)))

def load(fn): return [json.loads(l) for l in open(os.path.join(C,fn),encoding="utf-8") if l.strip()]
B  = load("batching.jsonl"); BC = load("batching_control.jsonl")
for name, R in [("batching", B), ("batching_control", BC)]:
    print(f"\n== {name}: {len(R)} records")
    print("keys:", sorted(R[0].keys()))
    cfg = R[0].get("config", {})
    print("config keys:", sorted(cfg.keys()) if isinstance(cfg, dict) else cfg)
    for key in ("regime","run_id","doc_id","schema_valid","max_new_tokens"):
        vals = [r.get(key, r.get("config",{}).get(key) if isinstance(r.get("config"),dict) else None) for r in R]
        c = collections.Counter(str(v)[:30] for v in vals)
        print(f"  {key}: {len(c)} distinct; top {c.most_common(4)}")
man = json.load(open(os.path.join(C,"manifest.json")))
print("\nmanifest keys:", len(man)); print([k for k in man if "batch" in k.lower() or "probe" in k.lower()][:40])


# ---- block 2 ----
import itertools, numpy as np
from scipy.stats import fisher_exact

def ents(r):
    return frozenset((e["start"], e["end"]) for e in (r.get("pred_entities") or []) if e.get("start") is not None)

def summarize(R, label):
    by = collections.defaultdict(list)
    for r in R: by[r["doc_id"]].append(r)
    rows = []
    for d, rs in by.items():
        raws = [r["raw_output"] for r in rs]
        val  = [r for r in rs if r["schema_valid"]]
        raw_identical = len(set(raws)) == 1
        ent_pairs = list(itertools.combinations([ents(r) for r in val], 2))
        ent_diff  = sum(a != b for a, b in ent_pairs)
        rows.append(dict(doc=d, n=len(rs), n_valid=len(val), raw_identical=raw_identical,
                         raw_pairs=len(list(itertools.combinations(raws,2))),
                         raw_pairs_diff=sum(a!=b for a,b in itertools.combinations(raws,2)),
                         ent_pairs=len(ent_pairs), ent_pairs_diff=ent_diff))
    import pandas as pd
    df = pd.DataFrame(rows)
    print(f"\n== {label}: {len(df)} docs, {df.n.sum()} generations, runs/doc {sorted(collections.Counter(df.n).items())}")
    print(f"  raw output byte-identical across all runs: {df.raw_identical.sum()}/{len(df)} docs; "
          f"differing raw pairs {df.raw_pairs_diff.sum()}/{df.raw_pairs.sum()}")
    print(f"  docs with >=2 valid runs: {(df.n_valid>=2).sum()}; valid entity-set pairs {df.ent_pairs.sum()}, differing {df.ent_pairs_diff.sum()}")
    return df

print("batch_size values:", collections.Counter((r["regime"], r["batch_size"]) for r in B))
print("control batch_size:", collections.Counter(r["batch_size"] for r in BC), "| lang:", collections.Counter(r["lang"] for r in BC))
print("control config:", collections.Counter((r["config"]["temperature"], r["config"]["prompt_id"], r["config"]["shot_seed"]) for r in BC))
print("batching config:", collections.Counter((r["config"]["temperature"], r["config"]["prompt_id"], r["config"]["shot_seed"]) for r in B))

dA  = summarize([r for r in B if r["regime"]=="A"], "PROBE regime A (alone)")
dB  = summarize([r for r in B if r["regime"]=="B"], "PROBE regime B (shared batch)")
dBC = summarize(BC, "EXTRA batch-1 runs (batching_control.jsonl)")

# Fisher exact on documents whose raw outputs were not all identical, all 20 docs per regime
a_diff, b_diff = (~dA.raw_identical).sum(), (~dB.raw_identical).sum()
tab = [[a_diff, len(dA)-a_diff],[b_diff, len(dB)-b_diff]]
print("\nraw-output test, all 20 docs per regime:", tab, "two-sided Fisher p =", fisher_exact(tab)[1])


# ---- block 3 ----
import os, datetime
def cp(a,b):
    n=0
    for x,y in zip(a,b):
        if x!=y: break
        n+=1
    return n
byBC = collections.defaultdict(list)
for r in BC: byBC[r["doc_id"]].append(r)
bad = dBC[~dBC.raw_identical].doc.tolist()
print("docs:", bad)
for d in bad:
    rs = sorted(byBC[d], key=lambda r: r["timestamp"])
    print(f"\n### {d}")
    for r in rs:
        ts = datetime.datetime.utcfromtimestamp(r["timestamp"]).strftime("%m-%d %H:%M:%S")
        print(f"  {r['run_id'].split('::')[-1]:>6} t={ts} valid={r['schema_valid']!s:5} len={len(r['raw_output']):5} "
              f"ents={len(r.get('pred_entities') or [])} secs={r['seconds']:.1f}")
    raws = [r["raw_output"] for r in rs]
    for (i,a),(j,b) in itertools.combinations(enumerate(raws),2):
        if a!=b:
            k=cp(a,b); pre = a.startswith(b) or b.startswith(a)
            print(f"  r{i} vs r{j}: diverge at char {k} of {len(a)}/{len(b)}; prefix-only={pre}; "
                  f"A…{a[max(0,k-25):k+35]!r} | B…{b[max(0,k-25):k+35]!r}")

# session structure: replicate id vs date
sess = collections.Counter((r["run_id"].split("::")[-1], datetime.datetime.utcfromtimestamp(r["timestamp"]).strftime("%m-%d")) for r in BC)
print("\nreplicate x day:", sorted(sess.items()))
print("seconds distribution by replicate:", {k: round(np.median([r['seconds'] for r in BC if r['run_id'].endswith(k)]),1) for k in ['A_r0','A_r1','A_r2','A_r3']})


# ---- block 4 ----
from scipy.stats import beta, mannwhitneyu
import pandas as pd

# 1) Same-session batch-1 replicates only (A_r0..A_r2, 512-token budget)
same = [r for r in BC if r["run_id"].split("::")[-1] in ("A_r0","A_r1","A_r2")]
by = collections.defaultdict(list)
for r in same: by[r["doc_id"]].append(r["raw_output"])
n_docs = len(by); runs = collections.Counter(len(v) for v in by.values())
pairs = sum(len(list(itertools.combinations(v,2))) for v in by.values())
diff_pairs = sum(a!=b for v in by.values() for a,b in itertools.combinations(v,2))
docs_diff = sum(len(set(v))>1 for v in by.values())
print(f"same-session batch-1: {n_docs} docs, runs/doc {dict(runs)}, raw pairs {pairs}, differing {diff_pairs}, docs differing {docs_diff}")
# Ab1_r0 vs the same doc's earlier runs: identical or prefix?
ab = [r for r in BC if r["run_id"].endswith("Ab1_r0")]
ident = sum(r["raw_output"]==by[r["doc_id"]][0] for r in ab)
prefix = sum(r["raw_output"]!=by[r["doc_id"]][0] and by[r["doc_id"]][0].startswith(r["raw_output"]) for r in ab)
print(f"re-run two days later ({len(ab)} docs, lower budget): identical {ident}, exact prefix {prefix}, other {len(ab)-ident-prefix}")

def cp_upper(k, n, conf=0.95):   # exact Clopper-Pearson, two-sided interval's upper limit
    return beta.ppf(1-(1-conf)/2, k+1, n-k)
def one_sided_upper(k,n,conf=0.95):
    return beta.ppf(conf, k+1, n-k)
print(f"P(doc's repeated outputs differ) upper bounds, 0/{n_docs}: two-sided 95% CP {cp_upper(0,n_docs):.4f}; one-sided 95% {one_sided_upper(0,n_docs):.4f}")

# 2) Regime B: character of the divergences
byB = collections.defaultdict(list)
for r in sorted([r for r in B if r["regime"]=="B"], key=lambda r:r["replicate"]): byB[r["doc_id"]].append(r)
divs=[]
for d,rs in byB.items():
    for a,b in itertools.combinations(rs,2):
        A,Bo=a["raw_output"],b["raw_output"]
        if A!=Bo:
            k=cp(A,Bo); divs.append(dict(doc=d,at_char=k,lenA=len(A),lenB=len(Bo),prefix=A.startswith(Bo) or Bo.startswith(A),
                                     ctx=A[max(0,k-20):k+25]+" || "+Bo[max(0,k-20):k+25]))
dv=pd.DataFrame(divs); print("\nregime B differing pairs:", len(dv), "| prefix-only:", int(dv.prefix.sum()))
print(dv[["doc","at_char","lenA","lenB"]].to_string(index=False))
print("examples:"); [print("  ", c.replace("\n"," ")) for c in dv.ctx.head(4)]

# 3) Retained vs excluded documents in the parsed analysis: document length
test_en = {json.loads(l)["doc_id"]: json.loads(l) for l in open(os.path.join(C,"e3c_test_en.jsonl"),encoding="utf-8")}
for reg, df in (("A",dA),("B",dB)):
    kept = df[df.n_valid>=2].doc; drop = df[df.n_valid<2].doc
    lk = [len(test_en[d]["text"].split()) for d in kept]; ld = [len(test_en[d]["text"].split()) for d in drop]
    gk = [len(test_en[d]["entities"]) for d in kept]; gd = [len(test_en[d]["entities"]) for d in drop]
    p = mannwhitneyu(lk, ld).pvalue
    print(f"\nregime {reg}: kept {len(lk)} docs, words median {np.median(lk):.0f} (IQR {np.percentile(lk,25):.0f}-{np.percentile(lk,75):.0f}), gold ents median {np.median(gk):.0f}; "
          f"excluded {len(ld)}, words median {np.median(ld):.0f} (IQR {np.percentile(ld,25):.0f}-{np.percentile(ld,75):.0f}), gold ents median {np.median(gd):.0f}; Mann-Whitney p={p:.3f}")
# where did differing-in-B docs fall?
bdiff = dB[~dB.raw_identical].doc.tolist()
print("docs differing under batching:", bdiff, "| of these, parsed-valid in >=2 runs:", [d for d in bdiff if d in set(dB[dB.n_valid>=2].doc)])


# ---- block 5 ----
import re
keys = sorted(man.keys())
groups = collections.defaultdict(list)
for k in keys: groups[k.split(".")[0] if "." in k else k.split("/")[0]].append(k)
print({g: len(v) for g, v in groups.items()})
for pat in ["schema", "valid", "encoder", "seed", "second", "cost", "gpu", "usd", "label", "typed", "untyped", "share", "alpha", "ece", "f1", "provenance", "n_"]:
    hits = [k for k in keys if pat in k.lower()]
    print(f"\n[{pat}] {len(hits)}:", hits[:14])


# ---- block 6 ----
from scipy.stats import spearmanr, pearsonr
rows=[]
for k,v in man.items():
    parts=k.split("|")
    if parts[0] in ("validity","inst_extraction","inst_uncorrected") and len(parts)==5:
        _,cell,sysm,arm,grid=parts
        val = v["mean"] if isinstance(v,dict) and "mean" in v else (v if not isinstance(v,dict) else v.get("value"))
        lo = v.get("lo") if isinstance(v,dict) else None; hi = v.get("hi") if isinstance(v,dict) else None
        rows.append(dict(metric=parts[0],cell=cell,system=sysm,arm=arm,grid=grid,val=val,lo=lo,hi=hi))
M=pd.DataFrame(rows)
print("example raw value:", man["validity|e3c-en|qwen2.5-7b-nf4|fewshot|full"], man["inst_extraction|e3c-en|qwen2.5-7b-nf4|fewshot|matched"])
W_=M.pivot_table(index=["cell","system","arm","grid"],columns="metric",values="val").reset_index()
W_=W_[W_.system!="encoder-xlm-roberta-base"]
order={"control":0,"prompt":1,"fewshot":2,"temp03":3,"temp07":4}
W_["o"]=W_.arm.map(order); W_=W_.sort_values(["system","cell","grid","o"])
pd.set_option("display.width",200)
print(W_[W_.grid=="full"][["system","cell","arm","validity","inst_extraction","inst_uncorrected"]].to_string(index=False))

# correlation across arms, LLM cells, full grid, excluding control (control has 0 or near-0 instability by design)
F=W_[(W_.grid=="full")&(W_.arm!="control")].dropna(subset=["validity","inst_extraction"])
print(f"\nacross {len(F)} arm x cell points (control excluded):")
print("  Spearman validity vs extraction instability:", spearmanr(F.validity,F.inst_extraction))
print("  Pearson :", pearsonr(F.validity,F.inst_extraction))
for s,g in F.groupby("system"):
    print(f"  within {s} ({len(g)} pts): Spearman", spearmanr(g.validity,g.inst_extraction))
# within Qwen, which arm has lowest validity per language
q=W_[(W_.system.str.startswith("qwen"))&(W_.grid=="full")]
print("\nQwen validity by arm:\n", q.pivot(index="arm",columns="cell",values="validity").loc[["control","prompt","fewshot","temp03","temp07"]])


# ---- block 7 ----
rows=[]
for k,v in man.items():
    parts=k.split("|")
    if parts[0] in ("validity","inst_extraction","inst_uncorrected") and len(parts)==5:
        _,cell,sysm,arm,grid=parts
        if isinstance(v,list): val,lo,hi,n=(v+[None]*4)[:4]
        else: val,lo,hi,n=v,None,None,None
        rows.append(dict(metric=parts[0],cell=cell,system=sysm,arm=arm,grid=grid,val=val,lo=lo,hi=hi,n=n))
M=pd.DataFrame(rows)
W_=M.pivot_table(index=["cell","system","arm","grid"],columns="metric",values="val",aggfunc="first").reset_index()
Nn=M[M.metric=="inst_extraction"].set_index(["cell","system","arm","grid"]).n
W_=W_.join(Nn.rename("n_docs"),on=["cell","system","arm","grid"])
W_=W_[W_.system!="encoder-xlm-roberta-base"]
order={"control":0,"prompt":1,"fewshot":2,"temp03":3,"temp07":4}
W_["o"]=W_.arm.map(order); W_=W_.sort_values(["system","cell","grid","o"])
pd.set_option("display.width",220)
print(W_[W_.grid=="full"][["system","cell","arm","n_docs","validity","inst_extraction","inst_uncorrected"]].round(3).to_string(index=False))

F=W_[(W_.grid=="full")&(W_.arm!="control")].dropna(subset=["validity","inst_extraction"])
print(f"\nacross {len(F)} arm x cell points (control excluded):")
print("  Spearman:", spearmanr(F.validity,F.inst_extraction)); print("  Pearson :", pearsonr(F.validity,F.inst_extraction))
for s,g in F.groupby("system"):
    print(f"  within {s} ({len(g)} pts): Spearman rho={spearmanr(g.validity,g.inst_extraction)[0]:.3f} p={spearmanr(g.validity,g.inst_extraction)[1]:.3f}")
W_.to_csv("schema_vs_instability_by_arm.csv",index=False)


# ---- block 8 ----
import gzip
for fn, blob in [("generations.jsonl.gz","mcp-Google_Drive-blob-1797259673961-351xl5-315190cb.bin"),
                 ("encoder.jsonl.gz","mcp-Google_Drive-blob-1797259673311-vhtys3-01844e57.bin")]:
    shutil.copy(T+blob, os.path.join(C,fn))
def loadgz(fn):
    out=[]
    with gzip.open(os.path.join(C,fn),"rt",encoding="utf-8") as f:
        for l in f:
            if l.strip():
                try: out.append(json.loads(l))
                except Exception: pass
    return out
GEN = loadgz("generations.jsonl.gz"); ENC = loadgz("encoder.jsonl.gz")
allrows = GEN+ENC
scope = [r for r in allrows if r["config"].get("axis")=="scope"]
main  = [r for r in allrows if r["config"].get("axis")!="scope"]
llm   = [r for r in main if not r["config"]["model_key"].startswith("encoder")]
encoder=[r for r in main if r["config"]["model_key"].startswith("encoder")]
print(f"generations {len(GEN)}, encoder {len(ENC)}, total {len(allrows)}; main LLM {len(llm)}, scope {len(scope)}, encoder {len(encoder)}")
print("manifest says:", man["n_records_total"], man["n_main_grid_llm"], man["n_scope_arms"], man["n_encoder_passes"])

# --- exact manifest helpers ---
def sp(r, typed=True):
    return ({(e["start"],e["end"],e["label"]) for e in r["pred_entities"]} if typed else {(e["start"],e["end"]) for e in r["pred_entities"]})
def gd(r, typed=True):
    return ({(e["start"],e["end"],e["label"]) for e in r["gold_entities"]} if typed else {(e["start"],e["end"]) for e in r["gold_entities"]})
def pf1(a,b):
    if not a and not b: return 1.0
    if not a or not b: return 0.0
    return 2*len(a&b)/(len(a)+len(b))
def in_subgrid(c):
    T_,p,s,r = c["temperature"],c["prompt_id"],c["shot_seed"],c["replicate"]
    if T_==0.0 and p=="P1" and s==0 and r in (0,1): return True
    if T_==0.0 and p in ("P2","P3") and s==0 and r==0: return True
    if T_==0.0 and p=="P1" and s in (1,2) and r==0: return True
    if T_==0.7 and p=="P1" and s==0 and r in (0,1): return True
    return False
ARMS = {
 "control": lambda c: c["temperature"]==0.0 and c["prompt_id"] in ("P1","NA") and c["shot_seed"]==0,
 "prompt":  lambda c: c["temperature"]==0.0 and c["shot_seed"]==0 and c["replicate"]==0 and c["prompt_id"] in ("P1","P2","P3"),
 "fewshot": lambda c: c["temperature"]==0.0 and c["prompt_id"]=="P1" and c["replicate"]==0,
 "temp03":  lambda c: c["temperature"]==0.3,
 "temp07":  lambda c: c["temperature"]==0.7,
}
CELLS = sorted({(r["corpus"],r["lang"],r["config"]["model_key"]) for r in main})
def cell_rows(cn,lang,mk,subgrid=False):
    out=[r for r in main if r["corpus"]==cn and r["lang"]==lang and r["config"]["model_key"]==mk]
    return [r for r in out if in_subgrid(r["config"])] if subgrid else out
def inst_by_doc(rs, filt=None, valid_only=True, typed=True):
    g=collections.defaultdict(list)
    for r in rs:
        if filt is None or filt(r["config"]): g[r["doc_id"]].append(r)
    out={}
    for d,v in g.items():
        vv=[x for x in v if x["schema_valid"]] if valid_only else v
        prs=list(itertools.combinations([sp(x,typed) for x in vv],2))
        out[d]=1.0-float(np.mean([pf1(a,b) for a,b in prs])) if prs else float("nan")
    return out
def mean_n(dct):
    v=[x for x in dct.values() if not np.isnan(x)]; return (float(np.mean(v)) if v else float("nan"), len(v))

# verify every inst_extraction / inst_uncorrected point estimate and n against the manifest
mism=0; checked=0
for cn,lang,mk in CELLS:
    tag=f"{cn}-{lang}|{mk}"
    for arm,f in ARMS.items():
        for gname,sub in (("full",False),("matched",True)):
            for met,vo in (("inst_extraction",True),("inst_uncorrected",False)):
                k=f"{met}|{tag}|{arm}|{gname}"
                if k not in man: continue
                m,n = mean_n(inst_by_doc(cell_rows(cn,lang,mk,sub),f,vo))
                ref=man[k]; checked+=1
                if (np.isnan(ref[0]) and np.isnan(m)): continue
                if abs(m-ref[0])>1e-9 or n!=ref[3]:
                    mism+=1; print("MISMATCH",k,round(m,4),n,"vs",[round(ref[0],4),ref[3]])
print(f"checked {checked} manifest estimates; mismatches: {mism}")
print("CELLS:", CELLS)


# ---- block 9 ----
def ctrl(r): c=r["config"]; return c["temperature"]==0.0 and c["prompt_id"]=="P1" and c["shot_seed"]==0
print("max_new_tokens in main records:", collections.Counter((r["config"]["model_key"], r.get("max_new_tokens", r["config"].get("max_new_tokens"))) for r in llm))
summary=[]
for cn,lang,mk in CELLS:
    if mk.startswith("encoder"): continue
    rs=[r for r in cell_rows(cn,lang,mk) if ctrl(r)]
    by=collections.defaultdict(list)
    for r in rs: by[r["doc_id"]].append(r)
    reps=collections.Counter(len(v) for v in by.values())
    raw_pairs=raw_diff=0; docs_raw_diff=0; valid2=0; ent_pairs=ent_diff=0; both_invalid=0; one_invalid=0
    for d,v in by.items():
        raws=[x["raw_output"] for x in v]
        pr=list(itertools.combinations(raws,2)); raw_pairs+=len(pr); k=sum(a!=b for a,b in pr); raw_diff+=k; docs_raw_diff+=k>0
        vv=[x for x in v if x["schema_valid"]]
        if len(vv)>=2:
            valid2+=1
            for a,b in itertools.combinations(vv,2): ent_pairs+=1; ent_diff+= sp(a)!=sp(b)
        for a,b in itertools.combinations(v,2):
            if not a["schema_valid"] and not b["schema_valid"]: both_invalid+=1
            elif a["schema_valid"]!=b["schema_valid"]: one_invalid+=1
    summary.append(dict(cell=f"{cn}-{lang}",system=mk,docs=len(by),runs_per_doc=dict(reps),raw_pairs=raw_pairs,raw_pairs_differ=raw_diff,
                        docs_raw_differ=docs_raw_diff,docs_2valid=valid2,valid_pairs=ent_pairs,valid_pairs_entity_differ=ent_diff,
                        pairs_both_invalid=both_invalid,pairs_one_invalid=one_invalid))
S=pd.DataFrame(summary); print(S.to_string(index=False))

# cross-session: local main-grid control (768-token cap, Aug/Sep) vs batching_control A_r0 (512 cap, 9 Sep)
mainctrl={}
for r in llm:
    if r["config"]["model_key"].startswith("qwen") and ctrl(r) and r["config"]["replicate"]==0: mainctrl[r["doc_id"]]=r
same_rep={r["doc_id"]:r for r in BC if r["run_id"].endswith("A_r0")}
ident=pref=other=0; other_ex=[]
for d,r in same_rep.items():
    a=mainctrl[d]["raw_output"]; b=r["raw_output"]
    if a==b: ident+=1
    elif a.startswith(b) or b.startswith(a): pref+=1
    else: other+=1; other_ex.append((d,cp(a,b),len(a),len(b)))
ts_main=[mainctrl[d]["timestamp"] for d in same_rep if "timestamp" in mainctrl[d]]
fmt_t=lambda t: datetime.datetime.fromtimestamp(t, datetime.UTC).strftime("%Y-%m-%d")
print(f"\nlocal cross-session ({fmt_t(min(ts_main))}..{fmt_t(max(ts_main))} vs 2026-09-09), {len(same_rep)} docs: identical {ident}, exact prefix (budget) {pref}, diverged {other}")
print("diverged examples:", other_ex[:6])


# ---- block 10 ----
for mk in ("qwen2.5-7b-nf4","gpt-4o-mini-api"):
    rs=[r for r in GEN if r["config"]["model_key"]==mk and r["config"].get("axis")!="scope"]
    nt=[r.get("n_output_tokens") for r in rs if r.get("n_output_tokens") is not None]
    print(f"{mk}: records {len(rs)}, with n_output_tokens {len(nt)}, max {max(nt) if nt else None}, "
          f"count at max {sum(x==max(nt) for x in nt) if nt else 0}, top values {collections.Counter(nt).most_common(3)}")
    inv=[r for r in rs if not r["schema_valid"]]
    print(f"   invalid: {len(inv)}; failure modes {collections.Counter(r.get('schema_failure_mode') for r in inv).most_common(6)}")


# ---- block 11 ----
import re as _re
def texts(raw): return _re.findall(r'"text"\s*:\s*"([^"]*)"', raw)
def loop(raw, k=6):
    t=texts(raw)
    if len(t)<k: return False
    tail=t[-k:]
    return len(set(tail))<=2          # last k entity strings collapse to <=2 distinct values
def fmode(r, cap):
    if r["schema_valid"]: return "valid"
    n=r.get("n_output_tokens") or 0
    if n==0: return "empty output"
    if n>=cap: return "cap hit, repetition loop" if loop(r["raw_output"]) else "cap hit, no loop"
    return "below cap, malformed"
def armof(c):
    for a,f in ARMS.items():
        if a!="control" and f(c) and not (c["temperature"]==0 and c["prompt_id"]=="P1" and c["shot_seed"]==0): return a
    return "control/baseline" if ARMS["control"](c) else "other"
rows=[]
for r in llm:
    mk=r["config"]["model_key"]; cap=512 if mk.startswith("qwen") else 768
    rows.append(dict(system=mk, cell=f'{r["corpus"]}-{r["lang"]}', arm=armof(r["config"]), mode=fmode(r,cap)))
FM=pd.DataFrame(rows)
print(pd.crosstab([FM.system,FM.cell],FM["mode"]))
print("\nQwen, share of failures by mode:"); q=FM[(FM.system.str.startswith("qwen"))&(FM["mode"]!="valid")]
print((q["mode"].value_counts(normalize=True)).round(3))
print("\nQwen failure rate by arm and mode (E3C EN+FR):")
qq=FM[FM.system.str.startswith("qwen")]
print(pd.crosstab(qq.arm, qq["mode"], normalize="index").round(3))
print("\nexample loop tail:", texts([r for r in llm if r["config"]["model_key"].startswith("qwen") and not r["schema_valid"]][0]["raw_output"])[-8:])


# ---- block 12 ----
pd.set_option("display.max_columns",20); pd.set_option("display.width",250)
t1=pd.crosstab([FM.system,FM.cell],FM["mode"]); print(t1.to_string())
qq=FM[FM.system.str.startswith("qwen")]
t2=pd.crosstab(qq.arm, qq["mode"], normalize="index").round(3); print("\nQwen by arm (row shares):\n", t2.to_string())
g=FM[FM.system.str.startswith("gpt")&(FM["mode"]!="valid")]
print("\nGPT failure modes (share):\n", g["mode"].value_counts(normalize=True).round(3).to_string())
t1.to_csv("schema_failure_modes_by_cell.csv"); t2.to_csv("schema_failure_modes_qwen_by_arm.csv")


# ---- block 13 ----
from scipy.stats import mannwhitneyu as MWU
rows=[]
for cn,lang,mk in CELLS:
    if not mk.startswith("gpt"): continue
    by=collections.defaultdict(dict)
    for r in cell_rows(cn,lang,mk):
        if ctrl(r): by[r["doc_id"]][r["config"]["replicate"]]=r
    for d,v in by.items():
        if 0 not in v or 1 not in v: continue
        a,b=v[0],v[1]
        la,lb=a.get("token_logprobs") or [], b.get("token_logprobs") or []
        same_raw = a["raw_output"]==b["raw_output"]
        n=min(len(la),len(lb))
        # first token index where logprobs differ by more than 1e-6, and first where they differ by > 0.5 (likely a fork)
        d_any = next((i for i in range(n) if abs(la[i]-lb[i])>1e-6), None)
        absd = [abs(la[i]-lb[i]) for i in range(n)]
        fork = None
        if not same_raw:
            fork = next((i for i in range(n) if abs(la[i]-lb[i])>0.5), n)
        pre = absd[:fork] if fork is not None else absd
        rows.append(dict(cell=f"{cn}-{lang}",doc=d,same_raw=same_raw,same_ents=(sp(a)==sp(b)) if a["schema_valid"] and b["schema_valid"] else None,
                         gap_s=abs(b["timestamp"]-a["timestamp"]),ntok=n,
                         exact_lp=(la==lb), first_lp_diff=d_any, max_pre_diff=max(pre) if pre else 0.0,
                         median_pre_diff=float(np.median(pre)) if pre else 0.0,
                         fork=fork, p_fork_a=float(np.exp(la[fork])) if fork is not None and fork<len(la) else None,
                         p_fork_b=float(np.exp(lb[fork])) if fork is not None and fork<len(lb) else None))
H=pd.DataFrame(rows)
for c,g in H.groupby("cell"):
    s=g[g.same_raw]; dd=g[~g.same_raw]
    print(f"\n== {c}: pairs {len(g)}; time gap between replicates median {g.gap_s.median()/60:.1f} min (range {g.gap_s.min()/60:.1f}-{g.gap_s.max()/3600:.1f} h)")
    print(f"   identical raw output: {len(s)}; of these, log-probs bit-identical: {int(s.exact_lp.sum())}; "
          f"max |dlogprob| median {s.max_pre_diff.median():.2e} (max {s.max_pre_diff.max():.2e})")
    print(f"   differing raw output: {len(dd)}; |dlogprob| before fork median {dd.median_pre_diff.median():.2e}; "
          f"chosen-token prob at fork: median {np.nanmedian(pd.concat([dd.p_fork_a,dd.p_fork_b]).astype(float)):.3f}")
    if len(dd)>2 and len(s)>2:
        print(f"   time gap, differing vs identical pairs: medians {dd.gap_s.median()/60:.1f} vs {s.gap_s.median()/60:.1f} min, Mann-Whitney p={MWU(dd.gap_s,s.gap_s).pvalue:.3f}")
H.to_csv("hosted_control_pair_diagnostics.csv",index=False)
print("\nall chosen-token probabilities at forks, quartiles:", np.nanpercentile(pd.concat([H.p_fork_a,H.p_fork_b]).astype(float),[25,50,75]).round(3))
print("timestamps span:", datetime.datetime.fromtimestamp(min(r["timestamp"] for r in llm if r["config"]["model_key"].startswith("gpt")),datetime.UTC),
      "to", datetime.datetime.fromtimestamp(max(r["timestamp"] for r in llm if r["config"]["model_key"].startswith("gpt")),datetime.UTC))


# ---- block 14 ----
import tiktoken
try:
    enc = tiktoken.get_encoding("o200k_base")
    ok=True
except Exception as e:
    ok=False; print("tokenizer unavailable:", type(e).__name__, str(e)[:200])
if ok:
    rows=[]; mis=0
    for cn,lang,mk in CELLS:
        if not mk.startswith("gpt"): continue
        by=collections.defaultdict(dict)
        for r in cell_rows(cn,lang,mk):
            if ctrl(r): by[r["doc_id"]][r["config"]["replicate"]]=r
        for d,v in by.items():
            if 0 not in v or 1 not in v: continue
            a,b=v[0],v[1]; ta,tb=enc.encode(a["raw_output"]),enc.encode(b["raw_output"])
            la,lb=a.get("token_logprobs") or [],b.get("token_logprobs") or []
            if len(ta)!=len(la) or len(tb)!=len(lb): mis+=1; continue
            k=next((i for i in range(min(len(ta),len(tb))) if ta[i]!=tb[i]), None)
            if k is None: continue
            pre=[abs(la[i]-lb[i]) for i in range(k)]
            rows.append(dict(cell=f"{cn}-{lang}",doc=d,fork_tok=k,ntok=min(len(ta),len(tb)),
                             pa=float(np.exp(la[k])),pb=float(np.exp(lb[k])),
                             pre_max=max(pre) if pre else 0.0, pre_med=float(np.median(pre)) if pre else 0.0,
                             tok_a=enc.decode([ta[k]]),tok_b=enc.decode([tb[k]])))
    Fk=pd.DataFrame(rows)
    print(f"token/logprob length mismatches skipped: {mis}; forks located: {len(Fk)}")
    Fk["p_max"]=Fk[["pa","pb"]].max(axis=1); Fk["p_min"]=Fk[["pa","pb"]].min(axis=1)
    # under greedy decoding each run picks its argmax; a flip needs the two candidates near-tied
    print("chosen-token prob at the fork, per run: quartiles", np.percentile(pd.concat([Fk.pa,Fk.pb]),[10,25,50,75,90]).round(3))
    print("share of forks where both chosen tokens have p < 0.6:", round(((Fk.pa<0.6)&(Fk.pb<0.6)).mean(),3),
          "| at least one < 0.6:", round(((Fk.pa<0.6)|(Fk.pb<0.6)).mean(),3))
    print("prefix |dlogprob| before fork: median of per-pair max", f"{Fk.pre_max.median():.2e}", "; median of per-pair median", f"{Fk.pre_med.median():.2e}")
    print("fork position as fraction of output: median", round((Fk.fork_tok/Fk.ntok).median(),3))
    print(Fk[["cell","doc","fork_tok","pa","pb","tok_a","tok_b"]].head(10).to_string(index=False))
    # baseline: how often is a chosen token this uncertain anywhere in these outputs?
    allp=np.exp(np.concatenate([np.array(r["token_logprobs"]) for r in llm if r["config"]["model_key"].startswith("gpt") and ctrl(r) and r.get("token_logprobs")]))
    print("all control tokens: share with p<0.6 =", round((allp<0.6).mean(),4), " (n tokens", len(allp),")")
    Fk.to_csv("hosted_forks_tokenized.csv",index=False)


# ---- block 15 ----
def spans4(r): return [(e["start"],e["end"],e["label"],e.get("text","")) for e in r["pred_entities"]]
def overlaps(a,b): return a[0]<b[1] and b[0]<a[1]
def classify_pair(A,B):
    out=[]
    keyA={(s,e,l) for s,e,l,_ in A}; keyB={(s,e,l) for s,e,l,_ in B}
    posA={(s,e) for s,e,l,_ in A};   posB={(s,e) for s,e,l,_ in B}
    cA,cB=collections.Counter(t for *_,t in A),collections.Counter(t for *_,t in B)
    for surf in set(cA)|set(cB):
        if cA[surf]!=cB[surf] and min(cA[surf],cB[surf])>=1: out.append("duplicate multiplicity")
    for k in keyA-keyB:
        s,e,l=k
        if (s,e) in posB: out.append("label substitution"); continue
        out.append("boundary variation" if any(overlaps((s,e),x) for x in keyB) else "span present / absent")
    for k in keyB-keyA:
        s,e,l=k
        if (s,e) in posA: continue
        if any(overlaps((s,e),x) for x in keyA): continue
        out.append("span present / absent")
    return out
TAX_ARMS = {
  "identical repeat": lambda c: c["temperature"]==0.0 and c["prompt_id"]=="P1" and c["shot_seed"]==0,
  "prompt phrasing":  lambda c: c["temperature"]==0.0 and c["shot_seed"]==0 and c["replicate"]==0 and c["prompt_id"] in ("P1","P2","P3"),
  "demonstrations":   lambda c: c["temperature"]==0.0 and c["prompt_id"]=="P1" and c["replicate"]==0,
  "temperature 0.7":  lambda c: c["temperature"]==0.7,
}
CATS=["span present / absent","boundary variation","label substitution","duplicate multiplicity"]
by_doc=collections.defaultdict(list)
for r in llm: by_doc[(r["corpus"],r["lang"],r["doc_id"],r["config"]["model_key"])].append(r)
cnt=collections.defaultdict(collections.Counter)
for (cn,lang,did,mk),runs in by_doc.items():
    for arm,f in TAX_ARMS.items():
        sel=[r for r in runs if f(r["config"]) and r["schema_valid"]]
        seen=set()
        for a,b in itertools.combinations(sel,2):
            key=tuple(sorted((a["config_id"],b["config_id"])))
            if key in seen or a["config_id"]==b["config_id"]: continue
            seen.add(key)
            for c in classify_pair(spans4(a),spans4(b)): cnt[(mk,f"{cn}-{lang}",arm)][c]+=1
# pooled reproduction check against published Table 5
pool=collections.defaultdict(collections.Counter)
for (mk,cell,arm),c in cnt.items(): pool[arm].update(c)
print("POOLED (should match published Table 5):")
for arm in TAX_ARMS: print(f"  {arm:18s}", [pool[arm][c] for c in CATS], sum(pool[arm].values()))
rows=[]
for (mk,cell,arm),c in sorted(cnt.items()):
    tot=sum(c.values())
    rows.append(dict(system=mk,cell=cell,arm=arm,total=tot,**{k:c[k] for k in CATS},**{k+" %":round(100*c[k]/tot,1) if tot else None for k in CATS}))
TX=pd.DataFrame(rows)
order={a:i for i,a in enumerate(TAX_ARMS)}; TX["o"]=TX.arm.map(order); TX=TX.sort_values(["system","cell","o"]).drop(columns="o")
print("\nSTRATIFIED (shares within row, %):")
print(TX[["system","cell","arm","total"]+[k+" %" for k in CATS]].to_string(index=False))
TX.to_csv("taxonomy_stratified.csv",index=False)


# ---- block 16 ----
from scipy.stats import wilcoxon
rng=np.random.default_rng(20261214)
def bootmean(v,B=2000):
    v=np.asarray(v,float); bs=v[rng.integers(0,len(v),(B,len(v)))].mean(1)
    return float(v.mean()),float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))

# (1) MedMentions label share A by arm, matched subgrid
sub=cell_rows("medmentions","en","gpt-4o-mini-api",subgrid=True)
print("MedMentions, share of typed instability that disappears when labels are ignored (mean over documents):")
for arm in ["control","prompt","fewshot","temp07"]:
    ty=inst_by_doc(sub,ARMS[arm],True,True); un=inst_by_doc(sub,ARMS[arm],True,False)
    v=[(ty[d]-un[d])/ty[d] for d in ty if d in un and not np.isnan(ty[d]) and not np.isnan(un[d]) and ty[d]>1e-9]
    m,lo,hi=bootmean(v); print(f"  {arm:8s} {100*m:5.1f}% [{100*lo:.1f}, {100*hi:.1f}]  docs with typed instability>0: {len(v)}")
ty=inst_by_doc(sub,None,True,True); un=inst_by_doc(sub,None,True,False)
v=[(ty[d]-un[d])/ty[d] for d in ty if d in un and not np.isnan(ty[d]) and not np.isnan(un[d]) and ty[d]>1e-9]
print(f"  pooled   {100*np.mean(v):5.1f}%  (published 51.0%), docs {len(v)}")

# (2) paired per-document tests between adjacent arms, matched subgrid (Qwen also full grid)
tests=[]
for cn,lang,mk in CELLS:
    if mk.startswith("encoder"): continue
    rs=cell_rows(cn,lang,mk,subgrid=True)
    I={a:inst_by_doc(rs,ARMS[a],True) for a in ["control","prompt","fewshot","temp07"]}
    for a,b in [("control","prompt"),("prompt","fewshot"),("fewshot","temp07")]:
        docs=[d for d in I[a] if d in I[b] and not np.isnan(I[a][d]) and not np.isnan(I[b][d])]
        diff=np.array([I[b][d]-I[a][d] for d in docs])
        m,lo,hi=bootmean(diff)
        p=wilcoxon(diff,zero_method="wilcox").pvalue if np.any(diff!=0) else 1.0
        tests.append(dict(cell=f"{mk.split('-')[0]} {cn}-{lang}",comparison=f"{b} - {a}",n_docs=len(docs),mean_diff=m,lo=lo,hi=hi,p=p))
TT=pd.DataFrame(tests)
# Holm over all 15
o=np.argsort(TT.p.values); m_=len(o); adj=np.empty(m_); run=0
for rank,i in enumerate(o):
    run=max(run,(m_-rank)*TT.p.values[i]); adj[i]=min(1,run)
TT["p_holm"]=adj
print("\nPaired per-document differences between adjacent arms (extraction instability, matched subgrid):")
print(TT.round(4).to_string(index=False))
TT.to_csv("paired_arm_tests.csv",index=False)

# (3) scope records
print("\nscope configs:", collections.Counter((r["config"]["model_key"],r["lang"],r["config"]["prompt_id"],r["config"]["shot_seed"],r["config"]["replicate"],r["config"]["temperature"]) for r in scope).most_common(12))


# ---- block 17 ----
# ---- (3) scoped vs baseline, paired per document (GPT, E3C EN/FR) ----
SC_ARMS={"control":lambda c: c["prompt_id"]=="P4" and c["shot_seed"]==0,
         "prompt": lambda c: c["shot_seed"]==0 and c["replicate"]==0 and c["prompt_id"] in ("P4","P4b","P4c"),
         "fewshot":lambda c: c["prompt_id"]=="P4" and c["replicate"]==0}
sc_rows=[]
for lang in ("en","fr"):
    base=cell_rows("e3c",lang,"gpt-4o-mini-api")
    scp=[r for r in scope if r["lang"]==lang]
    for arm in ("control","prompt","fewshot"):
        Ib=inst_by_doc(base,ARMS[arm],True); Is=inst_by_doc(scp,SC_ARMS[arm],True)
        docs=[d for d in Ib if d in Is and not np.isnan(Ib[d]) and not np.isnan(Is[d])]
        diff=np.array([Is[d]-Ib[d] for d in docs]); m,lo,hi=bootmean(diff)
        p=wilcoxon(diff).pvalue if np.any(diff!=0) else 1.0
        sc_rows.append(dict(lang=lang,arm=arm,n_docs=len(docs),baseline=np.mean([Ib[d] for d in docs]),scoped=np.mean([Is[d] for d in docs]),
                            diff=m,lo=lo,hi=hi,p=p))
SC=pd.DataFrame(sc_rows)
o=np.argsort(SC.p.values); adj=np.empty(len(o)); run=0
for k,i in enumerate(o): run=max(run,(len(o)-k)*SC.p.values[i]); adj[i]=min(1,run)
SC["p_holm"]=adj
print("SCOPED minus BASELINE, extraction instability, paired per document:"); print(SC.round(4).to_string(index=False))
SC.to_csv("scope_vs_baseline_paired.csv",index=False)

# ---- (4) retention per arm, and all-arms-valid subset ----
ret=[]; allv=[]
for cn,lang,mk in CELLS:
    if mk.startswith("encoder"): continue
    rs=cell_rows(cn,lang,mk,subgrid=True); docs=sorted({r["doc_id"] for r in rs})
    valid_everywhere=[]
    for d in docs:
        ok=True
        for arm in ["control","prompt","fewshot","temp07"]:
            v=[r for r in rs if r["doc_id"]==d and ARMS[arm](r["config"])]
            if not all(r["schema_valid"] for r in v): ok=False
        if ok: valid_everywhere.append(d)
    for arm in ["control","prompt","fewshot","temp07"]:
        sel=[r for r in rs if ARMS[arm](r["config"])]
        by=collections.defaultdict(list)
        for r in sel: by[r["doc_id"]].append(r)
        npairs=sum(len(list(itertools.combinations(v,2))) for v in by.values())
        vp=sum(len(list(itertools.combinations([x for x in v if x["schema_valid"]],2))) for v in by.values())
        both_inv=sum(sum(1 for a,b in itertools.combinations(v,2) if not a["schema_valid"] and not b["schema_valid"]) for v in by.values())
        Ie=inst_by_doc(rs,ARMS[arm],True); kept=[d for d in Ie if not np.isnan(Ie[d])]
        Iv=[Ie[d] for d in valid_everywhere if d in Ie and not np.isnan(Ie[d])]
        ret.append(dict(cell=f"{mk.split('-')[0]} {cn}-{lang}",arm=arm,docs=len(by),docs_retained=len(kept),pairs=npairs,pairs_both_valid=vp,
                        pairs_both_invalid=both_inv,inst_all_retained=np.mean([Ie[d] for d in kept]),
                        docs_valid_every_arm=len(valid_everywhere),inst_valid_every_arm=np.mean(Iv) if Iv else np.nan))
RT=pd.DataFrame(ret); print("\nRETENTION per arm (matched subgrid):"); print(RT.round(3).to_string(index=False))
RT.to_csv("retention_by_arm.csv",index=False)
# ordering on the all-arms-valid subset
print("\nordering on documents valid in every arm:")
for c,g in RT.groupby("cell",sort=False):
    vals=g.set_index("arm").inst_valid_every_arm
    print(f"  {c:20s} n={int(g.docs_valid_every_arm.iloc[0])}: ", " < ".join(f"{a} {vals[a]:.3f}" for a in ["control","prompt","fewshot","temp07"]),
          "| monotone:", all(vals.values[i]<=vals.values[i+1] for i in range(3)))

# ---- (5) prompt arm without P2 (P1 vs P3 only) ----
print("\nPROMPT ARM with and without the ungrammatical P2 (extraction instability):")
for cn,lang,mk in CELLS:
    if mk.startswith("encoder"): continue
    rs=cell_rows(cn,lang,mk,subgrid=True)
    full=mean_n(inst_by_doc(rs,ARMS["prompt"],True))
    no2=mean_n(inst_by_doc(rs,lambda c: ARMS["prompt"](c) and c["prompt_id"]!="P2",True))
    only2=mean_n(inst_by_doc(rs,lambda c: ARMS["prompt"](c) and c["prompt_id"]!="P3",True))
    print(f"  {mk.split('-')[0]:8s} {cn}-{lang}: P1/P2/P3 {full[0]:.3f} (n={full[1]}) | P1 vs P3 only {no2[0]:.3f} (n={no2[1]}) | P1 vs P2 only {only2[0]:.3f}")


# ---- block 18 ----
DOC={}
for cn,fn,lang in (("e3c","e3c_test_en.jsonl","en"),("e3c","e3c_test_fr.jsonl","fr"),("medmentions","medmentions_test_en.jsonl","en")):
    for l in open(os.path.join(C,fn),encoding="utf-8"):
        d=json.loads(l); DOC[(cn,lang,d["doc_id"])]=d["text"]
TOK={k:[(m.start(),m.end()) for m in _re.finditer(r"\S+",t)] for k,t in DOC.items()}
def tok_labels(r,key):
    toks=TOK[key]; lab=["O"]*len(toks)
    for e in r["pred_entities"]:
        for i,(s,en) in enumerate(toks):
            if s<e["end"] and e["start"]<en: lab[i]=e["label"]
    return lab
def kappa(a,b):
    n=len(a)
    if n==0: return 1.0
    po=sum(x==y for x,y in zip(a,b))/n
    ca,cb=collections.Counter(a),collections.Counter(b)
    pe=sum(ca[k]*cb[k] for k in set(ca)|set(cb))/(n*n)
    return 1.0 if pe>=1-1e-12 else (po-pe)/(1-pe)
def jacc(a,b):
    if not a and not b: return 1.0
    return len(a&b)/len(a|b)
def inst_metric(rs,filt,metric,key3):
    g=collections.defaultdict(list)
    for r in rs:
        if filt(r["config"]) and r["schema_valid"]: g[r["doc_id"]].append(r)
    out=[]
    for d,v in g.items():
        if len(v)<2: continue
        if metric=="kappa_tok":
            labs=[tok_labels(x,key3+(d,)) for x in v]; vals=[kappa(a,b) for a,b in itertools.combinations(labs,2)]
        elif metric=="jaccard": vals=[jacc(sp(a),sp(b)) for a,b in itertools.combinations(v,2)]
        else: vals=[pf1(sp(a),sp(b)) for a,b in itertools.combinations(v,2)]
        out.append(1-np.mean(vals))
    return float(np.mean(out)) if out else np.nan, len(out)
rob=[]
for cn,lang,mk in CELLS:
    if mk.startswith("encoder"): continue
    rs=cell_rows(cn,lang,mk,subgrid=True)
    for met in ("f1","jaccard","kappa_tok"):
        vals={arm:inst_metric(rs,ARMS[arm],met,(cn,lang))[0] for arm in ["control","prompt","fewshot","temp07"]}
        v=list(vals.values())
        rob.append(dict(cell=f"{mk.split('-')[0]} {cn}-{lang}",metric={"f1":"1 - F1","jaccard":"1 - Jaccard","kappa_tok":"1 - token kappa"}[met],
                        **{a:round(x,3) for a,x in vals.items()},
                        control_lt_prompt_lt_demos=v[0]<v[1]<v[2], demos_le_T07=v[2]<=v[3]))
RB=pd.DataFrame(rob); print(RB.to_string(index=False)); RB.to_csv("metric_robustness_corrected.csv",index=False)

# ---- encoder: F1 per training seed (inference replicates are identical) ----
print("\nENCODER per-seed corpus F1 (replicate 0; replicate 1 identical?)")
for lang in ("en","fr"):
    rs=[r for r in encoder if r["lang"]==lang]
    f=collections.defaultdict(lambda:[0,0,0])
    rep_identical=all(sp(a)==sp(b) for a in rs for b in rs if a["doc_id"]==b["doc_id"] and a["config"]["shot_seed"]==b["config"]["shot_seed"] and a["config"]["replicate"]!=b["config"]["replicate"])
    for r in rs:
        if r["config"]["replicate"]!=0: continue
        P,G=sp(r),gd(r); s=r["config"]["shot_seed"]; f[s][0]+=len(P&G); f[s][1]+=len(P-G); f[s][2]+=len(G-P)
    F1={s:2*tp/(2*tp+fp+fn) for s,(tp,fp,fn) in f.items()}
    arr=np.array(list(F1.values()))
    print(f"  {lang}: seeds {sorted(F1)}; F1 {[round(F1[s],3) for s in sorted(F1)]}; mean {arr.mean():.3f}, SD (ddof=1) {arr.std(ddof=1):.3f}, range {arr.max()-arr.min():.3f}; repeat passes identical: {rep_identical}")


# ---- block 19 ----
gpt_recs=[r for r in GEN if r["config"]["model_key"].startswith("gpt")]
tin=sum(r.get("n_input_tokens") or 0 for r in gpt_recs); tout=sum(r.get("n_output_tokens") or 0 for r in gpt_recs)
print(f"hosted generations {len(gpt_recs)} (incl. scope arms); input tokens {tin:,}; output tokens {tout:,}; mean input/gen {tin/len(gpt_recs):.0f}")
print("manuscript-stated total API charge: US$0.93 -> per generation", round(0.93/len(gpt_recs),5))
jt=[]
for cn,lang,mk in CELLS:
    tag=f"{cn}-{lang}|{mk}"; sysname=mk.split("-")[0]
    ctrlv=man.get(f"inst_extraction|{tag}|control|{'full' if mk.startswith('encoder') else 'matched'}")
    pooled=man.get(f"inst_pooled_matched|{tag}")
    jt.append(dict(system=mk,cell=f"{cn}-{lang}",
        F1=round(man[f"f1_mean|{tag}"],3), F1_SD_across_runs=round(man[f"f1_sd|{tag}"],3), F1_range=round(man[f"f1_span|{tag}"],3),
        repeatability_identical_settings=round(ctrlv[0],3) if ctrlv else None,
        config_sensitivity_pooled=(None if mk.startswith("encoder") else round(pooled[0],3)),
        schema_valid=round(man[f"schema_valid_overall|{tag}"],3),
        median_s_per_doc=round(man[f"median_seconds|{tag}"],2), total_hours=round(man[f"total_seconds|{tag}"]/3600,2)))
JT=pd.DataFrame(jt); print(JT.to_string(index=False)); JT.to_csv("system_comparison.csv",index=False)


# ---- block 20 ----
def run_f1(rs):
    acc=collections.defaultdict(lambda:[0,0,0])
    for r in rs:
        if not r["schema_valid"]: continue
        P,G=sp(r),gd(r); a=acc[r["config_id"]]; a[0]+=len(P&G); a[1]+=len(P-G); a[2]+=len(G-P)
    out=[]
    for tp,fp,fn in acc.values():
        p=tp/(tp+fp) if tp+fp else 0; rc=tp/(tp+fn) if tp+fn else 0; out.append((p,rc,2*p*rc/(p+rc) if p+rc else 0))
    return np.array(out)
for lang in ("en","fr"):
    for grid,sub in (("full",False),("matched",True)):
        a=run_f1(cell_rows("e3c",lang,"qwen2.5-7b-nf4",sub))
        print(f"qwen e3c-{lang} {grid:7s}: runs {len(a)}, P {a[:,0].mean():.3f} R {a[:,1].mean():.3f} F1 {a[:,2].mean():.3f} SD {a[:,2].std():.3f} span {a[:,2].max()-a[:,2].min():.3f}")
print("published Table 6: EN runs 16, P 0.244 R 0.422 F1 0.309 SD 0.025 span 0.081 | FR runs 16, P 0.335 R 0.350 F1 0.342 SD 0.011 span 0.038")


# ---- block 21 ----
def kalpha_nominal(units):
    """units: list of lists of category values (one list per unit, one value per rater; units with <2 values ignored)."""
    coinc=collections.Counter(); n=0
    for vals in units:
        m=len(vals)
        if m<2: continue
        c=collections.Counter(vals)
        for a in c:
            for b in c:
                coinc[(a,b)] += (c[a]*(c[b]-(1 if a==b else 0)))/(m-1)
        n+=m
    if n==0: return np.nan
    nc=collections.Counter()
    for (a,b),v in coinc.items(): nc[a]+=v
    Do=sum(v for (a,b),v in coinc.items() if a!=b)/n
    De=sum(nc[a]*nc[b] for a in nc for b in nc if a!=b)/(n*(n-1))
    return 1-Do/De if De>0 else 1.0
alpha_rows=[]
for cn,lang,mk in CELLS:
    rs=cell_rows(cn,lang,mk,subgrid=not mk.startswith("encoder"))
    if mk.startswith("encoder"): rs=[r for r in rs if r["config"]["replicate"]==0]   # 5 seeds as raters
    for arm in (["all configurations"] if mk.startswith("encoder") else ["all configurations","control","prompt","fewshot","temp07"]):
        f=(lambda c: True) if arm=="all configurations" else ARMS[arm]
        by=collections.defaultdict(list)
        for r in rs:
            if f(r["config"]) and r["schema_valid"]: by[r["doc_id"]].append(r)
        units=[]
        for d,v in by.items():
            if len(v)<2: continue
            labs=[tok_labels(x,(cn,lang,d)) for x in v]
            units.extend([list(col) for col in zip(*labs)])
        alpha_rows.append(dict(system=mk,cell=f"{cn}-{lang}",arm=arm,alpha=round(kalpha_nominal(units),3),tokens=len(units)))
AL=pd.DataFrame(alpha_rows); print(AL.to_string(index=False)); AL.to_csv("krippendorff_alpha_token.csv",index=False)


# ---- block 22 ----
rows=[]
for cn,lang,mk in CELLS:
    if mk.startswith("encoder"): continue
    cap=512 if mk.startswith("qwen") else 768
    rs=cell_rows(cn,lang,mk,subgrid=True)
    for arm in ["control","prompt","fewshot","temp07"]:
        sel=[r for r in rs if ARMS[arm](r["config"])]
        modes=collections.Counter(fmode(r,cap) for r in sel)
        n=len(sel)
        rows.append(dict(cell=f"{mk.split('-')[0]} {cn}-{lang}",arm=arm,n=n,valid=round(modes['valid']/n,3),
                         loop=round(modes['cap hit, repetition loop']/n,3),cap_noloop=round(modes['cap hit, no loop']/n,3),
                         malformed=round(modes['below cap, malformed']/n,3),empty=round(modes['empty output']/n,3)))
CM=pd.DataFrame(rows); print(CM.to_string(index=False)); CM.to_csv("compliance_modes_matched.csv",index=False)
print("\nscope / cancellation manifest keys:")
for k in sorted(man):
    if k.startswith(("scope","cancellation","precision|e3c","recall|e3c")) or "scope" in k: print(" ",k,man[k])


# ---- block 23 ----
for cn,lang,mk in CELLS:
    rs=cell_rows(cn,lang,mk,subgrid=not mk.startswith("encoder"))
    print(f"{mk:26s} {cn}-{lang}: records {len(rs)}, configs {len({r['config_id'] for r in rs})}, valid {np.mean([r['schema_valid'] for r in rs]):.3f}")


# ---- block 24 ----
print(H.groupby("cell").gap_s.agg(["median","max"]).round(1)); print("overall max (s):", round(H.gap_s.max(),1))


# ---- block 25 ----
for lang in ("en","fr"):
    rs=[r for r in encoder if r["lang"]==lang and r["config"]["replicate"]==0]
    I=inst_by_doc(rs,None,True)
    v=[x for x in I.values() if not np.isnan(x)]
    print(lang, "encoder across 5 seeds: instability", bootmean(v), "docs", len(v))
print("local prompt arm (matched): EN", man["inst_extraction|e3c-en|qwen2.5-7b-nf4|prompt|matched"][:3], "FR", man["inst_extraction|e3c-fr|qwen2.5-7b-nf4|prompt|matched"][:3])


# ---- block 26 ----
def f3(x): return f"{x:.3f}".replace("0.",".",1) if x>=0 else "$-$"+f"{-x:.3f}".replace("0.",".",1)
CELLNAME={"qwen2.5 e3c-en":"Qwen2.5-7B, E3C EN","qwen2.5 e3c-fr":"Qwen2.5-7B, E3C FR","gpt e3c-en":"GPT-4o-mini, E3C EN",
          "gpt e3c-fr":"GPT-4o-mini, E3C FR","gpt medmentions-en":"GPT-4o-mini, MedMentions"}
order=["qwen2.5 e3c-en","qwen2.5 e3c-fr","gpt e3c-en","gpt e3c-fr","gpt medmentions-en"]
key={"qwen2.5 e3c-en":"e3c-en|qwen2.5-7b-nf4","qwen2.5 e3c-fr":"e3c-fr|qwen2.5-7b-nf4","gpt e3c-en":"e3c-en|gpt-4o-mini-api",
     "gpt e3c-fr":"e3c-fr|gpt-4o-mini-api","gpt medmentions-en":"medmentions-en|gpt-4o-mini-api"}
# --- B1: per-arm instability with CI + paired differences ---
L=[r"\begin{table}[tbp]",r"\centering",
   r"\caption{Extraction instability by arm with 95\% bootstrap intervals (matched configurations), and paired per-document differences between adjacent arms: mean difference, 95\% bootstrap interval, Holm-adjusted Wilcoxon signed-rank $p$ over the 15 comparisons.}",
   r"\label{tab:paired}",r"\footnotesize",r"\setlength{\tabcolsep}{3pt}",
   r"\begin{tabular}{@{}lllll@{}}",r"\toprule",
   r"Setting & Control & Prompt & Demonstrations & $T=0.7$ \\",r"\midrule"]
for c in order:
    vals=[man[f"inst_extraction|{key[c]}|{a}|matched"] for a in ["control","prompt","fewshot","temp07"]]
    L.append(CELLNAME[c]+" & "+" & ".join(f"{f3(v[0])} [{f3(v[1])}, {f3(v[2])}]" for v in vals)+r" \\")
    tt=TT[TT.cell==({"qwen2.5 e3c-en":"qwen2.5 e3c-en","qwen2.5 e3c-fr":"qwen2.5 e3c-fr"}.get(c,c))]
    cells=[]
    for comp in ["prompt - control","fewshot - prompt","temp07 - fewshot"]:
        r=tt[tt.comparison==comp].iloc[0]
        p=r.p_holm; ps=f"{p:.4f}" if p<0.001 else f"{p:.3f}"
        cells.append(f"{f3(r.mean_diff)} [{f3(r.lo)}, {f3(r['hi'])}], $p$={ps}")
    L.append(r"\quad difference & & "+" & ".join(cells)+r" \\")
L+= [r"\bottomrule",r"\end{tabular}",r"\end{table}"]
B1="\n".join(L)
# --- B2: robustness ---
L=[r"\begin{table}[tbp]",r"\centering",
   r"\caption{Instability under three agreement measures (matched configurations, pairs in which both runs parsed). Token kappa is computed over all whitespace tokens, so it counts negatives. The ordering control $<$ prompt $<$ demonstrations $\le$ $T=0.7$ holds in every row.}",
   r"\label{tab:robust}",r"\footnotesize",r"\begin{tabular}{@{}llcccc@{}}",r"\toprule",
   r"Setting & Measure & Control & Prompt & Demonstrations & $T=0.7$ \\",r"\midrule"]
for c in order:
    g=RB[RB.cell==c]
    for i,(_,r) in enumerate(g.iterrows()):
        name=CELLNAME[c] if i==0 else ""
        meas={"1 - F1":r"1 $-$ F1","1 - Jaccard":r"1 $-$ Jaccard","1 - token kappa":r"1 $-$ token $\kappa$"}[r.metric]
        L.append(f"{name} & {meas} & "+" & ".join(f3(r[a]) for a in ["control","prompt","fewshot","temp07"])+r" \\")
L+= [r"\bottomrule",r"\end{tabular}",r"\end{table}"]
B2="\n".join(L)
# --- B3: retention ---
L=[r"\begin{table}[tbp]",r"\centering",
   r"\caption{Documents and pairs retained per arm (matched configurations). Retained: documents with at least two parseable runs in the arm. Both failed: pairs in which neither run parsed (excluded from the primary measure). Last column: instability on the documents that parsed in every arm (number of documents in brackets).}",
   r"\label{tab:retention}",r"\footnotesize",r"\setlength{\tabcolsep}{4pt}",r"\begin{tabular}{@{}llrrrrrc@{}}",r"\toprule",
   r"Setting & Arm & Docs & Retained & Pairs & Both parsed & Both failed & Valid in every arm \\",r"\midrule"]
armname={"control":"control","prompt":"prompt","fewshot":"demonstrations","temp07":"$T=0.7$"}
for c in order:
    g=RT[RT.cell==c]
    for i,(_,r) in enumerate(g.iterrows()):
        name=CELLNAME[c] if i==0 else ""
        L.append(f"{name} & {armname[r.arm]} & {r.docs} & {r.docs_retained} & {r.pairs} & {r.pairs_both_valid} & {r.pairs_both_invalid} & {f3(r.inst_valid_every_arm)} ({r.docs_valid_every_arm})"+r" \\")
L+= [r"\bottomrule",r"\end{tabular}",r"\end{table}"]
B3="\n".join(L)
APP = "\n".join([r"\section{Supplementary analyses}",r"\label{app:supp}","",B1,"",B2,"",B3,""])
open("appendix_B.tex","w",encoding="utf-8").write(APP)
print(B1[:1800])


# ---- block 27 ----
L=[r"\begin{table}[tbp]",r"\centering",
   r"\caption{Extraction instability by arm with 95\% bootstrap intervals over documents (matched configurations).}",
   r"\label{tab:armci}",r"\footnotesize",r"\setlength{\tabcolsep}{4pt}",r"\begin{tabular}{@{}lcccc@{}}",r"\toprule",
   r"Setting & Control & Prompt & Demonstrations & $T=0.7$ \\",r"\midrule"]
for c in order:
    vals=[man[f"inst_extraction|{key[c]}|{a}|matched"] for a in ["control","prompt","fewshot","temp07"]]
    L.append(CELLNAME[c]+" & "+" & ".join(f"{f3(v[0])} [{f3(v[1])}, {f3(v[2])}]" for v in vals)+r" \\")
L+= [r"\bottomrule",r"\end{tabular}",r"\end{table}"]
T1="\n".join(L)
L=[r"\begin{table}[tbp]",r"\centering",
   r"\caption{Paired per-document comparisons between adjacent arms (matched configurations): mean difference in extraction instability, 95\% bootstrap interval over documents, and Wilcoxon signed-rank $p$, Holm-adjusted over the 15 comparisons.}",
   r"\label{tab:paired}",r"\footnotesize",r"\begin{tabular}{@{}llrccr@{}}",r"\toprule",
   r"Setting & Comparison & Documents & Difference & 95\% interval & $p_{\text{Holm}}$ \\",r"\midrule"]
compname={"prompt - control":"prompt $-$ control","fewshot - prompt":"demonstrations $-$ prompt","temp07 - fewshot":"$T=0.7$ $-$ demonstrations"}
for c in order:
    tt=TT[TT.cell==c]
    for i,comp in enumerate(["prompt - control","fewshot - prompt","temp07 - fewshot"]):
        r=tt[tt.comparison==comp].iloc[0]
        p=r.p_holm; ps="$<$0.0001" if p<0.0001 else (f"{p:.4f}" if p<0.001 else f"{p:.3f}")
        L.append(f"{CELLNAME[c] if i==0 else ''} & {compname[comp]} & {int(r.n_docs)} & {f3(r.mean_diff)} & [{f3(r.lo)}, {f3(r['hi'])}] & {ps}"+r" \\")
L+= [r"\bottomrule",r"\end{tabular}",r"\end{table}"]
T2="\n".join(L)
APP = "\n".join([r"\section{Supplementary analyses}",r"\label{app:supp}","",T1,"",T2,"",B2,"",B3,""])
open("appendix_B.tex","w",encoding="utf-8").write(APP); print(T2)


# ---- block 28 ----
import json, os, shutil, collections
from scipy.stats import fisher_exact
C = DATA
shutil.copy(src, C + "/batching_rerun.jsonl")
R = [json.loads(l) for l in open(C + "/batching_rerun.jsonl", encoding="utf-8") if l.strip()]
print(len(R), "records;", collections.Counter((r["regime"]) for r in R), "OOM:", sum(bool(r["generation_error"]) for r in R))
print("env:", {json.dumps(r["env"], sort_keys=True) for r in R})
dup = collections.Counter(r["run_id"] for r in R); print("duplicate run_ids:", sum(v > 1 for v in dup.values()))
TEST = [json.loads(l)["doc_id"] for l in open(C + "/e3c_test_en.jsonl", encoding="utf-8")]
FIRST = set(TEST[:20])
by = collections.defaultdict(dict)
for r in R: by[(r["doc_id"], r["regime"])][r["replicate"]] = r
def changed(reg, ids):
    out = {}
    for d in ids:
        rr = by.get((d, reg), {})
        if len(rr) < 3 or any(x["generation_error"] for x in rr.values()): continue
        out[d] = len({x["raw_output"] for x in rr.values()}) > 1
    return out
res = {}
for name, ids in [("all48", TEST), ("new28", [d for d in TEST if d not in FIRST]), ("first20", [d for d in TEST if d in FIRST])]:
    a, b = changed("A", ids), changed("B", ids); keep = [d for d in ids if d in a and d in b]
    ka, kb, k = sum(a[d] for d in keep), sum(b[d] for d in keep), len(keep)
    p = fisher_exact([[ka, k-ka], [kb, k-kb]])[1]
    res[name] = (ka, kb, k, p, [d for d in keep if b[d]], [d for d in keep if a[d]])
    print(f"{name:8s} alone {ka}/{k}  batched {kb}/{k}  Fisher two-sided p = {p:.4g}")
    print("   changed when batched:", res[name][4], " changed alone:", res[name][5])


# ---- block 29 ----
import json, os, collections
C = DATA
R = [json.loads(l) for l in open(C + "/batching_rerun.jsonl", encoding="utf-8") if l.strip()]
TEST = [json.loads(l)["doc_id"] for l in open(C + "/e3c_test_en.jsonl", encoding="utf-8")]
FIRST = TEST[:20]; NEW = TEST[20:]
print("B records per replicate:", collections.Counter(r["replicate"] for r in R if r["regime"] == "B"))
missing = [f"{d}::B_r{k}" for k in range(3) for d in TEST if not any(r["doc_id"] == d and r["regime"] == "B" and r["replicate"] == k for r in R)]
print("missing:", len(missing), missing[:3], "...")
import datetime
ts = sorted(r["timestamp"] for r in R)
print("first/last timestamp UTC:", datetime.datetime.utcfromtimestamp(ts[0]), datetime.datetime.utcfromtimestamp(ts[-1]))
gaps = [(b - a) / 60 for a, b in zip(ts, ts[1:])]; print("largest gap between generations (min):", round(max(gaps), 1))

by = collections.defaultdict(dict)
for r in R: by[(r["doc_id"], r["regime"])][r["replicate"]] = r["raw_output"]
# 28 new documents: A has 3 runs, B has 2 so far
newA = sum(len(set(by[(d, "A")].values())) > 1 for d in NEW)
newB2 = sum(len({by[(d, "B")][0], by[(d, "B")][1]}) > 1 for d in NEW)
print(f"new 28: alone changed across 3 runs: {newA}/28; batched changed between its 2 runs so far: {newB2}/28")
print("   which:", [d for d in NEW if len({by[(d, 'B')][0], by[(d, 'B')][1]}) > 1])

# Compare with the first probe (September session)
O = [json.loads(l) for l in open(C + "/batching.jsonl", encoding="utf-8")]
ob = collections.defaultdict(dict)
for r in O: ob[(r["doc_id"], r["regime"])][r["replicate"]] = r["raw_output"]
old_changed = sorted(d for d in FIRST if len(set(ob[(d, "B")].values())) > 1)
new_changed = sorted(d for d in FIRST if len(set(by[(d, "B")].values())) > 1)
print("first probe, changed when batched:", old_changed)
print("rerun,       changed when batched:", new_changed, " same documents:", old_changed == new_changed)
same_alone = sum(by[(d, "A")][0] == ob[(d, "A")][0] for d in FIRST)
print(f"alone output identical to the September session: {same_alone}/20")
print("September env keys:", sorted(k for k in O[0].keys())[:30])


# ---- block 30 ----
import json, os, collections, datetime
from scipy.stats import fisher_exact
C = DATA
R = [json.loads(l) for l in open(C + "/batching_rerun.jsonl", encoding="utf-8") if l.strip()]
R.sort(key=lambda r: r["timestamp"])
ts = [r["timestamp"] for r in R]
i = max(range(1, len(ts)), key=lambda k: ts[k] - ts[k-1])
print("break after record", i, "of", len(R), "| before:", R[i-1]["run_id"], "| after:", R[i]["run_id"])
s2 = R[i:]; print("session 2 records:", len(s2), collections.Counter((r["regime"], r["replicate"]) for r in s2))
print("session 1 ended", datetime.datetime.fromtimestamp(ts[i-1], datetime.UTC), "; session 2", datetime.datetime.fromtimestamp(ts[i], datetime.UTC), "to", datetime.datetime.fromtimestamp(ts[-1], datetime.UTC))
TEST = [json.loads(l)["doc_id"] for l in open(C + "/e3c_test_en.jsonl", encoding="utf-8")]
by = collections.defaultdict(dict)
for r in R: by[(r["doc_id"], r["regime"])][r["replicate"]] = r["raw_output"]
def fork(a, b):
    k = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    prefix = a.startswith(b) or b.startswith(a)
    return k, prefix
for d in TEST:
    outs = list(by[(d, "B")].values())
    if len(set(outs)) > 1:
        info = [fork(outs[0], o) for o in outs[1:] if o != outs[0]]
        print(d, "first differing character at", [k for k, _ in info], "| one a prefix of the other:", any(p for _, p in info), "| lengths", [len(o) for o in outs])
# what the paper can say now (2 batched runs for the 28 new documents)
print("Fisher, new 28 with 2 batched runs:", fisher_exact([[0, 28], [7, 21]])[1])
print("Fisher, all 48 as they stand (A: 3 runs; B: 3 runs first 20, 2 runs new 28):", fisher_exact([[0, 48], [12, 36]])[1])


# ---- block 31 ----
import gzip, json, os, collections, statistics
C = DATA
G = [json.loads(l) for l in gzip.open(C + "/generations.jsonl.gz", "rt", encoding="utf-8")]
g = [r for r in G if r.get("api_model") or "gpt" in str(r.get("config", {}).get("model_key", ""))]
by = collections.defaultdict(list)
for r in g: by[(r["corpus"], r["lang"])].append(r)
tot = 0
for k, v in sorted(by.items()):
    i = statistics.mean(r.get("n_input_tokens", 0) for r in v); o = statistics.mean(r.get("n_output_tokens", 0) for r in v)
    usd = (i * 0.15 + o * 0.60) / 1e6
    ndoc = len({r["doc_id"] for r in v})
    print(k, f"calls {len(v)}, docs {ndoc}, mean in {i:.0f}, out {o:.0f}, ${usd:.5f}/call, 5x docs = ${5*ndoc*usd:.3f}")
    tot += 5 * ndoc * usd
print(f"E2 estimate, full price: ${tot:.2f}")
print("models:", collections.Counter(r.get("api_model") for r in g))


# ---- block 32 ----
import json, os, shutil, collections, datetime
C = DATA
shutil.copy(src, C + "/batching_rerun_v2.jsonl")
R = [json.loads(l) for l in open(C + "/batching_rerun_v2.jsonl", encoding="utf-8") if l.strip()]
print(len(R), "records; duplicates:", sum(v > 1 for v in collections.Counter(r["run_id"] for r in R).values()))
print("by regime/replicate:", sorted(collections.Counter((r["regime"], r["replicate"]) for r in R).items()))
print("errors:", sum(bool(r["generation_error"]) for r in R))
envs = collections.Counter(json.dumps(r["env"], sort_keys=True) for r in R); print("software setups:", len(envs)); [print(" ", n, e) for e, n in envs.items()]
ts = sorted(r["timestamp"] for r in R); print("last record:", datetime.datetime.fromtimestamp(ts[-1], datetime.UTC))


# ---- block 33 ----
import json, os, shutil, collections, datetime, itertools
from scipy.stats import fisher_exact
C = DATA
R = [json.loads(l) for l in open(C + "/batching_rerun_final.jsonl", encoding="utf-8") if l.strip()]
print(len(R), "records | duplicates:", sum(v > 1 for v in collections.Counter(r["run_id"] for r in R).values()),
      "| errors:", sum(bool(r["generation_error"]) for r in R))
envs = collections.Counter(json.dumps(r["env"], sort_keys=True) for r in R); print("software setups:", dict(envs))
ts = sorted(r["timestamp"] for r in R)
print("runs from", datetime.datetime.fromtimestamp(ts[0], datetime.UTC), "to", datetime.datetime.fromtimestamp(ts[-1], datetime.UTC))
TEST = [json.loads(l)["doc_id"] for l in open(C + "/e3c_test_en.jsonl", encoding="utf-8")]
FIRST = set(TEST[:20])
by = collections.defaultdict(dict)
for r in R: by[(r["doc_id"], r["regime"])][r["replicate"]] = r
def changed(reg, ids):
    out = {}
    for d in ids:
        rr = by.get((d, reg), {})
        if len(rr) < 3 or any(x["generation_error"] for x in rr.values()): continue
        out[d] = len({x["raw_output"] for x in rr.values()}) > 1
    return out
rows = []
for name, ids in [("All 48 documents (primary)", TEST), ("28 new documents", [d for d in TEST if d not in FIRST]), ("20 documents of the first probe", [d for d in TEST if d in FIRST])]:
    a, b = changed("A", ids), changed("B", ids); keep = [d for d in ids if d in a and d in b]
    ka, kb, k = sum(a[d] for d in keep), sum(b[d] for d in keep), len(keep)
    p = fisher_exact([[ka, k-ka], [kb, k-kb]])[1]
    rows.append((name, ka, kb, k, p)); print(f"{name:32s} alone {ka}/{k}  batched {kb}/{k}  Fisher two-sided p = {p:.2g}")
# raw pairs and kind of differences
pa = pb = da = db = 0; prefix = 0
for d in TEST:
    for reg in "AB":
        outs = [by[(d, reg)][k]["raw_output"] for k in range(3)]
        for x, y in itertools.combinations(outs, 2):
            if reg == "A": pa += 1; da += x != y
            else:
                pb += 1; db += x != y
                if x != y and (x.startswith(y) or y.startswith(x)): prefix += 1
print(f"raw pairs differing: alone {da}/{pa}, batched {db}/{pb}; differing pairs where one output is a prefix of the other: {prefix}")
changed_b = sorted(d for d in TEST if len({by[(d, 'B')][k]["raw_output"] for k in range(3)}) > 1)
print("changed when batched:", changed_b)
# exact Clopper-Pearson upper bound for the alone regime
from scipy.stats import beta
print("alone, one-sided 95% upper bound on P(change):", round(1 - 0.05 ** (1/48), 4))
import csv
with open("e1_batch_probe_rerun.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["sample", "changed_alone", "changed_batched", "documents", "fisher_p_two_sided"])
    for r in rows: w.writerow([r[0], r[1], r[2], r[3], f"{r[4]:.3g}"])


# ---- block 34 ----
import json, os, collections, itertools, datetime
C = DATA
R = [json.loads(l) for l in open(C + "/batching_rerun_final.jsonl", encoding="utf-8") if l.strip()]
R.sort(key=lambda r: r["timestamp"])
# sessions = runs separated by more than 30 minutes
sess, s = {}, 0
for a, b in zip([None] + R[:-1], R):
    if a is not None and b["timestamp"] - a["timestamp"] > 1800: s += 1
    sess[b["run_id"]] = s
print("sessions:", s + 1, collections.Counter((sess[r["run_id"]], r["regime"]) for r in R))
by = collections.defaultdict(dict)
for r in R: by[(r["doc_id"], r["regime"])][r["replicate"]] = r
same = [0, 0]; cross = [0, 0]
for (d, reg), v in by.items():
    if reg != "B": continue
    for i, j in itertools.combinations(range(3), 2):
        x, y = v[i], v[j]; diff = x["raw_output"] != y["raw_output"]
        t = same if sess[x["run_id"]] == sess[y["run_id"]] else cross
        t[0] += diff; t[1] += 1
print(f"batched pairs differing, both runs in the same session: {same[0]}/{same[1]} ({same[0]/same[1]:.0%}); in different sessions: {cross[0]}/{cross[1]} ({cross[0]/cross[1]:.0%})")
from scipy.stats import fisher_exact
print("Fisher, same vs different session:", round(fisher_exact([[same[0], same[1]-same[0]], [cross[0], cross[1]-cross[0]]])[1], 3))
# alone runs: all in one session? and identical to the September probe
O = [json.loads(l) for l in open(C + "/batching.jsonl", encoding="utf-8")]
ob = {(r["doc_id"], r["regime"], r["replicate"]): r["raw_output"] for r in O}
TEST = [json.loads(l)["doc_id"] for l in open(C + "/e3c_test_en.jsonl", encoding="utf-8")]
print("alone sessions:", {sess[r["run_id"]] for r in R if r["regime"] == "A"})
print("alone output identical to September, all 3 runs:", sum(all(by[(d, "A")][k]["raw_output"] == ob[(d, "A", 0)] for k in range(3)) for d in TEST[:20]), "/ 20")


# ---- block 35 ----
import json, os, shutil, collections, itertools, re, datetime, statistics
C = DATA
A = [json.loads(l) for l in open(C + "/e2_fingerprint.jsonl", encoding="utf-8") if l.strip()]
ok = [r for r in A if not r.get("error")]
print(len(A), "records,", len(ok), "successful; errors:", collections.Counter(r["error"][:60] for r in A if r.get("error")))
print("duplicate successful run_ids:", sum(v > 1 for v in collections.Counter(r["run_id"] for r in ok).values()))
print("cost US$:", round(sum(r["usd"] for r in ok), 3), "| models:", dict(collections.Counter(r["response_model"] for r in ok)))
print("fingerprints:", dict(collections.Counter(r["system_fingerprint"] for r in ok)))
print("finish reasons:", dict(collections.Counter(r["finish_reason"] for r in ok)))
t = sorted(r["t_sent"] for r in ok); print("sent from", datetime.datetime.fromtimestamp(t[0], datetime.UTC), "to", datetime.datetime.fromtimestamp(t[-1], datetime.UTC))
# entity sets, resolved to offsets as in the study
docs = {}
for cn, lg, f in [("e3c", "en", "e3c_test_en"), ("e3c", "fr", "e3c_test_fr"), ("medmentions", "en", "medmentions_test_en")]:
    for l in open(f"{C}/{f}.jsonl", encoding="utf-8"):
        d = json.loads(l); docs[(cn, lg, d["doc_id"])] = d["text"]
F = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.MULTILINE)
def ents(raw, text, typed):
    try: obj = json.loads(F.sub("", raw).strip())
    except Exception: return None
    if not isinstance(obj, dict) or not isinstance(obj.get("entities"), list): return None
    out, cur = set(), {}
    for e in obj["entities"]:
        s = e if isinstance(e, str) else (e or {}).get("text") if isinstance(e, dict) else None
        if not isinstance(s, str): return None
        lab = (e.get("label", "") if typed and isinstance(e, dict) else "")
        i = text.find(s, cur.get(s, 0))
        if i == -1: i = text.find(s)
        if i == -1: continue
        cur[s] = i + max(1, len(s)); out.add((i, i + len(s), lab))
    return out
g = collections.defaultdict(list)
for r in ok: g[(r["corpus"], r["lang"], r["doc_id"])].append(r)
summary = []
for cn, lg in (("e3c", "en"), ("e3c", "fr"), ("medmentions", "en")):
    keys = [k for k in g if k[0] == cn and k[1] == lg]
    full = [k for k in keys if len(g[k]) == 5]
    raw_ch = sum(len({x["raw_output"] for x in g[k]}) > 1 for k in full)
    raw12 = sum(sorted(g[k], key=lambda x: x["repeat"])[0]["raw_output"] != sorted(g[k], key=lambda x: x["repeat"])[1]["raw_output"] for k in full)
    fpdoc = sum(len({x["system_fingerprint"] for x in g[k]}) > 1 for k in full)
    # entity sets: documents with >=2 parseable responses
    ent_docs = ent_ch = 0
    sf = sf_diff = df = df_diff = 0
    lp_same_tok = lp_bit = 0
    for k in full:
        v = g[k]; es = [ents(x["raw_output"], docs[k], cn == "medmentions") for x in v]
        val = [e for e in es if e is not None]
        if len(val) >= 2:
            ent_docs += 1; ent_ch += len({frozenset(e) for e in val}) > 1
        for a, b in itertools.combinations(v, 2):
            d = a["raw_output"] != b["raw_output"]
            if a["system_fingerprint"] == b["system_fingerprint"]: sf += 1; sf_diff += d
            else: df += 1; df_diff += d
            if not d and a["token_logprobs"] and len(a["token_logprobs"]) == len(b["token_logprobs"]):
                lp_same_tok += 1; lp_bit += a["token_logprobs"] == b["token_logprobs"]
    gaps = [abs(b["t_sent"] - a["t_sent"]) for k in full for a, b in itertools.combinations(g[k], 2)]
    row = dict(setting=f"{cn}/{lg}", documents=len(full), raw_changed_5=raw_ch, raw_changed_first2=raw12,
               entity_changed=ent_ch, entity_docs=ent_docs, docs_multi_fingerprint=fpdoc,
               same_fp_pairs=sf, same_fp_pairs_differing=sf_diff, diff_fp_pairs=df, diff_fp_pairs_differing=df_diff,
               token_identical_pairs=lp_same_tok, logprobs_bit_identical=lp_bit,
               max_gap_s=round(max(gaps), 1), median_gap_s=round(statistics.median(gaps), 1))
    summary.append(row); print(row)
import csv
with open("e2_fingerprint_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)


# ---- block 36 ----
import json, os, collections, itertools
C = DATA
A = [json.loads(l) for l in open(C + "/e2_fingerprint.jsonl", encoding="utf-8") if l.strip()]
g = collections.defaultdict(list)
for r in A: g[(r["corpus"], r["lang"], r["doc_id"])].append(r)
cnt = collections.Counter()
for v in g.values():
    for a, b in itertools.combinations(v, 2):
        if a["system_fingerprint"] != b["system_fingerprint"]: continue
        both = (a["cached_tokens"] > 0) + (b["cached_tokens"] > 0)
        cnt[(both, a["raw_output"] != b["raw_output"])] += 1
for both in (0, 1, 2):
    n = cnt[(both, True)] + cnt[(both, False)]
    if n: print(f"same-fingerprint pairs with {both} of 2 responses using the prompt cache: {cnt[(both, True)]}/{n} differ ({cnt[(both, True)]/n:.0%})")
print("share of responses using the cache:", round(sum(r['cached_tokens'] > 0 for r in A) / len(A), 2))
print("length-capped responses by corpus:", collections.Counter(r["corpus"] + "/" + r["lang"] for r in A if r["finish_reason"] == "length"))
tot_same = sum(v for (b, d), v in cnt.items()); tot_diff = sum(v for (b, d), v in cnt.items() if d)
print("all same-fingerprint pairs:", tot_diff, "/", tot_same)


# ---- block 37 ----
import gzip, json, os, collections
C = DATA
n = 0; ex = None; keys = collections.Counter()
for l in gzip.open(C + "/generations.jsonl.gz", "rt", encoding="utf-8"):
    r = json.loads(l); c = r["config"]
    keys[(c["model_key"], r["corpus"], r["lang"])] += 1
    if ex is None and "qwen" in c["model_key"] and c["temperature"] == 0 and c["prompt_id"] == "P1" and c["shot_seed"] == 0 and c["replicate"] == 0:
        ex = r
print(keys)
print({k: (v if k not in ("raw_output", "token_logprobs", "pred_entities", "gold_entities") else type(v).__name__) for k, v in ex.items()})
print(repr(ex["raw_output"][:200]))


# ---- block 38 ----
import gzip, json, os, datetime, collections
C = DATA
def rng(ts):
    ts = sorted(t for t in ts if t); f = lambda x: datetime.datetime.fromtimestamp(x, datetime.UTC).strftime("%Y-%m-%d %H:%M")
    return f(ts[0]), f(ts[-1]), len(ts)
g = collections.defaultdict(list)
for l in gzip.open(C + "/generations.jsonl.gz", "rt", encoding="utf-8"):
    r = json.loads(l); k = r["config"]["model_key"]
    scope = "scope" if str(r["config"].get("prompt_id", "")).startswith("P4") else "main"
    g[(k, scope)].append(r.get("timestamp"))
for k, v in sorted(g.items()): print(k, rng(v))
e = [json.loads(l).get("timestamp") for l in gzip.open(C + "/encoder.jsonl.gz", "rt", encoding="utf-8")]
print("encoder", rng(e))
for f in ["batching.jsonl", "batching_control.jsonl"]:
    print(f, rng([json.loads(l).get("timestamp") for l in open(C + "/" + f, encoding="utf-8")]))


# ---- block 39 ----
import json, os, datetime
C = DATA
f = lambda x: datetime.datetime.fromtimestamp(x, datetime.UTC).strftime("%Y-%m-%d %H:%M")
for fn in ["batching.jsonl", "batching_control.jsonl"]:
    ts = sorted(t for t in (json.loads(l).get("timestamp") for l in open(C + "/" + fn, encoding="utf-8")) if t)
    print(fn, f(ts[0]), f(ts[-1]), len(ts))


# ---- block 40 ----
import gzip, json, os, re, shutil, collections, itertools
import numpy as np
from scipy.stats import wilcoxon
C = DATA
NEW = [json.loads(l) for l in open(C + "/e3a_hosted.jsonl", encoding="utf-8") if l.strip()]
ok = {}
for r in NEW:
    if not r.get("error"): ok[r["run_id"]] = r          # last successful record per run_id
print(len(NEW), "records;", len(ok), "successful run_ids; errors:", collections.Counter((r.get("error") or "")[:40] for r in NEW if r.get("error")))
print("cost US$", round(sum(r["usd"] for r in ok.values()), 3), "| models:", collections.Counter(r["response_model"] for r in ok.values()))
print("finish:", collections.Counter(r["finish_reason"] for r in ok.values()))

OLD = [json.loads(l) for l in gzip.open(C + "/generations.jsonl.gz", "rt", encoding="utf-8")]
OLD = [r for r in OLD if r["config"]["model_key"] == "gpt-4o-mini-api"]
e3c_label = collections.Counter(e["label"] for r in OLD if r["corpus"] == "e3c" for e in r["pred_entities"]).most_common(1)[0][0]
MMLAB = sorted(["Virus","Bacterium","AnatomicalStructure","BodySystem","BodySubstance","Finding","InjuryOrPoisoning","BiologicFunction","HealthCareActivity","ResearchActivity","MedicalDevice","SpatialConcept","BiomedicalOccupation","Organization","ProfessionalGroup","PopulationGroup","Chemical","Food","IntellectualProduct","ClinicalAttribute","Eukaryote"])
print("E3C label:", e3c_label, "| MM labels in old records:", sorted({e['label'] for r in OLD if r['corpus']=='medmentions' for e in r['pred_entities']})[:6], "...")
FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.MULTILINE)
def parse(raw, text, mm):                     # the study's parsers (gpt_audit_resume.py, medmentions.py)
    try: obj = json.loads(FENCE.sub("", raw).strip())
    except json.JSONDecodeError: return None
    if not isinstance(obj, dict) or not isinstance(obj.get("entities"), list): return None
    out, cur = set(), {}
    for ent in obj["entities"]:
        if isinstance(ent, str): s, lab = ent, ("UNSPECIFIED" if mm else e3c_label)
        elif isinstance(ent, dict) and "text" in ent:
            s = str(ent["text"])
            if mm:
                lab = str(ent.get("label", "")).strip() or "UNSPECIFIED"
                if lab not in MMLAB:
                    m = [l for l in MMLAB if l.lower() == lab.lower()]; lab = m[0] if m else "UNSPECIFIED"
            else: lab = e3c_label
        else: return None
        i = text.find(s, cur.get(s, 0))
        if i == -1: i = text.find(s)
        if i == -1: continue
        cur[s] = i + max(1, len(s)); out.add((i, i + len(s), lab))
    return out
texts = {}
for cn, lg, f in [("e3c","en","e3c_test_en"),("e3c","fr","e3c_test_fr"),("medmentions","en","medmentions_test_en")]:
    for l in open(f"{C}/{f}.jsonl", encoding="utf-8"):
        d = json.loads(l); texts[(cn, lg, d["doc_id"])] = d["text"]
# entity sets per (setting, doc, config); None = schema failure
E = collections.defaultdict(dict)
for r in OLD:
    c = r["config"]
    if c["temperature"] == 0.0 and c["replicate"] == 0:
        E[(r["corpus"], r["lang"])][(r["doc_id"], c["prompt_id"], c["shot_seed"])] = ({(e["start"], e["end"], e["label"]) for e in r["pred_entities"]} if r["schema_valid"] else None)
    if c["temperature"] == 0.0 and c["prompt_id"] == "P1" and c["shot_seed"] == 0 and c["replicate"] == 1:
        E[(r["corpus"], r["lang"])][(r["doc_id"], "CTRL", 0)] = ({(e["start"], e["end"], e["label"]) for e in r["pred_entities"]} if r["schema_valid"] else None)
    if c["temperature"] == 0.7 and c["prompt_id"] == "P1" and c["shot_seed"] == 0 and c["replicate"] in (0, 1):
        E[(r["corpus"], r["lang"])][(r["doc_id"], f"T07r{c['replicate']}", 0)] = ({(e["start"], e["end"], e["label"]) for e in r["pred_entities"]} if r["schema_valid"] else None)
for r in ok.values():
    E[(r["corpus"], r["lang"])][(r["doc_id"], r["prompt_id"], r["shot_seed"])] = parse(r["raw_output"], texts[(r["corpus"], r["lang"], r["doc_id"])], r["corpus"] == "medmentions")
def pf1(a, b):
    if not a and not b: return 1.0
    if not a or not b: return 0.0
    return 2 * len(a & b) / (len(a) + len(b))
def arm(setting, keys):
    out = {}
    for d in sorted({k[0] for k in E[setting]}):
        sets = [E[setting].get((d,) + k) for k in keys]
        sets = [s for s in sets if s is not None]
        prs = list(itertools.combinations(sets, 2))
        if prs: out[d] = 1 - np.mean([pf1(a, b) for a, b in prs])
    return out
rng = np.random.default_rng(20261214)
def boot(v, B=2000):
    v = np.asarray(v); bs = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
P_OLD = [("P1",0),("P2",0),("P3",0)]; P_NEW = P_OLD + [(f"P{i}",0) for i in range(4, 9)]; P_NOP2 = [("P1",0),("P3",0)] + [(f"P{i}",0) for i in range(4, 9)]
S_OLD = [("P1",s) for s in (0,1,2)]; S_NEW = [("P1",s) for s in range(8)]
rows = []; tests = []
for st in [("e3c","en"),("e3c","fr"),("medmentions","en")]:
    ctrl = arm(st, [("P1",0),("CTRL",0)]); t07 = arm(st, [("T07r0",0),("T07r1",0)])
    A = {"control": ctrl, "prompt 3": arm(st, P_OLD), "prompt 8": arm(st, P_NEW), "prompt 7 (no P2)": arm(st, P_NOP2),
         "demos 3": arm(st, S_OLD), "demos 8": arm(st, S_NEW), "T0.7": t07}
    for k, v in A.items():
        m, lo, hi = boot(list(v.values())); rows.append((f"{st[0]}-{st[1]}", k, len(v), m, lo, hi))
    # pair-level spread
    for name, keys in [("wording pairs", P_NEW), ("draw pairs", S_NEW)]:
        pv = []
        for a, b in itertools.combinations(keys, 2):
            vals = [1 - pf1(E[st].get((d,)+a), E[st].get((d,)+b)) for d in {k[0] for k in E[st]} if E[st].get((d,)+a) is not None and E[st].get((d,)+b) is not None]
            pv.append(np.mean(vals))
        rows.append((f"{st[0]}-{st[1]}", f"{name} (n={len(pv)}): min/median/max", None, min(pv), np.median(pv), max(pv)))
    # paired tests
    for nm, x, y in [("prompt 8 - prompt 3", A["prompt 8"], A["prompt 3"]), ("demos 8 - demos 3", A["demos 8"], A["demos 3"]),
                     ("prompt 8 - control", A["prompt 8"], ctrl), ("demos 8 - prompt 8", A["demos 8"], A["prompt 8"]), ("T0.7 - demos 8", t07, A["demos 8"])]:
        ds = [d for d in x if d in y and not np.isnan(x[d]) and not np.isnan(y[d])]
        diff = [x[d] - y[d] for d in ds]; m, lo, hi = boot(diff)
        p = wilcoxon(diff).pvalue if any(diff) else 1.0
        tests.append((f"{st[0]}-{st[1]}", nm, len(ds), m, lo, hi, p))
for r in rows:
    print(f"{r[0]:15s} {r[1]:38s} " + (f"n={r[2]:3d} {r[3]:.3f} [{r[4]:.3f}, {r[5]:.3f}]" if r[2] is not None else f"{r[3]:.3f} / {r[4]:.3f} / {r[5]:.3f}"))
# Holm over the 9 ordering tests (prompt8-control, demos8-prompt8, T0.7-demos8 x 3 settings); report extension tests separately
order = [t for t in tests if t[1] in ("prompt 8 - control", "demos 8 - prompt 8", "T0.7 - demos 8")]
ps = sorted(range(len(order)), key=lambda i: order[i][6]); m = len(order); adj = [0]*m; run = 0
for rank, i in enumerate(ps): run = max(run, min(1, (m - rank) * order[i][6])); adj[i] = run
print()
for t in tests:
    a = adj[order.index(t)] if t in order else None
    print(f"{t[0]:15s} {t[1]:22s} n={t[2]:2d} diff {t[3]:+.3f} [{t[4]:+.3f}, {t[5]:+.3f}] p={t[6]:.2g}" + (f" p_Holm={a:.2g}" if a is not None else ""))
import csv
with open("e3a_hosted_arms.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["setting","arm_or_spread","documents","mean_or_min","lo_or_median","hi_or_max"]); w.writerows(rows)
with open("e3a_hosted_paired.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["setting","comparison","documents","diff","lo","hi","p","p_holm"])
    for t in tests: w.writerow(list(t) + [adj[order.index(t)] if t in order else ""])


# ---- block 41 ----
import json, os, re, itertools, collections, math
import numpy as np
C = DATA
# --- batch probe: document-level 2x2 and Newcombe interval for the difference in proportions
def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d; h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return c - h, c + h
for name, kb, kа, n in [("all 48", 14, 0, 48), ("new 28", 9, 0, 28), ("first 20", 5, 0, 20)]:
    p1, p2 = kb/n, kа/n; l1, u1 = wilson(kb, n); l2, u2 = wilson(kа, n); d = p1 - p2
    lo = d - math.sqrt((p1-l1)**2 + (u2-p2)**2); hi = d + math.sqrt((u1-p1)**2 + (p2-l2)**2)
    print(f"{name}: batched {kb}/{n} vs alone {kа}/{n}; difference {d:.3f} [{lo:.3f}, {hi:.3f}] (Newcombe)")
# --- fingerprint rerun: extraction instability over the 5 identical requests, study measure
A = [json.loads(l) for l in open(C + "/e2_fingerprint.jsonl", encoding="utf-8") if l.strip()]
texts = {}
for cn, lg, f in [("e3c","en","e3c_test_en"),("e3c","fr","e3c_test_fr"),("medmentions","en","medmentions_test_en")]:
    for l in open(f"{C}/{f}.jsonl", encoding="utf-8"):
        d = json.loads(l); texts[(cn, lg, d["doc_id"])] = d["text"]
MMLAB = sorted(["Virus","Bacterium","AnatomicalStructure","BodySystem","BodySubstance","Finding","InjuryOrPoisoning","BiologicFunction","HealthCareActivity","ResearchActivity","MedicalDevice","SpatialConcept","BiomedicalOccupation","Organization","ProfessionalGroup","PopulationGroup","Chemical","Food","IntellectualProduct","ClinicalAttribute","Eukaryote"])
FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.MULTILINE)
def parse(raw, text, mm):
    try: obj = json.loads(FENCE.sub("", raw).strip())
    except json.JSONDecodeError: return None
    if not isinstance(obj, dict) or not isinstance(obj.get("entities"), list): return None
    out, cur = set(), {}
    for ent in obj["entities"]:
        if isinstance(ent, str): s, lab = ent, ("UNSPECIFIED" if mm else "CLINENTITY")
        elif isinstance(ent, dict) and "text" in ent:
            s = str(ent["text"])
            if mm:
                lab = str(ent.get("label", "")).strip() or "UNSPECIFIED"
                if lab not in MMLAB:
                    m = [x for x in MMLAB if x.lower() == lab.lower()]; lab = m[0] if m else "UNSPECIFIED"
            else: lab = "CLINENTITY"
        else: return None
        i = text.find(s, cur.get(s, 0))
        if i == -1: i = text.find(s)
        if i == -1: continue
        cur[s] = i + max(1, len(s)); out.add((i, i+len(s), lab))
    return out
def pf1(a, b):
    if not a and not b: return 1.0
    if not a or not b: return 0.0
    return 2*len(a & b)/(len(a)+len(b))
g = collections.defaultdict(list)
for r in A: g[(r["corpus"], r["lang"], r["doc_id"])].append(r)
rng = np.random.default_rng(20261214)
for st in [("e3c","en"),("e3c","fr"),("medmentions","en")]:
    vals = []; rawpairs = [0, 0]
    for k, v in g.items():
        if (k[0], k[1]) != st: continue
        for a, b in itertools.combinations(v, 2): rawpairs[0] += a["raw_output"] != b["raw_output"]; rawpairs[1] += 1
        es = [parse(x["raw_output"], texts[k], st[0] == "medmentions") for x in v]
        es = [e for e in es if e is not None]
        prs = list(itertools.combinations(es, 2))
        if prs: vals.append(1 - np.mean([pf1(a, b) for a, b in prs]))
    v = np.array(vals); bs = v[rng.integers(0, len(v), (2000, len(v)))].mean(1)
    print(f"{st}: raw pairs differing {rawpairs[0]}/{rawpairs[1]}; instability {v.mean():.3f} [{np.percentile(bs,2.5):.3f}, {np.percentile(bs,97.5):.3f}] over {len(v)} documents")


# ---- block 42 ----
import gzip, json, os, collections
C = DATA
print(os.listdir(C))
recs = [json.loads(l) for l in gzip.open(C + "generations.jsonl.gz", "rt")]
print(len(recs)); print({k: (str(v)[:60]) for k, v in recs[0].items()})


# ---- block 43 ----
import ast
def cfg(r):
    c = r["config"]; return ast.literal_eval(c) if isinstance(c, str) else c
for r in recs: r["_c"] = cfg(r)
print(recs[0]["_c"])
# hosted T>0 seeds and local T>0 replicates
cnt = collections.Counter()
for r in recs:
    c = r["_c"]
    if c["temperature"] > 0:
        cnt[(c["model_key"], r["corpus"], c["temperature"], c["replicate"], str(r.get("api_seed", c.get("api_seed"))))] += 1
for k, v in sorted(cnt.items()): print(k, v)
print([k for k in recs[0].keys()])
