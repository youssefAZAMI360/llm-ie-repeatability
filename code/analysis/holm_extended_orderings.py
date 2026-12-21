"""
Holm adjustment of the 11 comparisons between adjacent arms after levels were added
(nine for the hosted model, two for the local model), Section 3.10.
Inputs: the paired-test tables written by revision_analyses.py.
"""
import os
import numpy as np
import pandas as pd

R = os.environ.get("RESULTS_DIR", "results")
H = pd.read_csv(os.path.join(R, "e3a_hosted_paired.csv"))
L = pd.read_csv(os.path.join(R, "e3b_local_paired.csv"))
fam = H[~H.comparison.str.contains(" - prompt 3| - demos 3")][["setting", "comparison", "documents", "diff", "p"]].copy()
fam["model"] = "hosted"
loc = L[L.comparison == "demos 6 - prompt 6"].rename(columns={"lang": "setting", "p_wilcoxon": "p"})
loc = loc[["setting", "comparison", "documents", "diff", "p"]].copy()
loc["model"] = "local"
F = pd.concat([fam, loc], ignore_index=True)
order = np.argsort(F.p.values)
m, running, adj = len(F), 0.0, np.empty(len(F))
for rank, i in enumerate(order):
    running = max(running, (m - rank) * F.p.values[i])
    adj[i] = min(1.0, running)
F["p_holm"] = adj
F.to_csv(os.path.join(R, "extended_ordering_holm.csv"), index=False)
print(F.to_string(index=False))
