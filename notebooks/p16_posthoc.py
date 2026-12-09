"""P16 post-hoc (computed after the run, descriptive): OPIF with the context inputs vs the Kim et al. setting
(FISM2 input, no context, original P8/gpu5 models) on the rebuilt test flares with a GOES window (95);
and the level / shape split of the GOES-vs-FISM2 gap (5-seed ensemble), old vs context runs.
    python p16_posthoc.py --repo <fism2_repro> --ctx <ctx results> --out <dir>
"""
import argparse, sys, os
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--repo", required=True); ap.add_argument("--ctx", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
sys.path.insert(0, os.path.join(a.repo, "notebooks"))
from stitch_analysis import stack, hboot_indep, holm
d = np.load(os.path.join(a.repo, "data/processed/events_latis.npz"), allow_pickle=False)
rowL = np.full(96, -1)
for i in np.where(d["is_test"])[0]:
    k = int(d["test_k"][i])
    if 0 <= k < 96: rowL[k] = i
yL = np.full((96, 180, 4), np.nan); yL[rowL >= 0] = d["Y"][rowL[rowL >= 0]]
xb = d["X_goes_b"].astype(float)
ok0 = np.array([r >= 0 and np.all(np.isfinite(xb[r]) & (xb[r] > 0)) and np.all(np.isfinite(yL[k]) & (yL[k] > 0)) for k, r in enumerate(rowL)])
Ro = os.path.join(a.repo, "results")
m4 = lambda L, y: 100 * (np.abs(10 ** L - y[None]) / y[None]).mean((-1, -2))
def parts(L, y):
    e = L.mean(0) - np.log10(y); es = e - e.mean(1, keepdims=True)
    return 100 * np.abs(10 ** e - 1).mean(), 100 * np.abs(10 ** es - 1).mean()
rows, ps = [], []
for m in ("GRU-z", "FCN-z"):
    A = stack(a.ctx, "p2_zscore_full_in-goes_convnn_p2nn", "oofL", m); K = stack(Ro, "p2_zscore_full_gpu5", "oofL", m)
    O = stack(Ro, "p2_zscore_full_in-goes_convnn_p2nn", "oofL", m)
    ok = ok0 & np.isfinite(A).all((0, 2, 3)) & np.isfinite(K).all((0, 2, 3)) & np.isfinite(O).all((0, 2, 3)); y = yL[ok]
    for nm, X in (("OPIF with context", A), ("OPIF before P14", O)):
        r = hboot_indep(m4(X[:, ok], y), m4(K[:, ok], y)); ps.append(r[3]) if nm == "OPIF with context" else None
        rows.append(dict(model=m, n=int(ok.sum()), comparison=f"{nm} - Kim setting (seed-mean MAPE4)", a=m4(X[:, ok], y).mean(), b=m4(K[:, ok], y).mean(),
                         d=r[0], lo=r[1], hi=r[2], p=r[3]))
    for R, t in ((Ro, "before P14"), (a.ctx, "with context")):
        F = stack(R, "p2_zscore_full_gpu5", "oofL", m); G = stack(R, "p2_zscore_full_in-goes_convnn_p2nn", "oofL", m)
        tf, sf = parts(F[:, ok], y); tg, sg = parts(G[:, ok], y)
        rows.append(dict(model=m, n=int(ok.sum()), comparison=f"ensemble MAPE4 total / level removed, FISM2 vs GOES+FCN converter ({t})",
                         a=tg, b=tf, d=tg - tf, lo=sg, hi=sf))
T = pd.DataFrame(rows); h = holm(ps); j = 0
for i, r in T.iterrows():
    if r.comparison.startswith("OPIF with context"):
        T.loc[i, "p_holm"] = h[j]; j += 1
T.to_csv(os.path.join(a.out, "p16_posthoc.csv"), index=False)
pd.set_option("display.width", 220); print(T.round(3).to_string(index=False))
print("(level/shape rows: a = GOES total, b = FISM2 total, lo = GOES level-removed, hi = FISM2 level-removed)")
