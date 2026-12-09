"""Paper-1 P15 (design: docs/decisions.md, 2026-11-30): superposition re-issue for consecutive flares. No training; the predictions of
the P13 run with the context inputs (P16) are re-combined.

  stitched (P13):      F(t) = F_old(t) for t < t_decl,  F_new(t - t_max) for t >= t_decl
  superposition (P15): F(t) = F_old(t) for t < t_decl,  F_old(t) + max(F_new(t - t_max) - F_old(t_max), 0) for t >= t_decl
                       (linear units, per seed and band; the earlier flare keeps decaying as its own forecast says, the new flare adds
                       only its excess above the old forecast at the new maximum)
Flares: the 276 flares outside the isolation rule with a next declaration (the P13 set; same filters as notebooks/stitch_analysis.py).
Primary family (Holm over GRU-z, FCN-z): t_decl < 60 min, MAPE4 over the minutes from t_decl, superposition - stitched.
Adoption rule: both negative with Holm p < 0.05 AND, on all 276 flares, the 180-min difference superposition - stitched has a 95 %
upper end below +0.3 pt for both models.

    python p15_superposition.py --repo <fism2_repro with notebooks/stitch_analysis.py> --results <results root with the P13 run and the
                                Kim et al. setting> --out <dir>
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--repo", required=True); ap.add_argument("--results", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--exp", default="p2_zscore_full_in-goes_convnn_next_p13"); ap.add_argument("--kim-exp", default="p2_zscore_full_p8")
ap.add_argument("--n-boot", type=int, default=10000)
a = ap.parse_args()
sys.path.insert(0, a.repo); sys.path.insert(0, os.path.join(a.repo, "notebooks"))
from stitch_analysis import stack, stitch, mape_ev, hboot_paired, holm  # noqa: E402
from src.eval.drap import event_absorption  # noqa: E402

R = Path(a.results); d = np.load(os.path.join(a.repo, "data/processed/events_latis.npz"), allow_pickle=False)
MODELS = ("GRU-z", "FCN-z")


def superpose(LA, LB, td, tm):
    FA, FB = 10 ** LA, 10 ** LB
    P = FA.copy()
    for i in range(LA.shape[1]):
        t = np.arange(int(td[i]), 180)
        base = FA[:, i, int(tm[i])][:, None, :]                           # old forecast at the new maximum (S, 1, 4)
        P[:, i, t] = FA[:, i, t] + np.maximum(FB[:, i, t - int(tm[i])] - base, 0.0)
    return np.log10(P)


E = pd.read_csv(R / a.exp / "extra_rows.csv"); N = pd.read_csv(R / a.exp / "next_rows.csv"); Ek = pd.read_csv(R / a.kim_exp / "extra_rows.csv")
rows, fam, ev = [], [], []
for m in MODELS:
    LA_all, LB_all = stack(R, a.exp, "oofN", m), stack(R, a.exp, "oofX", m)
    n_out = N[N.kind == "outside"]
    posE = {int(r): i for i, r in enumerate(E.dataset_row)}; posK = {int(r): i for i, r in enumerate(Ek.dataset_row)}
    keep = [j for j, r in zip(n_out.index, n_out.dataset_row) if int(r) in posE and int(r) in posK]
    nn = N.loc[keep]; LA, LB = LA_all[:, [posE[int(r)] for r in nn.dataset_row]], LB_all[:, nn.index.values]
    LK = stack(R, a.kim_exp, "oofN", m)[:, [posK[int(r)] for r in nn.dataset_row]]
    ok = np.isfinite(LA).all((0, 2, 3)) & np.isfinite(LB).all((0, 2, 3)) & np.isfinite(LK).all((0, 2, 3))
    nn, LA, LB = nn[ok], LA[:, ok], LB[:, ok]
    y = d["Y"][nn.dataset_row.values].astype(np.float64); td, tm = nn.t_decl.values, nn.t_max.values
    LS, LP = stitch(LA, LB, td, tm), superpose(LA, LB, td, tm)
    after = np.arange(180)[None, :] >= td[:, None]
    early = td < 60
    mPa, mSa = mape_ev(LP, y, after), mape_ev(LS, y, after)
    r_ = hboot_paired((mPa - mSa)[:, early], a.n_boot); fam.append(r_)
    rows.append(dict(model=m, set="t_decl < 60 min", n=int(early.sum()), comparison="superposition - stitched (minutes from t_decl)",
                     a=mPa[:, early].mean(), b=mSa[:, early].mean(), d=r_[0], lo=r_[1], hi=r_[2], p=r_[3], family=True))
    mP, mS, mA = mape_ev(LP, y), mape_ev(LS, y), mape_ev(LA, y)
    for lab, k in (("all with a next declaration", np.ones(len(nn), bool)), ("t_decl < 60 min", early), ("t_decl >= 60 min", ~early)):
        r1 = hboot_paired((mP - mS)[:, k], a.n_boot)
        rows.append(dict(model=m, set=lab, n=int(k.sum()), comparison="superposition - stitched (180 min)", a=mP[:, k].mean(), b=mS[:, k].mean(),
                         d=r1[0], lo=r1[1], hi=r1[2], p=r1[3], family=False))
        r2 = hboot_paired((mP - mA)[:, k], a.n_boot)
        rows.append(dict(model=m, set=lab, n=int(k.sum()), comparison="superposition - single (180 min)", a=mP[:, k].mean(), b=mA[:, k].mean(),
                         d=r2[0], lo=r2[1], hi=r2[2], p=r2[3], family=False))
        r3 = hboot_paired((mPa - mSa)[:, k], a.n_boot)
        rows.append(dict(model=m, set=lab, n=int(k.sum()), comparison="superposition - stitched (minutes from t_decl)", a=mPa[:, k].mean(), b=mSa[:, k].mean(),
                         d=r3[0], lo=r3[1], hi=r3[2], p=r3[3], family=False))
    lyb = np.log10(y[:, :, 0])
    bias = lambda L: float(((L.mean(0)[:, :, 0] - lyb) * after).sum() / after.sum())  # noqa: E731
    rows.append(dict(model=m, set="all with a next declaration", n=len(nn), comparison="mean log10 bias 0.1-0.8 nm from t_decl: superposition, stitched, single",
                     a=bias(LP), b=bias(LS), d=bias(LA), family=False))
    pk = pd.to_datetime(pd.Series(d["peak"][nn.dataset_row.values].astype(str))).values
    eP, eS = 10 ** LP.mean(0)[:, :, 0], 10 ** LS.mean(0)[:, :, 0]
    ab = []
    for i in range(len(nn)):
        at, z = event_absorption(y[i, :, 0], pk[i])
        if z[0] >= 90:
            continue
        dm = z < 90
        ab.append([np.abs(event_absorption(e[i], pk[i])[0][dm] - at[dm]).mean() for e in (eP, eS)])
    ab = np.array(ab); rng = np.random.default_rng(2030); W = rng.multinomial(len(ab), np.full(len(ab), 1 / len(ab)), size=2000) / len(ab)
    bs = W @ (ab[:, 0] - ab[:, 1])
    rows.append(dict(model=m, set="daytime", n=len(ab), comparison="10 MHz absorption MAE dB: superposition - stitched", a=ab[:, 0].mean(), b=ab[:, 1].mean(),
                     d=float((ab[:, 0] - ab[:, 1]).mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), family=False))
    nt = N[N.kind == "test"]
    if len(nt):
        inv = {int(i): int(d["test_k"][i]) for i in np.where(d["is_test"])[0]}
        LT = stack(R, a.exp, "oofL", m); kk = [inv[int(r)] for r in nt.dataset_row]
        LAt, LBt = LT[:, kk], LB_all[:, nt.index.values]
        okt = np.isfinite(LAt).all((0, 2, 3)) & np.isfinite(LBt).all((0, 2, 3))
        yt = d["Y"][nt.dataset_row.values[okt]].astype(np.float64); tdt, tmt = nt.t_decl.values[okt], nt.t_max.values[okt]
        rows.append(dict(model=m, set="test flares, next declaration", n=int(okt.sum()), comparison="superposition - stitched (180 min)",
                         a=mape_ev(superpose(LAt[:, okt], LBt[:, okt], tdt, tmt), yt).mean(), b=mape_ev(stitch(LAt[:, okt], LBt[:, okt], tdt, tmt), yt).mean(),
                         family=False))
    for i in range(len(nn)):
        ev.append(dict(model=m, dataset_row=int(nn.dataset_row.values[i]), t_decl=int(td[i]), t_max=int(tm[i]), MAPE4_sup=float(mP[:, i].mean()),
                       MAPE4_stitch=float(mS[:, i].mean()), MAPE4_single=float(mA[:, i].mean()), MAPE4_sup_after=float(mPa[:, i].mean()),
                       MAPE4_stitch_after=float(mSa[:, i].mean())))
ph = holm([f[3] for f in fam]); j = 0
T = pd.DataFrame(rows)
for i, r in T.iterrows():
    if r.family:
        T.loc[i, "p_holm"] = ph[j]; j += 1
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
T.to_csv(out / "paper1_p15_superposition.csv", index=False); pd.DataFrame(ev).to_csv(out / "paper1_p15_events.csv", index=False)
pd.set_option("display.width", 240); pd.set_option("display.max_colwidth", 70); print(T.round(4).to_string(index=False))
prim = T[T.family]
all276 = T[(T.set == "all with a next declaration") & (T.comparison == "superposition - stitched (180 min)")]
adopt = bool((prim.d < 0).all() and (prim.p_holm < 0.05).all() and (all276.hi < 0.3).all())
print("\nDECISION (rule fixed before the run): " + ("superposition REPLACES the stitched re-issue in OPIF" if adopt
      else "rule not met - OPIF keeps the stitched re-issue; report the numbers as they are"))
