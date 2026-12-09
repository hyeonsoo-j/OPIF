"""Paper-1 P13 (design: docs/decisions.md, 2026-11-27): does the forecast issued at the next declared flare reduce the 3-h error?

For every flare with a next declaration of the armed detector inside its 180-min window (next_rows.csv of run.py --predict-next),
the STITCHED forecast is the flare's own forecast for minutes 0 .. t_decl-1 and, from t_decl on, the forecast issued at that
declaration (oofX_*, input window ending at the next maximum t_max), read at lead t - t_max. It is compared with the SINGLE
forecast kept for all 180 minutes (oofN_* of the same run, same seeds) and with the Kim et al. setting (benchmark FISM2 input,
peak-issued, single forecast; P8 results/p2_zscore_full_p8, oofN_*). Truth: the FISM2 bands of the first flare, minutes 0..179.

Primary family (Holm, 2): MAPE4 over minutes 0..179, stitched - single, operational GRU-z and FCN-z, flares outside the isolation
rule with a next declaration and a complete next window; hierarchical bootstrap (flares and seeds resampled, seeds paired),
10,000. Decision: "the new forecast at the next declaration reduces the 3-h error of consecutive flares" if both differences are
negative with Holm p < 0.05. Reported as well (outside the family): minutes from t_decl on; strata t_decl < 60 / >= 60 min;
mean log10 bias of the 0.1-0.8 nm band from t_decl on; stitched - Kim setting; coverage of the
stitched 90 % interval (0.1-0.8 nm); 10 MHz absorption over Korea (daytime flares); the test flares with a next declaration;
reproducibility of the single forecasts against P8 (seed-mean MAPE4 difference) and the converter's validation RMSE.

    python notebooks/stitch_analysis.py --results results [--events data/processed/events_latis.npz] [--exp p2_zscore_full_in-goes_convnn_next_p13]
Outputs: results/full_server/paper1_p13_stitch.csv, paper1_p13_stitch_events.csv
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODELS = ("GRU-z", "FCN-z")
BL = [slice(i, i + 30) for i in range(0, 180, 30)]


def stack(R, exp, pre, m):
    fs = sorted(glob.glob(f"{R}/{exp}/{pre}_{m}_s*.npy"))
    if len(fs) != 5:
        raise SystemExit(f"{exp}: expected 5 seeds of {pre}_{m}, found {len(fs)}")
    return np.stack([np.load(f, allow_pickle=False).astype(np.float64) for f in fs])          # log10, (5, n, 180, 4)


def conf_norm(Lv, yv, Lt, level=0.9):
    """'conf-norm' split-conformal interval, identical to notebooks/analyze_p7_p8.conf_norm (30-min blocks, s0 = median spread)."""
    mu_v, sd_v = Lv.mean(0), Lv.std(0); res_v = yv - mu_v; mu_t, sd_t = Lt.mean(0), Lt.std(0)
    lo, hi = np.zeros_like(mu_t), np.zeros_like(mu_t)
    for b in range(4):
        for bl in BL:
            s0 = np.median(sd_v[:, bl, b]); r = np.sort((np.abs(res_v[:, bl, b]) / (sd_v[:, bl, b] + s0)).ravel()); n = len(r)
            half = r[min(n, int(np.ceil((n + 1) * level))) - 1] * (sd_t[:, bl, b] + s0)
            lo[:, bl, b], hi[:, bl, b] = mu_t[:, bl, b] - half, mu_t[:, bl, b] + half
    return lo, hi


def stitch(LA, LB, td, tm):
    """LA (S, n, 180, 4) own forecasts, LB (S, n, 180, 4) forecasts issued at the next declaration (row-aligned), td / tm (n,)."""
    S = LA.copy()
    for i in range(LA.shape[1]):
        t = np.arange(int(td[i]), 180)
        S[:, i, t] = LB[:, i, t - int(tm[i])]
    return S


def mape_ev(L, y, mask=None):
    """(S, n) MAPE4 per seed and flare, over the minutes in mask (n, 180) (all minutes if None)."""
    rel = np.abs(10 ** L - y[None]) / y[None]
    r = rel.mean(-1)                                                    # (S, n, 180)
    if mask is None:
        return 100 * r.mean(-1)
    return 100 * (r * mask[None]).sum(-1) / mask.sum(-1)[None]


def hboot_paired(D, B=10000, seed=2026):
    """D (S, n) paired differences: mean, 95 % interval and p from resampling flares and seeds."""
    rng = np.random.default_rng(seed); S, n = D.shape
    W = rng.multinomial(n, np.full(n, 1 / n), size=B) / n; C = rng.multinomial(S, np.full(S, 1 / S), size=B) / S
    out = np.einsum("bs,sn,bn->b", C, D, W)
    return float(D.mean()), *(float(v) for v in np.percentile(out, [2.5, 97.5])), float(min(1.0, max(2 * min((out <= 0).mean(), (out >= 0).mean()), 1 / B)))


def hboot_indep(A, Bm, B=10000, seed=2027):
    """A (Sa, n), Bm (Sb, n) scores of two models on the same flares: flares paired, seeds resampled independently."""
    rng = np.random.default_rng(seed); n = A.shape[1]
    W = rng.multinomial(n, np.full(n, 1 / n), size=B) / n
    Ca = rng.multinomial(A.shape[0], np.full(A.shape[0], 1 / A.shape[0]), size=B) / A.shape[0]
    Cb = rng.multinomial(Bm.shape[0], np.full(Bm.shape[0], 1 / Bm.shape[0]), size=B) / Bm.shape[0]
    out = ((W @ A.T) * Ca).sum(1) - ((W @ Bm.T) * Cb).sum(1)
    return float(A.mean() - Bm.mean()), *(float(v) for v in np.percentile(out, [2.5, 97.5])), float(min(1.0, 2 * min((out <= 0).mean(), (out >= 0).mean())))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--events", default=str(ROOT / "data/processed/events_latis.npz"))
    ap.add_argument("--exp", default="p2_zscore_full_in-goes_convnn_next_p13")
    ap.add_argument("--kim-exp", default="p2_zscore_full_p8")
    ap.add_argument("--p8-exp", default="p2_zscore_full_in-goes_convnn_p8")
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args(argv)
    R = Path(a.results); OUT = R / "full_server"; OUT.mkdir(parents=True, exist_ok=True)
    os.environ.update(FISM_PROTOCOL="full", FISM_EVENTS=str(Path(a.events).resolve()), FISM_DEVICE_QUIET="1", FISM_INPUT="goes_b",
                      FISM_PREDICT_EXTRA="0", FISM_PREDICT_OPS="0", FISM_PREDICT_NEXT="0", FISM_ISSUE_DELAY="0",
                      FISM_EXCLUDE_NEAR_TEST_H="0", FISM_EXCLUDE_RANDOM_N="0", FISM_EXCLUDE_SAME_AR="0", FISM_SPLIT_LIKE_GOES="0")
    from src.data import pool
    from src.eval.drap import event_absorption
    d = np.load(a.events, allow_pickle=False)
    Yp = pool.load_full()[1]                                          # GOES pool rows (validation targets)
    E = pd.read_csv(R / a.exp / "extra_rows.csv"); N = pd.read_csv(R / a.exp / "next_rows.csv")
    Ek = pd.read_csv(R / a.kim_exp / "extra_rows.csv")
    rows_all = []; ev_rows = []; fam = []
    for m in MODELS:
        LA_all, LB_all = stack(R, a.exp, "oofN", m), stack(R, a.exp, "oofX", m)
        Lk_all = stack(R, a.kim_exp, "oofN", m)
        L8 = stack(R, a.p8_exp, "oofN", m)
        vf = sorted(glob.glob(f"{R}/{a.exp}/val_{m}_s*.npz")); vs = [np.load(f) for f in vf]
        Lv = np.stack([v["pred_log"].astype(np.float64) for v in vs]); yv = np.log10(Yp[vs[0]["idx"]])
        n_out = N[N.kind == "outside"]
        posE = {int(r): i for i, r in enumerate(E.dataset_row)}; posK = {int(r): i for i, r in enumerate(Ek.dataset_row)}
        keep = [j for j, r in zip(n_out.index, n_out.dataset_row) if int(r) in posE and int(r) in posK]
        nn = N.loc[keep]; iA = [posE[int(r)] for r in nn.dataset_row]; iK = [posK[int(r)] for r in nn.dataset_row]
        LA, LB, LK = LA_all[:, iA], LB_all[:, nn.index.values], Lk_all[:, iK]
        ok = np.isfinite(LA).all((0, 2, 3)) & np.isfinite(LB).all((0, 2, 3)) & np.isfinite(LK).all((0, 2, 3))
        nn, LA, LB, LK = nn[ok], LA[:, ok], LB[:, ok], LK[:, ok]
        y = d["Y"][nn.dataset_row.values].astype(np.float64); td, tm = nn.t_decl.values, nn.t_max.values
        LS = stitch(LA, LB, td, tm)
        after = np.arange(180)[None, :] >= td[:, None]
        mS, mA, mK = mape_ev(LS, y), mape_ev(LA, y), mape_ev(LK, y)
        d1 = hboot_paired(mS - mA, a.n_boot)
        fam.append((m, d1))
        rows_all.append(dict(model=m, set="outside the rule, next declaration", n=len(nn), comparison="stitched - single (180 min)", MAPE4_a=mS.mean(),
                             MAPE4_b=mA.mean(), d=d1[0], lo=d1[1], hi=d1[2], p=d1[3]))
        da = hboot_paired(mape_ev(LS, y, after) - mape_ev(LA, y, after), a.n_boot)
        rows_all.append(dict(model=m, set="outside the rule, next declaration", n=len(nn), comparison="stitched - single (minutes from t_decl)",
                             MAPE4_a=mape_ev(LS, y, after).mean(), MAPE4_b=mape_ev(LA, y, after).mean(), d=da[0], lo=da[1], hi=da[2], p=da[3]))
        for lab, k in (("t_decl < 60 min", td < 60), ("t_decl >= 60 min", td >= 60)):          # strata fixed before the run
            if k.sum() >= 5:
                ds = hboot_paired((mS - mA)[:, k], a.n_boot)
                rows_all.append(dict(model=m, set=f"outside the rule, next declaration, {lab}", n=int(k.sum()), comparison="stitched - single (180 min)",
                                     MAPE4_a=mS[:, k].mean(), MAPE4_b=mA[:, k].mean(), d=ds[0], lo=ds[1], hi=ds[2], p=ds[3]))
        lyb = np.log10(y[:, :, 0])
        bias = lambda L: float(((L.mean(0)[:, :, 0] - lyb) * after).sum() / after.sum())            # noqa: E731
        rows_all.append(dict(model=m, set="outside the rule, next declaration", n=len(nn), comparison="mean log10 bias 0.1-0.8 nm from t_decl: stitched, single",
                             MAPE4_a=bias(LS), MAPE4_b=bias(LA)))
        dk = hboot_indep(mS, mK, a.n_boot)
        rows_all.append(dict(model=m, set="outside the rule, next declaration", n=len(nn), comparison="stitched (operational) - Kim et al. setting (FISM2 input, single)",
                             MAPE4_a=mS.mean(), MAPE4_b=mK.mean(), d=dk[0], lo=dk[1], hi=dk[2], p=dk[3]))
        dka = hboot_indep(mA, mK, a.n_boot)
        rows_all.append(dict(model=m, set="outside the rule, next declaration", n=len(nn), comparison="single (operational) - Kim et al. setting",
                             MAPE4_a=mA.mean(), MAPE4_b=mK.mean(), d=dka[0], lo=dka[1], hi=dka[2], p=dka[3]))
        # coverage of the 90 % interval, 0.1-0.8 nm
        loA, hiA = conf_norm(Lv, yv, LA); loB, hiB = conf_norm(Lv, yv, LB)
        loS, hiS = stitch(loA[None], loB[None], td, tm)[0], stitch(hiA[None], hiB[None], td, tm)[0]
        ly = np.log10(y)
        insA = ((ly >= loA) & (ly <= hiA))[:, :, 0]; insS = ((ly >= loS) & (ly <= hiS))[:, :, 0]
        rows_all.append(dict(model=m, set="outside the rule, next declaration", n=len(nn), comparison="coverage 0.1-0.8 nm: stitched, single",
                             MAPE4_a=float(insS.mean()), MAPE4_b=float(insA.mean())))
        # absorption over Korea, daytime flares (zenith angle at the peak < 90 deg)
        pk = pd.to_datetime(pd.Series(d["peak"][nn.dataset_row.values].astype(str))).values
        eS, eA, eK = 10 ** LS.mean(0)[:, :, 0], 10 ** LA.mean(0)[:, :, 0], 10 ** LK.mean(0)[:, :, 0]
        ab = []
        for i in range(len(nn)):
            at, z = event_absorption(y[i, :, 0], pk[i])
            if z[0] >= 90:
                continue
            dm = z < 90
            ab.append([np.abs(event_absorption(e[i], pk[i])[0][dm] - at[dm]).mean() for e in (eS, eA, eK)])
        ab = np.array(ab)
        rows_all.append(dict(model=m, set="outside the rule, next declaration, daytime", n=len(ab), comparison="10 MHz absorption MAE (dB): stitched, single, Kim setting",
                             MAPE4_a=float(ab[:, 0].mean()), MAPE4_b=float(ab[:, 1].mean()), d=float(ab[:, 2].mean())))
        # test flares with a next declaration (descriptive)
        nt = N[N.kind == "test"]
        if len(nt):
            rowL = {int(d["test_k"][i]): int(i) for i in np.where(d["is_test"])[0]}
            inv = {v: k for k, v in rowL.items()}
            LT = stack(R, a.exp, "oofL", m)
            kk = [inv[int(r)] for r in nt.dataset_row]
            LAt, LBt = LT[:, kk], LB_all[:, nt.index.values]
            okt = np.isfinite(LAt).all((0, 2, 3)) & np.isfinite(LBt).all((0, 2, 3))
            if okt.any():
                yt = d["Y"][nt.dataset_row.values[okt]].astype(np.float64)
                LSt = stitch(LAt[:, okt], LBt[:, okt], nt.t_decl.values[okt], nt.t_max.values[okt])
                rows_all.append(dict(model=m, set="test flares, next declaration", n=int(okt.sum()), comparison="stitched - single (180 min)",
                                     MAPE4_a=mape_ev(LSt, yt).mean(), MAPE4_b=mape_ev(LAt[:, okt], yt).mean(), d=float((mape_ev(LSt, yt) - mape_ev(LAt[:, okt], yt)).mean())))
        # reproducibility of the single forecasts against P8
        E8 = pd.read_csv(R / a.p8_exp / "extra_rows.csv"); pos8 = {int(r): i for i, r in enumerate(E8.dataset_row)}
        both = [r for r in E.dataset_row if int(r) in pos8]
        yb = d["Y"][np.array(both)].astype(np.float64)
        m_new = mape_ev(LA_all[:, [posE[int(r)] for r in both]], yb).mean(0); m_old = mape_ev(L8[:, [pos8[int(r)] for r in both]], yb).mean(0)
        rows_all.append(dict(model=m, set="all flares outside the rule", n=len(both), comparison="reproducibility: this run - P8 (seed-mean MAPE4)",
                             MAPE4_a=float(m_new.mean()), MAPE4_b=float(m_old.mean()), d=float(m_new.mean() - m_old.mean())))
        for i in range(len(nn)):
            ev_rows.append(dict(model=m, dataset_row=int(nn.dataset_row.values[i]), event=str(nn.event.values[i]), t_decl=int(td[i]), t_max=int(tm[i]),
                                MAPE4_stitched=float(mS[:, i].mean()), MAPE4_single=float(mA[:, i].mean()), MAPE4_kim=float(mK[:, i].mean())))
    adj = holm([f[1][3] for f in fam])
    for (m, _), pa in zip(fam, adj):
        for r in rows_all:
            if r["model"] == m and r["comparison"] == "stitched - single (180 min)" and r["set"] == "outside the rule, next declaration":
                r["p_holm"] = float(pa)
    T = pd.DataFrame(rows_all); T.to_csv(OUT / "paper1_p13_stitch.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(OUT / "paper1_p13_stitch_events.csv", index=False)
    pd.set_option("display.width", 220); print(T.round(4).to_string(index=False))
    ok = all(f[1][0] < 0 for f in fam) and all(p < 0.05 for p in adj)
    print("\nDECISION (rule fixed before the run): " + ("the new forecast at the next declaration REDUCES the 3-h error of consecutive flares"
          if ok else "no reduction shown by the pre-specified family - report the numbers as they are"))
    conv = os.environ.get("FISM_CONV_RMSE_DEX")
    if conv:
        print(f"converter validation RMSE (this process): {conv} dex")
    return 0


if __name__ == "__main__":
    sys.exit(main())
