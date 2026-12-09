"""Paper-1 stage B of P17 / P18 / P21 (designs: docs/decisions.md 2026-11-30), computed from the stage-A results (patch_v23).

    python notebooks/p23_forward_analysis.py --stage <unpacked p23_stageA_results> --events <events_latis.npz of the dataset>
           --ref-orig <fism2_repro results (P8)> --ref-ctx <fism2_repro_ctx results (P16)> --det-ref <dataset full_server> --out <dir>
           [--part p17|p18|p21|all]

Families (pre-registered): P17 A = OPIF - Kim setting, B = OPIF - OPIF before the context inputs (forward isolated flares with complete
windows, seed-mean MAPE4, hierarchical bootstrap with seeds resampled independently, Holm over 2 each); P18 = single-input arm - both
(VALIDATION flares, Holm over 4); P21 = tuned - OPIF on the forward flares (Holm over 2). Everything else is descriptive.
The pool (src/data/pool.py, no training) gives the validation targets; the forward targets come from events_forward.npz.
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
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "notebooks"))
from stitch_analysis import conf_norm, hboot_indep, holm, mape_ev  # noqa: E402

MODELS = ("GRU-z", "FCN-z")
BANDS = ("0.1-0.8 nm", "9.0-9.9 nm", "13.0-13.9 nm", "30.0-30.9 nm")


def stack(d, pre, m):
    fs = sorted(glob.glob(f"{d}/{pre}_{m}_s*.npy"))
    if len(fs) != 5:
        raise SystemExit(f"{d}: expected 5 seeds of {pre}_{m}, found {len(fs)}")
    return np.stack([np.load(f).astype(np.float64) for f in fs])


def fwd(d, m, n_rows):
    """(5, n_rows, 180, 4) log10 forecasts indexed by the row of events_forward.npz (NaN where the arm has no input window)."""
    fr = pd.read_csv(f"{d}/forward_rows.csv")
    A = stack(d, "oofF", m)
    out = np.full((5, n_rows, 180, 4), np.nan)
    out[:, fr.forward_row.values] = A
    return out


def val(d, m):
    vs = [np.load(f) for f in sorted(glob.glob(f"{d}/val_{m}_s*.npz"))]
    assert len(vs) == 5 and all(np.array_equal(v["idx"], vs[0]["idx"]) for v in vs)
    return vs[0]["idx"], np.stack([v["pred_log"].astype(np.float64) for v in vs])


def ok_rows(L):
    return np.isfinite(L).all((0, 2, 3))


def parts(L, y):
    e = L.mean(0) - np.log10(y); es = e - e.mean(1, keepdims=True)
    return 100 * np.abs(10 ** e - 1).mean(), 100 * np.abs(10 ** es - 1).mean()


def ens_mape_band(L, y):
    return 100 * (np.abs(10 ** L.mean(0) - y) / y).mean(1).mean(0)          # (4,)


def coverage(lo, hi, ly):
    c = (lo <= ly) & (ly <= hi)                                              # (n, 180, 4)
    return c


def fboot_mean(v, B=4000, seed=7):
    rng = np.random.default_rng(seed); n = len(v)
    W = rng.multinomial(n, np.full(n, 1 / n), size=B) / n
    return np.percentile(W @ v, [2.5, 97.5])


def fboot_diff(a, b, B=4000, seed=8):
    lo, hi = fboot_mean(a - b, B, seed)
    return float((a - b).mean()), float(lo), float(hi)


def pool_targets(events, inp):
    """Validation pool indices and targets (Y) from the pool with the given input variant (no training)."""
    os.environ.update(FISM_PROTOCOL="full", FISM_EVENTS=str(events), FISM_INPUT=inp, FISM_EXCLUDE_NEAR_TEST_H="0", FISM_ISSUE_DELAY="0",
                      FISM_PREDICT_EXTRA="0", FISM_PREDICT_OPS="0", FISM_PREDICT_NEXT="0", FISM_PREDICT_FORWARD="0", FISM_SPLIT_LIKE_GOES="0")
    from src.data import pool
    pool.load_full.cache_clear()
    X, Y, names, meta, tr, va, te, te_latis = pool.load_full()
    return va, Y


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True); ap.add_argument("--events", required=True)
    ap.add_argument("--ref-orig", required=True); ap.add_argument("--ref-ctx", required=True); ap.add_argument("--det-ref", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--part", default="all"); ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    S = Path(a.stage); Ro, Rc = S / "fism2_repro/results", S / "fism2_repro_ctx/results"
    F = np.load(S / "fism2_repro/data/processed/events_forward.npz", allow_pickle=False)
    Y, sel, cls, sat = F["Y"].astype(np.float64), F["selected"].astype(bool), F["cls"].astype(str), F["goes_sat"]
    peak = pd.to_datetime(pd.Series(F["peak"].astype(str))).values
    n = len(Y); isX = np.char.startswith(cls.astype(str), "X")
    ARM = {"Kim setting": Ro / "p2_zscore_full_fwd_p17", "before context": Ro / "p2_zscore_full_in-goes_convnn_fwd_p17",
           "OPIF": Rc / "p2_zscore_full_in-goes_convnn_fwd_p17", "FISM2 input + context": Rc / "p2_zscore_full_fwd_p17",
           "F10.7 only": Rc / "p2_zscore_full_in-goes_convnn_fwd_p18f107", "24-h background only": Rc / "p2_zscore_full_in-goes_convnn_fwd_p18bg"}
    INP = {"Kim setting": "default", "FISM2 input + context": "default"}            # all others: GOES (+ converter)
    # rebuilt test flares (same construction as p16_posthoc.py)
    d = np.load(a.events, allow_pickle=False)
    rowL = np.full(96, -1)
    for i in np.where(d["is_test"])[0]:
        k = int(d["test_k"][i])
        if 0 <= k < 96:
            rowL[k] = i
    yL = np.full((96, 180, 4), np.nan); yL[rowL >= 0] = d["Y"][rowL[rowL >= 0]]
    xb = d["X_goes_b"].astype(float)
    okL = np.array([r >= 0 and np.all(np.isfinite(xb[r]) & (xb[r] > 0)) and np.all(np.isfinite(yL[k]) & (yL[k] > 0)) for k, r in enumerate(rowL)])
    rows, fam = [], []

    def add(**kw):
        rows.append(kw)

    if a.part in ("p17", "all"):
        # ---- 0. reproduction: seed-mean MAPE4 of the rebuilt test flares vs the earlier runs (criterion 0.01 pt)
        REF = {"Kim setting": f"{a.ref_orig}/p2_zscore_full_p8", "before context": f"{a.ref_orig}/p2_zscore_full_in-goes_convnn_p8",
               "OPIF": f"{a.ref_ctx}/p2_zscore_full_in-goes_convnn_p8", "FISM2 input + context": f"{a.ref_ctx}/p2_zscore_full_p8"}
        for arm, ref in REF.items():
            for m in MODELS:
                A, R = stack(ARM[arm], "oofL", m), stack(ref, "oofL", m)
                k = okL & ok_rows(A) & ok_rows(R)
                ma, mr = mape_ev(A[:, k], yL[k]).mean(), mape_ev(R[:, k], yL[k]).mean()
                add(part="P17 reproduction", model=m, set=f"rebuilt test ({k.sum()})", comparison=f"{arm}: forward run - earlier run ({Path(ref).name})",
                    a=ma, b=mr, d=ma - mr, family="", note="criterion |d| < 0.01 pt: " + ("met" if abs(ma - mr) < 0.01 else "NOT met"))
        L = {arm: {m: fwd(ARM[arm], m, n) for m in MODELS} for arm in ("Kim setting", "before context", "OPIF", "FISM2 input + context")}
        # ---- families A and B
        for famname, other in (("A", "Kim setting"), ("B", "before context")):
            ps, idx = [], []
            for m in MODELS:
                k = sel & ok_rows(L["OPIF"][m]) & ok_rows(L[other][m])
                A, Bm = mape_ev(L["OPIF"][m][:, k], Y[k]), mape_ev(L[other][m][:, k], Y[k])
                r = hboot_indep(A, Bm, a.n_boot)
                ps.append(r[3]); idx.append(len(rows))
                add(part=f"P17 family {famname}", model=m, set=f"forward isolated ({k.sum()})", comparison=f"OPIF - {other} (seed-mean MAPE4)",
                    a=A.mean(), b=Bm.mean(), d=r[0], lo=r[1], hi=r[2], p=r[3], family=famname)
            h = holm(ps)
            for j, i in enumerate(idx):
                rows[i]["p_holm"] = h[j]
            dd = [rows[i] for i in idx]
            if famname == "A":
                st = []
                if all(r_["hi"] < 0.5 for r_ in dd):
                    st.append("not worse by more than 0.5 pt")
                if all(r_["d"] < 0 for r_ in dd) and all(r_["p_holm"] < 0.05 for r_ in dd):
                    st.append("better")
                fam.append(("P17 family A (OPIF - Kim setting)", "; ".join(st) or "neither statement"))
            else:
                ok = all(r_["d"] < 0 for r_ in dd) and all(r_["p_holm"] < 0.05 for r_ in dd)
                fam.append(("P17 family B (OPIF - before context)", "replicated" if ok else "not replicated"))
        # ---- descriptive: secondary arm, ensembles per band, level / shape, coverage, X class, outside the rule, satellites, absorption
        for m in MODELS:
            k = sel & np.all([ok_rows(L[x][m]) for x in L], axis=0)
            A, K = mape_ev(L["FISM2 input + context"][m][:, k], Y[k]), mape_ev(L["Kim setting"][m][:, k], Y[k])
            r = hboot_indep(A, K, a.n_boot)
            add(part="P17 descriptive", model=m, set=f"forward isolated, all arms ({k.sum()})", comparison="FISM2 input + context - Kim setting",
                a=A.mean(), b=K.mean(), d=r[0], lo=r[1], hi=r[2], p=r[3])
            for arm in L:
                e = ens_mape_band(L[arm][m][:, k], Y[k]); t, s = parts(L[arm][m][:, k], Y[k])
                add(part="P17 descriptive", model=m, set=f"forward isolated, all arms ({k.sum()})", comparison=f"{arm}: 5-seed ensemble MAPE4 / per band / level removed",
                    a=float(e.mean()), b=s, **{f"band_{j}": float(e[j]) for j in range(4)}, note=f"total {t:.2f}, level removed {s:.2f}")
        # coverage with the paper's conf-norm intervals calibrated on each arm's own validation flares
        VT = {inp: pool_targets(a.events, "goes_b" if inp == "goes" else "default") for inp in ("goes", "default")}
        for arm in L:
            inp = INP.get(arm, "goes"); va, YP = VT[inp]
            for m in MODELS:
                vi, Lv = val(ARM[arm], m)
                assert np.array_equal(np.sort(vi), np.sort(va)), f"{arm}: validation rows differ from the pool"
                yv = np.log10(YP[vi])
                for lab, k in (("forward isolated", sel & ok_rows(L[arm][m])), ("forward X class (all)", isX & ok_rows(L[arm][m])),
                               ("forward outside the rule", ~sel & ok_rows(L[arm][m])), ("rebuilt test", None)):
                    if k is None:
                        LT = stack(ARM[arm], "oofL", m); kk = okL & ok_rows(LT); lo, hi = conf_norm(Lv, yv, LT[:, kk]); ly = np.log10(yL[kk])
                    else:
                        kk = k; lo, hi = conf_norm(Lv, yv, L[arm][m][:, k]); ly = np.log10(Y[k])
                    c = coverage(lo, hi, ly)
                    pf0, pf4 = c[:, :, 0].mean(1), c.mean((1, 2))
                    ci0, ci4 = fboot_mean(pf0), fboot_mean(pf4)
                    add(part="P17 coverage", model=m, set=f"{lab} ({int(np.sum(kk))})", comparison=f"{arm}: 90 % interval coverage, 0.1-0.8 nm / four bands",
                        a=float(pf0.mean()), lo=float(ci0[0]), hi=float(ci0[1]), b=float(pf4.mean()), note=f"four bands [{ci4[0]:.3f}, {ci4[1]:.3f}]")
        for m in MODELS:
            k = ~sel & ok_rows(L["OPIF"][m]) & ok_rows(L["Kim setting"][m])
            A, K = mape_ev(L["OPIF"][m][:, k], Y[k]), mape_ev(L["Kim setting"][m][:, k], Y[k]); r = hboot_indep(A, K, a.n_boot)
            add(part="P17 descriptive", model=m, set=f"forward outside the rule, single forecast ({k.sum()})", comparison="OPIF - Kim setting",
                a=A.mean(), b=K.mean(), d=r[0], lo=r[1], hi=r[2], p=r[3])
            k = sel & ok_rows(L["OPIF"][m]) & ok_rows(L["Kim setting"][m])
            for s_ in np.unique(sat[k]):
                kk = k & (sat == s_)
                A, K = mape_ev(L["OPIF"][m][:, kk], Y[kk]), mape_ev(L["Kim setting"][m][:, kk], Y[kk]); r = hboot_indep(A, K, 4000)
                add(part="P17 descriptive", model=m, set=f"forward isolated, GOES-{s_} ({kk.sum()})", comparison="OPIF - Kim setting",
                    a=A.mean(), b=K.mean(), d=r[0], lo=r[1], hi=r[2], p=r[3])
            kk = k & isX
            A, K = mape_ev(L["OPIF"][m][:, kk], Y[kk]), mape_ev(L["Kim setting"][m][:, kk], Y[kk]); r = hboot_indep(A, K, 4000)
            add(part="P17 descriptive", model=m, set=f"forward isolated X class ({kk.sum()})", comparison="OPIF - Kim setting", a=A.mean(), b=K.mean(),
                d=r[0], lo=r[1], hi=r[2], p=r[3])
            from src.eval.drap import event_absorption
            ab = []
            eO, eK = 10 ** L["OPIF"][m].mean(0)[:, :, 0], 10 ** L["Kim setting"][m].mean(0)[:, :, 0]
            for i in np.where(k)[0]:
                at, z = event_absorption(Y[i, :, 0], peak[i])
                if z[0] >= 90:
                    continue
                dm = z < 90
                ab.append([np.abs(event_absorption(e[i], peak[i])[0][dm] - at[dm]).mean() for e in (eO, eK)])
            ab = np.array(ab); dd = fboot_diff(ab[:, 0], ab[:, 1])
            add(part="P17 descriptive", model=m, set=f"forward isolated, daytime at the peak ({len(ab)})", comparison="10 MHz absorption MAE over Korea (dB): OPIF - Kim setting",
                a=float(ab[:, 0].mean()), b=float(ab[:, 1].mean()), d=dd[0], lo=dd[1], hi=dd[2])
        # detector on the forward flares vs the dataset (k = 2, raw stream; descriptive)
        E = pd.read_csv(S / "fism2_repro/results/full_server_fwd/peak_detector_events_v3.csv")
        E["selected"] = F["selected"][E["row"].values]
        D0 = pd.read_csv(f"{a.det_ref}/peak_detector_events_v3.csv")
        D0["selected"] = d["selected"][D0["row"].values].astype(bool) | D0["is_test"].astype(bool)
        for lab, T in (("dataset isolated + test", D0[D0.selected]), ("forward isolated", E[E.selected]), ("forward all", E)):
            own = T["own_raw_k2"]
            add(part="P17 detector", model="-", set=f"{lab} ({len(T)})", comparison="k = 2: own maximum declared / on time (<= 4 min) / median latency",
                a=float(own.notna().mean()), b=float(((own >= 0) & (own <= 4)).mean()), d=float(own.median()))
    if a.part in ("p18", "all"):
        va, YP = pool_targets(a.events, "goes_b")
        Lt = {arm: {m: stack(ARM[arm], "oofL", m) for m in MODELS} for arm in ("OPIF", "F10.7 only", "24-h background only", "before context")}
        Lf = {arm: {m: fwd(ARM[arm], m, n) for m in MODELS} for arm in Lt}
        ps, idx = [], []
        for arm in ("F10.7 only", "24-h background only", "before context"):
            for m in MODELS:
                vi, Lv = val(ARM[arm], m); vb, Lb = val(ARM["OPIF"], m)
                assert np.array_equal(vi, vb)
                yv = YP[vi]
                A, Bm = mape_ev(Lv, yv), mape_ev(Lb, yv); r = hboot_indep(A, Bm, a.n_boot)
                fam_ = arm != "before context"
                if fam_:
                    ps.append(r[3]); idx.append(len(rows))
                add(part="P18 primary" if fam_ else "P18 reference", model=m, set=f"validation ({len(vi)})", comparison=f"{arm} - both (seed-mean MAPE4)",
                    a=A.mean(), b=Bm.mean(), d=r[0], lo=r[1], hi=r[2], p=r[3], family="P18" if fam_ else "")
                for lab, LL, yy, kk in (("rebuilt test", Lt, yL, okL), ("forward isolated", Lf, Y, sel)):
                    k = kk & ok_rows(LL[arm][m]) & ok_rows(LL["OPIF"][m])
                    A2, B2 = mape_ev(LL[arm][m][:, k], yy[k]), mape_ev(LL["OPIF"][m][:, k], yy[k]); r2 = hboot_indep(A2, B2, 4000)
                    add(part="P18 descriptive", model=m, set=f"{lab} ({k.sum()})", comparison=f"{arm} - both", a=A2.mean(), b=B2.mean(), d=r2[0], lo=r2[1], hi=r2[2], p=r2[3])
        h = holm(ps)
        for j, i in enumerate(idx):
            rows[i]["p_holm"] = h[j]
        for arm in ("F10.7 only", "24-h background only"):
            dd = [r_ for r_ in rows if r_.get("family") == "P18" and r_["comparison"].startswith(arm)]
            other = "the 24-h background" if arm == "F10.7 only" else "F10.7"
            carries = all(abs(r_["d"]) < 0.3 for r_ in dd)
            fam.append((f"P18: dropping {other} (arm '{arm}') changes validation MAPE4 by", ", ".join(f"{r_['model']} {r_['d']:+.2f}" for r_ in dd)
                        + (f" -> '{arm.split(' only')[0]}' carries the gain (< 0.3 pt for both)" if carries else " -> not < 0.3 pt for both")))
    if a.part in ("p21", "all"):
        T = {"GRU-z": Rc / "p21_optuna_ctx_gru", "FCN-z": Rc / "p21_optuna_ctx_fcn"}
        ps, idx = [], []
        for m in MODELS:
            Lo = fwd(ARM["OPIF"], m, n); Lu = fwd(T[m], f"{m}-optuna", n)
            k = sel & ok_rows(Lo) & ok_rows(Lu)
            A, Bm = mape_ev(Lu[:, k], Y[k]), mape_ev(Lo[:, k], Y[k]); r = hboot_indep(A, Bm, a.n_boot)
            ps.append(r[3]); idx.append(len(rows))
            add(part="P21 forward", model=m, set=f"forward isolated ({k.sum()})", comparison="tuned with context - OPIF (seed-mean MAPE4)",
                a=A.mean(), b=Bm.mean(), d=r[0], lo=r[1], hi=r[2], p=r[3], family="P21")
            LTu, LTo = stack(T[m], "oofL", f"{m}-optuna"), stack(ARM["OPIF"], "oofL", m)
            k = okL & ok_rows(LTu) & ok_rows(LTo)
            A, Bm = mape_ev(LTu[:, k], yL[k]), mape_ev(LTo[:, k], yL[k]); r = hboot_indep(A, Bm, a.n_boot)
            add(part="P21 test", model=m, set=f"rebuilt test ({k.sum()})", comparison="tuned with context - OPIF", a=A.mean(), b=Bm.mean(),
                d=r[0], lo=r[1], hi=r[2], p=r[3])
        h = holm(ps)
        for j, i in enumerate(idx):
            rows[i]["p_holm"] = h[j]
    T_ = pd.DataFrame(rows)
    T_.to_csv(out / f"p23_stageB_{a.part}.csv", index=False)
    with pd.option_context("display.width", 260, "display.max_rows", 400, "display.max_colwidth", 80):
        cols = [c for c in ["part", "model", "set", "comparison", "a", "b", "d", "lo", "hi", "p", "p_holm", "note"] if c in T_.columns]
        print(T_[cols].round(4).to_string(index=False))
    for k_, v_ in fam:
        print(f"{k_}: {v_}")
    pd.DataFrame(fam, columns=["question", "answer"]).to_csv(out / f"p23_stageB_{a.part}_decisions.csv", index=False)


if __name__ == "__main__":
    main()
