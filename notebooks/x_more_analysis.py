"""More experiments after X1-X5 (design: docs/decisions_append_x26.md, fixed before the runs). No training here.

    python notebooks/x_more_analysis.py --orig <fism2_repro> --ctx <fism2_repro_ctx> --out <dir> [--part x2c x8 x9 x10]

  x2c  the central comparison scored against the GOES XRS-B observation (0.1-0.8 nm): OPIF vs the models of Kim et al. driven
       by GOES XRS-B. Families X2-C (MAPE) and X2-D (10 MHz absorption), forward isolated flares.
  x8   90 % intervals of the 0.1-0.8 nm forecast, X-class coverage: the three variants of notebooks/split_conformal_full.py
       (--cond none / peak / class) in two frames - calibrated on the validation flares only (frame 1), and re-calibrated with
       the forward flares of 2023-04..2024-12 and evaluated on 2025-01..2026-10 (frame 2, adoption rule) -> x8_decision.json.
       Also the coverage against the observation (the part of X2 that patch_v24 left out).
  x9   reported only: where the difference "OPIF - Kim et al. model with GOES input" comes from (band, lead time, flare class,
       the steps input pipeline / context inputs, median and share of flares, the most influential flare) and the error per
       minute of lead time of every arm (x9_lead_curves.csv, for a figure).
  x10  attribution: the models of Kim et al. with GOES input AND the two context inputs of OPIF (run in fism2_repro_ctx on the
       merged events file, tag x10; control without the context inputs, tag x10c). Families X10-A (forward isolated) and
       X10-B (rebuilt test).
The tables have the columns of notebooks/x_extra_analysis.py; *_decisions.csv holds the sentences fixed in the design.
A part whose inputs are missing is skipped with a message; a part that fails does not stop the others (exit code 1).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "notebooks")); sys.path.insert(0, str(ROOT / "scripts/download"))
import x_extra_analysis as XA  # noqa: E402
from stitch_analysis import conf_norm, holm, mape_ev  # noqa: E402
from x_extra_analysis import ARCHS, MODELS, PAPER, Skip, Table, absorption_err, cmp_indep, fboot, finite, mape0, s_sat  # noqa: E402

BANDS = ("0.1-0.8 nm", "9.0-9.9 nm", "13.0-13.9 nm", "30.0-30.9 nm")
BL = [slice(i * 30, (i + 1) * 30) for i in range(6)]
LEADS = (("minutes 0-29", 0, 30), ("minutes 30-89", 30, 90), ("minutes 90-179", 90, 180))
SPLIT = np.datetime64("2025-01-01T00:00")     # frame 2 of X8: calibration before, evaluation from this instant on
POST = "reported only; not in a family"


# ---------------------------------------------------------------------------------------------------------------- helpers
def family3(T, name, idx, s_better, s_worse=None, margin=None, s_margin=None):
    """Holm within the family; the sentences fixed in the design (better / worse need every member, Holm p < 0.05)."""
    h = holm([T.rows[i]["p"] for i in idx])
    for j, i in enumerate(idx):
        T.rows[i]["p_holm"] = float(h[j]); T.rows[i]["family"] = name
    rr = [T.rows[i] for i in idx]; st = []; sig = all(r["p_holm"] < 0.05 for r in rr)
    if sig and all(r["d"] < 0 for r in rr):
        st.append(s_better)
    if s_worse and sig and all(r["d"] > 0 for r in rr):
        st.append(s_worse)
    if margin is not None and all(r["hi"] < margin for r in rr):
        st.append(s_margin)
    T.dec.append(dict(family=name, answer="; ".join(st) or "no statement holds", detail=" | ".join(
        f"{r['model']}: {r['d']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}], Holm p = {r['p_holm']:.4f}" for r in rr)))


def boot_stat(v, fn, B=4000, seed=17):
    """Statistic fn (rows -> value, applied along axis 1) of v (n,) with a 95 % interval from resampling the flares."""
    v = np.asarray(v, float); n = len(v)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed); out = fn(v[rng.integers(0, n, (B, n))])
    return float(fn(v[None])[0]), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def cls_value(c):
    """'M2.1' -> 2.1e-5 (W m-2), 'X1.3' -> 1.3e-4; unknown letters -> NaN."""
    c = str(c).strip()
    try:
        return float(c[1:]) * {"A": 1e-8, "B": 1e-7, "C": 1e-6, "M": 1e-5, "X": 1e-4}[c[0]]
    except (KeyError, ValueError, IndexError):
        return float("nan")


def win_mask(n, t0, t1):
    m = np.zeros((n, 180), bool); m[:, t0:t1] = True
    return m


def pool_all(events):
    """Inputs, targets, validation indices, satellites and the X-class flag of every pool row (GOES XRS-B input; no training)."""
    os.environ.update(FISM_PROTOCOL="full", FISM_EVENTS=str(events), FISM_INPUT="goes_b", FISM_EXCLUDE_NEAR_TEST_H="0", FISM_ISSUE_DELAY="0",
                      FISM_PREDICT_EXTRA="0", FISM_PREDICT_OPS="0", FISM_PREDICT_NEXT="0", FISM_PREDICT_FORWARD="0", FISM_SPLIT_LIKE_GOES="0")
    from src.data import pool
    pool.load_full.cache_clear()
    X, Y, names, meta, tr, va, te, te_latis = pool.load_full()
    d = np.load(events, allow_pickle=False)
    sat_by_peak = dict(zip(pd.to_datetime(pd.Series(d["peak"].astype(str))).dt.floor("min"), d["goes_sat"].astype(int)))
    sat = np.array([sat_by_peak.get(pd.Timestamp(t).floor("min"), -1) for t in meta["peak_time"].values])
    return dict(X=np.asarray(X, float), Y=np.asarray(Y, float), va=np.asarray(va), sat=sat, is_x=meta["is_x"].values.astype(bool))


# ---------------------------------------------------------------------------------------------------------------- X2-C / X2-D
def part_x2c(D, out, nb):
    T = Table(); O = D.obsF(); okO = np.isfinite(O).all(1); Y0 = D.YF[:, :, 0]; iC, iD = [], []
    for m in MODELS:
        pm = PAPER[m]; Lo, Lp = D.fwd("OPIF", m)[..., 0], D.fwd("PAPER-GOES", pm)[..., 0]
        base = okO & finite(Lo) & finite(Lp); k = D.selF & base
        A, B = mape0(Lo[:, k], O[k]), mape0(Lp[:, k], O[k])
        iC.append(cmp_indep(T, "X2-C", m, "forward isolated, complete observation", f"OPIF - Kim et al. model ({pm}) with GOES input, 0.1-0.8 nm MAPE against the GOES observation", A, B, nb))
        d = A.mean(0) - B.mean(0); md = boot_stat(d, lambda x: np.median(x, 1)); wr = boot_stat((d < 0).astype(float), lambda x: x.mean(1))
        T.rows[iC[-1]]["note"] = f"median of the per-flare difference {md[0]:+.2f} [{md[1]:+.2f}, {md[2]:+.2f}] pt; OPIF more accurate in {100 * wr[0]:.1f} % [{100 * wr[1]:.1f}, {100 * wr[2]:.1f}] of the flares"
        eo, idx = absorption_err(10 ** Lo[:, k].mean(0), O[k], D.peakF[k]); ep, _ = absorption_err(10 ** Lp[:, k].mean(0), O[k], D.peakF[k])
        r = fboot(eo - ep)
        iD.append(T.add(part="X2-D", model=m, set=f"forward isolated, daytime ({len(idx)})", comparison=f"OPIF - Kim et al. model ({pm}) with GOES input, 10 MHz absorption MAE (dB), truth from the GOES observation",
                        a=float(eo.mean()) if len(eo) else float("nan"), b=float(ep.mean()) if len(ep) else float("nan"), d=r[0], lo=r[1], hi=r[2], p=r[3]))
        sets = {"forward isolated": k, "forward isolated, no defect (rule D)": k & ~D.defF, "forward isolated, FISM2 lacks the flare": k & D.defF,
                "forward outside the rule": ~D.selF & base, "forward isolated, X class": k & D.isXF}
        for sn, kk in sets.items():
            if not kk.any():
                continue
            for arm, L in (("OPIF", Lo), (f"Kim et al. model ({pm}) with GOES input", Lp)):
                e = L[:, kk].mean(0) - np.log10(O[kk])
                T.add(part="X2 reported", model=m, set=f"{sn} ({kk.sum()})", comparison=f"{arm}: 0.1-0.8 nm MAPE vs observation / vs FISM2; bias vs observation (dex)",
                      a=float(mape0(L[:, kk], O[kk]).mean()), b=float(mape0(L[:, kk], Y0[kk]).mean()), d=float(e.mean()),
                      note=f"MAPE vs observation minutes 0-29 {mape0(L[:, kk, :30], O[kk, :30]).mean():.1f}, 30-179 {mape0(L[:, kk, 30:], O[kk, 30:]).mean():.1f}; bias minutes 0-9 {e[:, :10].mean():+.3f}")
            if sn != "forward isolated":
                cmp_indep(T, "X2 reported", m, sn, f"OPIF - Kim et al. model ({pm}) with GOES input, 0.1-0.8 nm MAPE against the GOES observation", mape0(Lo[:, kk], O[kk]), mape0(Lp[:, kk], O[kk]), nb)
        try:                                                        # rebuilt test flares, by satellite generation
            OL = D.obsL(); To, Tp = D.test("OPIF", m)[..., 0], D.test("PAPER-GOES", pm)[..., 0]
            for lab, g in (("GOES 8-15", (D.satL > 0) & (D.satL <= 15)), ("GOES 16-18", D.satL >= 16)):
                kt = D.okL & g & np.isfinite(OL).all(1) & finite(To) & finite(Tp)
                if kt.any():
                    cmp_indep(T, "X2 reported", m, f"rebuilt test, {lab}, complete observation", f"OPIF - Kim et al. model ({pm}) with GOES input, 0.1-0.8 nm MAPE against the GOES observation",
                              mape0(To[:, kt], OL[kt]), mape0(Tp[:, kt], OL[kt]), nb)
        except Skip as e:
            print(f"[x2c] test flares skipped ({e})")
    for arm, names in (("PAPER-GOES", ARCHS), ("PAPER-FISM", ARCHS), ("NOCTX", MODELS), ("KIM", MODELS), ("OPIF", MODELS)):   # every arm on one set
        for nm in names:
            try:
                L = D.fwd(arm, nm)[..., 0]
            except Skip as e:
                print(f"[x2c] {arm} {nm}: skipped ({e})"); continue
            kk = D.selF & okO & finite(L); A = mape0(L[:, kk], O[kk]); md = boot_stat(A.mean(0), lambda x: np.median(x, 1))
            T.add(part="X2 reported", model=nm, set=f"forward isolated, complete observation ({kk.sum()})", comparison=f"{arm}: 0.1-0.8 nm MAPE vs observation (mean) / vs FISM2; median over flares vs observation",
                  a=float(A.mean()), b=float(mape0(L[:, kk], Y0[kk]).mean()), d=md[0], lo=md[1], hi=md[2])
    family3(T, "X2-C (0.1-0.8 nm MAPE vs observation, OPIF vs Kim et al. models with GOES input, forward isolated)", iC,
            "against the observation OPIF is more accurate in 0.1-0.8 nm than the Kim et al. models driven by the real-time input",
            "against the observation the Kim et al. models driven by the real-time input are more accurate in 0.1-0.8 nm than OPIF", 1.0, "OPIF is not worse by more than 1.0 pt")
    family3(T, "X2-D (absorption MAE vs observation, OPIF vs Kim et al. models with GOES input, forward isolated daytime)", iD,
            "against the observation OPIF has the smaller absorption error than the Kim et al. models driven by the real-time input",
            "against the observation the Kim et al. models driven by the real-time input have the smaller absorption error", 0.01, "OPIF is not worse by more than 0.01 dB")
    T.save(out, "x2c_obs_paper")


# ---------------------------------------------------------------------------------------------------------------- X8
def cq(r, level=0.9):
    r = np.sort(np.asarray(r, float).ravel()); n = len(r)
    return r[min(n, int(math.ceil((n + 1) * level))) - 1]


def conf_groups(Lc, yc, gc, Lt, gt, level=0.9, min_group=8):
    """'conf-norm' split-conformal bounds with conditional quantiles, as notebooks/split_conformal_full.py: per band, 30-min
    block and group; a group with fewer than min_group calibration flares uses all calibration flares.
    Lc (S, nc, 180, 4) / yc (nc, 180, 4) calibration forecasts and log10 targets, gc (nc,) groups; Lt (S, nt, 180, 4), gt (nt,)."""
    mu_c, sd_c = Lc.mean(0), Lc.std(0); res = np.abs(yc - mu_c); mu_t, sd_t = Lt.mean(0), Lt.std(0)
    lo, hi = np.full(mu_t.shape, np.nan), np.full(mu_t.shape, np.nan)
    for b in range(4):
        rb, sc, st, mt_, lob, hib = res[:, :, b], sd_c[:, :, b], sd_t[:, :, b], mu_t[:, :, b], lo[:, :, b], hi[:, :, b]
        for bl in BL:
            for g in np.unique(gt):
                mc = gc == g
                if mc.sum() < min_group:
                    mc = np.ones(len(gc), bool)
                mt = gt == g
                s0 = np.median(sc[mc][:, bl]); q = cq(rb[mc][:, bl] / (sc[mc][:, bl] + s0), level)
                half = q * (st[mt][:, bl] + s0)
                lob[mt, bl] = mt_[mt][:, bl] - half; hib[mt, bl] = mt_[mt][:, bl] + half
    return lo, hi


def x8_groups(method, xc, isx_c, xt, isx_t):
    """Groups of the calibration and the evaluation flares for one method; the note says what was done."""
    if method == "peak":
        thr = float(np.median(xc))
        return (xc >= thr).astype(int), (xt >= thr).astype(int), f"split at log10 peak XRS-B = {thr:.3f} (median of the calibration flares)"
    if method == "class":
        nx = int(isx_c.sum())
        if nx < 8:
            return np.zeros(len(xc), int), np.zeros(len(xt), int), f"only {nx} X-class calibration flares - same as 'none'"
        return isx_c.astype(int), isx_t.astype(int), f"{nx} X-class calibration flares"
    return np.zeros(len(xc), int), np.zeros(len(xt), int), ""


def x8_add(T, part, method, m, lab, lo, hi, ly, obs=None, note=""):
    """One row: a = 0.1-0.8 nm coverage (lo, hi = its interval over flares), b = four-band coverage, d = mean width (dex)."""
    n = len(ly)
    if n == 0:
        T.add(part=part, model=m, set=f"{lab} (0)", comparison=f"{method}: 90 % interval, 0.1-0.8 nm coverage / four bands / mean width (dex)", note="no flares in this set")
        return float("nan"), float("nan")
    c = (lo <= ly) & (ly <= hi); c0 = c[:, :, 0].mean(1); w0 = float((hi - lo)[:, :, 0].mean()); r = fboot(c0); bits = [note] if note else []
    if obs is not None:
        ko = np.isfinite(obs).all(1)
        if ko.any():
            lob = np.log10(obs[ko]); co = ((lo[ko][:, :, 0] <= lob) & (lob <= hi[ko][:, :, 0])).mean(1)
            bits.append(f"coverage against the observation {co.mean():.3f} ({int(ko.sum())} flares)")
    T.add(part=part, model=m, set=f"{lab} ({n})", comparison=f"{method}: 90 % interval, 0.1-0.8 nm coverage / four bands / mean width (dex)",
          a=r[0], lo=r[1], hi=r[2], b=float(c.mean()), d=w0, note="; ".join(bits))
    return r[0], w0


def part_x8(D, out, nb):
    T = Table(); F = D.F; E = D.E
    P = pool_all(D.a.events or D.C / "data/processed/events_latis.npz"); va = P["va"]
    lyF = np.log10(np.where(D.YF > 0, D.YF, np.nan)); xF = np.log10(s_sat(D.satF) * F["X_goes_b"].astype(float)[:, -1])
    early = D.peakF < SPLIT; late = ~early
    try:
        obsF = D.obsF()
    except Skip as e:
        print(f"[x8] coverage against the observation skipped ({e})"); obsF = None
    r0 = np.clip(D.rowL, 0, None); xL = np.log10(s_sat(D.satL) * E["X_goes_b"].astype(float)[r0, -1]); isxL = np.char.startswith(E["cls"].astype(str)[r0], "X") & (D.rowL >= 0)
    lyL = np.log10(np.where(D.yL > 0, D.yL, np.nan))
    METH = ("none", "peak", "class"); f2 = {me: {} for me in METH}
    for m in MODELS:
        vi, Lv = XA.val_preds(D.dir["OPIF"], m)
        if set(vi.tolist()) != set(va.tolist()):
            raise Skip("validation rows of the OPIF run differ from the pool")
        yv = np.log10(P["Y"][vi]); xv = np.log10(s_sat(P["sat"][vi]) * P["X"][vi, -1]); isxv = P["is_x"][vi]
        Lf = D.fwd("OPIF", m); okf = finite(Lf) & np.isfinite(lyF).all((1, 2)); Lt = D.test("OPIF", m); okt = D.okL & finite(Lt)
        lo0, hi0 = conf_norm(Lv, yv, Lf[:, okf]); lo1, hi1 = conf_groups(Lv, yv, np.zeros(len(vi), int), Lf[:, okf], np.zeros(int(okf.sum()), int))
        T.add(part="X8 check", model=m, set=f"forward ({int(okf.sum())})", comparison="'none' of this script vs stitch_analysis.conf_norm (max |difference| of the bounds, dex)",
              a=float(max(np.abs(lo0 - lo1).max(), np.abs(hi0 - hi1).max())), note=f"validation flares {len(vi)}, X class among them {int(isxv.sum())}")
        # frame 1: calibrated on the validation flares only, evaluated on every forward flare and on the rebuilt test flares
        for me in METH:
            gc, gt, note = x8_groups(me, xv, isxv, xF[okf], D.isXF[okf]); lo, hi = conf_groups(Lv, yv, gc, Lf[:, okf], gt)
            sel, isx, ly, ob = D.selF[okf], D.isXF[okf], lyF[okf], None if obsF is None else obsF[okf]
            for lab, kk in (("forward isolated", sel), ("forward X class (all)", isx), ("forward X class, isolated", isx & sel), ("forward outside the rule", ~sel)):
                x8_add(T, "X8 frame 1 (calibrated on the validation flares)", me, m, lab, lo[kk], hi[kk], ly[kk], None if ob is None else ob[kk], note)
            gc, gt, note = x8_groups(me, xv, isxv, xL[okt], isxL[okt]); lo, hi = conf_groups(Lv, yv, gc, Lt[:, okt], gt)
            for lab, kk in (("rebuilt test", np.ones(int(okt.sum()), bool)), ("rebuilt test, X class", isxL[okt])):
                x8_add(T, "X8 frame 1 (calibrated on the validation flares)", me, m, lab, lo[kk], hi[kk], lyL[okt][kk], None, note)
        # frame 2: validation + forward flares before 2025-01-01 -> forward flares from 2025-01-01 on
        for variant, cal in (("validation + forward isolated flares of 2023-04..2024-12", okf & early & D.selF), ("validation + ALL forward flares of 2023-04..2024-12 (sensitivity)", okf & early)):
            Lc = np.concatenate([Lv, Lf[:, cal]], axis=1); yc = np.concatenate([yv, lyF[cal]]); xc = np.concatenate([xv, xF[cal]]); isxc = np.concatenate([isxv, D.isXF[cal]])
            ev = okf & late; sel, isx, ly, ob = D.selF[ev], D.isXF[ev], lyF[ev], None if obsF is None else obsF[ev]
            for me in METH:
                gc, gt, note = x8_groups(me, xc, isxc, xF[ev], isx); lo, hi = conf_groups(Lc, yc, gc, Lf[:, ev], gt)
                part = f"X8 frame 2 (calibrated on {variant}; evaluated on 2025-01..2026-10)"; note = f"{len(yc)} calibration flares" + (f"; {note}" if note else "")
                res = {}
                for lab, kk in (("forward isolated", sel), ("forward X class (all)", isx), ("forward X class, isolated", isx & sel), ("forward outside the rule", ~sel)):
                    res[lab] = x8_add(T, part, me, m, lab, lo[kk], hi[kk], ly[kk], None if ob is None else ob[kk], note)
                if variant.startswith("validation + forward isolated"):
                    f2[me][m] = dict(cov_x=res["forward X class (all)"][0], cov_iso=res["forward isolated"][0], width_iso=res["forward isolated"][1])
    # adoption rule (frame 2, calibration with the isolated flares): X class >= 0.85 and isolated 0.88-0.94 for both models -> the narrowest
    ok = {me: all(m in f2[me] and f2[me][m]["cov_x"] >= 0.85 and 0.88 <= f2[me][m]["cov_iso"] <= 0.94 for m in MODELS) for me in METH}
    width = {me: float(np.mean([f2[me][m]["width_iso"] for m in MODELS])) if all(m in f2[me] for m in MODELS) else float("nan") for me in METH}
    cand = [me for me in METH if ok[me]]; adopt = min(cand, key=lambda me: width[me]) if cand else "none-adopted"
    T.dec.append(dict(family="X8 adoption (frame 2: X class >= 0.85 and isolated 0.88-0.94, both models; then the narrowest)",
                      answer=(f"adopted: conditional quantiles '{adopt}', re-calibrated with the recent flares" if cand else "not adopted - the intervals stay as they are; the X-class coverage is a limitation"),
                      detail=" | ".join(f"{me}: " + ", ".join(f"{m} X {f2[me][m]['cov_x']:.3f} / isolated {f2[me][m]['cov_iso']:.3f}" for m in MODELS if m in f2[me]) + f", mean width {width[me]:.3f} dex, passes {ok[me]}" for me in METH)))
    def clean(o):
        if isinstance(o, dict):
            return {k_: clean(v) for k_, v in o.items()}
        return None if isinstance(o, float) and not np.isfinite(o) else o
    json.dump(clean(dict(adopt=adopt, passes=ok, mean_width_dex=width, frame2=f2)), open(out / "x8_decision.json", "w"), indent=1)
    T.save(out, "x8_xclass_intervals")


# ---------------------------------------------------------------------------------------------------------------- X9 (reported)
def part_x9(D, out, nb):
    T = Table(); nF = D.nF; cv = np.array([cls_value(c) for c in D.F["cls"].astype(str)]); eid = D.F["event_id"].astype(str)
    grp = (("M1.0-M4.9", (cv >= 1e-5) & (cv < 5e-5)), ("M5.0-M9.9", (cv >= 5e-5) & (cv < 1e-4)), ("X class", cv >= 1e-4))
    curves = []
    for m in MODELS:
        pm = PAPER[m]; Lo, Lp = D.fwd("OPIF", m), D.fwd("PAPER-GOES", pm); To, Tp = D.test("OPIF", m), D.test("PAPER-GOES", pm)
        k = D.selF & finite(Lo) & finite(Lp); kt = D.okL & finite(To) & finite(Tp); cmpn = f"OPIF - Kim et al. model ({pm}) with GOES input"
        for sn, A_, B_, y, kk in (("forward isolated", Lo, Lp, D.YF, k), ("rebuilt test", To, Tp, D.yL, kt)):
            n = len(kk)
            for b in range(4):                                     # per band
                cmp_indep(T, "X9 band", m, sn, f"{cmpn}, MAPE of {BANDS[b]}", mape0(A_[:, kk][..., b], y[kk][..., b]), mape0(B_[:, kk][..., b], y[kk][..., b]), nb)
            for lab, t0, t1 in LEADS:                              # per lead window, and band x lead window
                w = win_mask(n, t0, t1)[kk]
                cmp_indep(T, "X9 lead", m, sn, f"{cmpn}, MAPE4 of {lab}", mape_ev(A_[:, kk], y[kk], w), mape_ev(B_[:, kk], y[kk], w), nb)
                for b in range(4):
                    cmp_indep(T, "X9 band x lead", m, sn, f"{cmpn}, MAPE of {BANDS[b]}, {lab}", mape0(A_[:, kk][..., b], y[kk][..., b], w), mape0(B_[:, kk][..., b], y[kk][..., b], w), nb)
            A, B = mape_ev(A_[:, kk], y[kk]), mape_ev(B_[:, kk], y[kk]); d = A.mean(0) - B.mean(0)       # robustness of the mean
            md = boot_stat(d, lambda x: np.median(x, 1)); wr = boot_stat((d < 0).astype(float), lambda x: x.mean(1))
            T.add(part="X9 robust", model=m, set=f"{sn} ({kk.sum()})", comparison=f"{cmpn}: median of the per-flare MAPE4 difference (pt)", d=md[0], lo=md[1], hi=md[2])
            T.add(part="X9 robust", model=m, set=f"{sn} ({kk.sum()})", comparison=f"{cmpn}: share of the flares in which OPIF is more accurate", a=wr[0], lo=wr[1], hi=wr[2])
            if len(d) > 1:
                loo = (d.sum() - d) / (len(d) - 1) - d.mean(); j = int(np.argmax(np.abs(loo)))
                T.add(part="X9 robust", model=m, set=f"{sn} ({kk.sum()})", comparison=f"{cmpn}: mean difference, and the largest change of it when one flare is left out", a=float(d.mean()), d=float(loo[j]),
                      note=(f"flare {eid[np.where(kk)[0][j]]}" if sn.startswith("forward") else f"test flare k = {int(np.where(kk)[0][j])}") + f", its own difference {d[j]:+.1f} pt")
        for gl, g in grp:                                          # flare class (forward isolated), all and without the flares FISM2 lacks
            for sfx, kk in (("", k & g), (", rule D", k & g & ~D.defF)):
                cmp_indep(T, "X9 class", m, f"forward isolated, {gl}{sfx}", f"{cmpn}, seed-mean MAPE4", mape_ev(Lo[:, kk], D.YF[kk]), mape_ev(Lp[:, kk], D.YF[kk]), nb)
        try:                                                       # the two steps from the Kim et al. model to OPIF
            Ln, Tn = D.fwd("NOCTX", m), D.test("NOCTX", m)
            for sn, A_, N_, B_, y, kk in (("forward isolated", Lo, Ln, Lp, D.YF, k & finite(Ln)), ("rebuilt test", To, Tn, Tp, D.yL, kt & finite(Tn))):
                cmp_indep(T, "X9 steps", m, sn, f"step 1, input pipeline and training of OPIF without the context inputs: NOCTX - Kim et al. model ({pm}) with GOES input, MAPE4",
                          mape_ev(N_[:, kk], y[kk]), mape_ev(B_[:, kk], y[kk]), nb)
                cmp_indep(T, "X9 steps", m, sn, "step 2, the two context inputs: OPIF - NOCTX, MAPE4", mape_ev(A_[:, kk], y[kk]), mape_ev(N_[:, kk], y[kk]), nb)
        except Skip as e:
            print(f"[x9] steps skipped for {m} ({e})")
    # error per minute of lead time, every arm on the same flares (those of X1-A with the GRU pair)
    try:
        base = D.selF & finite(D.fwd("OPIF", "GRU-z")) & finite(D.fwd("PAPER-GOES", "GRU"))
        for arm, names in (("OPIF", MODELS), ("NOCTX", MODELS), ("KIM", MODELS), ("PAPER-GOES", ARCHS), ("PAPER-FISM", ARCHS), ("PAPER-GOES-CTX", ARCHS)):
            for nm in names:
                try:
                    L = D.fwd(arm, nm)
                except Skip:
                    continue
                kk = base & finite(L); rel = 100 * np.abs(10 ** L[:, kk] - D.YF[kk][None]) / D.YF[kk][None]      # (S, n, 180, 4)
                pm_ = rel.mean((0, 1))                                                                         # (180, 4)
                for t in range(180):
                    curves.append(dict(set="forward isolated", n=int(kk.sum()), arm=arm, model=nm, minute=t, mape4=float(pm_[t].mean()),
                                       **{f"mape_{BANDS[b].split()[0]}": float(pm_[t, b]) for b in range(4)}))
        T.add(part="X9 counts", model="-", set=f"forward isolated ({int(base.sum())})", comparison="flares of the curves in x9_lead_curves.csv (seed-mean MAPE per minute of lead time)", a=float(base.sum()), b=float(nF))
    except Skip as e:
        print(f"[x9] lead curves skipped ({e})")
    pd.DataFrame(curves).to_csv(out / "x9_lead_curves.csv", index=False)
    for r in T.rows:
        if r["part"] != "X9 counts" and not r.get("note"):
            r["note"] = POST
    T.dec.append(dict(family="X9 (where the difference comes from)", answer="reported only - no sentence was fixed for this part", detail=""))
    T.save(out, "x9_where")


# ---------------------------------------------------------------------------------------------------------------- X10
def part_x10(D, out, nb):
    T = Table(); c = D.C / "results"; rows = D.C / "data/processed/x_merged_rows.csv"
    D.src["PAPER-GOES-CTX"] = [("merged", c / "repro_cv96_full_in-goes_b_x10", rows)]
    D.src["PAPER-GOES-CTL"] = [("merged", c / "repro_cv96_full_in-goes_b_x10c", rows)]
    if not (c / "repro_cv96_full_in-goes_b_x10").is_dir():
        raise Skip(f"folder missing: {c / 'repro_cv96_full_in-goes_b_x10'}")
    iA, iB = [], []
    for m in MODELS:
        pm = PAPER[m]; Lo, Lc = D.fwd("OPIF", m), D.fwd("PAPER-GOES-CTX", pm); To, Tc = D.test("OPIF", m), D.test("PAPER-GOES-CTX", pm)
        k = D.selF & finite(Lo) & finite(Lc); kt = D.okL & finite(To) & finite(Tc); cmpn = f"OPIF - Kim et al. model ({pm}) with GOES input and the context inputs, seed-mean MAPE4"
        iA.append(cmp_indep(T, "X10-A", m, "forward isolated", cmpn, mape_ev(Lo[:, k], D.YF[k]), mape_ev(Lc[:, k], D.YF[k]), nb))
        iB.append(cmp_indep(T, "X10-B", m, "rebuilt test", cmpn, mape_ev(To[:, kt], D.yL[kt]), mape_ev(Tc[:, kt], D.yL[kt]), nb))
        kk = k & ~D.defF
        cmp_indep(T, "X10 reported", m, "forward isolated, rule D", cmpn, mape_ev(Lo[:, kk], D.YF[kk]), mape_ev(Lc[:, kk], D.YF[kk]), nb)
        for b in range(4):
            cmp_indep(T, "X10 reported", m, "forward isolated", f"OPIF - Kim et al. model ({pm}) with GOES input and the context inputs, MAPE of {BANDS[b]}",
                      mape0(Lo[:, k][..., b], D.YF[k][..., b]), mape0(Lc[:, k][..., b], D.YF[k][..., b]), nb)
    for arch in ARCHS:                                             # what the context inputs do to the models of Kim et al.
        try:
            Lc, Tc = D.fwd("PAPER-GOES-CTX", arch), D.test("PAPER-GOES-CTX", arch)
        except Skip as e:
            print(f"[x10] {arch}: skipped ({e})"); continue
        try:                                                       # 'without' = the control of the same copy and events file; else the X1 run
            Lp, Tp = D.fwd("PAPER-GOES-CTL", arch), D.test("PAPER-GOES-CTL", arch); ref = "control x10c"
        except Skip:
            try:
                Lp, Tp = D.fwd("PAPER-GOES", arch), D.test("PAPER-GOES", arch); ref = "X1 run"
            except Skip as e:
                print(f"[x10] {arch}: no run without the context inputs ({e})"); continue
        k = D.selF & finite(Lc) & finite(Lp); kt = D.okL & finite(Tc) & finite(Tp)
        cmpn = f"Kim et al. model ({arch}) with GOES input: with the context inputs - without ({ref}), seed-mean MAPE4"
        i = cmp_indep(T, "X10 reported", arch, "forward isolated", cmpn, mape_ev(Lc[:, k], D.YF[k]), mape_ev(Lp[:, k], D.YF[k]), nb)
        ens = 100 * (np.abs(10 ** Lc[:, k].mean(0) - D.YF[k]) / D.YF[k]).mean((0, 1))
        T.rows[i]["note"] = "with the context inputs, ensemble MAPE per band: " + " / ".join(f"{v:.1f}" for v in ens)
        cmp_indep(T, "X10 reported", arch, "rebuilt test", cmpn, mape_ev(Tc[:, kt], D.yL[kt]), mape_ev(Tp[:, kt], D.yL[kt]), nb)
        for o in MODELS:
            Lo = D.fwd("OPIF", o); kk = D.selF & finite(Lo) & finite(Lc)
            cmp_indep(T, "X10 reported", o, "forward isolated", f"OPIF - Kim et al. model ({arch}) with GOES input and the context inputs, seed-mean MAPE4 (all architectures)",
                      mape_ev(Lo[:, kk], D.YF[kk]), mape_ev(Lc[:, kk], D.YF[kk]), nb)
        try:                                                       # control: the ctx copy without the context inputs = the runs of X1
            Lz, Tz, L1, T1 = D.fwd("PAPER-GOES-CTL", arch), D.test("PAPER-GOES-CTL", arch), D.fwd("PAPER-GOES", arch), D.test("PAPER-GOES", arch)
            bt = np.isfinite(Tz) & np.isfinite(T1); bf = np.isfinite(Lz) & np.isfinite(L1)
            T.add(part="X10 check", model=arch, set=f"rebuilt test / forward ({int(finite(Lz).sum())})", comparison="control (ctx copy, no context inputs) vs the X1 run in fism2_repro: max |dlog10| of the test / forward forecasts",
                  a=float(np.abs(Tz - T1)[bt].max()) if bt.any() else float("nan"), b=float(np.abs(Lz - L1)[bf].max()) if bf.any() else float("nan"))
        except Skip as e:
            print(f"[x10] control check of {arch} not available ({e})")
    s = "OPIF is more accurate than the models of Kim et al. even when these receive the same context inputs"
    w = "the models of Kim et al. with the context inputs of OPIF are more accurate than OPIF"
    family3(T, "X10-A (OPIF vs Kim et al. models with GOES input and the context inputs, forward isolated)", iA, s, w, 0.5, "OPIF is not worse by more than 0.5 pt")
    family3(T, "X10-B (the same, rebuilt test)", iB, s, w, 0.5, "OPIF is not worse by more than 0.5 pt")
    T.save(out, "x10_attribution")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orig", required=True, help="fism2_repro (original code, no context inputs)")
    ap.add_argument("--ctx", required=True, help="fism2_repro_ctx (context inputs)")
    ap.add_argument("--out", required=True); ap.add_argument("--part", nargs="+", default=["x2c", "x10", "x9", "x8"])
    ap.add_argument("--events", default=None, help="dataset events of the ctx copy (default <ctx>/data/processed/events_latis.npz)")
    ap.add_argument("--forward", default=None, help="default <orig>/data/processed/events_forward.npz")
    ap.add_argument("--tag", default="x4"); ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); D = XA.Data(a); done, bad = [], []
    c = D.C / "results"                                             # X9 reads the X10 arm when it exists (curves only)
    D.src.setdefault("PAPER-GOES-CTX", [("merged", c / "repro_cv96_full_in-goes_b_x10", D.C / "data/processed/x_merged_rows.csv")])
    for p in a.part:
        print(f"\n===== {p} =====", flush=True)
        try:
            {"x2c": part_x2c, "x8": part_x8, "x9": part_x9, "x10": part_x10}[p](D, out, a.n_boot); done.append(p)
        except Skip as e:
            print(f"[{p}] SKIPPED: {e}")
        except Exception:                                           # noqa: BLE001 - the other parts still run
            import traceback
            traceback.print_exc(); bad.append(p); print(f"[{p}] FAILED (see the traceback above); the remaining parts continue", flush=True)
    print(f"\nfinished: {done or 'nothing'}" + (f"; FAILED: {bad}" if bad else "") + f" -> {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
