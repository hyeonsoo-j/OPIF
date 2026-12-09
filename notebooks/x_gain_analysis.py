"""Raising the accuracy of OPIF after X1-X10 (design: docs/decisions_append_x27.md). No training here.

    python notebooks/x_gain_analysis.py --orig <fism2_repro> --ctx <fism2_repro_ctx> --out <dir> [--part x11 x12 x13]

  x11  level calibration with recent flares (no training): the mean level residual (log10 FISM2 - log10 forecast, mean of the
       180 minutes) of the isolated flares whose FISM2 is already published is added to the three EUV bands of a new forecast.
       Fixed rule: latency 7 days, window 27 days, at least 3 flares, 0.1-0.8 nm unchanged. Families X11-A (with - without),
       X11-B (OPIF vs the models of Kim et al. with GOES input when both are calibrated), X11-C (calibrated OPIF vs the
       FISM2-input setting). Sensitivity to latency / window / bands and a time-split selection check are reported.
  x12  retraining with the recent flares: OPIF trained on the dataset + the forward isolated flares before 2025-01-01
       (scripts/x_build_recent.py; run tag x12) against OPIF as it is, on the flares from 2025-01-01 on (family X12-A) and on
       the rebuilt test flares (X12-B). Reported: with the calibration of x11 on top, bands, the observation.
  x13  other networks: LSTM-z, RNN-z and Transformer-z trained in the pipeline of OPIF (run tag x13). Families X13-A / X13-B:
       the equal-weight ensemble of the five networks against the GRU-z and the FCN-z ensemble of OPIF (forward isolated /
       rebuilt test). Reported: every network alone, validation scores, the ensemble with the calibration of x11.
The tables have the columns of notebooks/x_extra_analysis.py; *_decisions.csv holds the sentences fixed in the design.
A part whose inputs are missing is skipped with a message; a part that fails does not stop the others (exit code 1).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "notebooks")); sys.path.insert(0, str(ROOT / "scripts/download"))
import x_extra_analysis as XA  # noqa: E402
from stitch_analysis import holm, mape_ev  # noqa: E402
from x_extra_analysis import MODELS, PAPER, Skip, Table, cmp_indep, fboot, finite, hpair, mape0  # noqa: E402

BANDS = ("0.1-0.8 nm", "9.0-9.9 nm", "13.0-13.9 nm", "30.0-30.9 nm")
CAL_L, CAL_W, CAL_N = 7.0, 27.0, 3            # the fixed rule of X11: latency (days), window (days), least number of flares
EUV, ALL4 = (1, 2, 3), (0, 1, 2, 3)           # bands that receive the correction (rule: the three EUV bands)
WIN_D = 180 / 1440.0                          # length of a forecast window in days
SPLIT = np.datetime64("2025-01-01T00:00")     # X12: training flares before, evaluation from this instant on
NETS = ("LSTM-z", "RNN-z", "Transformer-z")   # X13: the other networks of configs/p2_zscore.yaml
GRID_L, GRID_W = (1.0, 3.0, 7.0, 14.0, 30.0), (7.0, 14.0, 27.0, 81.0)
REP = "reported only; not in a family"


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


def days(peaks):
    return np.asarray(peaks, dtype="datetime64[m]").astype(np.int64) / 1440.0


def level_resid(L, ly):
    """(S, n, 4): mean over the 180 minutes of log10 truth - log10 forecast (NaN where either is missing)."""
    return (ly[None] - L).mean(2)


def roll_weights(t, cal, lat=CAL_L, win=CAL_W):
    """(n, n) 0/1 matrix: column j is a calibration flare of row i when it is in `cal`, its 180-minute window ended at least
    `lat` days before the peak of i, and its peak lies at most lat + win days before the peak of i."""
    t = np.asarray(t, float); cal = np.asarray(cal, bool)
    return (cal[None, :] & (t[None, :] + WIN_D + lat <= t[:, None]) & (t[None, :] >= t[:, None] - lat - win)).astype(float)


def corrections(L, ly, t, cal, lat=CAL_L, win=CAL_W, n_min=CAL_N):
    """(S, n, 4) mean level residual of the calibration flares of every row (0 with fewer than n_min of them), per seed; and
    the number of calibration flares (n,). The row itself and later flares never enter."""
    W = roll_weights(t, cal, lat, win); n = W.sum(1)
    r = np.where(np.asarray(cal, bool)[None, :, None], np.nan_to_num(level_resid(L, ly), nan=0.0), 0.0)
    c = np.einsum("ij,sjb->sib", W, r) / np.maximum(n, 1.0)[None, :, None]
    c[:, n < n_min] = 0.0
    return c, n.astype(int)


def apply(L, c, bands=EUV):
    out = L.copy(); b = list(bands)
    out[..., b] = out[..., b] + c[:, :, None, :][..., b]
    return out


def ens4(L, y):
    """(n,) MAPE4 of the mean forecast over the members (first axis)."""
    return mape_ev(L.mean(0, keepdims=True), y)[0]


def band_str(L, y):
    return " / ".join(f"{v:.1f}" for v in 100 * (np.abs(10 ** L.mean(0) - y) / y).mean((0, 1)))


def paired(T, part, m, setname, comp, A, B, nb, note=None):
    """Row of a paired comparison (the same seeds on both sides): A - B, hierarchical bootstrap over flares and seeds."""
    if A.shape[1] == 0:
        return T.add(part=part, model=m, set=f"{setname} (0)", comparison=comp, d=float("nan"), lo=float("nan"), hi=float("nan"), p=1.0, note="no flares in this set")
    r = hpair(A - B, nb)
    return T.add(part=part, model=m, set=f"{setname} ({A.shape[1]})", comparison=comp, a=float(A.mean()), b=float(B.mean()), d=r[0], lo=r[1], hi=r[2], p=r[3], note=note)


def flare_boot(T, part, m, setname, comp, a, b, nb, note=None):
    """Row of a comparison of two single forecasts (ensembles): per-flare difference a - b, bootstrap over the flares."""
    if len(a) == 0:
        return T.add(part=part, model=m, set=f"{setname} (0)", comparison=comp, d=float("nan"), lo=float("nan"), hi=float("nan"), p=1.0, note="no flares in this set")
    r = fboot(a - b, B=nb)
    return T.add(part=part, model=m, set=f"{setname} ({len(a)})", comparison=comp, a=float(a.mean()), b=float(b.mean()), d=r[0], lo=r[1], hi=r[2], p=r[3], note=note)


class Frame:
    """Forward flares: times, targets and the calibration of one set of forecasts."""

    def __init__(self, D):
        self.D = D; self.t = days(D.peakF); self.Y = D.YF
        self.okY = np.all(np.isfinite(D.YF) & (D.YF > 0), axis=(1, 2)); self.ly = np.log10(np.where(D.YF > 0, D.YF, np.nan))
        self.late = D.peakF >= SPLIT

    def cal(self, L, lat=CAL_L, win=CAL_W, bands=EUV):
        """Calibrated forecasts, number of calibration flares per row, rows with a forecast and a target."""
        ok = finite(L) & self.okY
        c, n = corrections(L, self.ly, self.t, self.D.selF & ok & ~self.D.defF, lat, win)
        return apply(L, c, bands), n, ok


# ---------------------------------------------------------------------------------------------------------------- X11
def part_x11(D, out, nb):
    T = Table(); Fr = Frame(D); Y = Fr.Y; iA, iB, iC = [], [], []
    try:
        O = D.obsF(); okO = np.isfinite(O).all(1)
    except Skip as e:
        print(f"[x11] scores against the observation skipped ({e})"); O = None
    rule = f"latency {CAL_L:g} d, window {CAL_W:g} d, at least {CAL_N} flares, EUV bands"
    for m in MODELS:
        pm = PAPER[m]; Lo = D.fwd("OPIF", m); Lc, n, ok = Fr.cal(Lo); k = D.selF & ok
        A1, A0 = mape_ev(Lc[:, k], Y[k]), mape_ev(Lo[:, k], Y[k])
        iA.append(paired(T, "X11-A", m, "forward isolated", f"OPIF with the level calibration ({rule}) - OPIF, seed-mean MAPE4", A1, A0, nb,
                         note=f"forecasts that receive a correction {100 * (n[k] >= CAL_N).mean():.1f} %; ensemble MAPE per band without {band_str(Lo[:, k], Y[k])} -> with {band_str(Lc[:, k], Y[k])}"))
        sets = {"forward isolated, no defect (rule D)": k & ~D.defF, "forward isolated, peak before 2025-01-01": k & ~Fr.late, "forward isolated, peak from 2025-01-01": k & Fr.late,
                "forward isolated, X class": k & D.isXF, "forward outside the rule": ~D.selF & ok, "forward isolated, with a correction": k & (n >= CAL_N)}
        for sn, kk in sets.items():
            paired(T, "X11 reported", m, sn, "OPIF with the level calibration - OPIF, seed-mean MAPE4", mape_ev(Lc[:, kk], Y[kk]), mape_ev(Lo[:, kk], Y[kk]), nb,
                   note=f"ensemble MAPE4 without {ens4(Lo[:, kk], Y[kk]).mean():.2f} -> with {ens4(Lc[:, kk], Y[kk]).mean():.2f}" if kk.any() else None)
        for b in range(4):
            paired(T, "X11 band", m, "forward isolated", f"OPIF with the level calibration - OPIF, MAPE of {BANDS[b]}", mape0(Lc[:, k][..., b], Y[k][..., b]), mape0(Lo[:, k][..., b], Y[k][..., b]), nb)
        r = level_resid(Lo, Fr.ly).mean(0)                              # level residual of the ensemble: how long does it persist?
        kk = np.where(k & ~D.defF)[0]; o = kk[np.argsort(Fr.t[kk])]; dt = np.diff(Fr.t[o])
        for lo_, hi_ in ((0, 1), (1, 3), (3, 7), (7, 14), (14, 30)):
            s = (dt >= lo_) & (dt < hi_)
            if s.sum() >= 10:
                cc = [float(np.corrcoef(r[o[1:]][s, b], r[o[:-1]][s, b])[0, 1]) for b in range(4)]
                T.add(part="X11 persistence", model=m, set=f"consecutive isolated flares {lo_}-{hi_} d apart ({int(s.sum())})",
                      comparison="correlation of the level residual with that of the previous isolated flare (mean of the three EUV bands; 0.1-0.8 nm)", a=float(np.mean(cc[1:])), b=cc[0],
                      note="per band " + " / ".join(f"{v:+.2f}" for v in cc))
        best = {}                                                       # sensitivity: latency x window x bands (nothing is selected here)
        for lat in GRID_L:
            for win in GRID_W:
                c, nn = corrections(Lo, Fr.ly, Fr.t, D.selF & ok & ~D.defF, lat, win)
                for bl, bn in ((EUV, "EUV bands"), (ALL4, "all four bands")):
                    Lx = apply(Lo, c, bl); Ax = mape_ev(Lx[:, k], Y[k])
                    paired(T, "X11 sensitivity", m, "forward isolated", f"latency {lat:g} d, window {win:g} d, {bn}: with - without, seed-mean MAPE4", Ax, A0, nb,
                           note=f"peak before 2025-01-01 {mape_ev(Lx[:, k & ~Fr.late], Y[k & ~Fr.late]).mean() - mape_ev(Lo[:, k & ~Fr.late], Y[k & ~Fr.late]).mean():+.2f}, from 2025-01-01 "
                                f"{mape_ev(Lx[:, k & Fr.late], Y[k & Fr.late]).mean() - mape_ev(Lo[:, k & Fr.late], Y[k & Fr.late]).mean():+.2f}; with a correction {100 * (nn[k] >= CAL_N).mean():.0f} %")
                    if lat == CAL_L and bl == EUV and (k & ~Fr.late).any():
                        best[win] = (float(mape_ev(Lx[:, k & ~Fr.late], Y[k & ~Fr.late]).mean()), Lx)
        if best and (k & Fr.late).any():                                # the window one would pick on the earlier flares, scored on the later ones
            wsel = min(best, key=lambda w: best[w][0]); kl = k & Fr.late
            paired(T, "X11 time split", m, "forward isolated, peak from 2025-01-01", f"window chosen on the flares before 2025-01-01 ({wsel:g} d; latency {CAL_L:g} d, EUV bands): with - without, seed-mean MAPE4",
                   mape_ev(best[wsel][1][:, kl], Y[kl]), mape_ev(Lo[:, kl], Y[kl]), nb, note="MAPE4 before 2025-01-01 per window: " + ", ".join(f"{w:g} d {v[0]:.2f}" for w, v in best.items()))
        c, nn = corrections(Lo, Fr.ly, Fr.t, ok & ~D.defF)              # calibration flares not restricted to the isolated ones
        paired(T, "X11 sensitivity", m, "forward isolated", "calibration from every flare (isolated or not), fixed rule otherwise: with - without, seed-mean MAPE4", mape_ev(apply(Lo, c)[:, k], Y[k]), A0, nb)
        if O is not None:                                               # the 0.1-0.8 nm band is not touched by the rule; shown for the variant that touches it
            ko = k & okO; c, _ = corrections(Lo, Fr.ly, Fr.t, D.selF & ok & ~D.defF)
            paired(T, "X11 reported", m, "forward isolated, complete observation", "all four bands corrected (NOT the rule): 0.1-0.8 nm MAPE against the GOES observation, with - without",
                   mape0(apply(Lo, c, ALL4)[:, ko][..., 0], O[ko]), mape0(Lo[:, ko][..., 0], O[ko]), nb, note="the fixed rule leaves this band unchanged (difference 0 by construction)")
        # the comparators, as they are and with the same calibration
        for arm, mm, label in (("PAPER-GOES", pm, f"Kim et al. model ({pm}) with GOES input"), ("KIM", m, "Kim setting (FISM2 input, not real time)"),
                               ("PAPER-FISM", pm, f"Kim et al. model ({pm}) with FISM2 input (not real time)"), ("NOCTX", m, "OPIF without the context inputs"),
                               ("FISMCTX", m, "FISM2 input with the context inputs (not real time)"), ("PAPER-GOES-CTX", pm, f"Kim et al. model ({pm}) with GOES input and the context inputs")):
            try:
                Lp = D.fwd(arm, mm)
            except (Skip, KeyError) as e:
                print(f"[x11] {m}: comparator {arm} not available ({e})"); continue
            Lpc, _, okp = Fr.cal(Lp); kk = D.selF & ok & okp
            ao, ap, apc = mape_ev(Lc[:, kk], Y[kk]), mape_ev(Lp[:, kk], Y[kk]), mape_ev(Lpc[:, kk], Y[kk])
            i1 = cmp_indep(T, "X11 reported", m, "forward isolated", f"OPIF with the level calibration - {label}, as it is, seed-mean MAPE4", ao, ap, nb)
            i2 = cmp_indep(T, "X11 reported", m, "forward isolated", f"OPIF with the level calibration - {label}, with the same calibration, seed-mean MAPE4", ao, apc, nb)
            paired(T, "X11 reported", m, "forward isolated", f"{label}: with the level calibration - without, seed-mean MAPE4", apc, ap, nb)
            kd = kk & ~D.defF
            cmp_indep(T, "X11 reported", m, "forward isolated, no defect (rule D)", f"OPIF with the level calibration - {label}, as it is, seed-mean MAPE4", mape_ev(Lc[:, kd], Y[kd]), mape_ev(Lp[:, kd], Y[kd]), nb)
            if arm == "PAPER-GOES":
                T.rows[i2]["part"] = "X11-B"; iB.append(i2)
            if arm == "KIM":
                T.rows[i1]["part"] = "X11-C"; iC.append(i1)
    family3(T, "X11-A (level calibration with recent flares: with - without, forward isolated; the rule was chosen after looking at these flares)", iA,
            "the level calibration with recent flares reduces the error of OPIF", "the level calibration with recent flares increases the error of OPIF")
    if iB:
        family3(T, "X11-B (OPIF vs Kim et al. models with GOES input, both with the level calibration, forward isolated)", iB,
                "with the same level calibration on both sides OPIF is more accurate than the models of Kim et al. driven by the real-time input",
                "with the same level calibration on both sides the models of Kim et al. driven by the real-time input are more accurate than OPIF", 0.5, "OPIF is not worse by more than 0.5 pt")
    if iC:
        family3(T, "X11-C (OPIF with the level calibration vs the Kim setting with FISM2 input, forward isolated)", iC,
                "OPIF with the level calibration is more accurate than the FISM2-input setting, which cannot run in real time",
                "the FISM2-input setting is more accurate than OPIF with the level calibration", 0.5, "OPIF with the level calibration is not worse by more than 0.5 pt")
    T.save(out, "x11_level_calibration")


# ---------------------------------------------------------------------------------------------------------------- X12
def part_x12(D, out, nb):
    T = Table(); Fr = Frame(D); Y = Fr.Y; c = D.C / "results"; d = c / "p2_zscore_full_in-goes_convnn_x12"; rows = D.C / "data/processed/x_recent_rows.csv"
    if not d.is_dir() or not rows.exists():
        raise Skip(f"missing: {d} or {rows}")
    D.src["OPIF-R"] = [("merged", d, rows)]
    R = pd.read_csv(rows); a_ = R[(R.src == 1) & R.added.astype(bool)]; addF = np.zeros(D.nF, bool); addF[a_.src_row.values.astype(int)] = True
    try:
        O = D.obsF(); okO = np.isfinite(O).all(1)
    except Skip as e:
        print(f"[x12] scores against the observation skipped ({e})"); O = None
    iA, iB = [], []; new = "OPIF retrained with the isolated flares before 2025-01-01"
    for m in MODELS:
        Lr, Lo = D.fwd("OPIF-R", m), D.fwd("OPIF", m); okr, oko = finite(Lr) & Fr.okY, finite(Lo) & Fr.okY; both = okr & oko
        k = D.selF & Fr.late & both
        iA.append(cmp_indep(T, "X12-A", m, "forward isolated, peak from 2025-01-01", f"{new} - OPIF, seed-mean MAPE4", mape_ev(Lr[:, k], Y[k]), mape_ev(Lo[:, k], Y[k]), nb))
        if k.any():
            T.rows[iA[-1]]["note"] = f"ensemble MAPE per band: retrained {band_str(Lr[:, k], Y[k])}; as it is {band_str(Lo[:, k], Y[k])}"
        Tr, To = D.test("OPIF-R", m), D.test("OPIF", m); kt = D.okL & finite(Tr) & finite(To)
        iB.append(cmp_indep(T, "X12-B", m, "rebuilt test", f"{new} - OPIF, seed-mean MAPE4", mape_ev(Tr[:, kt], D.yL[kt]), mape_ev(To[:, kt], D.yL[kt]), nb))
        for sn, kk in (("forward isolated, peak from 2025-01-01, no defect (rule D)", k & ~D.defF), ("forward outside the rule, peak from 2025-01-01", ~D.selF & Fr.late & both),
                       ("forward outside the rule, peak before 2025-01-01 (not trained on)", ~D.selF & ~Fr.late & both)):
            cmp_indep(T, "X12 reported", m, sn, f"{new} - OPIF, seed-mean MAPE4", mape_ev(Lr[:, kk], Y[kk]), mape_ev(Lo[:, kk], Y[kk]), nb)
        for b in range(4):
            cmp_indep(T, "X12 band", m, "forward isolated, peak from 2025-01-01", f"{new} - OPIF, MAPE of {BANDS[b]}", mape0(Lr[:, k][..., b], Y[k][..., b]), mape0(Lo[:, k][..., b], Y[k][..., b]), nb)
        if O is not None:
            ko = k & okO
            cmp_indep(T, "X12 reported", m, "forward isolated, peak from 2025-01-01, complete observation", f"{new} - OPIF, 0.1-0.8 nm MAPE against the GOES observation",
                      mape0(Lr[:, ko][..., 0], O[ko]), mape0(Lo[:, ko][..., 0], O[ko]), nb)
        # the level calibration of X11 on top (the calibration flares of the retrained model are those it was not trained on)
        Lrc, nr, _ = Fr.cal(Lr); Loc, no, _ = Fr.cal(Lo)
        ar, arc, ao, aoc = (mape_ev(x[:, k], Y[k]) for x in (Lr, Lrc, Lo, Loc))
        paired(T, "X12 with calibration", m, "forward isolated, peak from 2025-01-01", f"{new}: with the level calibration - without, seed-mean MAPE4", arc, ar, nb,
               note=f"forecasts that receive a correction {100 * (nr[k] >= CAL_N).mean():.1f} %" if k.any() else None)
        paired(T, "X12 with calibration", m, "forward isolated, peak from 2025-01-01", "OPIF: with the level calibration - without, seed-mean MAPE4", aoc, ao, nb,
               note=f"forecasts that receive a correction {100 * (no[k] >= CAL_N).mean():.1f} %" if k.any() else None)
        cmp_indep(T, "X12 with calibration", m, "forward isolated, peak from 2025-01-01", f"{new} and the level calibration - OPIF with the level calibration, seed-mean MAPE4", arc, aoc, nb)
        cmp_indep(T, "X12 with calibration", m, "forward isolated, peak from 2025-01-01", f"{new} (no calibration) - OPIF with the level calibration, seed-mean MAPE4", ar, aoc, nb)
        try:                                                            # checks: what the retrained run was fitted on
            v0, _ = XA.val_preds(D.dir["OPIF"], m); v1, _ = XA.val_preds(d, m)
            vnote = f"validation rows: {len(v0)} before, {len(v1)} now; the earlier ones all kept: {set(v0.tolist()) <= set(v1.tolist())}"
        except Skip as e:
            vnote = f"validation files not compared ({e})"
        T.add(part="X12 check", model=m, set=f"forward flares added to the training pool ({int(addF.sum())})", comparison="added flares that still have a forecast in the retrained run (must be 0, or flares the pool dropped as invalid)",
              a=float((finite(Lr) & addF).sum()), b=float((addF & D.selF & ~Fr.late & ~D.defF).sum()), note=vnote)
    family3(T, "X12-A (OPIF retrained with the flares before 2025-01-01 vs OPIF, forward isolated flares from 2025-01-01)", iA,
            "retraining with the recent flares reduces the error on the later flares", "retraining with the recent flares increases the error on the later flares")
    family3(T, "X12-B (the same, rebuilt test)", iB, "retraining with the recent flares reduces the error on the test flares",
            "retraining with the recent flares increases the error on the test flares", 0.5, "on the test flares the retrained model is not worse by more than 0.5 pt")
    T.save(out, "x12_retrain_recent")


# ---------------------------------------------------------------------------------------------------------------- X13
def part_x13(D, out, nb):
    T = Table(); Fr = Frame(D); Y = Fr.Y; c = D.C / "results"; d = c / "p2_zscore_full_in-goes_convnn_x13"
    if not d.is_dir():
        raise Skip(f"folder missing: {d}")
    D.src["OPIF-NET"] = [("merged", d, D.C / "data/processed/x_merged_rows.csv")]
    Lf = {m: D.fwd("OPIF", m) for m in MODELS}; Lt = {m: D.test("OPIF", m) for m in MODELS}; folder = {m: D.dir["OPIF"] for m in MODELS}
    for n in NETS:
        try:
            Lf[n], Lt[n] = D.fwd("OPIF-NET", n), D.test("OPIF-NET", n); folder[n] = d
        except Skip as e:
            print(f"[x13] {n}: skipped ({e})")
    nets = [n for n in NETS if n in Lf]
    if not nets:
        raise Skip(f"no forecasts of {NETS} in {d}")
    allm = list(MODELS) + nets; k = D.selF & Fr.okY & np.all([finite(Lf[m]) for m in allm], axis=0); kt = D.okL & np.all([finite(Lt[m]) for m in allm], axis=0)
    combos = {m: [m] for m in allm}; pair = " + ".join(MODELS); five = f"the {len(allm)} networks"
    combos[pair] = list(MODELS); combos[five] = allm
    stack_f = {cn: np.concatenate([Lf[m] for m in ms]) for cn, ms in combos.items()}; stack_t = {cn: np.concatenate([Lt[m] for m in ms]) for cn, ms in combos.items()}
    val = {}
    try:                                                                # validation flares: what one would have picked without the forward flares
        import x_more_analysis as XM
        P = XM.pool_all(D.a.events or D.C / "data/processed/events_latis.npz"); Lv = {}
        for m in allm:
            vi, Lv[m] = XA.val_preds(folder[m], m)
            if set(vi.tolist()) != set(P["va"].tolist()):
                raise Skip(f"validation rows of {m} differ from the pool")
            Lv[m] = Lv[m][:, np.argsort(vi)]
        yv = P["Y"][np.sort(P["va"])]
        val = {cn: float(ens4(np.concatenate([Lv[m] for m in ms]), yv).mean()) for cn, ms in combos.items()}
    except Skip as e:
        print(f"[x13] validation scores skipped ({e})")
    except Exception as e:                                              # noqa: BLE001 - the pool needs src/ and the data files
        print(f"[x13] validation scores not available ({type(e).__name__}: {e})")
    ef = {cn: ens4(stack_f[cn][:, k], Y[k]) for cn in combos}; et = {cn: ens4(stack_t[cn][:, kt], D.yL[kt]) for cn in combos}
    for cn, ms in combos.items():
        T.add(part="X13 ensembles", model=cn, set=f"forward isolated ({int(k.sum())}) / rebuilt test ({int(kt.sum())})", comparison="MAPE4 of the mean forecast of the members: forward isolated (a), rebuilt test (b), validation (d)",
              a=float(ef[cn].mean()), b=float(et[cn].mean()), d=val.get(cn, float("nan")),
              note=f"{5 * len(ms)} members; forward isolated without the flares of rule D {ens4(stack_f[cn][:, k & ~D.defF], Y[k & ~D.defF]).mean():.2f}; per band (forward isolated) {band_str(stack_f[cn][:, k], Y[k])}")
    iA, iB = [], []
    for m in MODELS:
        iA.append(flare_boot(T, "X13-A", m, "forward isolated", f"ensemble of {five} ({5 * len(allm)} members) - OPIF {m} (5 members), MAPE4 of the mean forecast", ef[five], ef[m], nb))
        iB.append(flare_boot(T, "X13-B", m, "rebuilt test", f"ensemble of {five} ({5 * len(allm)} members) - OPIF {m} (5 members), MAPE4 of the mean forecast", et[five], et[m], nb))
        flare_boot(T, "X13 reported", m, "forward isolated", f"{pair} (10 members) - OPIF {m} (5 members), MAPE4 of the mean forecast", ef[pair], ef[m], nb)
        kd = k & ~D.defF
        flare_boot(T, "X13 reported", m, "forward isolated, no defect (rule D)", f"ensemble of {five} - OPIF {m}, MAPE4 of the mean forecast", ens4(stack_f[five][:, kd], Y[kd]), ens4(stack_f[m][:, kd], Y[kd]), nb)
    for n in nets:                                                      # another network instead of GRU-z / FCN-z?
        for m in MODELS:
            cmp_indep(T, "X13 network", n, "forward isolated", f"{n} in the pipeline of OPIF - OPIF {m}, seed-mean MAPE4", mape_ev(Lf[n][:, k], Y[k]), mape_ev(Lf[m][:, k], Y[k]), nb)
            cmp_indep(T, "X13 network", n, "rebuilt test", f"{n} in the pipeline of OPIF - OPIF {m}, seed-mean MAPE4", mape_ev(Lt[n][:, kt], D.yL[kt]), mape_ev(Lt[m][:, kt], D.yL[kt]), nb)
    if val:
        singles = {m: val[m] for m in allm}; pick = min(singles, key=singles.get)
        T.add(part="X13 validation", model=pick, set="validation flares", comparison="the single network with the lowest validation MAPE4 (ensemble of its 5 seeds), and its forward isolated / rebuilt test MAPE4",
              a=float(ef[pick].mean()), b=float(et[pick].mean()), d=singles[pick], note="validation MAPE4: " + ", ".join(f"{m} {v:.2f}" for m, v in val.items()))
    Lcal, n5, _ = Fr.cal(stack_f[five])                                 # the level calibration of X11 on top of the ensemble
    e5c = ens4(Lcal[:, k], Y[k])
    flare_boot(T, "X13 with calibration", five, "forward isolated", f"ensemble of {five}: with the level calibration of X11 - without, MAPE4 of the mean forecast", e5c, ef[five], nb)
    for m in MODELS:
        Lmc, _, _ = Fr.cal(Lf[m])
        flare_boot(T, "X13 with calibration", m, "forward isolated", f"ensemble of {five} with the level calibration - OPIF {m} with the level calibration, MAPE4 of the mean forecast", e5c, ens4(Lmc[:, k], Y[k]), nb)
    s = "the equal-weight ensemble of the five networks is more accurate than a single network of OPIF"
    w = "the equal-weight ensemble of the five networks is less accurate than a single network of OPIF"
    family3(T, "X13-A (ensemble of the five networks vs the GRU-z and the FCN-z ensemble of OPIF, forward isolated)", iA, s, w)
    family3(T, "X13-B (the same, rebuilt test)", iB, s, w)
    T.save(out, "x13_networks")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orig", required=True, help="fism2_repro (original code, no context inputs)")
    ap.add_argument("--ctx", required=True, help="fism2_repro_ctx (context inputs)")
    ap.add_argument("--out", required=True); ap.add_argument("--part", nargs="+", default=["x11", "x12", "x13"])
    ap.add_argument("--events", default=None, help="dataset events of the ctx copy (default <ctx>/data/processed/events_latis.npz)")
    ap.add_argument("--forward", default=None, help="default <orig>/data/processed/events_forward.npz")
    ap.add_argument("--tag", default="x4"); ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); D = XA.Data(a); done, bad = [], []
    c = D.C / "results"                                                 # X11 also calibrates the X10 arm when it exists
    D.src.setdefault("PAPER-GOES-CTX", [("merged", c / "repro_cv96_full_in-goes_b_x10", D.C / "data/processed/x_merged_rows.csv")])
    for p in a.part:
        print(f"\n===== {p} =====", flush=True)
        try:
            {"x11": part_x11, "x12": part_x12, "x13": part_x13}[p](D, out, a.n_boot); done.append(p)
        except Skip as e:
            print(f"[{p}] SKIPPED: {e}")
        except Exception:                                               # noqa: BLE001 - the other parts still run
            import traceback
            traceback.print_exc(); bad.append(p); print(f"[{p}] FAILED (see the traceback above); the remaining parts continue", flush=True)
    print(f"\nfinished: {done or 'nothing'}" + (f"; FAILED: {bad}" if bad else "") + f" -> {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
