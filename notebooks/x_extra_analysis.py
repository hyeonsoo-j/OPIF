"""Extra experiments X1-X5 (design: docs/decisions_append_x24.md, fixed before the runs). No training here.

    python notebooks/x_extra_analysis.py --orig <fism2_repro> --ctx <fism2_repro_ctx> --out <dir> [--part x1 x2 x3 x4] [--tag x4]

  x1  OPIF vs the models of Kim et al. (their configuration) driven by GOES XRS-B: families X1-A (forward isolated), X1-B (test)
  x2  0.1-0.8 nm forecasts scored against the GOES XRS-B observation: families X2-A (MAPE), X2-B (10 MHz absorption)
  x3  harmonized GOES scale ('scale' arm): adoption on the VALIDATION flares only -> x3_decision.json; test / forward
      numbers are computed only if the arm is adopted
  x4  forecast in force (first forecast, +10-min re-issue, superposition at the next declaration) on all forward flares:
      X4-A (vs the Kim setting), X4-B (vs Kim models with GOES input), X4-C (P15 out of sample); rolling re-issue at
      +10/+20/+30 min: X5-A (test), X5-B (forward isolated)
Parts whose result folders are missing are skipped with a message; a part that stops with an error does not stop the parts
after it (the exit code is then 1). Every table has the columns part, model, set, comparison, a, b, d, lo, hi, p, p_holm,
family, note; *_decisions.csv holds the sentences fixed in the design.

Forward forecasts of the models of Kim et al. (PAPER-GOES, PAPER-FISM) are read from the first of these that is complete
(patch_v25; the families, sets and statistics of X1 / X4-B are unchanged):
  1. <orig>/results/repro_cv96_full[_in-goes_b]_fwd_x1   run.py --predict-forward            (oofF_*, forward_rows.csv)
  2. <orig>/results/repro_cv96_full[_in-goes_b]_x1m      merged events file, --predict-extra (oofN_*, extra_rows.csv,
                                                         <orig>/data/processed/x_merged_rowso.csv)
  3. <ctx>/results/repro_cv96_full[_in-goes_b]_fwd_x1c   --predict-forward in the ctx copy, no context inputs
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "notebooks")); sys.path.insert(0, str(ROOT / "scripts/download"))
from stitch_analysis import hboot_indep, hboot_paired, holm, mape_ev  # noqa: E402

MODELS = ("GRU-z", "FCN-z")
PAPER = {"GRU-z": "GRU", "FCN-z": "FCN"}
ARCHS = ("FCN", "RNN", "LSTM", "GRU", "Transformer")
SCALE_B = 0.7


class Skip(Exception):
    pass


# ---------------------------------------------------------------------------------------------------------------- loading
def stack(d, pre, m):
    fs = sorted(glob.glob(f"{d}/{pre}_{m}_s*.npy"))
    if len(fs) != 5:
        raise Skip(f"{d}: expected 5 seeds of {pre}_{m}, found {len(fs)}")
    return np.stack([np.load(f, allow_pickle=False).astype(np.float64) for f in fs])


def by_row(d, pre, m, table, col, n):
    """(5, n, 180, 4) log10 forecasts indexed by the row named in <table>.<col> (NaN where the run has no such row)."""
    t = pd.read_csv(f"{d}/{table}"); A = stack(d, pre, m)
    out = np.full((A.shape[0], n, 180, 4), np.nan); out[:, t[col].values.astype(int)] = A
    return out


def finite(L):
    return np.isfinite(L).all(tuple(i for i in range(L.ndim) if i != 1))


def s_sat(sat):
    s = np.asarray(sat).astype(int)
    return np.where((s > 0) & (s <= 15), SCALE_B, 1.0)


def obs_target(st, n, sat, max_gap=5):
    """GOES XRS-B observation on the FISM2 scale, minutes 0..179 from the peak, per row of the events file (NaN = incomplete)."""
    from build_events import fill_short_gaps
    row, pre = st["row"].astype(int), int(st["pre"]); O = np.full((n, 180), np.nan)
    for j, i in enumerate(row):
        seg = fill_short_gaps(st["xrsb"][j, pre - 59:pre + 180].astype(float), max_gap)[59:59 + 180]
        if len(seg) == 180 and np.all(np.isfinite(seg) & (seg > 0)):
            O[i] = seg
    return O * s_sat(sat)[:, None]


def defect(x_fism, x_goes_b, sat, thr=-0.5):
    """Rule D (fixed 2026-11-30): FISM2 0.1-0.8 nm at the peak more than 0.5 dex below the harmonized GOES XRS-B."""
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.log10(x_fism[:, -1]) - np.log10(s_sat(sat) * x_goes_b[:, -1])
    return np.nan_to_num(g, nan=0.0) < thr


def mape0(L0, o, mask=None):
    """(S, n) MAPE of one band per seed and flare; L0 (S, n, 180) log10, o (n, 180)."""
    r = np.abs(10 ** L0 - o[None]) / o[None]
    return 100 * r.mean(-1) if mask is None else 100 * (r * mask[None]).sum(-1) / mask.sum(-1)[None]


def fboot(d, B=2000, seed=11):
    d = np.asarray(d, float); rng = np.random.default_rng(seed); n = len(d)
    if n == 0:
        return float('nan'), float('nan'), float('nan'), 1.0
    out = (rng.multinomial(n, np.full(n, 1 / n), size=B) / n) @ d
    return float(d.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)), float(min(1.0, max(2 * min((out <= 0).mean(), (out >= 0).mean()), 1 / B)))


def absorption_err(flux_pred, flux_true, peaks):
    """Per daytime flare: mean |absorption(pred) - absorption(true)| over the daytime minutes (10 MHz, central Korea). -> (errors, index)."""
    from src.eval.drap import event_absorption
    err, idx = [], []
    for i in range(len(flux_true)):
        at, z = event_absorption(flux_true[i], peaks[i])
        if z[0] >= 90:
            continue
        dm = z < 90
        err.append(float(np.abs(event_absorption(flux_pred[i], peaks[i])[0][dm] - at[dm]).mean())); idx.append(i)
    return np.array(err), np.array(idx, dtype=int)


class Data:
    def __init__(self, a):
        self.a = a; O, C = Path(a.orig), Path(a.ctx); self.O, self.C = O, C
        self.F = np.load(a.forward or O / "data/processed/events_forward.npz", allow_pickle=False)
        self.E = np.load(a.events or C / "data/processed/events_latis.npz", allow_pickle=False)
        F, E = self.F, self.E
        self.nF, self.YF, self.selF, self.satF = len(F["Y"]), F["Y"].astype(np.float64), F["selected"].astype(bool), F["goes_sat"].astype(int)
        self.peakF = pd.to_datetime(pd.Series(F["peak"].astype(str))).values
        self.defF = defect(F["X_fism"].astype(float), F["X_goes_b"].astype(float), self.satF)
        self.isXF = np.char.startswith(F["cls"].astype(str), "X")
        rowL = np.full(96, -1)
        for i in np.where(E["is_test"])[0]:
            k = int(E["test_k"][i])
            if 0 <= k < 96:
                rowL[k] = i
        self.rowL = rowL; yL = np.full((96, 180, 4), np.nan); yL[rowL >= 0] = E["Y"][rowL[rowL >= 0]]; self.yL = yL
        xb = E["X_goes_b"].astype(float)
        self.okL = np.array([r >= 0 and np.all(np.isfinite(xb[r]) & (xb[r] > 0)) and np.all(np.isfinite(yL[k]) & (yL[k] > 0)) for k, r in enumerate(rowL)])
        self.satL = np.where(rowL >= 0, E["goes_sat"].astype(int)[np.clip(rowL, 0, None)], -1)
        self.peakL = pd.to_datetime(pd.Series(np.where(rowL >= 0, E["peak"].astype(str)[np.clip(rowL, 0, None)], "2000-01-01T00:00"))).values
        r = O / "results"; c = C / "results"
        self.dir = {"KIM": r / "p2_zscore_full_fwd_p17", "NOCTX": r / "p2_zscore_full_in-goes_convnn_fwd_p17",
                    "OPIF": c / "p2_zscore_full_in-goes_convnn_fwd_p17", "FISMCTX": c / "p2_zscore_full_fwd_p17",
                    "PAPER-GOES": r / "repro_cv96_full_in-goes_b_fwd_x1", "PAPER-FISM": r / "repro_cv96_full_fwd_x1",
                    "OPIF-scale": c / "p2_zscore_full_in-goes_convnn_fwd_x3s"}
        rows_o = O / "data/processed/x_merged_rowso.csv"
        # where the forecasts of an arm may lie: (route, folder, table of the merged rows); the first complete one is used
        self.src = {k: [("forward", v, None)] for k, v in self.dir.items()}
        for arm, stem in (("PAPER-GOES", "repro_cv96_full_in-goes_b"), ("PAPER-FISM", "repro_cv96_full")):
            self.src[arm] += [("merged", r / f"{stem}_x1m", rows_o), ("forward", c / f"{stem}_fwd_x1c", None)]
        self.stF = r / "full_server_fwd/peak_detector_streams.npz"; self.stE = r / "full_server/peak_detector_streams.npz"
        self.detF = r / "full_server_fwd/peak_detector_events_v3.csv"
        self._cache, self.route = {}, {}

    def _fwd_one(self, route, d, rows, m):
        """(5, nF, 180, 4) forward forecasts of one folder, or None when this folder does not hold them."""
        d = Path(d)
        if route == "forward":
            if not (d / "forward_rows.csv").exists() or len(glob.glob(f"{d}/oofF_{m}_s*.npy")) != 5:
                return None
            return by_row(d, "oofF", m, "forward_rows.csv", "forward_row", self.nF)
        if not (d / "extra_rows.csv").exists() or rows is None or not Path(rows).exists() or len(glob.glob(f"{d}/oofN_{m}_s*.npy")) != 5:
            return None
        R = pd.read_csv(rows); t = pd.read_csv(d / "extra_rows.csv"); A = stack(d, "oofN", m)
        mr = t["dataset_row"].values.astype(int)                    # rows of the merged events file
        if len(R) < self.nF or mr.max() >= len(R) or int((R.src == 1).sum()) != self.nF:
            raise Skip(f"{rows} does not belong to the forward file ({int((R.src == 1).sum())} forward rows, {self.nF} expected)")
        k = R.src.values[mr] == 1
        out = np.full((A.shape[0], self.nF, 180, 4), np.nan); out[:, R.src_row.values[mr][k].astype(int)] = A[:, k]
        return out

    def fwd(self, arm, m):
        key = (arm, m)
        if key not in self._cache:
            for route, d, rows in self.src[arm]:
                L = self._fwd_one(route, d, rows, m) if Path(d).is_dir() else None
                if L is not None:
                    self._cache[key] = L; self.route[key] = f"{Path(d).name} ({'--predict-forward' if route == 'forward' else 'merged file, --predict-extra'})"
                    break
            else:
                raise Skip(f"no forward forecasts of {arm} {m} in " + ", ".join(Path(d).name for _, d, _ in self.src[arm]))
        return self._cache[key]

    def test_dirs(self, arm, m):
        """Folders of an arm that hold the 5 rebuilt-test forecasts of model m, in the order of use."""
        return [Path(d) for _, d, _ in self.src[arm] if Path(d).is_dir() and len(glob.glob(f"{d}/oofL_{m}_s*.npy")) == 5]

    def test(self, arm, m):
        ds = self.test_dirs(arm, m)
        if not ds:
            raise Skip(f"no test forecasts of {arm} {m} in " + ", ".join(Path(d).name for _, d, _ in self.src[arm]))
        return stack(ds[0], "oofL", m)

    def obsF(self):
        if "obsF" not in self._cache:
            if not self.stF.exists():
                raise Skip(f"streams missing: {self.stF}")
            self._cache["obsF"] = obs_target(np.load(self.stF, allow_pickle=False), self.nF, self.satF)
        return self._cache["obsF"]

    def obsL(self):
        if "obsL" not in self._cache:
            if not self.stE.exists():
                raise Skip(f"streams missing: {self.stE}")
            o = obs_target(np.load(self.stE, allow_pickle=False), len(self.E["Y"]), self.E["goes_sat"].astype(int))
            oL = np.full((96, 180), np.nan); oL[self.rowL >= 0] = o[self.rowL[self.rowL >= 0]]; self._cache["obsL"] = oL
        return self._cache["obsL"]


class Table:
    def __init__(self):
        self.rows, self.dec = [], []

    def add(self, **kw):
        self.rows.append(kw); return len(self.rows) - 1

    def family(self, name, idx, sentence_better, margin=None, sentence_margin=None):
        """Holm within the family; the sentences fixed in the design."""
        h = holm([self.rows[i]["p"] for i in idx])
        for j, i in enumerate(idx):
            self.rows[i]["p_holm"] = float(h[j]); self.rows[i]["family"] = name
        rr = [self.rows[i] for i in idx]; st = []
        if all(r["d"] < 0 for r in rr) and all(r["p_holm"] < 0.05 for r in rr):
            st.append(sentence_better)
        if margin is not None and all(r["hi"] < margin for r in rr):
            st.append(sentence_margin)
        self.dec.append(dict(family=name, answer="; ".join(st) or "no statement holds", detail=" | ".join(
            f"{r['model']}: {r['d']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}], Holm p = {r['p_holm']:.4f}" for r in rr)))

    def save(self, out, stem):
        T = pd.DataFrame(self.rows)
        for c in ("part", "model", "set", "comparison", "a", "b", "d", "lo", "hi", "p", "p_holm", "family", "note"):
            if c not in T:
                T[c] = np.nan
        T.to_csv(out / f"{stem}.csv", index=False); pd.DataFrame(self.dec).to_csv(out / f"{stem}_decisions.csv", index=False)
        pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
        print(T[["part", "model", "set", "comparison", "a", "b", "d", "lo", "hi", "p_holm"]].round(4).to_string(index=False))
        for d in self.dec:
            print(f"DECISION {d['family']}: {d['answer']}  ({d['detail']})")


def hpair(D, nb):
    """hboot_paired, or NaNs (p = 1) for an empty set."""
    return hboot_paired(D, nb) if D.shape[1] else (float('nan'), float('nan'), float('nan'), 1.0)


def cmp_indep(T, part, m, setname, comp, A, B, nb):
    if A.shape[1] == 0:
        return T.add(part=part, model=m, set=f"{setname} (0)", comparison=comp, d=float('nan'), lo=float('nan'), hi=float('nan'), p=1.0, note="no flares in this set")
    r = hboot_indep(A, B, nb)
    return T.add(part=part, model=m, set=f"{setname} ({A.shape[1]})", comparison=comp, a=float(A.mean()), b=float(B.mean()), d=r[0], lo=r[1], hi=r[2], p=r[3])


# ---------------------------------------------------------------------------------------------------------------- X1
def part_x1(D, out, nb):
    T = Table(); iA, iB = [], []
    for m in MODELS:
        pm = PAPER[m]
        try:
            Lo, Lp = D.fwd("OPIF", m), D.fwd("PAPER-GOES", pm)
            k = D.selF & finite(Lo) & finite(Lp)
            A, B = mape_ev(Lo[:, k], D.YF[k]), mape_ev(Lp[:, k], D.YF[k])
            iA.append(cmp_indep(T, "X1-A", m, "forward isolated", f"OPIF - Kim et al. model ({pm}) with GOES input, seed-mean MAPE4", A, B, nb))
            T.rows[iA[-1]]["note"] = "forecasts of the Kim et al. model from " + D.route[("PAPER-GOES", pm)]
            kk = k & ~D.defF
            cmp_indep(T, "X1 reported", m, "forward isolated, rule D", f"OPIF - Kim et al. model ({pm}) with GOES input", mape_ev(Lo[:, kk], D.YF[kk]), mape_ev(Lp[:, kk], D.YF[kk]), nb)
            ko = ~D.selF & finite(Lo) & finite(Lp)
            cmp_indep(T, "X1 reported", m, "forward outside the rule, single forecast", f"OPIF - Kim et al. model ({pm}) with GOES input", mape_ev(Lo[:, ko], D.YF[ko]), mape_ev(Lp[:, ko], D.YF[ko]), nb)
        except Skip as e:
            print(f"[x1] X1-A not computed for {m} ({e})")
        To, Tp = D.test("OPIF", m), D.test("PAPER-GOES", pm)
        kt = D.okL & finite(To) & finite(Tp)
        iB.append(cmp_indep(T, "X1-B", m, "rebuilt test", f"OPIF - Kim et al. model ({pm}) with GOES input, seed-mean MAPE4", mape_ev(To[:, kt], D.yL[kt]), mape_ev(Tp[:, kt], D.yL[kt]), nb))
    s = "OPIF is more accurate than the models of Kim et al. driven by the real-time input"
    if len(iA) == len(MODELS):
        T.family("X1-A (forward isolated)", iA, s)
    else:
        T.dec.append(dict(family="X1-A (forward isolated)", answer="not computed - the forward forecasts of the Kim et al. models are missing", detail=""))
    T.family("X1-B (rebuilt test)", iB, s)
    for arm, names in (("PAPER-GOES", ARCHS), ("PAPER-FISM", ARCHS), ("NOCTX", MODELS), ("KIM", MODELS), ("OPIF", MODELS)):
        for nm in names:
            try:
                Lt = D.test(arm, nm)
            except Skip as e:
                print(f"[x1] {arm} {nm}: skipped ({e})"); continue
            kt = D.okL & finite(Lt); row = dict(part="X1 reported", model=nm, b=float(mape_ev(Lt[:, kt], D.yL[kt]).mean()))
            ens_t = 100 * (np.abs(10 ** Lt[:, kt].mean(0) - D.yL[kt]) / D.yL[kt]).mean((0, 1))
            try:
                L = D.fwd(arm, nm); k = D.selF & finite(L); ens = 100 * (np.abs(10 ** L[:, k].mean(0) - D.YF[k]) / D.YF[k]).mean((0, 1))
                row.update(set=f"forward isolated ({k.sum()}) / rebuilt test ({kt.sum()})", a=float(mape_ev(L[:, k], D.YF[k]).mean()),
                           note="ensemble MAPE per band: forward " + " / ".join(f"{v:.1f}" for v in ens) + "; test " + " / ".join(f"{v:.1f}" for v in ens_t))
            except Skip as e:
                print(f"[x1] {arm} {nm}: no forward forecasts ({e})")
                row.update(set=f"forward isolated (none) / rebuilt test ({kt.sum()})", note="ensemble MAPE per band: test " + " / ".join(f"{v:.1f}" for v in ens_t))
            T.add(comparison=f"{arm}: seed-mean MAPE4 forward / test", **row)
    for m in MODELS:                                               # added in patch_v25 after the first results; reported, not in a family
        pm = PAPER[m]; cmp = f"OPIF - Kim et al. model ({pm}) with FISM2 input (their published setting), seed-mean MAPE4"
        try:
            To, Tf = D.test("OPIF", m), D.test("PAPER-FISM", pm); kt = D.okL & finite(To) & finite(Tf)
            i = cmp_indep(T, "X1 reported", m, "rebuilt test", cmp, mape_ev(To[:, kt], D.yL[kt]), mape_ev(Tf[:, kt], D.yL[kt]), nb)
            T.rows[i]["note"] = "added after the first results (patch_v25); not in a family"
            Lo, Lf = D.fwd("OPIF", m), D.fwd("PAPER-FISM", pm); k = D.selF & finite(Lo) & finite(Lf)
            i = cmp_indep(T, "X1 reported", m, "forward isolated", cmp, mape_ev(Lo[:, k], D.YF[k]), mape_ev(Lf[:, k], D.YF[k]), nb)
            T.rows[i]["note"] = "added after the first results (patch_v25); not in a family; FISM2 input is not available at issue time"
        except Skip as e:
            print(f"[x1] OPIF vs the Kim et al. model with FISM2 input, {m}: {e}")
    POST = "added after the first results (patch_v25); not in a family"
    for m in MODELS:                                               # OPIF against EVERY architecture of Kim et al. with GOES input
        for arch in ARCHS:
            cmp = f"OPIF - Kim et al. model ({arch}) with GOES input, seed-mean MAPE4 (all architectures)"
            try:
                To, Tp = D.test("OPIF", m), D.test("PAPER-GOES", arch); kt = D.okL & finite(To) & finite(Tp)
                i = cmp_indep(T, "X1 reported", m, "rebuilt test", cmp, mape_ev(To[:, kt], D.yL[kt]), mape_ev(Tp[:, kt], D.yL[kt]), nb); T.rows[i]["note"] = POST
                Lo, Lp = D.fwd("OPIF", m), D.fwd("PAPER-GOES", arch); k = D.selF & finite(Lo) & finite(Lp)
                i = cmp_indep(T, "X1 reported", m, "forward isolated", cmp, mape_ev(Lo[:, k], D.YF[k]), mape_ev(Lp[:, k], D.YF[k]), nb); T.rows[i]["note"] = POST
            except Skip:
                pass
    for arm in ("PAPER-GOES", "PAPER-FISM"):                        # the reruns must reproduce the test forecasts of the first X1 runs
        for nm in ARCHS:
            ds = D.test_dirs(arm, nm)
            for d2 in ds[1:]:
                a0, a1 = stack(ds[0], "oofL", nm), stack(d2, "oofL", nm); both = np.isfinite(a0) & np.isfinite(a1)
                T.add(part="X1 check", model=nm, set=f"rebuilt test ({int(finite(a0).sum())})", comparison=f"{arm}: {d2.name} vs {ds[0].name}, test forecasts (max |dlog10|)",
                      a=float(np.abs(a0 - a1)[both].max()) if both.any() else float('nan'))
    T.save(out, "x1_paper_goes")


# ---------------------------------------------------------------------------------------------------------------- X2
def part_x2(D, out, nb):
    T = Table(); O = D.obsF(); okO = np.isfinite(O).all(1); Y0 = D.YF[:, :, 0]
    chk = []
    for sv in np.unique(D.satF):                                   # is the observation target a valid stand-in for FISM2?
        k = (D.satF == sv) & okO & ~D.defF
        if k.any():
            r = np.log10(Y0[k]) - np.log10(O[k])
            chk.append(dict(set="forward", sat=int(sv), n=int(k.sum()), median_log_fism_over_obs_at_peak=float(np.median(r[:, 0])),
                            median_sd_over_180min=float(np.median(r.std(1)))))
    iA, iB = [], []
    arms = [x for x in ("OPIF", "KIM", "NOCTX", "FISMCTX", "OPIF-scale") if Path(D.dir[x]).is_dir()]
    for m in MODELS:
        L = {x: D.fwd(x, m)[..., 0] for x in arms}
        base = okO & np.all([finite(L[x]) for x in ("OPIF", "KIM")], axis=0)
        k = D.selF & base
        A, B = mape0(L["OPIF"][:, k], O[k]), mape0(L["KIM"][:, k], O[k])
        iA.append(cmp_indep(T, "X2-A", m, "forward isolated, complete observation", "OPIF - Kim setting, 0.1-0.8 nm MAPE against the GOES observation", A, B, nb))
        eo, idx = absorption_err(10 ** L["OPIF"][:, k].mean(0), O[k], D.peakF[k]); ek, _ = absorption_err(10 ** L["KIM"][:, k].mean(0), O[k], D.peakF[k])
        r = fboot(eo - ek)
        iB.append(T.add(part="X2-B", model=m, set=f"forward isolated, daytime ({len(idx)})", comparison="OPIF - Kim setting, 10 MHz absorption MAE (dB), truth from the GOES observation",
                        a=float(eo.mean()), b=float(ek.mean()), d=r[0], lo=r[1], hi=r[2], p=r[3]))
        sets = {"forward isolated": D.selF & base, "forward isolated, no defect (rule D)": D.selF & base & ~D.defF,
                "forward isolated, FISM2 lacks the flare": D.selF & base & D.defF, "forward outside the rule": ~D.selF & base,
                "forward all, FISM2 lacks the flare": base & D.defF}
        for sn, kk in sets.items():
            if not kk.any():
                continue
            for x in arms:
                if not finite(L[x])[kk].all():
                    kk = kk & finite(L[x])
            for x in arms:
                e = L[x][:, kk].mean(0) - np.log10(O[kk])
                T.add(part="X2 reported", model=m, set=f"{sn} ({kk.sum()})", comparison=f"{x}: 0.1-0.8 nm MAPE vs observation / vs FISM2; bias vs observation (dex)",
                      a=float(mape0(L[x][:, kk], O[kk]).mean()), b=float(mape0(L[x][:, kk], Y0[kk]).mean()), d=float(e.mean()),
                      note=f"MAPE vs observation minutes 0-29 {mape0(L[x][:, kk, :30], O[kk, :30]).mean():.1f}, 30-179 {mape0(L[x][:, kk, 30:], O[kk, 30:]).mean():.1f}; bias minutes 0-9 {e[:, :10].mean():+.3f}")
        try:                                                        # rebuilt test flares, by satellite generation
            OL = D.obsL(); To, Tk = D.test("OPIF", m)[..., 0], D.test("KIM", m)[..., 0]
            for lab, g in (("GOES 8-15", (D.satL > 0) & (D.satL <= 15)), ("GOES 16-18", D.satL >= 16)):
                kt = D.okL & g & np.isfinite(OL).all(1) & finite(To) & finite(Tk)
                if kt.any():
                    cmp_indep(T, "X2 reported", m, f"rebuilt test, {lab}, complete observation", "OPIF - Kim setting, 0.1-0.8 nm MAPE against the GOES observation",
                              mape0(To[:, kt], OL[kt]), mape0(Tk[:, kt], OL[kt]), nb)
        except Skip as e:
            print(f"[x2] test flares skipped ({e})")
    T.family("X2-A (0.1-0.8 nm MAPE vs observation, forward isolated)", iA, "against the observation OPIF is more accurate than the Kim setting", 1.0, "OPIF is not worse by more than 1.0 pt")
    T.family("X2-B (absorption MAE vs observation, forward isolated daytime)", iB, "against the observation OPIF has the smaller absorption error", 0.01, "OPIF is not worse by more than 0.01 dB")
    T.add(part="X2 counts", model="-", set="forward", comparison="flares / with complete observation / isolated with complete observation / rule D (all, isolated)",
          a=float(D.nF), b=float(okO.sum()), d=float((okO & D.selF).sum()), note=f"rule D: {int(D.defF.sum())} all, {int((D.defF & D.selF).sum())} isolated")
    pd.DataFrame(chk).to_csv(out / "x2_obs_target_check.csv", index=False)
    T.save(out, "x2_obs_scores")


# ---------------------------------------------------------------------------------------------------------------- X3
def pool_val(events):
    """Targets and satellites of every pool row and the validation indices of the GOES-input pools (no training, no converter)."""
    os.environ.update(FISM_PROTOCOL="full", FISM_EVENTS=str(events), FISM_INPUT="goes_b", FISM_EXCLUDE_NEAR_TEST_H="0", FISM_ISSUE_DELAY="0",
                      FISM_PREDICT_EXTRA="0", FISM_PREDICT_OPS="0", FISM_PREDICT_NEXT="0", FISM_PREDICT_FORWARD="0", FISM_SPLIT_LIKE_GOES="0")
    from src.data import pool
    pool.load_full.cache_clear()
    X, Y, names, meta, tr, va, te, te_latis = pool.load_full()
    d = np.load(events, allow_pickle=False)
    sat_by_peak = dict(zip(pd.to_datetime(pd.Series(d["peak"].astype(str))).dt.floor("min"), d["goes_sat"].astype(int)))
    sat = np.array([sat_by_peak.get(pd.Timestamp(t).floor("min"), -1) for t in meta["peak_time"].values])
    return np.asarray(va), Y, sat


def val_preds(d, m):
    vs = [np.load(f, allow_pickle=False) for f in sorted(glob.glob(f"{d}/val_{m}_s*.npz"))]
    if len(vs) != 5:
        raise Skip(f"{d}: expected 5 validation files of {m}")
    assert all(np.array_equal(v["idx"], vs[0]["idx"]) for v in vs)
    return vs[0]["idx"], np.stack([v["pred_log"].astype(np.float64) for v in vs])


def part_x3(D, out, nb):
    T = Table(); d1, d2 = D.dir["OPIF"], D.dir["OPIF-scale"]
    if not Path(d2).is_dir():
        raise Skip(f"folder missing: {d2}")
    va, Yp, satp = pool_val(D.a.events or D.C / "data/processed/events_latis.npz")
    ok_bias, ok_acc = [], []
    for m in MODELS:
        i1, L1 = val_preds(d1, m); i2, L2 = val_preds(d2, m)
        if not (np.array_equal(i1, i2) and set(i1.tolist()) == set(va.tolist())):
            raise Skip("validation rows of the two runs differ from each other or from the pool")
        Yv, sat = Yp[i1], satp[i1]; new = sat >= 16
        b1 = (L1.mean(0)[new, :10, 0] - np.log10(Yv[new, :10, 0])).mean(1); b2 = (L2.mean(0)[new, :10, 0] - np.log10(Yv[new, :10, 0])).mean(1)
        r1, r2 = fboot(b1), fboot(b2)
        T.add(part="X3 rule 1", model=m, set=f"validation, GOES 16+ ({new.sum()})", comparison="mean log10 bias of 0.1-0.8 nm, minutes 0-9: scale arm / OPIF v1 (dex)",
              a=r2[0], b=r1[0], d=abs(r2[0]) / max(abs(r1[0]), 1e-12), lo=r2[1], hi=r2[2], note=f"v1 interval [{r1[1]:+.3f}, {r1[2]:+.3f}]; d = |scale| / |v1|, rule: <= 0.5")
        ok_bias.append(bool(new.any()) and abs(r2[0]) <= 0.5 * abs(r1[0]))
        i = cmp_indep(T, "X3 rule 2", m, "validation", "scale arm - OPIF v1, seed-mean MAPE4", mape_ev(L2, Yv), mape_ev(L1, Yv), nb)
        T.rows[i]["note"] = "rule: upper end < +0.3 pt"; ok_acc.append(T.rows[i]["hi"] < 0.3)
        old = (sat > 0) & (sat <= 15)
        T.add(part="X3 reported", model=m, set=f"validation, GOES 8-15 ({old.sum()})", comparison="mean log10 bias of 0.1-0.8 nm, minutes 0-9: scale arm / OPIF v1 (dex)",
              a=float((L2.mean(0)[old, :10, 0] - np.log10(Yv[old, :10, 0])).mean()), b=float((L1.mean(0)[old, :10, 0] - np.log10(Yv[old, :10, 0])).mean()))
    adopt = bool(all(ok_bias) and all(ok_acc))
    T.dec.append(dict(family="X3 adoption (validation flares only)", answer="scale arm ADOPTED as OPIF v2" if adopt else "not adopted - OPIF keeps its inputs",
                      detail=f"rule 1 (bias halved) {ok_bias}, rule 2 (MAPE4 upper end < +0.3 pt) {ok_acc}"))
    json.dump(dict(adopt="scale" if adopt else "none", rule_bias=[bool(v) for v in ok_bias], rule_mape=[bool(v) for v in ok_acc]), open(out / "x3_decision.json", "w"))
    if adopt:                                                       # scored once, after the decision; does not change it
        for m in MODELS:
            L1, L2 = D.fwd("OPIF", m), D.fwd("OPIF-scale", m); k = D.selF & finite(L1) & finite(L2)
            cmp_indep(T, "X3 after adoption", m, "forward isolated", "OPIF v2 - v1, seed-mean MAPE4", mape_ev(L2[:, k], D.YF[k]), mape_ev(L1[:, k], D.YF[k]), nb)
            cmp_indep(T, "X3 after adoption", m, "forward isolated", "OPIF v2 - v1, 0.1-0.8 nm MAPE", mape0(L2[:, k][..., 0], D.YF[k, :, 0]), mape0(L1[:, k][..., 0], D.YF[k, :, 0]), nb)
            kk = k & ~D.defF
            T.add(part="X3 after adoption", model=m, set=f"forward isolated, rule D ({kk.sum()})", comparison="mean log10 bias of 0.1-0.8 nm, minutes 0-9: v2 / v1 (dex)",
                  a=float((L2[:, kk].mean(0)[:, :10, 0] - np.log10(D.YF[kk, :10, 0])).mean()), b=float((L1[:, kk].mean(0)[:, :10, 0] - np.log10(D.YF[kk, :10, 0])).mean()))
            T1, T2 = D.test("OPIF", m), D.test("OPIF-scale", m); kt = D.okL & finite(T1) & finite(T2)
            cmp_indep(T, "X3 after adoption", m, "rebuilt test", "OPIF v2 - v1, seed-mean MAPE4", mape_ev(T2[:, kt], D.yL[kt]), mape_ev(T1[:, kt], D.yL[kt]), nb)
    T.save(out, "x3_harmonize")


# ---------------------------------------------------------------------------------------------------------------- X4 / X5
def compose(FA, issues, FN, td, tm, superpose=True):
    """Forecast in force, linear units -> log10. FA (S, n, 180, 4) first forecast; issues = [(k, FBk)] later issues in ascending k
    (used from minute k if complete and, when a next declaration exists, k < t_decl); FN forecast issued at the next declared
    maximum (read at lead t - t_max); td / tm (n,) declaration and maximum minutes (-1 = none).
    From t_decl on: F_prev(t) + max(F_new(t - t_max) - F_prev(t_max), 0), F_prev = the forecast in force just before."""
    P = 10 ** FA
    for k, FB in issues:
        ok = np.isfinite(FB).all((0, 2, 3)) & ((td < 0) | (td > k))
        P[:, ok, k:] = 10 ** FB[:, ok, k:]
    if superpose:
        for i in np.where((td >= 0) & np.isfinite(FN).all((0, 2, 3)))[0]:
            t = np.arange(int(td[i]), 180); prev = P[:, i].copy()
            P[:, i, t] = prev[:, t] + np.maximum(10 ** FN[:, i, t - int(tm[i])] - prev[:, int(tm[i])][:, None, :], 0.0)
    return np.log10(P)


def part_x4(D, out, nb):
    a = D.a; C = D.C; tag = a.tag; T = Table(); res = C / "results"; proc = C / "data/processed"
    hs = "h" if tag.endswith("h") else ""
    rows_csv = proc / f"x_merged_rows{hs}.csv"
    dA = res / f"p2_zscore_full_in-goes_convnn_next_{tag}"
    dB = {k: res / f"p2_zscore_full_in-goes_convnn_d{k}_{tag}" for k in (10, 20, 30)}
    if not (rows_csv.exists() and dA.is_dir() and dB[10].is_dir()):
        raise Skip(f"merged runs missing ({dA.name}, {dB[10].name} or {rows_csv.name})")
    R = pd.read_csv(rows_csv); nM = len(R); fw = R[R.src == 1]; mrow = fw.merged_row.values; frow = fw.src_row.values
    td_all, tm_all = np.where(R.has_next, R.t_decl, -1).astype(int), np.where(R.has_next, R.t_max, -1).astype(int)
    det = pd.read_csv(D.detF); own = np.full(D.nF, np.nan); own[det["row"].values.astype(int)] = det["own_raw_k2"].values
    declared = (own >= 0) & (own <= 4)
    Y, sel, dfc = D.YF[frow], D.selF[frow], D.defF[frow]; td, tm, dec = td_all[mrow], tm_all[mrow], declared[frow]
    mask = np.zeros((len(frow), 180), bool); mask[:, 2:] = True
    rolling = all(v.is_dir() for v in dB.values())
    Em = np.load(proc / f"x_events_merged{hs}.npz", allow_pickle=False); Y_ds = Em["Y"].astype(np.float64)
    iA, iB, iC, i5a, i5b = [], [], [], [], []
    for m in MODELS:
        FA_all = by_row(dA, "oofN", m, "extra_rows.csv", "dataset_row", nM); FN_all = by_row(dA, "oofX", m, "next_rows.csv", "dataset_row", nM)
        FB_all = {k: by_row(v, "oofN", m, "extra_rows.csv", "dataset_row", nM) for k, v in dB.items() if v.is_dir()}
        FA, FN = FA_all[:, mrow], FN_all[:, mrow]; FB = {k: v[:, mrow] for k, v in FB_all.items()}
        K = D.fwd("KIM", m)[:, frow]
        if not tag.endswith("h"):                                  # the merged run must reproduce the P17 forecasts of OPIF v1
            Lp = D.fwd("OPIF", m)[:, frow]; both = finite(FA) & finite(Lp)
            T.add(part="X4 check", model=m, set=f"forward ({both.sum()})", comparison="first forecast of the merged run vs P17 (max |dlog10|)", a=float(np.abs(FA[:, both] - Lp[:, both]).max()))
        Cc = compose(FA, [(10, FB[10])], FN, td, tm)               # OPIF as in the paper + superposition (P15)
        base = finite(FA) & finite(K) & np.isfinite(Y).all((1, 2))
        k = base & dec
        iA.append(cmp_indep(T, "X4-A", m, "forward, declared, all flares", "OPIF forecast in force - Kim setting, MAPE4 minutes 2-179", mape_ev(Cc[:, k], Y[k], mask[k]), mape_ev(K[:, k], Y[k], mask[k]), nb))
        for sn, kk in (("forward isolated, declared", k & sel), ("forward outside the rule, declared", k & ~sel), ("forward declared, rule D", k & ~dfc), ("forward declared, X class", k & D.isXF[frow]),
                       ("forward declared, X class, rule D", k & D.isXF[frow] & ~dfc)):
            i = cmp_indep(T, "X4 reported", m, sn, "OPIF forecast in force - Kim setting, MAPE4 minutes 2-179", mape_ev(Cc[:, kk], Y[kk], mask[kk]), mape_ev(K[:, kk], Y[kk], mask[kk]), nb)
            if sn.endswith("X class, rule D"):
                T.rows[i]["note"] = "added after the first results (patch_v25); not in a family"
        steps = {"first forecast only": FA, "+ re-issue at +10 min": compose(FA, [(10, FB[10])], FN, td, tm, superpose=False), "+ superposition at the next declaration": Cc}
        for sn, Ls in steps.items():
            T.add(part="X4 reported", model=m, set=f"forward, declared, all flares ({k.sum()})", comparison=f"components: {sn}", a=float(mape_ev(Ls[:, k], Y[k], mask[k]).mean()), b=float(mape_ev(K[:, k], Y[k], mask[k]).mean()),
                  note=f"0.1-0.8 nm: {mape0(Ls[:, k][..., 0], Y[k, :, 0], mask[k]).mean():.2f} vs Kim setting {mape0(K[:, k][..., 0], Y[k, :, 0], mask[k]).mean():.2f}")
        try:
            Pg = D.fwd("PAPER-GOES", PAPER[m])[:, frow]; kk = k & finite(Pg)
            iB.append(cmp_indep(T, "X4-B", m, "forward, declared, all flares", f"OPIF forecast in force - Kim et al. model ({PAPER[m]}) with GOES input, MAPE4 minutes 2-179", mape_ev(Cc[:, kk], Y[kk], mask[kk]), mape_ev(Pg[:, kk], Y[kk], mask[kk]), nb))
            T.rows[iB[-1]]["note"] = "forecasts of the Kim et al. model from " + D.route[("PAPER-GOES", PAPER[m])]
        except Skip as e:
            print(f"[x4] X4-B skipped for {m} ({e})")
        try:                                                        # the same against the observation (0.1-0.8 nm)
            Ob = D.obsF()[frow]; kk = k & np.isfinite(Ob).all(1)
            cmp_indep(T, "X4 reported", m, "forward, declared, complete observation", "OPIF forecast in force - Kim setting, 0.1-0.8 nm MAPE vs observation, minutes 2-179", mape0(Cc[:, kk][..., 0], Ob[kk], mask[kk]), mape0(K[:, kk][..., 0], Ob[kk], mask[kk]), nb)
        except Skip as e:
            print(f"[x4] observation scoring skipped ({e})")
        # X4-C: P15 out of sample (F_prev = first forecast, exactly as P15), forward flares outside the rule with a next declaration
        nx = finite(FA) & finite(FN) & (td >= 0) & ~sel & np.isfinite(Y).all((1, 2))
        SU, ST = compose(FA, [], FN, td, tm), FA.copy()
        for i in np.where(nx)[0]:
            t = np.arange(int(td[i]), 180); ST[:, i, t] = FN[:, i, t - int(tm[i])]
        after = np.arange(180)[None, :] >= td[:, None]; early = nx & (td < 60)
        r = hpair(mape_ev(SU[:, early], Y[early], after[early]) - mape_ev(ST[:, early], Y[early], after[early]), nb)
        iC.append(T.add(part="X4-C", model=m, set=f"forward outside the rule, next declaration < 60 min ({early.sum()})", comparison="superposition - stitched, MAPE4 from t_decl (P15 out of sample)",
                        a=float(mape_ev(SU[:, early], Y[early], after[early]).mean()), b=float(mape_ev(ST[:, early], Y[early], after[early]).mean()), d=r[0], lo=r[1], hi=r[2], p=r[3]))
        er = early & ~dfc; r = hpair(mape_ev(SU[:, er], Y[er], after[er]) - mape_ev(ST[:, er], Y[er], after[er]), nb)
        T.add(part="X4 reported", model=m, set=f"forward outside the rule, next declaration < 60 min, rule D ({er.sum()})", comparison="superposition - stitched, MAPE4 from t_decl",
              d=r[0], lo=r[1], hi=r[2], p=r[3], note="added after the first results (patch_v25); not in a family")
        for lab, P_, Q_ in (("superposition - single", SU, FA), ("stitched - single", ST, FA), ("superposition - stitched", SU, ST)):
            r = hpair(mape_ev(P_[:, nx], Y[nx]) - mape_ev(Q_[:, nx], Y[nx]), nb)
            T.add(part="X4 reported", model=m, set=f"forward outside the rule, next declaration ({nx.sum()})", comparison=f"{lab}, MAPE4 180 min", a=float(mape_ev(P_[:, nx], Y[nx]).mean()), b=float(mape_ev(Q_[:, nx], Y[nx]).mean()), d=r[0], lo=r[1], hi=r[2], p=r[3])
        # regression check on the dataset flares outside the rule: the P15 numbers (87 flares, -3.36 / -4.56 pt with OPIF v1)
        ds = R[(R.src == 0) & ~R.selected & ~R.is_test & R.has_next]; dr = ds.merged_row.values
        A0, N0 = FA_all[:, dr], FN_all[:, dr]; y0 = Y_ds[dr]; t0, m0 = td_all[dr], tm_all[dr]; ok0 = finite(A0) & finite(N0)
        S0, Q0 = compose(A0, [], N0, t0, m0), A0.copy()
        for i in np.where(ok0)[0]:
            t = np.arange(int(t0[i]), 180); Q0[:, i, t] = N0[:, i, t - int(m0[i])]
        e0 = ok0 & (t0 < 60); af0 = np.arange(180)[None, :] >= t0[:, None]
        T.add(part="X4 check", model=m, set=f"dataset outside the rule, next declaration < 60 min ({e0.sum()} of {ok0.sum()})", comparison="superposition - stitched from t_decl (P15: -3.36 / -4.56 pt on 87 flares; the Kim-setting filter of P15 is not applied here)",
              a=float(mape_ev(S0[:, e0], y0[e0], af0[e0]).mean()), b=float(mape_ev(Q0[:, e0], y0[e0], af0[e0]).mean()), d=float((mape_ev(S0[:, e0], y0[e0], af0[e0]) - mape_ev(Q0[:, e0], y0[e0], af0[e0])).mean()))
        if rolling:                                                 # X5: re-issue every 10 minutes up to +30
            Rr = compose(FA, [(10, FB[10]), (20, FB[20]), (30, FB[30])], FN, td, tm)
            m20 = np.zeros((len(frow), 180), bool); m20[:, 20:] = True
            kk = base & dec & sel
            r = hpair(mape_ev(Rr[:, kk], Y[kk], m20[kk]) - mape_ev(Cc[:, kk], Y[kk], m20[kk]), nb)
            i5b.append(T.add(part="X5-B", model=m, set=f"forward isolated, declared ({kk.sum()})", comparison="re-issue at +10/+20/+30 - re-issue at +10 only, MAPE4 minutes 20-179",
                             a=float(mape_ev(Rr[:, kk], Y[kk], m20[kk]).mean()), b=float(mape_ev(Cc[:, kk], Y[kk], m20[kk]).mean()), d=r[0], lo=r[1], hi=r[2], p=r[3]))
            cmp_indep(T, "X5 reported", m, "forward, declared, all flares", "rolling forecast in force - Kim setting, MAPE4 minutes 2-179", mape_ev(Rr[:, k], Y[k], mask[k]), mape_ev(K[:, k], Y[k], mask[k]), nb)
            LA = stack(dA, "oofL", m); LB = {q: stack(dB[q], "oofL", m) for q in (10, 20, 30)}; none = -np.ones(96, int)
            kt = D.okL & finite(LA) & np.all([finite(v) for v in LB.values()], axis=0); t20 = np.zeros((96, 180), bool); t20[:, 20:] = True
            Rt = compose(LA, [(10, LB[10]), (20, LB[20]), (30, LB[30])], LA, none, none, superpose=False); Ct = compose(LA, [(10, LB[10])], LA, none, none, superpose=False)
            r = hpair(mape_ev(Rt[:, kt], D.yL[kt], t20[kt]) - mape_ev(Ct[:, kt], D.yL[kt], t20[kt]), nb)
            i5a.append(T.add(part="X5-A", model=m, set=f"rebuilt test ({kt.sum()})", comparison="re-issue at +10/+20/+30 - re-issue at +10 only, MAPE4 minutes 20-179",
                             a=float(mape_ev(Rt[:, kt], D.yL[kt], t20[kt]).mean()), b=float(mape_ev(Ct[:, kt], D.yL[kt], t20[kt]).mean()), d=r[0], lo=r[1], hi=r[2], p=r[3]))
            for q, prev in ((10, LA), (20, LB[10]), (30, LB[20])):
                mq = np.zeros((96, 180), bool); mq[:, q:] = True
                r = hpair(mape_ev(LB[q][:, kt], D.yL[kt], mq[kt]) - mape_ev(prev[:, kt], D.yL[kt], mq[kt]), nb)
                T.add(part="X5 reported", model=m, set=f"rebuilt test ({kt.sum()})", comparison=f"issue at +{q} min - the issue before it, MAPE4 for lead >= {q} min", d=r[0], lo=r[1], hi=r[2], p=r[3],
                      note=f"0.1-0.8 nm: {(mape0(LB[q][:, kt][..., 0], D.yL[kt, :, 0], mq[kt]) - mape0(prev[:, kt][..., 0], D.yL[kt, :, 0], mq[kt])).mean():+.2f} pt")
    T.family("X4-A (forecast in force vs Kim setting, all declared forward flares)", iA, "scored as operated, OPIF is more accurate than the Kim setting")
    if len(iB) == 2:
        T.family("X4-B (forecast in force vs Kim et al. models with GOES input)", iB, "scored as operated, OPIF is more accurate than the Kim et al. models driven by the real-time input")
    T.family("X4-C (P15 out of sample)", iC, "replicated: the superposition re-issue improves on the stitched re-issue")
    if len(i5a) == 2:
        T.family("X5-A (rolling re-issue, rebuilt test)", i5a, "adopted: re-issue every 10 min up to +30 min")
        T.family("X5-B (rolling re-issue, forward isolated)", i5b, "replicated on the forward flares")
    T.add(part="X4 counts", model="-", set="forward", comparison="flares in the merged file / declared within 4 min / with a next declaration / with more than one later declaration",
          a=float(len(frow)), b=float(dec.sum()), d=float((td >= 0).sum()), note=f"more than one later declaration: {int((fw.n_later_declarations.values > 1).sum())}")
    T.save(out, f"{tag}_inforce")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orig", required=True, help="fism2_repro (original code, no context inputs)")
    ap.add_argument("--ctx", required=True, help="fism2_repro_ctx (context inputs)")
    ap.add_argument("--out", required=True); ap.add_argument("--part", nargs="+", default=["x2", "x1", "x3", "x4"])
    ap.add_argument("--events", default=None, help="dataset events of the ctx copy (default <ctx>/data/processed/events_latis.npz)")
    ap.add_argument("--forward", default=None, help="default <orig>/data/processed/events_forward.npz")
    ap.add_argument("--tag", default="x4", help="tag of the merged runs (x4, or x4h for the harmonized OPIF v2)")
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); D = Data(a); done, bad = [], []
    for p in a.part:
        print(f"\n===== {p} =====", flush=True)
        try:
            {"x1": part_x1, "x2": part_x2, "x3": part_x3, "x4": part_x4}[p](D, out, a.n_boot); done.append(p)
        except Skip as e:
            print(f"[{p}] SKIPPED: {e}")
        except Exception:                                           # noqa: BLE001 - the other parts still run
            import traceback
            traceback.print_exc(); bad.append(p); print(f"[{p}] FAILED (see the traceback above); the remaining parts continue", flush=True)
    print(f"\nfinished: {done or 'nothing'}" + (f"; FAILED: {bad}" if bad else "") + f" -> {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
