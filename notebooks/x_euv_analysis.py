"""X6 (= P20): the EUV bands against observations instead of FISM2 (design: docs/decisions.md 2026-11-30 P20 and
docs/decisions_append_x28.md, fixed before any EUV observation was downloaded). Descriptive only; no training, no adoption.

    python notebooks/x_euv_analysis.py --orig <fism2_repro> --ctx <fism2_repro_ctx> --out <dir> [--obs-dir <ctx>/data/processed]

Observations (scripts/x_fetch_euv.py): x_euvobs_eve.npz - SDO/EVE Level 2 spectra integrated over 9.0-9.9, 13.0-13.9 and
30.0-30.9 nm (2010-05 .. 2014-05; rebuilt test and validation flares); x_euvobs_euvs.npz - GOES-R EUVS He II 30.4 nm line
irradiance for the 30.0-30.9 nm band (2017-; forward flares, later test and validation flares).
Per flare and band, over the observed minutes of the 180 minutes from the peak (at least 150), in log10:
  shape error  = RMS of (A - observation) after removing its mean (one offset per flare and band; dex) - independent of the
                 calibration of either side, and of any level correction of a forecast;
  correlation  = Pearson correlation of the two log profiles;
  offset       = mean of (A - observation) (dex; a line against a band for EUVS, so only its spread is meaningful there);
  decay amplitude = maximum of the 5-min running mean minus the mean of minutes 150-179 (dex).
A = the FISM2 target, the OPIF forecast (mean of the 5 seeds) and the forecasts of the comparison arms.
Tables: x6_euv_observation.csv (+ _decisions.csv, empty: nothing is decided here) and x6_euv_flares.csv (one line per flare,
band and source, for figures). The flares with a catalogue peak from 2026-11-01 on are never scored.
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
from x_extra_analysis import MODELS, PAPER, Skip, Table, fboot, finite  # noqa: E402

BANDS = ("0.1-0.8 nm", "9.0-9.9 nm", "13.0-13.9 nm", "30.0-30.9 nm")
MIN_VALID = 150
SEAL = np.datetime64("2026-11-01T00:00")
ARMS = (("KIM", "Kim setting (FISM2 input, not real time)"), ("PAPER-GOES", "Kim et al. model with GOES input"), ("NOCTX", "OPIF without the context inputs"))


def stats(A, O):
    """A, O (n, 180) log10 with NaN. -> shape error, correlation, offset, number of common minutes (each (n,); NaN below MIN_VALID)."""
    v = np.isfinite(A) & np.isfinite(O); n = v.sum(1); d = np.where(v, A - O, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        off = np.nanmean(d, 1) if len(d) else np.zeros(0); sh = np.sqrt(np.nanmean((d - off[:, None]) ** 2, 1)) if len(d) else np.zeros(0)
        a = np.where(v, A, np.nan); o = np.where(v, O, np.nan)
        a = a - np.nanmean(a, 1, keepdims=True); o = o - np.nanmean(o, 1, keepdims=True)
        cc = np.nansum(a * o, 1) / np.sqrt(np.nansum(a * a, 1) * np.nansum(o * o, 1))
    bad = n < MIN_VALID
    return np.where(bad, np.nan, sh), np.where(bad, np.nan, cc), np.where(bad, np.nan, off), n


def amplitude(X):
    """Decay amplitude (dex) of (n, 180) log10 profiles: maximum of the 5-min running mean minus the mean of minutes 150-179."""
    n = len(X); out = np.full(n, np.nan)
    for i in range(n):
        x = X[i]; ok = np.isfinite(x)
        if ok.sum() < MIN_VALID or ok[150:].sum() < 10:
            continue
        w = np.array([np.nanmean(x[j:j + 5]) if np.isfinite(x[j:j + 5]).sum() >= 3 else np.nan for j in range(176)])
        if np.isfinite(w).any():
            out[i] = np.nanmax(w) - np.nanmean(x[150:])
    return out


def load_obs(f):
    z = np.load(f, allow_pickle=False); pre = int(z["pre"]); o = z["obs"].astype(float)[:, pre:pre + 180]
    return dict(key=z["key"].astype(str), group=z["group"].astype(str), idx=z["idx"].astype(int), peak=pd.to_datetime(pd.Series(z["peak"].astype(str))).values,
                obs=np.log10(np.where(o > 0, o, np.nan)), sat=z["sat"].astype(int) if "sat" in z.files else None)


class Forecasts:
    """Targets and ensemble forecasts (log10) of one group of flares, addressed by the index stored with the observations."""

    def __init__(self, D):
        self.D = D; self._val = None

    def _pool(self):
        if self._val is None:
            va, Y, _ = XA.pool_val(self.D.a.events or self.D.C / "data/processed/events_latis.npz"); self._val = (np.asarray(va), Y)
        return self._val

    def truth(self, group, idx):
        D = self.D
        Y = D.yL[idx] if group == "test" else D.YF[idx] if group == "fwd" else self._pool()[1][idx]
        return np.log10(np.where(Y > 0, Y, np.nan))

    def forecast(self, arm, m, group, idx):
        """(n, 180, 4) mean of the seeds; rows without a forecast are NaN."""
        D = self.D; mm = PAPER[m] if arm.startswith("PAPER") else m
        if group == "test":
            return D.test(arm, mm).mean(0)[idx]
        if group == "fwd":
            return D.fwd(arm, mm).mean(0)[idx]
        folders = [D.dir[arm]] if arm in D.dir else []
        folders += [d for d in D.test_dirs(arm, mm) if d not in folders]
        for d in folders:
            try:
                vi, Lv = XA.val_preds(d, mm)
            except Skip:
                continue
            pos = {int(p): j for j, p in enumerate(vi)}; out = np.full((len(idx), 180, 4), np.nan); L = Lv.mean(0)
            for j, p in enumerate(idx):
                if int(p) in pos:
                    out[j] = L[pos[int(p)]]
            return out
        raise Skip(f"no validation forecasts of {arm} {mm}")


def diff_row(T, part, m, setname, comp, a, b, nb, note=None):
    k = np.isfinite(a) & np.isfinite(b)
    if not k.any():
        return T.add(part=part, model=m, set=f"{setname} (0)", comparison=comp, note="no flares with both values")
    r = fboot((a - b)[k], B=nb)
    return T.add(part=part, model=m, set=f"{setname} ({int(k.sum())})", comparison=comp, a=float(a[k].mean()), b=float(b[k].mean()), d=r[0], lo=r[1], hi=r[2], p=r[3], note=note)


def part_x6(D, out, nb, obs_dir):
    T = Table(); FC = Forecasts(D); per_flare = []; any_obs = False
    sources = (("EVE", obs_dir / "x_euvobs_eve.npz", ((0, 1), (1, 2), (2, 3)), "SDO/EVE band integral"),
               ("EUVS", obs_dir / "x_euvobs_euvs.npz", ((None, 3),), "GOES-R EUVS He II 30.4 nm line"))
    for sname, f, bandmap, what in sources:
        if not f.exists():
            print(f"[x6] {sname}: {f} missing - skipped"); continue
        any_obs = True; ob = load_obs(f); part = f"X6 {sname}"
        keep = ob["peak"] < SEAL
        groups = [("test", "rebuilt test", ob["group"] == "test"), ("val", "validation", ob["group"] == "val")]
        fw = ob["group"] == "fwd"
        if fw.any():
            sel = np.zeros(len(fw), bool); dfc = np.zeros(len(fw), bool); sel[fw] = D.selF[ob["idx"][fw]]; dfc[fw] = D.defF[ob["idx"][fw]]
            groups += [("fwd", "forward isolated", fw & sel), ("fwd", "forward isolated, no defect (rule D)", fw & sel & ~dfc), ("fwd", "forward outside the rule", fw & ~sel)]
        for g, glabel, gm in groups:
            gm = gm & keep
            if not gm.any():
                continue
            idx = ob["idx"][gm]
            try:
                truth = FC.truth(g, idx)
            except Exception as e:  # noqa: BLE001 - the validation targets need the pool
                print(f"[x6] {sname} {glabel}: targets not available ({type(e).__name__}: {e})"); continue
            for ob_b, tb in bandmap:
                O = ob["obs"][gm] if ob_b is None else ob["obs"][gm][:, :, ob_b]; Yb = truth[:, :, tb]; setn = f"{glabel}, {BANDS[tb]}"
                shF, ccF, ofF, n = stats(Yb, O); amO, amF = amplitude(O), amplitude(Yb); ok = np.isfinite(shF)
                T.add(part=part, model="-", set=f"{setn} ({int(ok.sum())} of {int(gm.sum())} flares with >= {MIN_VALID} observed minutes)",
                      comparison=f"FISM2 target vs observation ({what}): shape error dex (a), median correlation of the log profiles (b), mean level offset dex (d)",
                      a=float(np.nanmean(shF)) if ok.any() else float("nan"), b=float(np.nanmedian(ccF)) if ok.any() else float("nan"), d=float(np.nanmean(ofF)) if ok.any() else float("nan"),
                      note=f"spread of the level offset between flares (sd) {np.nanstd(ofF):.3f} dex" if ok.any() else None)
                diff_row(T, part, "-", setn, "decay amplitude (dex): FISM2 target (a) - observation (b)", amF, amO, nb)
                rec = dict(source=sname, band=BANDS[tb], group=glabel, key=ob["key"][gm], idx=idx, peak=ob["peak"][gm], n_minutes=n, shape_fism2=shF, corr_fism2=ccF, offset_fism2=ofF, amp_obs=amO, amp_fism2=amF)
                for m in MODELS:
                    try:
                        Lo = FC.forecast("OPIF", m, g, idx)[:, :, tb]
                    except Skip as e:
                        print(f"[x6] {sname} {glabel} {m}: OPIF forecasts not available ({e})"); continue
                    shP, ccP, ofP, _ = stats(Lo, O); shPF, ccPF, _, _ = stats(Lo, np.where(np.isfinite(O), Yb, np.nan)); amP = amplitude(np.where(np.isfinite(O), Lo, np.nan))
                    kk = np.isfinite(shP)
                    T.add(part=part, model=m, set=f"{setn} ({int(kk.sum())})", comparison="OPIF forecast vs observation: shape error dex (a), median correlation (b), mean level offset dex (d)",
                          a=float(np.nanmean(shP)) if kk.any() else float("nan"), b=float(np.nanmedian(ccP)) if kk.any() else float("nan"), d=float(np.nanmean(ofP)) if kk.any() else float("nan"))
                    T.add(part=part, model=m, set=f"{setn} ({int(np.isfinite(shPF).sum())})", comparison="OPIF forecast vs FISM2 target, on the observed minutes: shape error dex (a), median correlation (b)",
                          a=float(np.nanmean(shPF)) if np.isfinite(shPF).any() else float("nan"), b=float(np.nanmedian(ccPF)) if np.isfinite(ccPF).any() else float("nan"))
                    diff_row(T, part, m, setn, "shape error against the observation (dex): OPIF forecast (a) - FISM2 target (b)", shP, shF, nb,
                             note="main descriptive comparison of P20; positive = the forecast is farther from the observed shape than FISM2 itself")
                    diff_row(T, part, m, setn, "correlation with the observation: OPIF forecast (a) - FISM2 target (b)", ccP, ccF, nb)
                    diff_row(T, part, m, setn, "decay amplitude (dex): OPIF forecast (a) - observation (b)", amP, amO, nb)
                    for arm, label in ARMS:
                        try:
                            La = FC.forecast(arm, m, g, idx)[:, :, tb]
                        except (Skip, KeyError) as e:
                            print(f"[x6] {sname} {glabel} {m}: {arm} not available ({e})"); continue
                        shA, _, _, _ = stats(La, O)
                        diff_row(T, part, m, setn, f"shape error against the observation (dex): OPIF forecast (a) - {label} (b)", shP, shA, nb)
                    rec.update({f"shape_opif_{m}": shP, f"corr_opif_{m}": ccP, f"offset_opif_{m}": ofP, f"amp_opif_{m}": amP})
                per_flare.append(pd.DataFrame(rec))
    if not any_obs:
        raise Skip(f"no observation file in {obs_dir} (scripts/x_fetch_euv.py)")
    T.save(out, "x6_euv_observation")
    if per_flare:
        pd.concat(per_flare, ignore_index=True).to_csv(out / "x6_euv_flares.csv", index=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orig", required=True); ap.add_argument("--ctx", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--obs-dir", default=None, help="folder of x_euvobs_eve.npz / x_euvobs_euvs.npz (default <ctx>/data/processed)")
    ap.add_argument("--events", default=None); ap.add_argument("--forward", default=None)
    ap.add_argument("--tag", default="x4"); ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); D = XA.Data(a)
    try:
        part_x6(D, out, a.n_boot, Path(a.obs_dir) if a.obs_dir else D.C / "data/processed")
    except Skip as e:
        print(f"[x6] SKIPPED: {e}"); return 0
    print(f"\nfinished: x6 -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
