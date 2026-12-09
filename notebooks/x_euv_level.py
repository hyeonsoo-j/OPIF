"""patch_v29: X6b, X6L and X1c (design: docs/decisions_append_x29.md, appended to docs/decisions.md before this is run).
No training and no download: the reduced observations of patch_v28 and the forecasts already on disk are read.

    python notebooks/x_euv_level.py --orig <fism2_repro> --ctx <fism2_repro_ctx> --out <dir> [--part x6b x6l x1c]
                                    [--obs-dir <ctx>/data/processed] [--clean-dir <out>/obs_clean]

  x6b  X6 (notebooks/x_euv_analysis.py) again after removing the minutes in which the observing satellite is in the shadow of
       the Earth. Rule: a minute is an eclipse minute when the observed 30.0-30.9 nm value (SDO/EVE band integral; GOES-R EUVS
       He II 30.4 nm line) is more than 0.3 dex below its median over the 180 minutes from the peak; these minutes and the 5
       minutes before and after each are removed in every band of the flare. -> x6b_euv_observation.csv, x6b_euv_flares.csv,
       x6b_eclipse_minutes.csv. Descriptive, no family.
  x6l  level of the EUV forecasts against the observation (X6 compares shapes only). Per flare and band: level difference =
       mean of log10 A - log10 observation on the common minutes (at least 150); scale constant c = median of that difference
       for the FISM2 target over the flares of the same source, band, group and satellite; level error = level difference - c;
       score = mean absolute level error. Family X6L-A: GOES-R EUVS, forward isolated, OPIF - Kim et al. model with GOES input.
       -> x6l_level.csv (+ _decisions.csv), x6l_level_flares.csv, x6l_scale_constants.csv.
  x1c  cost of the real-time input for the five models of Kim et al.: GOES input - FISM2 input, seed-mean MAPE4, with intervals.
       Family X1c-A: forward isolated, Holm over the five architectures. -> x1c_realtime_cost.csv (+ _decisions.csv).
A part whose inputs are missing is skipped with a message; a part that stops with an error does not stop the parts after it
(the exit code is then 1). The flares with a catalogue peak from 2026-11-01 on are never scored.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "notebooks")); sys.path.insert(0, str(ROOT / "scripts/download"))
import x_euv_analysis as XE  # noqa: E402
import x_extra_analysis as XA  # noqa: E402
from stitch_analysis import mape_ev  # noqa: E402
from x_euv_analysis import BANDS, SEAL, Forecasts, diff_row, load_obs, stats  # noqa: E402
from x_extra_analysis import ARCHS, MODELS, Skip, Table, cmp_indep, finite, mape0  # noqa: E402
from x_more_analysis import family3  # noqa: E402

DIP, PAD, MIN_SAT = 0.3, 5, 5
FILES = (("EVE", "x_euvobs_eve.npz", 2), ("EUVS", "x_euvobs_euvs.npz", None))      # source, file, index of the 30.0-30.9 nm series in obs
LEVEL_ARMS = (("NOCTX", "OPIF without the context inputs"), ("KIM", "Kim setting (FISM2 input, not real time)"),
              ("PAPER-GOES", "Kim et al. model with GOES input"), ("PAPER-FISM", "Kim et al. model with FISM2 input"),
              ("FISMCTX", "FISM2 input with the context inputs"), ("PAPER-GOES-CTX", "Kim et al. model with GOES input and the context inputs"))
S_BETTER = "against the observed He II 30.4 nm line the level of the OPIF forecast is closer than that of the models of Kim et al. driven by the real-time input"
S_WORSE = "against the observed He II 30.4 nm line the level of the models of Kim et al. driven by the real-time input is closer than that of the OPIF forecast"
C_COST = "driven by the real-time input the models of Kim et al. are less accurate than with their published input, on the flares after the data set"
C_GAIN = "driven by the real-time input the models of Kim et al. are more accurate than with their published input, on the flares after the data set"


# ---------------------------------------------------------------------------------------------------------------- X6b
def eclipse_minutes(o30, pre):
    """o30 (n, T) observed 30.0-30.9 nm values (linear, NaN = missing), pre = minutes before the peak in the array.
    -> (removed (n, T) bool, low (n, T) bool, depth (n,) lowest value below the window median in dex, NaN without a low minute)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        L = np.log10(np.where(o30 > 0, o30, np.nan))
    n, T = L.shape; med = np.full(n, np.nan); win = L[:, pre:pre + 180]
    for i in range(n):
        if np.isfinite(win[i]).any():
            med[i] = np.nanmedian(win[i])
    with np.errstate(invalid="ignore"):
        low = L < (med[:, None] - DIP)
    rem = low.copy()
    for s in range(1, PAD + 1):
        rem[:, s:] |= low[:, :-s]; rem[:, :-s] |= low[:, s:]
    depth = np.full(n, np.nan)
    for i in np.where(low.any(1))[0]:
        depth[i] = float(np.nanmin(np.where(low[i], L[i] - med[i], np.nan)))
    return rem, low, depth


def clean_obs(obs_dir: Path, clean_dir: Path):
    """Writes copies of the observation files without the eclipse minutes; returns the table of the flares touched."""
    clean_dir.mkdir(parents=True, exist_ok=True); rows = []; found = False
    for sname, fname, b30 in FILES:
        f = obs_dir / fname
        if not f.exists():
            print(f"[x6b] {sname}: {f} missing - skipped"); continue
        found = True; z = np.load(f, allow_pickle=False); obs = z["obs"].astype(float); pre = int(z["pre"])
        rem, low, depth = eclipse_minutes(obs if b30 is None else obs[:, :, b30], pre)
        out = obs.copy(); out[rem] = np.nan
        np.savez_compressed(clean_dir / fname, **{k: (out if k == "obs" else z[k]) for k in z.files})
        w = slice(pre, pre + 180)
        for i in np.where(rem[:, w].any(1))[0]:
            k = np.where(rem[i, w])[0]; one = obs[i, w] if b30 is None else obs[i, w, b30]
            rows.append(dict(source=sname, key=str(z["key"][i]), group=str(z["group"][i]), peak=str(z["peak"][i]), minutes_removed=int(len(k)), first_minute=int(k.min()),
                             last_minute=int(k.max()), minutes_low=int(low[i, w].sum()), lowest_dex_below_median=depth[i],
                             observed_before=int(np.isfinite(one).sum()), observed_after=int((np.isfinite(one) & ~rem[i, w]).sum())))
        print(f"[x6b] {sname}: eclipse minutes removed in {int(rem[:, w].any(1).sum())} of {len(obs)} flares")
    if not found:
        raise Skip(f"no observation file in {obs_dir} (scripts/x_fetch_euv.py, patch_v28)")
    return pd.DataFrame(rows, columns=["source", "key", "group", "peak", "minutes_removed", "first_minute", "last_minute", "minutes_low", "lowest_dex_below_median",
                                       "observed_before", "observed_after"])


def part_x6b(D, out, nb, obs_dir, clean_dir):
    E = clean_obs(obs_dir, clean_dir); E.to_csv(out / "x6b_eclipse_minutes.csv", index=False)
    print(E.to_string(index=False) if len(E) else "[x6b] no eclipse minute found")
    tmp = out / "x6b_tmp"; tmp.mkdir(exist_ok=True)
    XE.part_x6(D, tmp, nb, clean_dir)
    for name in ("x6_euv_observation.csv", "x6_euv_observation_decisions.csv", "x6_euv_flares.csv"):
        if (tmp / name).exists():
            shutil.move(str(tmp / name), str(out / name.replace("x6_", "x6b_", 1)))
    shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------------------------------------------- X6L
def scale_constants(off, sat):
    """off (n,) level difference of the FISM2 target against the observation, sat (n,). -> c (n,), table rows (sat, n, c, used)."""
    ok = np.isfinite(off); c = np.full(len(off), np.nan); rows = []
    if not ok.any():
        return c, rows
    c_all = float(np.median(off[ok]))
    for s in np.unique(sat):
        k = (sat == s) & ok; own = int(k.sum()) >= MIN_SAT; c[sat == s] = float(np.median(off[k])) if own else c_all
        rows.append(dict(satellite=int(s), flares=int(k.sum()), constant=float(np.median(off[k])) if k.any() else float("nan"), used=float(c[sat == s][0]) if (sat == s).any() else float("nan"),
                         own_constant=bool(own)))
    rows.append(dict(satellite=-1, flares=int(ok.sum()), constant=c_all, used=c_all, own_constant=True))
    return c, rows


def _abs_centered(e, k):
    out = np.full(len(e), np.nan)
    if k.any():
        out[k] = np.abs(e[k] - e[k].mean())
    return out


def part_x6l(D, out, nb, obs_dir, clean_dir):
    if not any((clean_dir / f).exists() for _, f, _ in FILES):
        clean_obs(obs_dir, clean_dir)
    D.src.setdefault("PAPER-GOES-CTX", [("merged", D.C / "results/repro_cv96_full_in-goes_b_x10", D.C / "data/processed/x_merged_rows.csv")])
    T = Table(); FC = Forecasts(D); per_flare = []; consts = []; fam = []
    sources = (("EVE", clean_dir / "x_euvobs_eve.npz", ((0, 1), (1, 2), (2, 3)), "SDO/EVE band integral"),
               ("EUVS", clean_dir / "x_euvobs_euvs.npz", ((None, 3),), "GOES-R EUVS He II 30.4 nm line"))
    for sname, f, bandmap, what in sources:
        if not f.exists():
            print(f"[x6l] {sname}: {f} missing - skipped"); continue
        ob = load_obs(f); part = f"X6L {sname}"; keep = ob["peak"] < SEAL
        sat_all = ob["sat"] if ob["sat"] is not None else np.zeros(len(ob["key"]), int)
        for g, glabel in (("test", "rebuilt test"), ("val", "validation (used for early stopping and the intervals, not for fitting)"), ("fwd", "forward")):
            gm = (ob["group"] == g) & keep
            if not gm.any():
                continue
            idx = ob["idx"][gm]; sat = sat_all[gm]
            try:
                truth = FC.truth(g, idx)
            except Exception as e:  # noqa: BLE001 - the validation targets need the training pool
                print(f"[x6l] {sname} {glabel}: targets not available ({type(e).__name__}: {e})"); continue
            if g == "fwd":
                sel, dfc = D.selF[idx], D.defF[idx]
                subsets = (("forward isolated", sel), ("forward isolated, no defect (rule D)", sel & ~dfc), ("forward outside the rule", ~sel))
            else:
                sel = dfc = np.zeros(len(idx), bool); subsets = ((glabel, np.ones(len(idx), bool)),)
            for ob_b, tb in bandmap:
                O = ob["obs"][gm] if ob_b is None else ob["obs"][gm][:, :, ob_b]; Yb = truth[:, :, tb]; Yobs = np.where(np.isfinite(O), Yb, np.nan)
                _, _, offF, nmin = stats(Yb, O); c, crow = scale_constants(offF, sat); eF = offF - c
                consts += [dict(source=sname, band=BANDS[tb], group=g, **r) for r in crow]
                rec = dict(source=sname, band=BANDS[tb], group=g, key=ob["key"][gm], idx=idx, peak=ob["peak"][gm], satellite=sat, isolated=sel, defect=dfc, n_minutes=nmin,
                           scale_constant=c, level_fism2=eF)
                err, vsF = {}, {}
                for arm, _ in (("OPIF", "OPIF"),) + LEVEL_ARMS:
                    for m in MODELS:
                        try:
                            L = FC.forecast(arm, m, g, idx)[:, :, tb]
                        except (Skip, KeyError) as e:
                            print(f"[x6l] {sname} {glabel} {BANDS[tb]} {m}: {arm} not available ({e})"); continue
                        err[(arm, m)] = stats(L, O)[2] - c; vsF[(arm, m)] = stats(L, Yobs)[2]; rec[f"level_{arm}_{m}"] = err[(arm, m)]
                per_flare.append(pd.DataFrame(rec))
                for slabel, sm in subsets:
                    setn = f"{slabel}, {BANDS[tb]}"; k = sm & np.isfinite(eF)
                    T.add(part=part, model="-", set=f"{setn} ({int(k.sum())} of {int(sm.sum())})",
                          comparison=f"FISM2 target, level against the observation ({what}): mean absolute error dex (a), sd (b), mean (d)",
                          a=float(np.abs(eF[k]).mean()) if k.any() else float("nan"), b=float(eF[k].std()) if k.any() else float("nan"), d=float(eF[k].mean()) if k.any() else float("nan"))
                    for (arm, m), e in err.items():
                        ka = sm & np.isfinite(e); lab = dict((("OPIF", "OPIF"),) + LEVEL_ARMS)[arm]
                        if ka.any():
                            T.add(part=part, model=m, set=f"{setn} ({int(ka.sum())})", comparison=f"{lab}: level against the observation: mean absolute error dex (a), sd (b), mean error (d)",
                                  a=float(np.abs(e[ka]).mean()), b=float(e[ka].std()), d=float(e[ka].mean()),
                                  note=f"against FISM2 on the same minutes: mean absolute level difference {np.nanmean(np.abs(vsF[(arm, m)][ka])):.4f} dex, mean {np.nanmean(vsF[(arm, m)][ka]):+.4f}")
                    for m in MODELS:
                        if ("OPIF", m) not in err:
                            continue
                        eO = np.where(sm, err[("OPIF", m)], np.nan)
                        for arm, lab in LEVEL_ARMS:
                            if (arm, m) not in err:
                                continue
                            eA = np.where(sm, err[(arm, m)], np.nan); kk = np.isfinite(eO) & np.isfinite(eA)
                            i = diff_row(T, part, m, setn, f"mean absolute level error against the observation (dex): OPIF (a) - {lab} (b)", np.abs(eO), np.abs(eA), nb)
                            diff_row(T, part, m, setn, f"the same, flare-to-flare part (mean error of each arm removed): OPIF (a) - {lab} (b)", _abs_centered(eO, kk), _abs_centered(eA, kk), nb)
                            if sname == "EUVS" and slabel == "forward isolated" and arm == "PAPER-GOES" and kk.any():
                                fam.append(i)
                            if sname == "EUVS" and slabel == "forward isolated" and arm in ("PAPER-GOES", "NOCTX"):
                                for s in np.unique(sat):
                                    ks = sat == s
                                    if int((kk & ks).sum()) >= 20:
                                        diff_row(T, part, m, f"{setn}, GOES-{int(s)}", f"mean absolute level error against the observation (dex): OPIF (a) - {lab} (b)",
                                                 np.where(ks, np.abs(eO), np.nan), np.where(ks, np.abs(eA), np.nan), nb)
    name = "X6L-A (level against the observed He II 30.4 nm line, OPIF vs Kim et al. models with GOES input, forward isolated)"
    if len(fam) == len(MODELS):
        family3(T, name, fam, S_BETTER, S_WORSE)
    else:
        T.dec.append(dict(family=name, answer="not computed - the GOES-R observation or the forward forecasts of the Kim et al. models with GOES input are missing", detail=""))
    if not T.rows:
        raise Skip(f"no observation file in {clean_dir}")
    T.save(out, "x6l_level")
    if per_flare:
        pd.concat(per_flare, ignore_index=True).to_csv(out / "x6l_level_flares.csv", index=False)
    pd.DataFrame(consts).to_csv(out / "x6l_scale_constants.csv", index=False)


# ---------------------------------------------------------------------------------------------------------------- X1c
def part_x1c(D, out, nb):
    T = Table(); fam = []; comp = "Kim et al. model: GOES input (a) - FISM2 input (b), seed-mean MAPE4"; kept = {}
    for arch in ARCHS:
        try:
            Tg, Tf = D.test("PAPER-GOES", arch), D.test("PAPER-FISM", arch); kt = D.okL & finite(Tg) & finite(Tf)
            cmp_indep(T, "X1c reported", arch, "rebuilt test", comp, mape_ev(Tg[:, kt], D.yL[kt]), mape_ev(Tf[:, kt], D.yL[kt]), nb); kept[("test", arch)] = (Tg, Tf, kt)
        except Skip as e:
            print(f"[x1c] {arch}: no test forecasts ({e})")
        try:
            Lg, Lf = D.fwd("PAPER-GOES", arch), D.fwd("PAPER-FISM", arch)
        except Skip as e:
            print(f"[x1c] {arch}: no forward forecasts ({e})"); continue
        k = D.selF & finite(Lg) & finite(Lf); kept[("fwd", arch)] = (Lg, Lf, k)
        if k.any():
            fam.append(cmp_indep(T, "X1c-A", arch, "forward isolated", comp, mape_ev(Lg[:, k], D.YF[k]), mape_ev(Lf[:, k], D.YF[k]), nb))
        kd = k & ~D.defF
        cmp_indep(T, "X1c reported", arch, "forward isolated, rule D", comp, mape_ev(Lg[:, kd], D.YF[kd]), mape_ev(Lf[:, kd], D.YF[kd]), nb)
    name = "X1c-A (cost of the real-time input for the models of Kim et al., forward isolated, five architectures)"
    if len(fam) == len(ARCHS):
        family3(T, name, fam, C_GAIN, C_COST)
    else:
        T.dec.append(dict(family=name, answer="not computed - the forward forecasts of the Kim et al. models are missing", detail=""))
    for key, label, Y, extra in (("fwd", "forward isolated", D.YF, None), ("fwd", "forward isolated, rule D", D.YF, ~D.defF), ("test", "rebuilt test", D.yL, None)):
        have = [a for a in ARCHS if (key, a) in kept]
        if len(have) != len(ARCHS):
            continue
        k = np.logical_and.reduce([kept[(key, a)][2] for a in ARCHS])
        if extra is not None:
            k = k & extra
        if not k.any():
            continue
        A = np.concatenate([mape_ev(kept[(key, a)][0][:, k], Y[k]) for a in ARCHS], 0); B = np.concatenate([mape_ev(kept[(key, a)][1][:, k], Y[k]) for a in ARCHS], 0)
        cmp_indep(T, "X1c reported", "five architectures", label, comp + " (25 seeds on each side, flares common to all)", A, B, nb)
        for b in range(4):
            A = np.concatenate([mape0(kept[(key, a)][0][:, k][..., b], Y[k][:, :, b]) for a in ARCHS], 0); B = np.concatenate([mape0(kept[(key, a)][1][:, k][..., b], Y[k][:, :, b]) for a in ARCHS], 0)
            cmp_indep(T, "X1c reported", "five architectures", label, f"Kim et al. model: GOES input (a) - FISM2 input (b), seed-mean MAPE of {BANDS[b]}", A, B, nb)
    if not T.rows:
        raise Skip("no forecasts of the Kim et al. models")
    T.save(out, "x1c_realtime_cost")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orig", required=True); ap.add_argument("--ctx", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--part", nargs="+", default=["x6b", "x6l", "x1c"], choices=["x6b", "x6l", "x1c"])
    ap.add_argument("--obs-dir", default=None, help="folder of x_euvobs_eve.npz / x_euvobs_euvs.npz (default <ctx>/data/processed)")
    ap.add_argument("--clean-dir", default=None, help="folder for the observations without the eclipse minutes (default <out>/obs_clean)")
    ap.add_argument("--events", default=None); ap.add_argument("--forward", default=None)
    ap.add_argument("--tag", default="x4"); ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); D = XA.Data(a)
    obs_dir = Path(a.obs_dir) if a.obs_dir else D.C / "data/processed"; clean_dir = Path(a.clean_dir) if a.clean_dir else out / "obs_clean"
    bad = []
    for p in a.part:
        print(f"\n################ {p}")
        try:
            if p == "x6b":
                part_x6b(D, out, a.n_boot, obs_dir, clean_dir)
            elif p == "x6l":
                part_x6l(D, out, a.n_boot, obs_dir, clean_dir)
            else:
                part_x1c(D, out, a.n_boot)
        except Skip as e:
            print(f"[{p}] SKIPPED: {e}")
        except Exception:  # noqa: BLE001 - the other parts still run
            traceback.print_exc(); bad.append(p)
    print(f"\nfinished: {' '.join(a.part)} -> {out}" + (f" | FAILED: {' '.join(bad)}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
