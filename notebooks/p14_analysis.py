"""Paper-1 P14 (design: docs/decisions.md, 2026-11-29): do two context inputs available at issue time (log10 daily F10.7 and
log10 24-h GOES XRS-B background) reduce the error of the operational forecasts?

Runs compared (same seeds 0-4, same training rows; only the two static inputs differ):
  context   results/p14_context_full_in-goes_convnn_p14       (GOES + FCN converter, peak-issued, run.py --predict-extra)
  base      results/p2_zscore_full_in-goes_convnn_p2nn        (the operational models of the paper)
  base_ext  results/p2_zscore_full_in-goes_convnn_p8          (same models, predictions of the flares outside the rule)
  context_b results/p14_context_full_p14                      (benchmark FISM2 input, secondary)
  base_b    results/p2_zscore_full_gpu5

Primary family (Holm, 2): MAPE4 on the rebuilt test flares with a GOES window (95), context - base, operational GRU-z and FCN-z;
hierarchical bootstrap (flares paired, seeds of the two runs resampled independently), 10,000. Decision: the context inputs
become part of OPIF if both differences are negative with Holm p < 0.05.
Reported outside the family: validation flares (122); per band, total and level-removed (shape) error of the 5-seed ensembles;
the flares outside the isolation rule (393); 10 MHz absorption over Korea on the daytime test flares (31); the benchmark-input
models (96 test flares); the authors' arrays.

    python notebooks/p14_analysis.py --results results --events data/processed/p14_events_f107.npz
Output: results/full_server/paper1_p14_context.csv
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "notebooks"))
from stitch_analysis import holm, hboot_indep, stack  # noqa: E402

MODELS = ("GRU-z", "FCN-z")


def mape_sf(L, y):
    """(S, n) MAPE4 per seed and flare; L log10 (S, n, 180, 4), y physical (n, 180, 4)."""
    return 100 * (np.abs(10 ** L - y[None]) / y[None]).mean((-1, -2))


def ens_parts(L, y):
    """Per-band total and level-removed MAPE (%) of the ensemble mean."""
    e = L.mean(0) - np.log10(y); es = e - e.mean(1, keepdims=True)
    return 100 * np.abs(10 ** e - 1).mean((0, 1)), 100 * np.abs(10 ** es - 1).mean((0, 1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--events", default=str(ROOT / "data/processed/p14_events_f107.npz"))
    ap.add_argument("--context", default="p14_context_full_in-goes_convnn_p14")
    ap.add_argument("--base", default="p2_zscore_full_in-goes_convnn_p2nn")
    ap.add_argument("--base-ext", default="p2_zscore_full_in-goes_convnn_p8")
    ap.add_argument("--context-b", default="p14_context_full_p14")
    ap.add_argument("--base-b", default="p2_zscore_full_gpu5")
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args(argv)
    R = Path(a.results); OUT = R / "full_server"; OUT.mkdir(parents=True, exist_ok=True)
    os.environ.update(FISM_PROTOCOL="full", FISM_EVENTS=str(Path(a.events).resolve()), FISM_DEVICE_QUIET="1", FISM_INPUT="goes_b",
                      FISM_PREDICT_EXTRA="0", FISM_PREDICT_OPS="0", FISM_PREDICT_NEXT="0", FISM_ISSUE_DELAY="0",
                      FISM_EXCLUDE_NEAR_TEST_H="0", FISM_EXCLUDE_RANDOM_N="0", FISM_EXCLUDE_SAME_AR="0", FISM_SPLIT_LIKE_GOES="0")
    from src.data import pool
    from src.eval.drap import event_absorption
    d = np.load(a.events, allow_pickle=False)
    Yp = pool.load_full()[1]
    # rebuilt test flares in Zenodo order (rows of oofL), with a GOES window
    rowL = np.full(96, -1)
    for i in np.where(d["is_test"])[0]:
        k = int(d["test_k"][i])
        if 0 <= k < 96:
            rowL[k] = i
    yL = np.full((96, 180, 4), np.nan)
    yL[rowL >= 0] = d["Y"][rowL[rowL >= 0]]
    xb = d["X_goes_b"].astype(float)
    goes_ok = np.array([r >= 0 and np.all(np.isfinite(xb[r]) & (xb[r] > 0)) and np.all(np.isfinite(yL[k]) & (yL[k] > 0))
                        for k, r in enumerate(rowL)])
    rows, fam = [], []
    for m in MODELS:
        C, B = stack(R, a.context, "oofL", m), stack(R, a.base, "oofL", m)
        ok = goes_ok & np.isfinite(C).all((0, 2, 3)) & np.isfinite(B).all((0, 2, 3))
        y = yL[ok]; mc, mb = mape_sf(C[:, ok], y), mape_sf(B[:, ok], y)
        r_ = hboot_indep(mc, mb, a.n_boot)
        fam.append(r_)
        rows.append(dict(model=m, set="rebuilt test flares with a GOES window", n=int(ok.sum()), comparison="context - base (MAPE4)",
                         a=mc.mean(), b=mb.mean(), d=r_[0], lo=r_[1], hi=r_[2], p=r_[3]))
        tc, sc = ens_parts(C[:, ok], y); tb, sb = ens_parts(B[:, ok], y)
        for b in range(4):
            rows.append(dict(model=m, set="rebuilt test flares with a GOES window", n=int(ok.sum()), comparison=f"band {b}: ensemble MAPE total (context, base)",
                             a=tc[b], b=tb[b]))
            rows.append(dict(model=m, set="rebuilt test flares with a GOES window", n=int(ok.sum()), comparison=f"band {b}: ensemble MAPE level removed (context, base)",
                             a=sc[b], b=sb[b]))
        # absorption over Korea, daytime test flares
        pk = pd.to_datetime(pd.Series(d["peak"][rowL[ok]].astype(str))).values
        ec, eb = 10 ** C[:, ok].mean(0)[:, :, 0], 10 ** B[:, ok].mean(0)[:, :, 0]
        ab = []
        for i in range(int(ok.sum())):
            at, z = event_absorption(y[i, :, 0], pk[i])
            if z[0] >= 90:
                continue
            dm = z < 90
            ab.append([np.abs(event_absorption(e[i], pk[i])[0][dm] - at[dm]).mean() for e in (ec, eb)])
        ab = np.array(ab); rng = np.random.default_rng(2029); W = rng.multinomial(len(ab), np.full(len(ab), 1 / len(ab)), size=2000) / len(ab)
        bs = W @ (ab[:, 0] - ab[:, 1])
        rows.append(dict(model=m, set="daytime test flares", n=len(ab), comparison="10 MHz absorption MAE dB (context, base)", a=ab[:, 0].mean(), b=ab[:, 1].mean(),
                         d=float((ab[:, 0] - ab[:, 1]).mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5))))
        # validation flares
        vs_c = [np.load(f) for f in sorted(R.glob(f"{a.context}/val_{m}_s*.npz"))]; vs_b = [np.load(f) for f in sorted(R.glob(f"{a.base}/val_{m}_s*.npz"))]
        if vs_c and vs_b and np.array_equal(vs_c[0]["idx"], vs_b[0]["idx"]):
            yv = Yp[vs_c[0]["idx"]]
            Vc = np.stack([v["pred_log"].astype(float) for v in vs_c]); Vb = np.stack([v["pred_log"].astype(float) for v in vs_b])
            r_ = hboot_indep(mape_sf(Vc, yv), mape_sf(Vb, yv), a.n_boot)
            rows.append(dict(model=m, set="validation flares", n=len(yv), comparison="context - base (MAPE4)", a=mape_sf(Vc, yv).mean(), b=mape_sf(Vb, yv).mean(),
                             d=r_[0], lo=r_[1], hi=r_[2], p=r_[3]))
        # flares outside the isolation rule
        Ec, Eb = pd.read_csv(R / a.context / "extra_rows.csv"), pd.read_csv(R / a.base_ext / "extra_rows.csv")
        pb = {int(r): i for i, r in enumerate(Eb.dataset_row)}; both = [(i, pb[int(r)]) for i, r in enumerate(Ec.dataset_row) if int(r) in pb]
        Nc, Nb = stack(R, a.context, "oofN", m)[:, [i for i, _ in both]], stack(R, a.base_ext, "oofN", m)[:, [j for _, j in both]]
        okn = np.isfinite(Nc).all((0, 2, 3)) & np.isfinite(Nb).all((0, 2, 3))
        yn = d["Y"][np.array([int(Ec.dataset_row[i]) for i, _ in both])][okn].astype(float)
        r_ = hboot_indep(mape_sf(Nc[:, okn], yn), mape_sf(Nb[:, okn], yn), a.n_boot)
        rows.append(dict(model=m, set="flares outside the isolation rule", n=int(okn.sum()), comparison="context - base (MAPE4)",
                         a=mape_sf(Nc[:, okn], yn).mean(), b=mape_sf(Nb[:, okn], yn).mean(), d=r_[0], lo=r_[1], hi=r_[2], p=r_[3]))
        # authors' arrays
        Yz = pool.load_test96()[1].astype(float)
        Cz, Bz = stack(R, a.context, "oof", m), stack(R, a.base, "oof", m)
        rows.append(dict(model=m, set="authors' arrays (96)", n=96, comparison="ensemble MAPE4 (context, base)",
                         a=100 * (np.abs(10 ** Cz.mean(0) - Yz) / Yz).mean(), b=100 * (np.abs(10 ** Bz.mean(0) - Yz) / Yz).mean()))
        # benchmark input (secondary)
        if (R / a.context_b).exists():
            Cb, Bb = stack(R, a.context_b, "oofL", m), stack(R, a.base_b, "oofL", m)
            okb = (rowL >= 0) & np.isfinite(Cb).all((0, 2, 3)) & np.isfinite(Bb).all((0, 2, 3)) & np.all(np.isfinite(yL) & (yL > 0), axis=(1, 2))
            r_ = hboot_indep(mape_sf(Cb[:, okb], yL[okb]), mape_sf(Bb[:, okb], yL[okb]), a.n_boot)
            rows.append(dict(model=m, set="rebuilt test flares, benchmark FISM2 input", n=int(okb.sum()), comparison="context - base (MAPE4)",
                             a=mape_sf(Cb[:, okb], yL[okb]).mean(), b=mape_sf(Bb[:, okb], yL[okb]).mean(), d=r_[0], lo=r_[1], hi=r_[2], p=r_[3]))
    ph = holm([f[3] for f in fam])
    for r in rows:
        if r["set"] == "rebuilt test flares with a GOES window" and r["comparison"] == "context - base (MAPE4)":
            r["p_holm"] = float(ph[MODELS.index(r["model"])])
    f = np.asarray(d["f107_adj"], float); sel = d["selected"].astype(bool) | d["is_test"].astype(bool)
    rows.append(dict(model="-", set="events file", n=int(sel.sum()), comparison="isolated / test flares without F10.7", a=float((~np.isfinite(f) & sel).sum())))
    T = pd.DataFrame(rows); T.to_csv(OUT / "paper1_p14_context.csv", index=False)
    pd.set_option("display.width", 230); print(T.round(4).to_string(index=False))
    adopt = all(f_[0] < 0 for f_ in fam) and all(p < 0.05 for p in ph)
    print("\nDECISION (rule fixed before the run): " + ("the context inputs REDUCE the error -> part of OPIF" if adopt
          else "no reduction shown by the pre-specified family - report the numbers as they are; OPIF keeps its inputs"))
    print(f"written: {OUT / 'paper1_p14_context.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
