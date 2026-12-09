"""10 MHz absorption over central Korea: Kim et al. models vs ours (descriptive; design in docs/decisions.md, 2026-11-27).

  python notebooks/drap_vs_kim.py --results results
Outputs: results/full_server/paper1_drap_kim_isolated.csv, paper1_drap_kim_consecutive.csv, paper1_drap_kim_events.csv
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval.drap import event_absorption  # noqa: E402

_spec = importlib.util.spec_from_file_location("a78", ROOT / "notebooks/analyze_p7_p8.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

AUTH = ["FCN", "RNN", "LSTM", "GRU", "Transformer", "RandomForest", "LinearReg", "Power-law"]
OURS = {"FISM2 input": ("p2_zscore_full_gpu5", "p2_zscore_full_p8"), "operational": ("p2_zscore_full_in-goes_convnn_p2nn", "p2_zscore_full_in-goes_convnn_p8")}


def boot_mean(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    b = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default=str(ROOT / "results")); a = ap.parse_args()
    R = Path(a.results); OUT = R / "full_server"
    from src.data.cv96 import load_meta
    meta = load_meta()
    # ---------------- isolated test flares on the authors' arrays
    z = np.load(ROOT / "data/processed/zenodo_full.npz")
    Y = z["Y_true"].astype(np.float64)
    day = [e for e in range(len(Y)) if event_absorption(Y[e, :, 0], meta.peak_time.iloc[e])[1][0] < 90]
    truth = {e: event_absorption(Y[e, :, 0], meta.peak_time.iloc[e]) for e in day}

    def mae_iso(P):
        out = []
        for e in day:
            a_t, zen = truth[e]
            a_p, _ = event_absorption(P[e, :, 0], meta.peak_time.iloc[e])
            d = zen < 90
            out.append(np.abs(a_p[d] - a_t[d]).mean())
        return np.array(out)
    rows, per = [], {}
    for m in AUTH:
        per[f"Kim et al. {m}"] = mae_iso(z[f"Y_{m}"].astype(np.float64))
    for lab, (exp, _) in OURS.items():
        for m in ("GRU-z", "FCN-z"):
            fs = sorted(glob.glob(f"{R}/{exp}/oof_{m}_s*.npy"))
            E = 10 ** np.mean([np.load(f).astype(np.float64) for f in fs], axis=0)
            per[f"{m} | {lab}"] = mae_iso(E)
    for k, v in per.items():
        mu, lo, hi = boot_mean(v, seed=1)
        rows.append(dict(set="isolated test flares (authors' arrays)", model=k, n=len(v), MAE_dB=mu, lo=lo, hi=hi))
    best = "Kim et al. FCN"
    for k in per:
        if k.startswith(("GRU-z", "FCN-z")):
            d = per[k] - per[best]; mu, lo, hi = boot_mean(d, seed=2)
            rows.append(dict(set="isolated: ours - Kim et al. FCN (paired)", model=k, n=len(d), MAE_dB=mu, lo=lo, hi=hi))
    I = pd.DataFrame(rows); I.to_csv(OUT / "paper1_drap_kim_isolated.csv", index=False)
    print(I.round(4).to_string(index=False))
    # ---------------- consecutive flares (outside the isolation rule)
    d = np.load(ROOT / "data/processed/events_latis.npz", allow_pickle=False)
    st = np.load(R / "full_server/peak_detector_streams.npz", allow_pickle=False)
    assert int(st["pre"]) == A.PRE and (st["event_id"] == d["event_id"][st["row"]]).all()
    Tn = {int(r): A.next_declaration(st["xrsb"][j], 2, 2.0) for j, r in enumerate(st["row"])}
    ex = {lab: pd.read_csv(R / p8 / "extra_rows.csv").dataset_row.values for lab, (_, p8) in OURS.items()}
    common = np.intersect1d(ex["FISM2 input"], ex["operational"])
    ens = {}
    for lab, (_, p8) in OURS.items():
        pos = {int(r): i for i, r in enumerate(ex[lab])}
        sel = [pos[int(r)] for r in common]
        for m in ("GRU-z", "FCN-z"):
            fs = sorted(glob.glob(f"{R}/{p8}/oofN_{m}_s*.npy"))
            L = np.stack([np.load(f).astype(np.float64) for f in fs])
            ens[(lab, m)] = 10 ** L.mean(0)[sel]
    yx = d["Y"][common].astype(np.float64)
    pk = pd.to_datetime(d["peak"][common].astype(str))
    T = np.array([Tn.get(int(r), -1) for r in common])
    ev_rows = []
    for i in range(len(common)):
        a_t, zen = event_absorption(yx[i, :, 0], pk[i])
        if zen[0] >= 90 or T[i] < 0:
            continue
        dmin = zen < 90
        force = dmin & (np.arange(180) < T[i])
        rec = dict(dataset_row=int(common[i]), event=str(d["event_id"][common[i]]), next_decl_min=int(T[i]), n_day=int(dmin.sum()), n_force=int(force.sum()),
                   peak_abs_dB=float(a_t[0]))
        for (lab, m), E in ens.items():
            a_p, _ = event_absorption(E[i, :, 0], pk[i])
            err = np.abs(a_p - a_t)
            rec[f"{lab}|{m}|all"] = err[dmin].mean()
            rec[f"{lab}|{m}|force"] = err[force].mean() if force.any() else np.nan
            rec[f"{lab}|{m}|sum_all"], rec[f"{lab}|{m}|sum_force"] = err[dmin].sum(), err[force].sum()
        ev_rows.append(rec)
    Ev = pd.DataFrame(ev_rows); Ev.to_csv(OUT / "paper1_drap_kim_events.csv", index=False)
    rows = []
    for sc, nkey in (("all", "n_day"), ("force", "n_force")):
        for (lab, m) in ens:
            v = Ev[f"{lab}|{m}|{sc}"].dropna().values
            mu, lo, hi = boot_mean(v, seed=3)
            pooled = Ev[f"{lab}|{m}|sum_{sc}"].sum() / Ev[nkey].sum()
            rows.append(dict(scoring=sc, input=lab, model=m, n=len(v), MAE_dB=mu, lo=lo, hi=hi, MAE_pooled_minutes_dB=pooled,
                             mean_peak_abs_dB=Ev.peak_abs_dB.mean()))
        for m in ("GRU-z", "FCN-z"):
            dd = (Ev[f"operational|{m}|{sc}"] - Ev[f"FISM2 input|{m}|{sc}"]).dropna().values
            mu, lo, hi = boot_mean(dd, seed=4)
            rows.append(dict(scoring=sc, input="operational - FISM2 input (paired)", model=m, n=len(dd), MAE_dB=mu, lo=lo, hi=hi))
    for m in ("GRU-z", "FCN-z"):        # system contrast: Kim setting kept for 180 min vs OPIF in force
        v1, v2 = Ev[f"FISM2 input|{m}|all"], Ev[f"operational|{m}|force"]
        ok = v2.notna()
        mu, lo, hi = boot_mean((v2[ok] - v1[ok]).values, seed=5)
        rows.append(dict(scoring="OPIF in force - Kim setting all 180 min", input="paired", model=m, n=int(ok.sum()), MAE_dB=mu, lo=lo, hi=hi))
    C = pd.DataFrame(rows); C.to_csv(OUT / "paper1_drap_kim_consecutive.csv", index=False)
    print(f"\nconsecutive: {len(common)} flares in both sets, {len(Ev)} daytime; share with a next declaration "
          f"{(Ev.next_decl_min < 180).mean():.2f}; mean peak absorption {Ev.peak_abs_dB.mean():.2f} dB")
    print(C.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
