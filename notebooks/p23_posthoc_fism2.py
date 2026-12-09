"""Paper-1 P17, post hoc (NOT pre-registered; motivated by the largest per-flare differences of family A, seen first):
some forward flares have a FISM2 fism_flare_hr reference that misses the flare (FISM2 0.1-0.8 nm at the peak far below GOES XRS-B,
flat FISM2 time series; whole days such as 2024-12-29..31 and 2025-02-03). Family A / B again without the flares whose FISM2 peak is
more than 0.3 / 0.5 / 1.0 dex below GOES XRS-B at the peak, plus X class and satellite strata. Also the FISM2 - GOES-B gap at the peak
per satellite in the dataset and the forward set.

    python notebooks/p23_posthoc_fism2.py --stage <unpacked p23_stageA_results> --events <events_latis.npz> --out <dir>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
from p23_forward_analysis import fwd, ok_rows  # noqa: E402
from stitch_analysis import hboot_indep, holm, mape_ev  # noqa: E402


def gap_at_peak(E):
    xb, xf = E["X_goes_b"][:, -1].astype(float), E["X_fism"][:, -1].astype(float)
    g = np.full(len(xb), np.nan); ok = np.isfinite(xb) & (xb > 0) & np.isfinite(xf) & (xf > 0)
    g[ok] = np.log10(xf[ok]) - np.log10(xb[ok])
    return g


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True); ap.add_argument("--events", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    S, out = Path(a.stage), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    F = np.load(S / "fism2_repro/data/processed/events_forward.npz", allow_pickle=False)
    D = np.load(a.events, allow_pickle=False)
    Y, sel, n, sat = F["Y"].astype(float), F["selected"].astype(bool), len(F["Y"]), F["goes_sat"]
    isX = np.char.startswith(F["cls"].astype(str), "X")
    gf, gd = gap_at_peak(F), gap_at_peak(D)
    G = []
    for lab, E, g in (("dataset", D, gd), ("forward", F, gf)):
        for s in np.unique(E["goes_sat"]):
            m = (E["goes_sat"] == s) & np.isfinite(g)
            G.append(dict(set=lab, sat=int(s), n=int(m.sum()), median_gap_dex=float(np.median(g[m])), n_below_m05=int((g[m] < -0.5).sum())))
    pd.DataFrame(G).to_csv(out / "p23_fism2_gap_by_satellite.csv", index=False)
    bad = np.where(gf < -0.5)[0]
    pd.DataFrame(dict(event=F["event_id"][bad], peak=F["peak"][bad], sat=sat[bad], isolated=sel[bad], gap_dex=gf[bad].round(3))).to_csv(
        out / "p23_fism2_misses_flare.csv", index=False)
    A = {"OPIF": S / "fism2_repro_ctx/results/p2_zscore_full_in-goes_convnn_fwd_p17", "Kim setting": S / "fism2_repro/results/p2_zscore_full_fwd_p17",
         "before context": S / "fism2_repro/results/p2_zscore_full_in-goes_convnn_fwd_p17"}
    rows = []
    for m in ("GRU-z", "FCN-z"):
        L = {k: fwd(v, m, n) for k, v in A.items()}
        base = sel & ok_rows(L["OPIF"]) & ok_rows(L["Kim setting"]) & ok_rows(L["before context"])
        for thr in (None, -1.0, -0.5, -0.3):
            k = base if thr is None else base & (gf >= thr)
            for other in ("Kim setting", "before context"):
                x, y = mape_ev(L["OPIF"][:, k], Y[k]), mape_ev(L[other][:, k], Y[k]); r = hboot_indep(x, y, 10000)
                rows.append(dict(model=m, rule="all (pre-registered set)" if thr is None else f"FISM2 peak >= GOES-B peak {thr:+.1f} dex", n=int(k.sum()),
                                 comparison=f"OPIF - {other}", OPIF=x.mean(), other=y.mean(), d=r[0], lo=r[1], hi=r[2], p=r[3]))
        k = base & (gf >= -0.5)
        for lab, kk in (("X class", k & isX), ("GOES-16", k & (sat == 16)), ("GOES-18", k & (sat == 18)), ("GOES-19", k & (sat == 19))):
            x, y = mape_ev(L["OPIF"][:, kk], Y[kk]), mape_ev(L["Kim setting"][:, kk], Y[kk]); r = hboot_indep(x, y, 4000)
            rows.append(dict(model=m, rule=f"FISM2 peak >= GOES-B peak -0.5 dex, {lab}", n=int(kk.sum()), comparison="OPIF - Kim setting",
                             OPIF=x.mean(), other=y.mean(), d=r[0], lo=r[1], hi=r[2], p=r[3]))
    T = pd.DataFrame(rows)
    for (rule, comp), g in T.groupby(["rule", "comparison"]):
        if len(g) == 2:
            T.loc[g.index, "p_holm"] = holm(g.p.values)
    T.to_csv(out / "p23_posthoc_fism2_consistency.csv", index=False)
    with pd.option_context("display.width", 250):
        print(pd.DataFrame(G).to_string(index=False)); print(T.round(3).to_string(index=False))
    print(f"forward flares whose FISM2 peak is > 0.5 dex below GOES-B: {len(bad)} ({int(sel[bad].sum())} isolated); "
          f"dataset: {int((gd < -0.5).sum())} (test {int((D['is_test'].astype(bool) & (gd < -0.5)).sum())})")


if __name__ == "__main__":
    main()
