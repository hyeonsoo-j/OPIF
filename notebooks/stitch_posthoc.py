"""P13 post-hoc descriptive statistics (2026-11-27, computed after the run; outside the pre-specified family):
consecutive flares with a next declaration, stitched operational forecast vs the Kim et al. setting and the single forecast.
(1) 10 MHz absorption over central Korea (daytime flares): per-flare MAE, flare-resampling 95 % intervals (2,000);
(2) MAPE4 from t_decl on, stitched vs Kim setting (hierarchical bootstrap, seeds independent); (3) MAPE4 per 30-min lead block.
    python notebooks/stitch_posthoc.py --results results [--events data/processed/events_latis.npz]
Output: results/full_server/paper1_p13_posthoc.csv, paper1_p13_blocks.csv
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "notebooks"))
from stitch_analysis import stack, stitch, mape_ev, hboot_indep, hboot_paired  # noqa: E402
from src.eval.drap import event_absorption  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--results", default=str(ROOT / "results"))
ap.add_argument("--events", default=str(ROOT / "data/processed/events_latis.npz")); a = ap.parse_args()
R = Path(a.results); d = np.load(a.events, allow_pickle=False); EXP = "p2_zscore_full_in-goes_convnn_next_p13"; KIM = "p2_zscore_full_p8"
E = pd.read_csv(R / EXP / "extra_rows.csv"); N = pd.read_csv(R / EXP / "next_rows.csv"); Ek = pd.read_csv(R / KIM / "extra_rows.csv")
rows, blocks = [], []
rng = np.random.default_rng(2028)
for m in ("GRU-z", "FCN-z"):
    LA_all, LB_all, Lk_all = stack(R, EXP, "oofN", m), stack(R, EXP, "oofX", m), stack(R, KIM, "oofN", m)
    n_out = N[N.kind == "outside"]; posE = {int(r): i for i, r in enumerate(E.dataset_row)}; posK = {int(r): i for i, r in enumerate(Ek.dataset_row)}
    keep = [j for j, r in zip(n_out.index, n_out.dataset_row) if int(r) in posE and int(r) in posK]
    nn = N.loc[keep]; LA, LB, LK = LA_all[:, [posE[int(r)] for r in nn.dataset_row]], LB_all[:, nn.index.values], Lk_all[:, [posK[int(r)] for r in nn.dataset_row]]
    ok = np.isfinite(LA).all((0, 2, 3)) & np.isfinite(LB).all((0, 2, 3)) & np.isfinite(LK).all((0, 2, 3))
    nn, LA, LB, LK = nn[ok], LA[:, ok], LB[:, ok], LK[:, ok]
    y = d["Y"][nn.dataset_row.values].astype(np.float64); td, tm = nn.t_decl.values, nn.t_max.values
    LS = stitch(LA, LB, td, tm); after = np.arange(180)[None, :] >= td[:, None]
    # (2) from t_decl on, stitched vs Kim
    r_ = hboot_indep(mape_ev(LS, y, after), mape_ev(LK, y, after))
    rows.append(dict(model=m, n=len(nn), quantity="MAPE4 from t_decl: stitched - Kim setting", a=mape_ev(LS, y, after).mean(), b=mape_ev(LK, y, after).mean(),
                     d=r_[0], lo=r_[1], hi=r_[2], p=r_[3]))
    # (3) per 30-min block
    for k in range(6):
        msk = np.zeros((len(nn), 180), bool); msk[:, 30 * k:30 * k + 30] = True
        blocks.append(dict(model=m, block=f"{30 * k}-{30 * k + 29}", stitched=mape_ev(LS, y, msk).mean(), single=mape_ev(LA, y, msk).mean(),
                           kim=mape_ev(LK, y, msk).mean(), share_after=float(after[:, 30 * k:30 * k + 30].mean())))
    # (1) absorption, daytime flares
    pk = pd.to_datetime(pd.Series(d["peak"][nn.dataset_row.values].astype(str))).values
    eS, eA, eK = 10 ** LS.mean(0)[:, :, 0], 10 ** LA.mean(0)[:, :, 0], 10 ** LK.mean(0)[:, :, 0]
    ab, pkdb = [], []
    for i in range(len(nn)):
        at, z = event_absorption(y[i, :, 0], pk[i])
        if z[0] >= 90:
            continue
        dm = z < 90; pkdb.append(at.max())
        ab.append([np.abs(event_absorption(e[i], pk[i])[0][dm] - at[dm]).mean() for e in (eS, eA, eK)])
    ab = np.array(ab); n = len(ab); W = rng.multinomial(n, np.full(n, 1 / n), size=2000) / n
    for (ia, ib, lab) in ((0, 2, "stitched - Kim setting"), (0, 1, "stitched - single"), (1, 2, "single - Kim setting")):
        dd = ab[:, ia] - ab[:, ib]; bs = W @ dd
        rows.append(dict(model=m, n=n, quantity=f"10 MHz absorption MAE (dB), daytime: {lab}", a=ab[:, ia].mean(), b=ab[:, ib].mean(), d=dd.mean(),
                         lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), p=float(min(1, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))))
    rows.append(dict(model=m, n=n, quantity="mean peak absorption (dB), daytime", a=float(np.mean(pkdb))))
T = pd.DataFrame(rows); B = pd.DataFrame(blocks)
T.to_csv(R / "full_server/paper1_p13_posthoc.csv", index=False); B.to_csv(R / "full_server/paper1_p13_blocks.csv", index=False)
pd.set_option("display.width", 250); print(T.round(4).to_string(index=False)); print(B.round(2).to_string(index=False))
