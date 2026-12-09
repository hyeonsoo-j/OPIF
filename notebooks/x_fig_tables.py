"""patch_v30: compact per-flare and per-minute CSV tables for manuscript figures (main_v25 / si_v25).
No training, no downloads, no new hypothesis family. Reads forecasts already on disk and strictly excludes sealed flares
(catalogue peak >= 2026-11-01T00:00).

    python notebooks/x_fig_tables.py --orig <fism2_repro> --ctx <fism2_repro_ctx> --out <dir>
                                     [--part flares obs cal]
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "notebooks", ROOT / "scripts/download"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import x_extra_analysis as XA  # noqa: E402
import x_gain_analysis as XG  # noqa: E402
from stitch_analysis import mape_ev  # noqa: E402
from x_extra_analysis import Skip, finite, mape0, s_sat  # noqa: E402

SEAL = np.datetime64("2026-11-01T00:00")

ARMS_FLARES = (
    ("OPIF", "GRU-z", "OPIF_GRU"),
    ("OPIF", "FCN-z", "OPIF_FCN"),
    ("PAPER-GOES", "GRU", "PAPER_GOES_GRU"),
    ("PAPER-GOES", "FCN", "PAPER_GOES_FCN"),
    ("NOCTX", "GRU-z", "NOCTX_GRU"),
    ("NOCTX", "FCN-z", "NOCTX_FCN"),
    ("KIM", "GRU-z", "KIM_GRU"),
    ("KIM", "FCN-z", "KIM_FCN"),
    ("PAPER-FISM", "GRU", "PAPER_FISM_GRU"),
    ("PAPER-FISM", "FCN", "PAPER_FISM_FCN"),
    ("PAPER-GOES-CTX", "GRU", "PAPER_GOES_CTX_GRU"),
    ("PAPER-GOES-CTX", "FCN", "PAPER_GOES_CTX_FCN"),
)

ARMS_OBS = (
    ("OPIF_GRU", ("OPIF", "GRU-z")),
    ("OPIF_FCN", ("OPIF", "FCN-z")),
    ("PAPER_GOES_GRU", ("PAPER-GOES", "GRU")),
    ("PAPER_GOES_FCN", ("PAPER-GOES", "FCN")),
    ("NOCTX_GRU", ("NOCTX", "GRU-z")),
    ("KIM_GRU", ("KIM", "GRU-z")),
)


def _unsealed_mask(D: XA.Data) -> np.ndarray:
    return np.asarray(D.peakF, dtype="datetime64[m]") < SEAL


def part_flares(D: XA.Data, out: Path) -> Path:
    """Export per-flare metadata and seed-mean MAPE4 / per-band MAPE for all unsealed forward flares."""
    F = D.F
    nF = D.nF
    unsealed = _unsealed_mask(D)
    xb = F["X_goes_b"].astype(float)
    ok_goes = np.all(np.isfinite(xb) & (xb > 0), axis=1)
    ok_y = np.all(np.isfinite(D.YF) & (D.YF > 0), axis=(1, 2))
    rec: dict[str, np.ndarray] = dict(
        idx=np.arange(nF, dtype=int),
        event_id=F["event_id"].astype(str),
        peak=F["peak"].astype(str),
        cls=F["cls"].astype(str),
        goes_sat=D.satF.astype(int),
        selected=D.selF.astype(bool),
        ok_goes=(ok_goes & ok_y).astype(bool),
        defect=D.defF.astype(bool),
    )
    for arm, model, tag in ARMS_FLARES:
        m4 = np.full(nF, np.nan, dtype=float)
        mb = np.full((nF, 4), np.nan, dtype=float)
        try:
            L = D.fwd(arm, model)
        except (Skip, KeyError) as e:
            print(f"[flares] skip {arm} {model}: {e}")
        else:
            ok = finite(L) & ok_y & unsealed
            if ok.any():
                L_ok = L[:, ok]
                Y_ok = D.YF[ok]
                m4[ok] = mape_ev(L_ok, Y_ok).mean(axis=0)
                for b in range(4):
                    mb[ok, b] = mape0(L_ok[..., b], Y_ok[..., b]).mean(axis=0)
        rec[f"mape4_{tag}"] = m4
        if tag in ("OPIF_GRU", "OPIF_FCN", "PAPER_GOES_GRU", "PAPER_GOES_FCN"):
            for b in range(4):
                rec[f"mape_b{b}_{tag}"] = mb[:, b]
    df = pd.DataFrame(rec).loc[unsealed].reset_index(drop=True)
    p = out / "x30_forward_flares.csv"
    df.to_csv(p, index=False)
    iso = df[df["selected"] & df["ok_goes"]]
    print(f"[flares] wrote {p.name}: {len(df)} rows (isolated ok_goes: {len(iso)}, defect: {int(df['defect'].sum())})")
    for tag in ("OPIF_GRU", "PAPER_GOES_GRU", "OPIF_FCN", "PAPER_GOES_FCN"):
        c = f"mape4_{tag}"
        if iso[c].notna().any():
            print(f"  {tag:16s} isolated mean MAPE4 = {iso[c].mean():.4f} % (n={int(iso[c].notna().sum())})")
    return p


def part_obs(D: XA.Data, out: Path) -> tuple[Path, Path]:
    """Export minute-by-minute X-ray bias/MAPE vs GOES observation and 3 representative example flares."""
    O = D.obsF()
    unsealed = _unsealed_mask(D)
    ok_o = np.isfinite(O).all(axis=1) & (O > 0).all(axis=1)
    Y0 = D.YF[:, :, 0]
    ok_y0 = np.isfinite(Y0).all(axis=1) & (Y0 > 0).all(axis=1)
    base = unsealed & D.selF & ok_o & ok_y0

    loaded: dict[str, np.ndarray] = {}
    for tag, (arm, model) in ARMS_OBS:
        try:
            loaded[tag] = D.fwd(arm, model)[..., 0]
        except (Skip, KeyError) as e:
            print(f"[obs] skip {arm} {model}: {e}")

    # Common mask for OPIF_GRU & PAPER_GOES_GRU (the 840-flare X2-C set)
    k_main = base.copy()
    for req in ("OPIF_GRU", "PAPER_GOES_GRU"):
        if req in loaded:
            k_main &= finite(loaded[req])

    rows = []
    # FISM2 target against GOES observation on k_main
    if k_main.any():
        log_o = np.log10(O[k_main])
        err_f = np.log10(Y0[k_main]) - log_o
        pct_f = 100.0 * np.abs(Y0[k_main] - O[k_main]) / O[k_main]
        for t in range(180):
            v = err_f[:, t]
            rows.append(dict(
                arm="FISM2", n=int(k_main.sum()), minute=t,
                bias_mean_dex=float(v.mean()), bias_median_dex=float(np.median(v)),
                bias_p25_dex=float(np.percentile(v, 25)), bias_p75_dex=float(np.percentile(v, 75)),
                mape_obs_pct=float(pct_f[:, t].mean()),
            ))
    for tag, L0 in loaded.items():
        k = (k_main & finite(L0)) if k_main.any() else (base & finite(L0))
        if not k.any():
            continue
        log_o = np.log10(O[k])
        mu = L0[:, k].mean(axis=0)
        err = mu - log_o
        pct = 100.0 * np.abs(10.0 ** L0[:, k] - O[k][None, :, :]) / O[k][None, :, :]
        pct_seed_mean = pct.mean(axis=0)  # (n, 180)
        for t in range(180):
            v = err[:, t]
            rows.append(dict(
                arm=tag, n=int(k.sum()), minute=t,
                bias_mean_dex=float(v.mean()), bias_median_dex=float(np.median(v)),
                bias_p25_dex=float(np.percentile(v, 25)), bias_p75_dex=float(np.percentile(v, 75)),
                mape_obs_pct=float(pct_seed_mean[:, t].mean()),
            ))
    p_curves = out / "x30_obs_xray_curves.csv"
    pd.DataFrame(rows).to_csv(p_curves, index=False)
    print(f"[obs] wrote {p_curves.name}: {len(rows)} rows (k_main={int(k_main.sum())})")

    # Representative example flares: non-defect, smooth decay, closest to median OPIF - PAPER-GOES MAPE_obs diff
    ex_rows = []
    if "OPIF_GRU" in loaded and "PAPER_GOES_GRU" in loaded and k_main.any():
        Lo = loaded["OPIF_GRU"]
        Lp = loaded["PAPER_GOES_GRU"]
        k_nd = k_main & ~D.defF
        idx_all = np.where(k_main)[0]
        m_o_all = mape0(Lo[:, idx_all], O[idx_all]).mean(axis=0)
        m_p_all = mape0(Lp[:, idx_all], O[idx_all]).mean(axis=0)
        med_diff = float(np.median(m_o_all - m_p_all))

        idx_nd = np.where(k_nd)[0]
        m_o = mape0(Lo[:, idx_nd], O[idx_nd]).mean(axis=0)
        m_p = mape0(Lp[:, idx_nd], O[idx_nd]).mean(axis=0)
        m_o_f = mape0(Lo[:, idx_nd], Y0[idx_nd]).mean(axis=0)
        m_p_f = mape0(Lp[:, idx_nd], Y0[idx_nd]).mean(axis=0)
        smooth = np.array([O[i, 30:].max() < 0.7 * O[i, 0] for i in idx_nd], dtype=bool)
        cand = np.where(smooth)[0] if smooth.sum() >= 3 else np.arange(len(idx_nd))
        order = cand[np.argsort(np.abs((m_o[cand] - m_p[cand]) - med_diff))[:3]]

        F = D.F
        xb_pre = F["X_goes_b"].astype(float) * s_sat(D.satF)[:, None]
        xf_pre = F["X_fism"].astype(float)
        for rank, c_pos in enumerate(order, start=1):
            i = int(idx_nd[c_pos])
            ev = str(F["event_id"][i])
            pk = str(F["peak"][i])
            cl = str(F["cls"][i])
            sat = int(D.satF[i])
            for m_idx, t_min in enumerate(range(-59, 0)):
                ex_rows.append(dict(
                    rank=rank, idx=i, event_id=ev, peak=pk, cls=cl, goes_sat=sat, minute=t_min,
                    goes_xrsb_harm=float(xb_pre[i, m_idx]), fism2_x=float(xf_pre[i, m_idx]),
                    opif_gru_w=np.nan, opif_fcn_w=np.nan, paper_goes_gru_w=np.nan, paper_goes_fcn_w=np.nan,
                    mape_obs_opif_gru=float(m_o[c_pos]), mape_obs_paper_goes_gru=float(m_p[c_pos]),
                    mape_fism_opif_gru=float(m_o_f[c_pos]), mape_fism_paper_goes_gru=float(m_p_f[c_pos]),
                    median_diff_all=med_diff,
                ))
            op_g = 10.0 ** Lo[:, i].mean(axis=0)
            pg_g = 10.0 ** Lp[:, i].mean(axis=0)
            op_f = 10.0 ** loaded["OPIF_FCN"][:, i].mean(axis=0) if "OPIF_FCN" in loaded else np.full(180, np.nan)
            pg_f = 10.0 ** loaded["PAPER_GOES_FCN"][:, i].mean(axis=0) if "PAPER_GOES_FCN" in loaded else np.full(180, np.nan)
            for t in range(180):
                ex_rows.append(dict(
                    rank=rank, idx=i, event_id=ev, peak=pk, cls=cl, goes_sat=sat, minute=t,
                    goes_xrsb_harm=float(O[i, t]), fism2_x=float(Y0[i, t]),
                    opif_gru_w=float(op_g[t]), opif_fcn_w=float(op_f[t]),
                    paper_goes_gru_w=float(pg_g[t]), paper_goes_fcn_w=float(pg_f[t]),
                    mape_obs_opif_gru=float(m_o[c_pos]), mape_obs_paper_goes_gru=float(m_p[c_pos]),
                    mape_fism_opif_gru=float(m_o_f[c_pos]), mape_fism_paper_goes_gru=float(m_p_f[c_pos]),
                    median_diff_all=med_diff,
                ))
    p_ex = out / "x30_obs_xray_example.csv"
    pd.DataFrame(ex_rows).to_csv(p_ex, index=False)
    print(f"[obs] wrote {p_ex.name}: {len(ex_rows)} rows ({len(ex_rows) // 239 if ex_rows else 0} examples)")
    return p_curves, p_ex


def part_cal(D: XA.Data, out: Path) -> Path:
    """Export chronological per-flare EUV level residuals and L=7 d, W=27 d, nmin=3 rolling corrections."""
    unsealed = _unsealed_mask(D)
    t_days = XG.days(D.peakF)
    with np.errstate(invalid="ignore", divide="ignore"):
        ly = np.log10(np.where(D.YF > 0, D.YF, np.nan))
    ok_y = np.isfinite(ly).all(axis=(1, 2))

    rec: dict[str, np.ndarray] = dict(
        idx=np.arange(D.nF, dtype=int),
        event_id=D.F["event_id"].astype(str),
        peak=D.F["peak"].astype(str),
        selected=D.selF.astype(bool),
        defect=D.defF.astype(bool),
    )
    for model, tag in (("GRU-z", "GRU"), ("FCN-z", "FCN")):
        try:
            L = D.fwd("OPIF", model)
        except (Skip, KeyError) as e:
            print(f"[cal] skip OPIF {model}: {e}")
            continue
        ok = unsealed & finite(L) & ok_y
        cal = ok & D.selF & ~D.defF
        c, n_cal = XG.corrections(L, ly, t_days, cal, lat=XG.CAL_L, win=XG.CAL_W, n_min=XG.CAL_N)
        raw_res = XG.level_resid(L, ly).mean(axis=0)  # (nF, 4)
        corr_mean = c.mean(axis=0)                    # (nF, 4)
        rec[f"n_cal_7d27d_{tag}"] = n_cal
        for b in range(4):
            rec[f"resid_b{b}_{tag}"] = np.where(ok, raw_res[:, b], np.nan)
            rec[f"corr_b{b}_{tag}"] = np.where(ok, corr_mean[:, b], np.nan)
    df = pd.DataFrame(rec).loc[unsealed].reset_index(drop=True)
    p = out / "x30_cal_rolling_flares.csv"
    df.to_csv(p, index=False)
    print(f"[cal] wrote {p.name}: {len(df)} rows")
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--orig", required=True)
    ap.add_argument("--ctx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--events", default=None)
    ap.add_argument("--forward", default=None)
    ap.add_argument("--part", nargs="+", default=["flares", "obs", "cal"], choices=["flares", "obs", "cal"])
    a = ap.parse_args(argv)
    a.tag = "x4"
    a.n_boot = 100
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    D = XA.Data(a)
    D.src.setdefault("PAPER-GOES-CTX", [("merged", D.C / "results/repro_cv96_full_in-goes_b_x10", D.C / "data/processed/x_merged_rows.csv")])
    rc = 0
    for name in a.part:
        try:
            if name == "flares":
                part_flares(D, out)
            elif name == "obs":
                part_obs(D, out)
            elif name == "cal":
                part_cal(D, out)
        except Exception as e:  # noqa: BLE001
            rc = 1
            traceback.print_exc()
            print(f"[{name}] FAILED: {type(e).__name__}: {e}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
