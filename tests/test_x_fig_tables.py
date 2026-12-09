"""patch_v30: self-contained synthetic unit tests for notebooks/x_fig_tables.py (no network, no training)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "notebooks", ROOT / "scripts/download"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _make_synthetic_env(tmp_path: Path):
    """Build minimal synthetic orig/ and ctx/ trees matching XA.Data without needing external data files."""
    orig = tmp_path / "fism2_repro"
    ctx = tmp_path / "fism2_repro_ctx"
    for d in (
        orig / "data/processed",
        ctx / "data/processed",
        orig / "results/full_server_fwd",
        orig / "results/p2_zscore_full_fwd_p17",
        orig / "results/p2_zscore_full_in-goes_convnn_fwd_p17",
        orig / "results/repro_cv96_full_in-goes_b_x1m",
        orig / "results/repro_cv96_full_x1m",
        ctx / "results/p2_zscore_full_in-goes_convnn_fwd_p17",
        ctx / "results/repro_cv96_full_in-goes_b_x10",
    ):
        d.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(7)
    nE, nF = 10, 25
    # Minimal events_latis.npz
    np.savez_compressed(
        ctx / "data/processed/events_latis.npz",
        Y=10.0 ** rng.uniform(-5.5, -3.5, (nE, 180, 4)),
        X_goes_b=10.0 ** rng.uniform(-5.5, -4.2, (nE, 60)),
        goes_sat=np.full(nE, 15, dtype=int),
        is_test=np.zeros(nE, dtype=bool),
        test_k=np.full(nE, -1, dtype=int),
        peak=np.array([f"2012-01-{i+1:02d}T12:00" for i in range(nE)], dtype=str),
    )

    # Forward events: 24 unsealed flares across 2023-05..2025-05 (every 30 days) + 1 sealed flare (2026-11-15)
    t0 = pd.Timestamp("2023-05-01T10:00")
    peaks = [(t0 + pd.Timedelta(days=15 * i)).strftime("%Y-%m-%dT%H:%M") for i in range(nF - 1)] + ["2026-11-15T12:00"]
    ev_ids = [f"{p[:4]}{p[5:7]}{p[8:10]}_M2.{i%9}" for i, p in enumerate(peaks)]
    cls = [f"M2.{i%9}" for i in range(nF)]
    sel = np.ones(nF, dtype=bool)
    sel[3] = False
    sel[11] = False
    sat = np.where(np.arange(nF) % 2 == 0, 18, 16).astype(int)

    # Smooth decaying Y (nF, 180, 4) and pre-peak X
    tau = np.arange(180)[None, :]
    decay = 10.0 ** (-0.6 * tau / 180.0)
    y0 = (2e-5 * decay) * (10.0 ** rng.normal(0, 0.02, (nF, 180)))
    Y = np.stack([
        y0,
        4e-5 * (10.0 ** rng.normal(0, 0.01, (nF, 180))),
        2e-5 * (10.0 ** rng.normal(0, 0.01, (nF, 180))),
        6e-4 * (10.0 ** rng.normal(0, 0.01, (nF, 180))),
    ], axis=-1)
    xb = np.full((nF, 60), 2e-5)
    xf = np.full((nF, 60), 2e-5)
    xf[5, -1] = 2e-6  # Rule D defect flare at idx=5

    np.savez_compressed(
        orig / "data/processed/events_forward.npz",
        event_id=np.array(ev_ids, dtype=str),
        peak=np.array(peaks, dtype=str),
        cls=np.array(cls, dtype=str),
        goes_sat=sat,
        selected=sel,
        X_goes_b=xb,
        X_fism=xf,
        Y=Y,
    )

    # GOES XRS-B observation stream (pre=60, 240 mins): slightly lower than FISM2 in tail
    stream = np.full((nF, 240), np.nan)
    stream[:, :60] = xb
    stream[:, 60:] = y0 * (10.0 ** (-0.08 * tau / 180.0))
    np.savez_compressed(
        orig / "results/full_server_fwd/peak_detector_streams.npz",
        row=np.arange(nF, dtype=int),
        pre=np.int64(60),
        xrsb=stream,
    )

    # Forecasts (log10)
    ly = np.log10(Y)
    fwd_rows = pd.DataFrame({"forward_row": np.arange(nF, dtype=int)})
    for d, models, bias in (
        (ctx / "results/p2_zscore_full_in-goes_convnn_fwd_p17", ("GRU-z", "FCN-z"), 0.01),
        (orig / "results/p2_zscore_full_in-goes_convnn_fwd_p17", ("GRU-z", "FCN-z"), 0.05),
        (orig / "results/p2_zscore_full_fwd_p17", ("GRU-z", "FCN-z"), 0.02),
    ):
        fwd_rows.to_csv(d / "forward_rows.csv", index=False)
        for m in models:
            for s in range(5):
                pred = ly + bias + rng.normal(0, 0.01, ly.shape)
                np.save(d / f"oofF_{m}_s{s}.npy", pred.astype(np.float32))

    # Merged-file forecasts for PAPER-GOES, PAPER-FISM, PAPER-GOES-CTX
    m_rows = pd.DataFrame({"src": np.ones(nF, dtype=int), "src_row": np.arange(nF, dtype=int)})
    m_rows.to_csv(orig / "data/processed/x_merged_rowso.csv", index=False)
    m_rows.to_csv(ctx / "data/processed/x_merged_rows.csv", index=False)
    ex_rows = pd.DataFrame({"dataset_row": np.arange(nF, dtype=int)})
    for d, bias in (
        (orig / "results/repro_cv96_full_in-goes_b_x1m", -0.04),
        (orig / "results/repro_cv96_full_x1m", 0.03),
        (ctx / "results/repro_cv96_full_in-goes_b_x10", 0.01),
    ):
        ex_rows.to_csv(d / "extra_rows.csv", index=False)
        for m in ("GRU", "FCN"):
            for s in range(5):
                pred = ly + bias + rng.normal(0, 0.01, ly.shape)
                np.save(d / f"oofN_{m}_s{s}.npy", pred.astype(np.float32))

    return orig, ctx, nF


def test_x_fig_tables_exports_and_seal(tmp_path):
    import x_extra_analysis as XA
    import x_fig_tables as XFT
    from stitch_analysis import mape_ev

    orig, ctx, nF = _make_synthetic_env(tmp_path)
    out = tmp_path / "out"
    rc = XFT.main(["--orig", str(orig), "--ctx", str(ctx), "--out", str(out)])
    assert rc == 0

    # 1. Forward per-flare table: sealed flare excluded, MAPE4 matches mape_ev
    df = pd.read_csv(out / "x30_forward_flares.csv")
    assert len(df) == nF - 1
    assert (pd.to_datetime(df["peak"]) < pd.Timestamp("2026-11-01")).all()
    assert int(df["defect"].sum()) == 1 and bool(df.loc[df["idx"] == 5, "defect"].iloc[0])
    for col in ("mape4_OPIF_GRU", "mape4_PAPER_GOES_GRU", "mape_b0_OPIF_GRU", "mape_b3_PAPER_GOES_GRU"):
        assert col in df.columns
        assert df.loc[df["selected"] & df["ok_goes"], col].notna().all()

    D = XA.Data(type("A", (), dict(orig=str(orig), ctx=str(ctx), events=None, forward=None, tag="x4", n_boot=10))())
    Lo = D.fwd("OPIF", "GRU-z")
    iso_idx = df.loc[df["selected"] & df["ok_goes"], "idx"].values
    ref = mape_ev(Lo[:, iso_idx], D.YF[iso_idx]).mean(axis=0)
    assert np.allclose(df.loc[df["selected"] & df["ok_goes"], "mape4_OPIF_GRU"].values, ref, atol=1e-6)

    # 2. Observation curves and example flares
    dc = pd.read_csv(out / "x30_obs_xray_curves.csv")
    assert {"FISM2", "OPIF_GRU", "PAPER_GOES_GRU"}.issubset(set(dc["arm"]))
    assert len(dc[dc["arm"] == "OPIF_GRU"]) == 180
    assert set(dc[dc["arm"] == "OPIF_GRU"]["minute"]) == set(range(180))

    de = pd.read_csv(out / "x30_obs_xray_example.csv")
    assert de["rank"].nunique() == 3
    r1 = de[de["rank"] == 1]
    assert len(r1) == 239 and int(r1["minute"].min()) == -59 and int(r1["minute"].max()) == 179
    assert r1.loc[r1["minute"] >= 0, "opif_gru_w"].notna().all()
    assert r1.loc[r1["minute"] < 0, "opif_gru_w"].isna().all()

    # 3. Rolling level calibration table: strictly causal, zero correction when n_cal < 3
    dr = pd.read_csv(out / "x30_cal_rolling_flares.csv")
    assert len(dr) == nF - 1
    assert (dr.loc[dr["n_cal_7d27d_GRU"] < 3, "corr_b3_GRU"].fillna(0.0) == 0.0).all()
    assert (pd.to_datetime(dr["peak"]) < pd.Timestamp("2026-11-01")).all()
