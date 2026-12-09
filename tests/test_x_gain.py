"""Raising the accuracy of OPIF (patch_v27, design: docs/decisions_append_x27.md): the level calibration with recent flares
(no look-ahead, the rule), scripts/x_build_recent.py (the dataset flares keep their training / validation rows; the added
flares are trained on and no longer predicted), notebooks/x_gain_analysis.py on synthetic result folders, and one tiny run of
run.py on the events file with the recent flares (needs torch; skipped without it)."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests", ROOT / "scripts", ROOT / "scripts/download", ROOT / "notebooks"):
    sys.path.insert(0, str(p))
from test_delay_extra import _env  # noqa: E402
from test_x_extra import _fake, _setup, _tree  # noqa: E402

import x_build_recent as XR  # noqa: E402

CUT = "2023-04-19"


def test_level_calibration_rule():
    import x_gain_analysis as XG
    t = np.array([0.0, 1.0, 2.0, 3.0, 9.0, 9.2, 12.0, 40.0, 80.0]); n = len(t); rng = np.random.default_rng(1)
    ly = rng.normal(-5, 0.3, (n, 180, 4)); off = np.array([0.30, 0.10, -0.05, 0.02])
    L = np.repeat((ly - off)[None], 5, axis=0)                                           # every forecast too low by `off` (log10)
    cal = np.ones(n, bool); cal[1] = False                                               # flare 1 is not a calibration flare
    W = XG.roll_weights(t, cal)
    assert W[4].tolist() == [1, 0, 0, 0, 0, 0, 0, 0, 0]                                  # day 9: only the flare of day 0 ended 7 days earlier
    assert W[6].tolist() == [1, 0, 1, 1, 0, 0, 0, 0, 0]                                  # day 12: days 0, 2, 3 (day 1 is not in the set)
    assert W[7].tolist() == [0, 0, 0, 0, 1, 1, 1, 0, 0]                                  # day 40: the window reaches back 7 + 27 days
    assert W[8].sum() == 0 and np.all(np.triu(W) == 0)                                   # nothing in the window; never itself or a later flare
    c, k = XG.corrections(L, ly, t, cal)
    assert k.tolist() == [0, 0, 0, 0, 1, 2, 3, 3, 0]
    assert np.allclose(c[:, [6, 7]], off) and np.all(c[:, [0, 1, 2, 3, 4, 5, 8]] == 0)   # fewer than 3 calibration flares: no correction
    Lc = XG.apply(L, c)
    assert np.allclose(Lc[:, 6, :, 1:], ly[6, :, 1:]) and np.array_equal(Lc[..., 0], L[..., 0])       # EUV bands corrected, 0.1-0.8 nm unchanged
    assert np.allclose(XG.apply(L, c, XG.ALL4)[:, 7], ly[7]) and np.array_equal(Lc[:, 8], L[:, 8])
    ly2 = ly.copy(); ly2[6] += 1.0; ly2[8] -= 1.0                                        # the truth of a flare never enters its own correction
    c2, _ = XG.corrections(L, ly2, t, cal)
    assert np.array_equal(c2[:, 6], c[:, 6]) and np.array_equal(c2[:, 8], c[:, 8]) and not np.allclose(c2[:, 7], c[:, 7])
    c3, k3 = XG.corrections(L, ly, t, cal, lat=1.0, win=3.0, n_min=2)                    # another latency / window
    assert k3.tolist() == [0, 0, 1, 1, 0, 0, 2, 0, 0] and np.allclose(c3[:, 6], off)
    Ln = L.copy(); Ln[:, 2] = np.nan                                                     # a flare without a forecast must be left out by the caller
    c4, k4 = XG.corrections(Ln, ly, t, cal & np.isfinite(Ln).all((0, 2, 3)))
    assert k4[6] == 2 and np.all(c4[:, 6] == 0) and np.isfinite(c4).all()
    assert np.allclose(XG.ens4(L, 10 ** ly), 100 * (np.abs(10 ** L[0] - 10 ** ly) / 10 ** ly).mean((1, 2)))


def test_build_recent(tmp_path, monkeypatch):
    """The recent isolated flares join the training / validation rows; the dataset flares keep theirs; the added flares are no
    longer predicted as extra rows; rule D and the cut date are respected."""
    s = _setup(tmp_path); d, F = s["d"], s["F"]; nE, nF = len(d["event_id"]), len(F["event_id"]); out = tmp_path / "recent"
    assert XR.main(["--events", str(s["npz"]), "--forward", str(s["fnpz"]), "--out-dir", str(out), "--before", CUT]) == 0
    M = np.load(out / "x_events_recent.npz", allow_pickle=False); R = pd.read_csv(out / "x_recent_rows.csv")
    peakF = pd.to_datetime(pd.Series(F["peak"].astype(str))).values; exp = F["selected"].astype(bool) & (peakF < np.datetime64(CUT))
    assert exp.sum() >= 2 and (~exp & F["selected"].astype(bool)).sum() >= 2
    assert np.array_equal(M["selected"][:nE], d["selected"]) and np.array_equal(M["selected"][nE:], exp) and not M["is_test"][nE:].any()
    assert np.array_equal(R.added.values[nE:], exp) and not R.added.values[:nE].any() and (R.src.values == np.r_[np.zeros(nE, int), np.ones(nF, int)]).all()
    Rm = pd.read_csv(s["out"] / "x_merged_rows.csv")
    assert Rm[["merged_row", "src", "src_row", "event_id"]].equals(R[["merged_row", "src", "src_row", "event_id"]])
    for k in ("X", "Y", "X_goes_b", "peak", "event_id"):
        assert np.array_equal(M[k], np.load(s["out"] / "x_events_merged.npz", allow_pickle=False)[k], equal_nan=M[k].dtype.kind == "f")
    pool = _env(monkeypatch, s["npz"], s["post"], inp="goes_b", delay=0, extra=1)
    X0, Y0, n0, m0, tr0, va0, te0, tl0 = pool.load_full(); ex0 = pool.extra_index()[1].copy()
    pool = _env(monkeypatch, out / "x_events_recent.npz", s["post"], inp="goes_b", delay=0, extra=1)
    X1, Y1, n1, m1, tr1, va1, te1, tl1 = pool.load_full(); ex1 = pool.extra_index()[1].copy()
    valid = np.all(np.isfinite(F["X_goes_b"]) & (F["X_goes_b"] > 0), axis=1) & np.all(np.isfinite(F["Y"]) & (F["Y"] > 0), axis=(1, 2))
    assert set(tr0) <= set(tr1) and set(va0) <= set(va1)                                 # the dataset flares keep their rows
    assert (len(tr1) + len(va1)) - (len(tr0) + len(va0)) == int((exp & valid).sum())     # every valid added flare is fitted or validated
    assert np.array_equal(X1[tr0], X0[tr0]) and np.array_equal(Y1[va0], Y0[va0])
    assert np.array_equal(ex1[ex1 < nE], ex0) and set(ex1[ex1 >= nE] - nE) == set(np.where(~exp & valid)[0])   # predicted only: the other forward flares
    assert np.array_equal(te0, te1)
    # rule D: a flare that FISM2 lacks is not added
    F2 = dict(F); j = int(np.where(exp)[0][0]); xf = F2["X_fism"].copy(); xf[j] = xf[j] * 0.1; F2["X_fism"] = xf; f2 = tmp_path / "fwd_defect.npz"; np.savez_compressed(f2, **F2)
    assert XR.main(["--events", str(s["npz"]), "--forward", str(f2), "--out-dir", str(out), "--before", CUT, "--tag", "d"]) == 0
    Rd = pd.read_csv(out / "x_recent_rowsd.csv"); assert not Rd.added.values[nE + j] and Rd.added.sum() == exp.sum() - 1
    import x_extra_analysis as XA
    assert np.array_equal(XR.defect(F2["X_fism"], F2["X_goes_b"], F2["goes_sat"]), XA.defect(F2["X_fism"].astype(float), F2["X_goes_b"].astype(float), F2["goes_sat"]))
    # an added flare that does not peak after the dataset flares would change their assignment: refused
    E2 = dict(d); pk = E2["peak"].astype("U16").copy(); i = int(np.where(E2["selected"] & ~E2["is_test"])[0][0]); pk[i] = "2023-04-03T00:00"; E2["peak"] = pk
    e2 = tmp_path / "events_late.npz"; np.savez_compressed(e2, **E2)
    with pytest.raises(SystemExit):
        XR.main(["--events", str(e2), "--forward", str(s["fnpz"]), "--out-dir", str(out), "--before", CUT, "--tag", "x"])


def _gain_tree(tmp_path, monkeypatch, x12=True, x13=True, bias=0.08):
    """The synthetic tree of test_x_extra + the folders of X12 / X13. The OPIF forecasts are too low by `bias` (log10) in the EUV
    bands of every forward flare, so the level calibration has something to remove."""
    import x_extra_analysis as XA
    import x_gain_analysis as XG
    t = _tree(tmp_path, monkeypatch, paper="merged", x10=True); rc = t["ctx"] / "results"; proc = t["ctx"] / "data/processed"; rng = np.random.default_rng(9)
    p17 = rc / "p2_zscore_full_in-goes_convnn_fwd_p17"
    for f in p17.glob("oofF_*.npy"):
        a = np.load(f); a[..., 1:] -= bias; np.save(f, a)
    E = np.load(proc / "events_latis.npz", allow_pickle=False); yL = np.full((96, 180, 4), np.nan)
    for i in np.where(E["is_test"])[0]:
        yL[int(E["test_k"][i])] = E["Y"][i]
    v = np.load(p17 / "val_GRU-z_s0.npz"); vl = (v["idx"], 10 ** v["pred_log"].astype(float))
    ex_rows = pd.read_csv(rc / "p2_zscore_full_in-goes_convnn_next_x4/extra_rows.csv").dataset_row.values.astype(int)
    M = np.load(proc / "x_events_merged.npz", allow_pickle=False); nE = len(E["event_id"])
    if x12:
        fwd = t["orig"] / "data/processed/events_forward.npz"
        assert XR.main(["--events", str(proc / "events_latis.npz"), "--forward", str(fwd), "--out-dir", str(proc), "--before", CUT]) == 0
        R = pd.read_csv(proc / "x_recent_rows.csv"); rows = ex_rows[~R.added.values[ex_rows]]
        _fake(rc / "p2_zscore_full_in-goes_convnn_x12", XA.MODELS, yL, rng, 0.015, extra=(rows, M["Y"][rows]), val=(np.r_[vl[0], vl[0].max() + 1], np.concatenate([vl[1], vl[1][:1]])))
    if x13:
        _fake(rc / "p2_zscore_full_in-goes_convnn_x13", XG.NETS, yL, rng, 0.03, extra=(ex_rows, M["Y"][ex_rows]), val=vl)
    monkeypatch.setattr(XG, "SPLIT", np.datetime64(CUT))
    return t, nE


def test_gain_analysis_on_synthetic_results(tmp_path, monkeypatch):
    import x_gain_analysis as XG
    t, nE = _gain_tree(tmp_path, monkeypatch); out = t["out"]
    assert XG.main(["--orig", str(t["orig"]), "--ctx", str(t["ctx"]), "--out", str(out), "--part", "x11", "x12", "x13", "--n-boot", "200"]) == 0
    for stem in ("x11_level_calibration", "x12_retrain_recent", "x13_networks"):
        assert (out / f"{stem}.csv").exists() and (out / f"{stem}_decisions.csv").exists(), stem
    T = pd.read_csv(out / "x11_level_calibration.csv"); Dc = pd.read_csv(out / "x11_level_calibration_decisions.csv")
    assert (T.part == "X11-A").sum() == 2 and (T.part == "X11-B").sum() == 2 and (T.part == "X11-C").sum() == 2 and len(Dc) == 3
    cor = T[(T.part == "X11 reported") & T.set.str.startswith("forward isolated, with a correction") & T.comparison.str.startswith("OPIF with the level calibration - OPIF")]
    assert len(cor) == 2 and not cor.set.str.endswith("(0)").any() and (cor.d < 0).all() and (cor.hi < 0).all()     # the bias is removed where a correction applies
    xr = T[(T.part == "X11 band") & T.comparison.str.contains("0.1-0.8 nm")]; assert len(xr) == 2 and (xr.d.abs() < 1e-12).all()   # the X-ray band is not touched
    euv = T[(T.part == "X11 band") & ~T.comparison.str.contains("0.1-0.8 nm")]; assert len(euv) == 6 and (euv.d < 0).all()
    sens = T[T.part == "X11 sensitivity"]; assert len(sens) == 2 * (len(XG.GRID_L) * len(XG.GRID_W) * 2 + 1)
    fixed = sens[sens.comparison.str.startswith(f"latency {XG.CAL_L:g} d, window {XG.CAL_W:g} d, EUV bands")]
    assert np.allclose(fixed.d.values, T[T.part == "X11-A"].d.values)                                               # the grid holds the fixed rule
    assert (T.part == "X11 time split").sum() == 2 and T[T.part == "X11 time split"].comparison.str.contains("window chosen on the flares before").all()
    cmp_ = T[T.comparison.str.contains("with the same calibration")]
    assert {"Kim et al. model (GRU) with GOES input", "Kim setting", "OPIF without the context inputs"} <= {c.split(" - ")[1].split(",")[0].split(" (FISM2")[0] for c in cmp_.comparison}
    assert T[T.comparison.str.contains("NOT the rule")].shape[0] == 2
    T2 = pd.read_csv(out / "x12_retrain_recent.csv"); D2 = pd.read_csv(out / "x12_retrain_recent_decisions.csv")
    assert (T2.part == "X12-A").sum() == 2 and (T2.part == "X12-B").sum() == 2 and len(D2) == 2
    a = T2[T2.part == "X12-A"]; assert not a.set.str.endswith("(0)").any() and (a.d < 0).all()                      # retrained fakes carry no bias
    chk = T2[T2.part == "X12 check"]; assert len(chk) == 2 and (chk.a == 0).all() and (chk.b > 0).all() and chk.note.str.contains("the earlier ones all kept: True").all()
    assert (T2.part == "X12 with calibration").sum() == 8 and (T2.part == "X12 band").sum() == 8
    T3 = pd.read_csv(out / "x13_networks.csv"); D3 = pd.read_csv(out / "x13_networks_decisions.csv")
    assert (T3.part == "X13-A").sum() == 2 and (T3.part == "X13-B").sum() == 2 and len(D3) == 2
    en = T3[T3.part == "X13 ensembles"]; assert len(en) == 7 and en.a.notna().all() and en.b.notna().all() and en.d.notna().all()   # 5 networks, the pair, the five
    assert en.note.str.startswith("25 members").sum() == 1 and (T3.part == "X13 network").sum() == 3 * 2 * 2 and (T3.part == "X13 validation").sum() == 1
    assert (T3.part == "X13 with calibration").sum() == 3


def test_gain_analysis_without_the_new_runs(tmp_path, monkeypatch):
    """Without the folders of X12 / X13 those parts are skipped; X11 needs saved forecasts only."""
    import x_gain_analysis as XG
    t, _ = _gain_tree(tmp_path, monkeypatch, x12=False, x13=False); out = t["out"]
    assert XG.main(["--orig", str(t["orig"]), "--ctx", str(t["ctx"]), "--out", str(out), "--n-boot", "100"]) == 0
    assert (out / "x11_level_calibration.csv").exists() and not (out / "x12_retrain_recent.csv").exists() and not (out / "x13_networks.csv").exists()


def test_run_py_on_the_recent_events(tmp_path):
    """run.py trains on the events file with the recent flares: the added flares are fitted (no extra row), the others predicted."""
    pytest.importorskip("torch")
    s = _setup(tmp_path); nE = len(s["d"]["event_id"]); out = tmp_path / "recent"
    assert XR.main(["--events", str(s["npz"]), "--forward", str(s["fnpz"]), "--out-dir", str(out), "--before", CUT]) == 0
    R = pd.read_csv(out / "x_recent_rows.csv"); cfg = ROOT / "configs" / "pytest_x27.yaml"
    cfg.write_text("exp_id: pytest_x27\nseeds: [0]\nspecs:\n  - {name: GRU-z, type: dl, configs: [gru], standardize: true, train: {epochs: 1, patience: 1, sched_patience: 1}}\n")
    env = dict(os.environ, FISM_DEVICE_QUIET="1", OMP_NUM_THREADS="1", FISM_CONTEXT_INPUTS="f107_log,bg_goes_b_24h")
    for k in ("FISM_REQUIRE_GPU", "FISM_ISSUE_DELAY", "FISM_PREDICT_EXTRA", "FISM_INPUT", "FISM_PROTOCOL", "FISM_PREDICT_OPS", "FISM_GOES_OPS", "FISM_TRAIN_EXTRA_FOLD",
              "FISM_PREDICT_NEXT", "FISM_GOES_NEXT", "FISM_PREDICT_FORWARD", "FISM_FORWARD_EVENTS", "FISM_GOES_POST"):
        env.pop(k, None)
    made = ROOT / "results" / "pytest_x27_full_in-goes_b_x12"
    try:
        shutil.rmtree(made, ignore_errors=True)
        r = subprocess.run([sys.executable, "run.py", "--exp", "pytest_x27", "--protocol", "full", "--workers", "1", "--input", "goes_b", "--events", str(out / "x_events_recent.npz"),
                            "--predict-extra", "--tag", "x12"], env=env, cwd=ROOT, capture_output=True, text=True, timeout=1500)
        assert r.returncode == 0, r.stderr[-3000:]
        Er = pd.read_csv(made / "extra_rows.csv"); fw = Er.dataset_row.values[Er.dataset_row.values >= nE]
        assert len(fw) > 0 and not R.added.values[fw].any()                              # no added flare among the predicted-only rows
        a = np.load(made / "oofN_GRU-z_s0.npy"); assert a.shape == (len(Er), 180, 4) and np.isfinite(a).all()
        v = np.load(made / "val_GRU-z_s0.npz"); assert np.isfinite(v["pred_log"]).all() and np.isfinite(np.load(made / "oofL_GRU-z_s0.npy")).any()
    finally:
        cfg.unlink(missing_ok=True); shutil.rmtree(made, ignore_errors=True)
