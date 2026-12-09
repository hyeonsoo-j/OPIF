"""Extra experiments X1-X5 (patch_v24 / patch_v25, design: docs/decisions_append_x24.md).

scripts/x_build_inputs.py builds a harmonized events file and a merged events file (dataset + forward flares); the merged file
must leave the train / validation / test rows of the pool unchanged and route the forward flares through --predict-extra, also
with --issue-delay and --predict-next. notebooks/x_extra_analysis.py is run on synthetic result folders. The last test trains
one tiny model through run.py (needs torch; skipped without it)."""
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
from test_delay_extra import _dataset, _env  # noqa: E402
from test_goes_next import _streams  # noqa: E402
from test_p23_forward import _forward_npz  # noqa: E402

import x_build_inputs as XB  # noqa: E402


def _setup(tmp_path):
    """Synthetic dataset, forward file, streams of both (some rows with a second flare) and the merged files."""
    import build_goes_next
    ds, fw, out = tmp_path / "ds", tmp_path / "fw", tmp_path / "merged"
    for p in (ds, fw, out):
        p.mkdir()
    npz, post, d, not_iso = _dataset(ds, n_not_isolated=30)
    stE, _, _ = _streams(ds, d, [int(not_iso[0]), int(not_iso[4])])
    fnpz = fw / "events_forward.npz"; _forward_npz(fnpz)
    F = dict(np.load(fnpz, allow_pickle=False))
    stF, _, _ = _streams(fw, F, [1, 5, 9])
    nxt = ds / "next.npz"
    assert build_goes_next.main(["--events", str(npz), "--streams", str(stE), "--out", str(nxt)]) == 0
    assert XB.main(["merged", "--events", str(npz), "--forward", str(fnpz), "--streams", str(stE), "--fwd-streams", str(stF),
                    "--out-dir", str(out), "--check-post", str(post), "--check-next", str(nxt)]) == 0
    return dict(npz=npz, post=post, d=d, not_iso=not_iso, stE=stE, fnpz=fnpz, F=F, stF=stF, out=out, nxt=nxt)


def test_harm(tmp_path):
    npz, _, d, _ = _dataset(tmp_path)
    sat = d["goes_sat"].copy(); sat[::2] = 16; d["goes_sat"] = sat
    np.savez_compressed(npz, **d)
    out = tmp_path / "harm.npz"
    assert XB.main(["harm", "--events", str(npz), "--out", str(out)]) == 0
    h = np.load(out, allow_pickle=False); old = sat <= 15
    assert np.allclose(h["X_goes_b"][old], 0.7 * d["X_goes_b"][old]) and np.array_equal(h["X_goes_b"][~old], d["X_goes_b"][~old])
    assert np.allclose(h["X_goes_a"][old], 0.85 * d["X_goes_a"][old]) and np.allclose(h["bg_goes_b_24h"][old], 0.7 * d["bg_goes_b_24h"][old])
    for k in ("X", "Y", "X_fism", "f107_adj", "selected", "event_id", "peak"):
        assert np.array_equal(h[k], d[k])


def test_merged_files(tmp_path):
    s = _setup(tmp_path); d, F = s["d"], s["F"]; nE, nF = len(d["event_id"]), len(F["event_id"])
    M = np.load(s["out"] / "x_events_merged.npz", allow_pickle=False)
    P = np.load(s["out"] / "x_goes_post_merged.npz", allow_pickle=False); N = np.load(s["out"] / "x_goes_next_merged.npz", allow_pickle=False)
    R = pd.read_csv(s["out"] / "x_merged_rows.csv")
    assert len(M["event_id"]) == nE + nF == len(R) and P["xrsb_post"].shape == (nE + nF, 30)
    assert np.array_equal(M["Y"][:nE], d["Y"]) and np.array_equal(M["Y"][nE:], F["Y"]) and np.array_equal(M["selected"][:nE], d["selected"])
    assert not M["selected"][nE:].any() and not M["is_test"][nE:].any() and (M["test_k"][nE:] == -1).all() and (M["row"][nE:] >= XB.FWD_ROW0).all()
    assert np.array_equal(R.selected.values[nE:], F["selected"]) and (R.src.values[nE:] == 1).all() and np.array_equal(R.src_row.values[nE:], np.arange(nF))
    assert np.allclose(P["xrsb_post"][nE:, :30], 1.15 * F["Y"][:, 1:31, 0])              # forward minutes 1..30 from the forward streams
    assert set(np.where(N["has_next"][nE:])[0]) == {1, 5, 9} and (N["t_decl"][nE:][[1, 5, 9]] - N["t_max"][nE:][[1, 5, 9]] == 2).all()
    assert np.array_equal(N["event_id"], M["event_id"]) and np.array_equal(P["event_id"], M["event_id"])
    out2 = tmp_path / "merged_h"
    assert XB.main(["merged", "--events", str(s["npz"]), "--forward", str(s["fnpz"]), "--streams", str(s["stE"]), "--fwd-streams", str(s["stF"]),
                    "--out-dir", str(out2), "--tag", "h", "--harmonize"]) == 0
    H = np.load(out2 / "x_events_mergedh.npz", allow_pickle=False); PH = np.load(out2 / "x_goes_post_mergedh.npz", allow_pickle=False)
    assert np.allclose(H["X_goes_b"][:nE], 0.7 * d["X_goes_b"]) and np.allclose(PH["xrsb_post"][:nE], 0.7 * P["xrsb_post"][:nE], equal_nan=True)
    assert np.array_equal(H["X_goes_b"][nE:], M["X_goes_b"][nE:], equal_nan=True)         # forward flares are GOES-R (sat 18): unchanged
    assert np.array_equal(np.load(out2 / "x_goes_next_mergedh.npz")["t_decl"], N["t_decl"])  # declarations found on the unscaled streams


def test_append_equals_merged(tmp_path):
    """'append' (no streams) writes the same events file as 'merged', and a row table without the next-declaration columns."""
    s = _setup(tmp_path); out = tmp_path / "app"
    assert XB.main(["append", "--events", str(s["npz"]), "--forward", str(s["fnpz"]), "--out-dir", str(out)]) == 0
    A, M = np.load(out / "x_events_mergedo.npz", allow_pickle=False), np.load(s["out"] / "x_events_merged.npz", allow_pickle=False)
    assert set(A.files) == set(M.files)
    for k in M.files:
        assert np.array_equal(A[k], M[k], equal_nan=A[k].dtype.kind == "f"), k
    Ra, Rm = pd.read_csv(out / "x_merged_rowso.csv"), pd.read_csv(s["out"] / "x_merged_rows.csv")
    assert list(Ra.columns) == list(Rm.columns)[:len(Ra.columns)] and Ra.equals(Rm[Ra.columns]) and "has_next" not in Ra


@pytest.mark.parametrize("delay", [0, 10])
def test_merged_pool(tmp_path, monkeypatch, delay):
    """The merged file gives the same train / validation / test rows as the dataset file; the forward flares are extra rows."""
    s = _setup(tmp_path); d, F = s["d"], s["F"]; nE = len(d["event_id"])
    pool = _env(monkeypatch, s["npz"], s["post"], inp="goes_b", delay=delay, extra=1)
    X0, Y0, n0, m0, tr0, va0, te0, tl0 = pool.load_full(); ex0 = pool.extra_index()[1].copy()
    pool = _env(monkeypatch, s["out"] / "x_events_merged.npz", s["out"] / "x_goes_post_merged.npz", inp="goes_b", delay=delay, extra=1)
    X1, Y1, n1, m1, tr1, va1, te1, tl1 = pool.load_full(); idx1, ex1 = pool.extra_index()
    assert np.array_equal(tr0, tr1) and np.array_equal(va0, va1) and np.array_equal(te0, te1) and np.array_equal(tl0, tl1)
    nfix = 192 + len(tr0) + len(va0)
    assert np.array_equal(X0[:nfix], X1[:nfix]) and np.array_equal(Y0[:nfix], Y1[:nfix]) and n0[:nfix] == n1[:nfix]
    assert set(ex0) == set(ex1[ex1 < nE])                                                # the dataset flares outside the rule, as before
    fr = ex1[ex1 >= nE] - nE
    okF = np.all(np.isfinite(F["X_goes_b"]) & (F["X_goes_b"] > 0), axis=1) & np.all(np.isfinite(F["Y"]) & (F["Y"] > 0), axis=(1, 2))
    assert set(fr) == set(np.where(okF)[0])                                              # every valid forward flare, isolated or not
    j = int(np.where(ex1 == nE + fr[0])[0][0]); x = X1[idx1[j]]
    want = F["X_goes_b"][fr[0]] if delay == 0 else np.concatenate([F["X_goes_b"][fr[0]][delay:], 1.15 * F["Y"][fr[0], 1:delay + 1, 0]])
    assert np.allclose(x, want)
    if delay == 0:                                                                       # next-declaration rows of the forward flares
        monkeypatch.setenv("FISM_PREDICT_NEXT", "1"); monkeypatch.setenv("FISM_GOES_NEXT", str(s["out"] / "x_goes_next_merged.npz"))
        pool.load_full.cache_clear(); pool.load_full(); nx = pool.next_index()
        assert {nE + 1, nE + 5, nE + 9} <= set(nx["rows"].tolist())


def test_compose_and_targets():
    import x_extra_analysis as XA
    S, n = 2, 4
    FA, FB, FN = np.zeros((S, n, 180, 4)), np.full((S, n, 180, 4), np.log10(2.0)), np.full((S, n, 180, 4), np.log10(5.0))
    FB[:, 3] = np.nan                                             # flare 3: no re-issue available
    td, tm = np.array([-1, 30, 8, -1]), np.array([-1, 28, 6, -1])
    P = 10 ** XA.compose(FA, [(10, FB)], FN, td, tm)
    assert np.allclose(P[:, 0, :10], 1) and np.allclose(P[:, 0, 10:], 2)                 # isolated: first forecast, then the re-issue
    assert np.allclose(P[:, 1, 10:30], 2) and np.allclose(P[:, 1, 30:], 5)               # 2 + max(5 - 2, 0)
    assert np.allclose(P[:, 2, :8], 1) and np.allclose(P[:, 2, 8:], 5)                   # declared before +10: no re-issue, 1 + max(5 - 1, 0)
    assert np.allclose(P[:, 3], 1)
    Q = 10 ** XA.compose(FA, [(10, FB)], FN, td, tm, superpose=False)
    assert np.allclose(Q[:, 1, 10:], 2) and np.allclose(Q[:, 2], 1)
    low = 10 ** XA.compose(FA, [], np.full_like(FA, -1.0), td, tm)                       # a new forecast below the old one adds nothing
    assert np.allclose(low, 1)
    R = 10 ** XA.compose(FA, [(10, FB), (20, FB + 0.1)], FN, np.array([-1, 15, -1, -1]), np.array([-1, 13, -1, -1]), superpose=False)
    assert np.allclose(R[:, 0, 20:], 2 * 10 ** 0.1) and np.allclose(R[:, 1, 10:], 2)     # an issue after the next declaration is not used
    xb = np.full((3, 240), 1e-6); xb[1, 100] = np.nan; xb[2, 100:120] = np.nan
    st = dict(xrsb=xb, row=np.arange(3), pre=np.int64(60))
    O = XA.obs_target(st, 3, np.array([15, 16, 16]))
    assert np.allclose(O[0], 0.7e-6) and np.allclose(O[1], 1e-6) and np.isnan(O[2]).all()   # scale of GOES 8-15, short gap filled, long gap dropped
    xf = np.full((3, 60), 1e-5); xg = np.array([[1e-5 / 0.7] * 60, [1e-5] * 60, [1e-4] * 60])
    assert XA.defect(xf, xg, np.array([15, 16, 16])).tolist() == [False, False, True]


def _fake(d, models, y_test, rng, noise, fwd=None, extra=None, nxt=None, val=None):
    """A result folder with synthetic forecasts: truth + noise in log10 (5 seeds)."""
    d.mkdir(parents=True)
    for m in models:
        for s in range(5):
            np.save(d / f"oofL_{m}_s{s}.npy", (np.log10(np.clip(np.nan_to_num(y_test, nan=1e-6), 1e-12, None)) + rng.normal(0, noise, y_test.shape)).astype(np.float32))
            for pre, pack in (("oofF", fwd), ("oofN", extra), ("oofX", nxt)):
                if pack is not None:
                    np.save(d / f"{pre}_{m}_s{s}.npy", (np.log10(pack[1]) + rng.normal(0, noise, pack[1].shape)).astype(np.float32))
            if val is not None:
                np.savez_compressed(d / f"val_{m}_s{s}.npz", idx=val[0], pred_log=np.log10(val[1]) + rng.normal(0, noise, val[1].shape))
    if fwd is not None:
        pd.DataFrame(dict(forward_row=fwd[0])).to_csv(d / "forward_rows.csv", index=False)
    if extra is not None:
        pd.DataFrame(dict(dataset_row=extra[0])).to_csv(d / "extra_rows.csv", index=False)
    if nxt is not None:
        pd.DataFrame(dict(dataset_row=nxt[0])).to_csv(d / "next_rows.csv", index=False)


def _tree(tmp_path, monkeypatch, paper="forward", x10=False):
    """Synthetic result folders of every arm. paper: how the forward forecasts of the Kim et al. models are stored -
    "forward" (oofF_* in ..._fwd_x1), "merged" (..._fwd_x1 without them + ..._x1m on the merged file), "ctx" (..._fwd_x1c
    in the ctx copy) or "none"."""
    import x_extra_analysis as XA
    s = _setup(tmp_path); d, F = s["d"], s["F"]; nE, nF = len(d["event_id"]), len(F["event_id"]); rng = np.random.default_rng(5)
    orig, ctx, out = tmp_path / "orig", tmp_path / "ctx", tmp_path / "an"
    (orig / "data/processed").mkdir(parents=True); (ctx / "data/processed").mkdir(parents=True)
    shutil.copy(s["fnpz"], orig / "data/processed/events_forward.npz")
    dd = dict(d); sat = dd["goes_sat"].copy(); sat[::3] = 16; dd["goes_sat"] = sat      # some GOES-R rows for the X3 rule
    np.savez_compressed(ctx / "data/processed/events_latis.npz", **dd)
    for f in s["out"].iterdir():
        shutil.copy(f, ctx / "data/processed" / f.name)
    for sub, st in (("full_server", s["stE"]), ("full_server_fwd", s["stF"])):
        (orig / "results" / sub).mkdir(parents=True); shutil.copy(st, orig / "results" / sub / "peak_detector_streams.npz")
    own = np.full(nF, 2.0); own[3] = np.nan
    pd.DataFrame(dict(row=np.arange(nF), own_raw_k2=own)).to_csv(orig / "results/full_server_fwd/peak_detector_events_v3.csv", index=False)
    pool = _env(monkeypatch, s["npz"], s["post"], inp="goes_b", delay=0, extra=0)
    X, Y, names, meta, tr, va, te, tl = pool.load_full()
    yL = np.full((96, 180, 4), np.nan)
    for i in np.where(d["is_test"])[0]:
        yL[int(d["test_k"][i])] = d["Y"][i]
    okF = np.where(np.all(np.isfinite(F["X_goes_b"]) & (F["X_goes_b"] > 0), axis=1) & np.all(np.isfinite(F["Y"]) & (F["Y"] > 0), axis=(1, 2)))[0]
    fw = (okF, F["Y"][okF]); vl = (va, Y[va])
    R = pd.read_csv(s["out"] / "x_merged_rows.csv"); M = np.load(s["out"] / "x_events_merged.npz", allow_pickle=False)
    ex_rows = np.r_[np.where(~d["selected"] & ~d["is_test"])[0], nE + okF]; nx_rows = R.merged_row.values[R.has_next.values & np.isin(R.merged_row.values, ex_rows)]
    ex, nx = (ex_rows, M["Y"][ex_rows]), (nx_rows, M["Y"][nx_rows])
    ro, rc = orig / "results", ctx / "results"
    _fake(ro / "p2_zscore_full_fwd_p17", XA.MODELS, yL, rng, 0.03, fwd=fw)
    _fake(ro / "p2_zscore_full_in-goes_convnn_fwd_p17", XA.MODELS, yL, rng, 0.06, fwd=fw)
    _fake(rc / "p2_zscore_full_in-goes_convnn_fwd_p17", XA.MODELS, yL, rng, 0.02, fwd=fw, val=vl)
    _fake(rc / "p2_zscore_full_fwd_p17", XA.MODELS, yL, rng, 0.02, fwd=fw)
    _fake(rc / "p2_zscore_full_in-goes_convnn_fwd_x3s", XA.MODELS, yL, rng, 0.02, fwd=fw, val=vl)
    for stem in ("repro_cv96_full_in-goes_b", "repro_cv96_full"):
        _fake(ro / f"{stem}_fwd_x1", XA.ARCHS, yL, rng, 0.08, fwd=fw if paper == "forward" else None)
        if paper == "merged":                                     # the first runs hold no forward forecasts; a rerun on the merged file does
            assert XB.main(["append", "--events", str(s["npz"]), "--forward", str(s["fnpz"]), "--out-dir", str(orig / "data/processed")]) == 0
            _fake(ro / f"{stem}_x1m", XA.ARCHS, yL, rng, 0.08, extra=ex)
            for f in (ro / f"{stem}_fwd_x1").glob("oofL_*.npy"):  # same models: the rerun reproduces the test forecasts
                shutil.copy(f, ro / f"{stem}_x1m" / f.name)
        if paper == "ctx":
            _fake(rc / f"{stem}_fwd_x1c", XA.ARCHS, yL, rng, 0.08, fwd=fw)
    if x10:                                                       # Kim et al. models with the context inputs (ctx copy, merged file) + control
        _fake(rc / "repro_cv96_full_in-goes_b_x10", XA.ARCHS, yL, rng, 0.05, extra=ex)
        shutil.copytree(ro / "repro_cv96_full_in-goes_b_x1m", rc / "repro_cv96_full_in-goes_b_x10c")     # control = the X1 rerun
    _fake(rc / "p2_zscore_full_in-goes_convnn_next_x4", XA.MODELS, yL, rng, 0.02, extra=ex, nxt=nx)
    for k in (10, 20, 30):
        _fake(rc / f"p2_zscore_full_in-goes_convnn_d{k}_x4", XA.MODELS, yL, rng, 0.02 - 0.004 * k / 10, extra=ex)
    return dict(orig=orig, ctx=ctx, out=out, okF=okF, nF=nF, own=own)


def test_analysis_on_synthetic_results(tmp_path, monkeypatch):
    """x1, x2, x3 and x4 (with the rolling re-issue) run end to end and write their tables and decisions."""
    import x_extra_analysis as XA
    t = _tree(tmp_path, monkeypatch); out, okF, nF, own = t["out"], t["okF"], t["nF"], t["own"]
    assert XA.main(["--orig", str(t["orig"]), "--ctx", str(t["ctx"]), "--out", str(out), "--part", "x1", "x2", "x3", "x4", "--n-boot", "300"]) == 0
    for stem in ("x1_paper_goes", "x2_obs_scores", "x3_harmonize", "x4_inforce"):
        assert (out / f"{stem}.csv").exists() and (out / f"{stem}_decisions.csv").exists(), stem
    D1 = pd.read_csv(out / "x1_paper_goes_decisions.csv")
    assert D1.answer.str.contains("more accurate").all()                                 # noise 0.02 against 0.08: both families hold
    T4 = pd.read_csv(out / "x4_inforce.csv"); D4 = pd.read_csv(out / "x4_inforce_decisions.csv")
    assert {"X4-A", "X4-B", "X4-C", "X5-A", "X5-B", "X4 check", "X4 counts"} <= set(T4.part)
    assert D4.family.str.startswith("X4-A").any() and D4.family.str.startswith("X5-A").any()
    cnt = T4[T4.part == "X4 counts"].iloc[0]; assert cnt.a == len(okF) + (nF - len(okF)) == nF and cnt.b == np.isfinite(own).sum()
    assert (out / "x3_decision.json").exists() and (out / "x2_obs_target_check.csv").exists()


@pytest.mark.parametrize("paper", ["merged", "ctx", "none"])
def test_analysis_paper_routes(tmp_path, monkeypatch, paper):
    """Forward forecasts of the Kim et al. models: taken from the merged-file rerun or from the ctx copy when the first runs
    hold none; without any, X1-A and X4-B are left out and everything else is still computed (no crash)."""
    import x_extra_analysis as XA
    t = _tree(tmp_path, monkeypatch, paper=paper); out = t["out"]
    assert XA.main(["--orig", str(t["orig"]), "--ctx", str(t["ctx"]), "--out", str(out), "--part", "x1", "x4", "--n-boot", "200"]) == 0
    T1, D1 = pd.read_csv(out / "x1_paper_goes.csv"), pd.read_csv(out / "x1_paper_goes_decisions.csv"); T4 = pd.read_csv(out / "x4_inforce.csv")
    assert (T1.part == "X1-B").sum() == 2 and D1[D1.family.str.startswith("X1-B")].answer.str.contains("more accurate").all()
    fism = T1[T1.comparison.str.contains("FISM2 input")]
    if paper == "none":
        assert "X1-A" not in set(T1.part) and "X4-B" not in set(T4.part) and D1[D1.family.str.startswith("X1-A")].answer.str.contains("not computed").all()
        assert len(fism) == 2 and fism.set.str.startswith("rebuilt test").all()
    else:
        want = "merged file" if paper == "merged" else "fwd_x1c"
        assert T1[T1.part == "X1-A"].note.str.contains(want).all() and T4[T4.part == "X4-B"].note.str.contains(want).all()
        assert D1[D1.family.str.startswith("X1-A")].answer.str.contains("more accurate").all() and len(fism) == 4
        chk = T1[T1.part == "X1 check"]
        assert (len(chk) == 10 and (chk.a == 0).all()) if paper == "merged" else len(chk) == 10   # 5 architectures x 2 inputs
    assert {"X4-A", "X4-C", "X5-A", "X5-B"} <= set(T4.part)


def test_analysis_part_failure_is_contained(tmp_path, monkeypatch):
    """A part that raises does not stop the parts after it; the exit code reports it."""
    import x_extra_analysis as XA
    t = _tree(tmp_path, monkeypatch); out = t["out"]
    (t["orig"] / "results/p2_zscore_full_in-goes_convnn_fwd_p17/forward_rows.csv").unlink()        # NOCTX folder broken: x2 skips the arm
    shutil.rmtree(t["ctx"] / "results/p2_zscore_full_in-goes_convnn_fwd_x3s")
    monkeypatch.setattr(XA, "part_x2", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    assert XA.main(["--orig", str(t["orig"]), "--ctx", str(t["ctx"]), "--out", str(out), "--part", "x2", "x3", "x4", "--n-boot", "200"]) == 1
    assert (out / "x4_inforce.csv").exists() and not (out / "x3_harmonize.csv").exists()


def test_run_py_merged_route(tmp_path):
    """run.py: forward flares predicted through the merged file (--predict-extra) equal those of --predict-forward; --issue-delay works."""
    pytest.importorskip("torch")
    s = _setup(tmp_path); nE = len(s["d"]["event_id"]); mg = s["out"]
    cfg = ROOT / "configs" / "pytest_x24.yaml"
    cfg.write_text("exp_id: pytest_x24\nseeds: [0]\nspecs:\n"
                   "  - {name: GRU-z, type: dl, configs: [gru], standardize: true, extra: [f107_log, bg_goes_b_24h], train: {epochs: 1, patience: 1, sched_patience: 1}}\n")
    env = dict(os.environ, FISM_DEVICE_QUIET="1", OMP_NUM_THREADS="1")
    for k in ("FISM_REQUIRE_GPU", "FISM_ISSUE_DELAY", "FISM_PREDICT_EXTRA", "FISM_INPUT", "FISM_PROTOCOL", "FISM_PREDICT_OPS", "FISM_GOES_OPS", "FISM_TRAIN_EXTRA_FOLD",
              "FISM_PREDICT_NEXT", "FISM_GOES_NEXT", "FISM_PREDICT_FORWARD", "FISM_FORWARD_EVENTS", "FISM_CONTEXT_INPUTS", "FISM_GOES_POST"):
        env.pop(k, None)
    base = [sys.executable, "run.py", "--exp", "pytest_x24", "--protocol", "full", "--workers", "1", "--input", "goes_convnn"]
    made = ["pytest_x24_full_in-goes_convnn_fwd_a", "pytest_x24_full_in-goes_convnn_next_b", "pytest_x24_full_in-goes_convnn_d10_c"]
    try:
        for m in made:
            shutil.rmtree(ROOT / "results" / m, ignore_errors=True)
        r = subprocess.run(base + ["--events", str(s["npz"]), "--predict-forward", "--forward-events", str(s["fnpz"]), "--tag", "a"],
                           env=dict(env, FISM_GOES_POST=str(s["post"])), cwd=ROOT, capture_output=True, text=True, timeout=900)
        assert r.returncode == 0, r.stderr[-3000:]
        r = subprocess.run(base + ["--events", str(mg / "x_events_merged.npz"), "--predict-extra", "--predict-next", "--goes-next", str(mg / "x_goes_next_merged.npz"), "--tag", "b"],
                           env=dict(env, FISM_GOES_POST=str(mg / "x_goes_post_merged.npz")), cwd=ROOT, capture_output=True, text=True, timeout=900)
        assert r.returncode == 0, r.stderr[-3000:]
        A, B = ROOT / "results" / made[0], ROOT / "results" / made[1]
        assert (A / "forward_rows.csv").exists(), ("run.py --predict-forward finished but wrote no forward_rows.csv: src/experiments/cv.py of "
                                                   "this copy of the code does not save forward forecasts (compare it with fism2_repro_ctx)")
        Fr, Er, Nr = pd.read_csv(A / "forward_rows.csv"), pd.read_csv(B / "extra_rows.csv"), pd.read_csv(B / "next_rows.csv")
        oF, oN = np.load(A / "oofF_GRU-z_s0.npy"), np.load(B / "oofN_GRU-z_s0.npy")
        assert np.allclose(np.load(A / "oofL_GRU-z_s0.npy"), np.load(B / "oofL_GRU-z_s0.npy"), atol=2e-5)      # same training, same test forecasts
        pos = {int(r_): i for i, r_ in enumerate(Er.dataset_row)}
        assert set(nE + Fr.forward_row.values) <= set(pos)
        for j, fr in enumerate(Fr.forward_row.values):
            assert np.allclose(oF[j], oN[pos[nE + int(fr)]], atol=2e-5)                  # the two routes give the same forecast
        assert {nE + 1, nE + 5, nE + 9} <= set(Nr.dataset_row) and np.load(B / "oofX_GRU-z_s0.npy").shape == (len(Nr), 180, 4)
        r = subprocess.run(base + ["--events", str(mg / "x_events_merged.npz"), "--predict-extra", "--issue-delay", "10", "--tag", "c"],
                           env=dict(env, FISM_GOES_POST=str(mg / "x_goes_post_merged.npz")), cwd=ROOT, capture_output=True, text=True, timeout=900)
        assert r.returncode == 0, r.stderr[-3000:]
        Ec = pd.read_csv(ROOT / "results" / made[2] / "extra_rows.csv")
        assert (Ec.dataset_row >= nE).sum() == (Er.dataset_row >= nE).sum() and np.isfinite(np.load(ROOT / "results" / made[2] / "oofN_GRU-z_s0.npy")).all()
    finally:
        cfg.unlink(missing_ok=True)
        for m in made:
            shutil.rmtree(ROOT / "results" / m, ignore_errors=True)
