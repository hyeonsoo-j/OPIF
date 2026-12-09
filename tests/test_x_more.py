"""More experiments after X1-X5 (patch_v26, design: docs/decisions_append_x26.md): notebooks/x_more_analysis.py on synthetic
result folders, the conditional conformal bounds against the existing implementation, and one tiny run of the models of
Kim et al. with the context inputs through run.py (needs torch; skipped without it)."""
import json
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
from test_x_extra import _setup, _tree  # noqa: E402


def test_conf_groups_and_helpers():
    import x_more_analysis as XM
    from stitch_analysis import conf_norm
    rng = np.random.default_rng(0); S, nc, nt = 5, 40, 12
    yc, yt = rng.normal(-5, 0.3, (nc, 180, 4)), rng.normal(-5, 0.3, (nt, 180, 4))
    Lc, Lt = yc[None] + rng.normal(0, 0.05, (S, nc, 180, 4)), yt[None] + rng.normal(0, 0.05, (S, nt, 180, 4))
    z = lambda n: np.zeros(n, int)  # noqa: E731
    lo0, hi0 = conf_norm(Lc, yc, Lt); lo1, hi1 = XM.conf_groups(Lc, yc, z(nc), Lt, z(nt))
    assert np.allclose(lo0, lo1) and np.allclose(hi0, hi1)                               # 'none' = the existing conf-norm
    gc, gt = np.arange(nc) % 2, np.arange(nt) % 2
    Lc2 = Lc.copy(); Lc2[:, gc == 1] += rng.normal(0, 0.4, (1, int((gc == 1).sum()), 180, 4))      # group 1: much larger errors
    lo, hi = XM.conf_groups(Lc2, yc, gc, Lt, gt); w = (hi - lo).mean((1, 2))
    assert w[gt == 1].mean() > 3 * w[gt == 0].mean()                                     # wider bounds only where the errors are larger
    lop, hip = XM.conf_groups(Lc2, yc, z(nc), Lt, z(nt))
    few = np.zeros(nc, int); few[:3] = 1                                                 # a group with 3 calibration flares uses them all
    lof, hif = XM.conf_groups(Lc2, yc, few, Lt, gt)
    assert np.allclose(lof[gt == 1], lop[gt == 1]) and np.allclose(hif[gt == 1], hip[gt == 1])
    assert XM.cq(np.arange(1, 11)) == 10 and XM.cq(np.arange(1, 101)) == 91              # ceil((n + 1) * 0.9)-th smallest
    assert np.isclose(XM.cls_value("M2.1"), 2.1e-5) and np.isclose(XM.cls_value("X1.3"), 1.3e-4) and np.isnan(XM.cls_value("?"))
    g = XM.x8_groups("class", np.zeros(10), np.array([True] * 3 + [False] * 7), np.zeros(4), np.array([True, False, False, True]))
    assert not g[0].any() and not g[1].any() and "same as 'none'" in g[2]                # fewer than 8 X-class calibration flares
    T = XM.Table(); i = [T.add(model="a", d=1.0, lo=0.2, hi=1.5, p=0.001), T.add(model="b", d=2.0, lo=0.5, hi=3.0, p=0.01)]
    XM.family3(T, "f", i, "better", "worse", 0.5, "margin"); assert T.dec[0]["answer"] == "worse"
    T = XM.Table(); i = [T.add(model="a", d=-1.0, lo=-2.0, hi=-0.2, p=0.001), T.add(model="b", d=0.1, lo=-0.5, hi=0.4, p=0.6)]
    XM.family3(T, "f", i, "better", "worse", 0.5, "margin"); assert T.dec[0]["answer"] == "margin"


@pytest.mark.parametrize("split", ["2023-04-19T00:00", None])
def test_more_analysis_on_synthetic_results(tmp_path, monkeypatch, split):
    """x2c, x10, x9 and x8 run end to end; frame 2 of X8 with flares on both sides of the split date and with none after it."""
    import x_more_analysis as XM
    t = _tree(tmp_path, monkeypatch, paper="merged", x10=True); out = t["out"]
    f = t["orig"] / "data/processed/events_forward.npz"; F = dict(np.load(f, allow_pickle=False))
    cls = F["cls"].astype("U8"); cls[::2] = "X1.0"; F["cls"] = cls; np.savez_compressed(f, **F)       # some X-class forward flares
    if split:
        monkeypatch.setattr(XM, "SPLIT", np.datetime64(split))
    assert XM.main(["--orig", str(t["orig"]), "--ctx", str(t["ctx"]), "--out", str(out), "--part", "x2c", "x10", "x9", "x8", "--n-boot", "200"]) == 0
    for stem in ("x2c_obs_paper", "x10_attribution", "x9_where", "x8_xclass_intervals"):
        assert (out / f"{stem}.csv").exists() and (out / f"{stem}_decisions.csv").exists(), stem
    T2 = pd.read_csv(out / "x2c_obs_paper.csv"); assert (T2.part == "X2-C").sum() == 2 and (T2.part == "X2-D").sum() == 2
    assert pd.read_csv(out / "x2c_obs_paper_decisions.csv").family.str.startswith(("X2-C", "X2-D")).all()
    T10, D10 = pd.read_csv(out / "x10_attribution.csv"), pd.read_csv(out / "x10_attribution_decisions.csv")
    assert (T10.part == "X10-A").sum() == 2 and (T10.part == "X10-B").sum() == 2
    assert D10.answer.str.contains("even when these receive the same context inputs").all()         # noise 0.02 against 0.05
    chk = T10[T10.part == "X10 check"]; assert len(chk) == 5 and (chk.a == 0).all() and (chk.b == 0).all()   # control = copy of the X1 rerun
    assert T10[T10.comparison.str.contains("with the context inputs - without")].comparison.str.contains("control x10c").all()
    T9 = pd.read_csv(out / "x9_where.csv"); C9 = pd.read_csv(out / "x9_lead_curves.csv")
    assert {"X9 band", "X9 lead", "X9 band x lead", "X9 robust", "X9 class", "X9 steps", "X9 counts"} <= set(T9.part)
    assert (T9.part == "X9 band x lead").sum() == 2 * 2 * 12 and (C9.groupby(["arm", "model"]).size() == 180).all()
    assert (T9.part == "X9 class").sum() == 2 * 3 * 2 and T9[T9.part == "X9 class"].set.str.contains("rule D").sum() == 6
    assert {"OPIF", "KIM", "NOCTX", "PAPER-GOES", "PAPER-FISM", "PAPER-GOES-CTX"} <= set(C9.arm) and np.isfinite(C9.mape4).all()
    T8 = pd.read_csv(out / "x8_xclass_intervals.csv"); dec = json.load(open(out / "x8_decision.json"))
    assert (T8[T8.part == "X8 check"].a < 1e-9).all() and T8.part.str.startswith("X8 frame 1").any() and T8.part.str.startswith("X8 frame 2").any()
    f1 = T8[T8.part.str.startswith("X8 frame 1") & T8.set.str.startswith("forward isolated")]
    assert len(f1) == 2 * 3 and f1.a.between(0, 1).all() and (f1.d > 0).all()                        # 2 models x 3 methods, a coverage and a width
    late = T8[T8.part.str.contains("forward isolated flares of 2023-04") & T8.set.str.startswith("forward isolated")]
    if split:
        assert late.a.notna().all() and set(dec["passes"]) == {"none", "peak", "class"} and "coverage against the observation" in "".join(late.note.fillna(""))
    else:                                                                                            # no flare after the split date: nothing to adopt, no crash
        assert late.set.str.endswith("(0)").all() and dec["adopt"] == "none-adopted" and not any(dec["passes"].values())


def test_more_analysis_without_x10_runs(tmp_path, monkeypatch):
    """Without the X10 folders that part is skipped and the others are still written."""
    import x_more_analysis as XM
    t = _tree(tmp_path, monkeypatch, paper="merged"); out = t["out"]
    assert XM.main(["--orig", str(t["orig"]), "--ctx", str(t["ctx"]), "--out", str(out), "--part", "x10", "x9", "x2c", "--n-boot", "100"]) == 0
    assert not (out / "x10_attribution.csv").exists() and (out / "x9_where.csv").exists() and (out / "x2c_obs_paper.csv").exists()
    assert "PAPER-GOES-CTX" not in set(pd.read_csv(out / "x9_lead_curves.csv").arm)


def test_run_py_paper_models_with_context(tmp_path):
    """run.py: every architecture of the Kim et al. configuration accepts the two context inputs (FISM_CONTEXT_INPUTS) on the
    merged file with --predict-extra, and the inputs really enter the networks (more parameters, other forecasts)."""
    pytest.importorskip("torch")
    s = _setup(tmp_path); mg = s["out"]; nE = len(s["d"]["event_id"])
    cfg = ROOT / "configs" / "pytest_x26.yaml"; tr = "train: {epochs: 1, patience: 1, sched_patience: 1}"
    cfg.write_text("exp_id: pytest_x26\nseeds: [0]\nspecs:\n"
                   f"  - {{name: FCN, type: dl, configs: [fcn_w0, fcn_w1, fcn_w2, fcn_w3], {tr}}}\n"
                   + "".join(f"  - {{name: {n}, type: dl, configs: [{c}], {tr}}}\n" for n, c in (("RNN", "rnn"), ("LSTM", "lstm"), ("GRU", "gru"), ("Transformer", "transformer"))))
    env = dict(os.environ, FISM_DEVICE_QUIET="1", OMP_NUM_THREADS="1")
    for k in ("FISM_REQUIRE_GPU", "FISM_ISSUE_DELAY", "FISM_PREDICT_EXTRA", "FISM_INPUT", "FISM_PROTOCOL", "FISM_PREDICT_OPS", "FISM_GOES_OPS", "FISM_TRAIN_EXTRA_FOLD",
              "FISM_PREDICT_NEXT", "FISM_GOES_NEXT", "FISM_PREDICT_FORWARD", "FISM_FORWARD_EVENTS", "FISM_CONTEXT_INPUTS", "FISM_GOES_POST"):
        env.pop(k, None)
    base = [sys.executable, "run.py", "--exp", "pytest_x26", "--protocol", "full", "--workers", "1", "--input", "goes_b", "--events", str(mg / "x_events_merged.npz"), "--predict-extra"]
    made = ["pytest_x26_full_in-goes_b_ctx", "pytest_x26_full_in-goes_b_ctl"]
    try:
        for m in made:
            shutil.rmtree(ROOT / "results" / m, ignore_errors=True)
        r = subprocess.run(base + ["--tag", "ctx"], env=dict(env, FISM_CONTEXT_INPUTS="f107_log,bg_goes_b_24h"), cwd=ROOT, capture_output=True, text=True, timeout=1500)
        assert r.returncode == 0, r.stderr[-3000:]
        assert "context inputs ['f107_log', 'bg_goes_b_24h'] added to ['FCN', 'RNN', 'LSTM', 'GRU', 'Transformer']" in r.stdout
        r = subprocess.run(base + ["--tag", "ctl"], env=env, cwd=ROOT, capture_output=True, text=True, timeout=1500)
        assert r.returncode == 0, r.stderr[-3000:]
        A, B = ROOT / "results" / made[0], ROOT / "results" / made[1]
        Er = pd.read_csv(A / "extra_rows.csv"); assert (Er.dataset_row >= nE).sum() > 0 and Er.equals(pd.read_csv(B / "extra_rows.csv"))
        for n in ("FCN", "RNN", "LSTM", "GRU", "Transformer"):
            a, b = np.load(A / f"oofN_{n}_s0.npy"), np.load(B / f"oofN_{n}_s0.npy")
            assert a.shape == (len(Er), 180, 4) and np.isfinite(a).all() and np.isfinite(np.load(A / f"oofL_{n}_s0.npy")).any() and not np.allclose(a, b)
            pa, pb = (json.load(open(d / f"info_{n}_s0.json")) for d in (A, B))
            pa, pb = ((x[0] if isinstance(x, list) else x)["params"] for x in (pa, pb))
            assert pa > pb, f"{n}: the context inputs did not enter the network"
    finally:
        cfg.unlink(missing_ok=True)
        for m in made:
            shutil.rmtree(ROOT / "results" / m, ignore_errors=True)
