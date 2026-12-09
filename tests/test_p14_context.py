"""Paper-1 P14 (patch_v21, 2026-11-29): F10.7 filled from LISIRD (scripts/add_f107_lisird.py), the 'f107_log' static input and
run.py with configs/p14_context.yaml-style specs (two static context inputs)."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests")); sys.path.insert(0, str(ROOT / "scripts"))

from test_delay_extra import _dataset  # noqa: E402


def _lisird(path, days, vals):
    jd = [(pd.Timestamp(t) - pd.Timestamp("1970-01-01")).total_seconds() / 86400 + 2440587.5 for t in days]
    pd.DataFrame({"time (Julian Date)": jd, "observed_flux (solar flux unit (SFU))": np.array(vals) + 3,
                  "adjusted_flux (solar flux unit (SFU))": vals}).to_csv(path, index=False)


def test_add_f107_lisird(tmp_path):
    import add_f107_lisird as A
    peaks = np.array(["2003-05-02T10:00", "2003-05-02T23:00", "2004-11-03T12:00", "2006-01-01T00:00"])
    npz = tmp_path / "ev.npz"
    np.savez_compressed(npz, peak=peaks, f107_adj=np.array([np.nan, np.nan, 101.0, 90.0]), selected=np.ones(4, bool),
                        is_test=np.zeros(4, bool), X=np.ones((4, 60)))
    lis = tmp_path / "l.csv"
    _lisird(lis, ["2003-05-01T18:00", "2003-05-01T20:00", "2003-05-02T20:00", "2004-11-02T22:00", "2004-12-31T22:00"],
            [120.0, 121.0, 130.0, 101.0, 95.0])
    out = tmp_path / "out.npz"
    assert A.main(["--events", str(npz), "--lisird", str(lis), "--out", str(out)]) == 0
    g = np.load(out)
    assert np.allclose(g["f107_adj"], [121.0, 121.0, 101.0, 90.0])          # last measurement before the flare day, kept values
    assert np.array_equal(g["X"], np.ones((4, 60)))
    np.savez_compressed(npz, peak=peaks, f107_adj=np.array([np.nan, np.nan, 105.0, 90.0]), selected=np.ones(4, bool),
                        is_test=np.zeros(4, bool), X=np.ones((4, 60)))
    assert A.main(["--events", str(npz), "--lisird", str(lis), "--out", str(tmp_path / "o2.npz")]) == 1   # disagreement stops
    assert not (tmp_path / "o2.npz").exists()


def test_static_f107_log():
    from src.experiments.cv import static_features
    meta = pd.DataFrame({"f107_adj": [100.0, 1000.0, np.nan], "bg_goes_b_24h": [1e-6, 1e-7, 1e-6]})
    F = static_features(["f107_log", "bg_goes_b_24h"], meta, np.arange(3))
    assert np.allclose(F[:2, 0], [2.0, 3.0]) and np.isclose(F[2, 0], 2.5) and np.allclose(F[:, 1], [-6, -7, -6])


def test_run_py_p14(tmp_path):
    """run.py with two static context inputs: trains, predicts every row set and keeps the inputs in the spec."""
    npz, post, d, _ = _dataset(tmp_path, n_not_isolated=10)
    g = dict(np.load(npz, allow_pickle=False))
    rng = np.random.default_rng(0); n = len(g["peak"])
    g["f107_adj"] = rng.uniform(70, 250, n); g["bg_goes_b_24h"] = 10 ** rng.uniform(-7, -5.5, n)
    np.savez_compressed(npz, **g)
    cfg = ROOT / "configs" / "pytest_p14.yaml"
    cfg.write_text("exp_id: pytest_p14\nseeds: [0]\nspecs:\n"
                   "  - {name: GRU-z, type: dl, configs: [gru], standardize: true, extra: [f107_log, bg_goes_b_24h], "
                   "train: {epochs: 1, patience: 1, sched_patience: 1}}\n")
    env = dict(os.environ, FISM_GOES_POST=str(post), FISM_DEVICE_QUIET="1", OMP_NUM_THREADS="1")
    for k in ("FISM_REQUIRE_GPU", "FISM_ISSUE_DELAY", "FISM_PREDICT_EXTRA", "FISM_INPUT", "FISM_PROTOCOL", "FISM_PREDICT_OPS",
              "FISM_GOES_OPS", "FISM_TRAIN_EXTRA_FOLD", "FISM_PREDICT_NEXT", "FISM_GOES_NEXT"):
        env.pop(k, None)
    made = "pytest_p14_full_p14"
    try:
        shutil.rmtree(ROOT / "results" / made, ignore_errors=True)
        r = subprocess.run([sys.executable, "run.py", "--exp", "pytest_p14", "--protocol", "full", "--events", str(npz), "--workers", "1",
                            "--predict-extra", "--tag", "p14"], env=env, cwd=ROOT, capture_output=True, text=True, timeout=900)
        assert r.returncode == 0, r.stderr[-3000:]
        assert "WARNING f107_log" not in r.stdout
        res = ROOT / "results" / made
        for pre in ("oof", "oofL", "oofN"):
            a = np.load(res / f"{pre}_GRU-z_s0.npy"); assert np.isfinite(a).all()
        assert (res / "val_GRU-z_s0.npz").exists() and (res / "extra_rows.csv").exists()
    finally:
        cfg.unlink(missing_ok=True)
        shutil.rmtree(ROOT / "results" / made, ignore_errors=True)


def test_run_py_context_switch(tmp_path):
    """P16: FISM_CONTEXT_INPUTS adds the static context inputs to every neural model of any configuration."""
    npz, post, d, _ = _dataset(tmp_path, n_not_isolated=10)
    g = dict(np.load(npz, allow_pickle=False))
    rng = np.random.default_rng(1); n = len(g["peak"])
    g["f107_adj"] = rng.uniform(70, 250, n); g["bg_goes_b_24h"] = 10 ** rng.uniform(-7, -5.5, n)
    np.savez_compressed(npz, **g)
    cfg = ROOT / "configs" / "pytest_p16.yaml"
    cfg.write_text("exp_id: pytest_p16\nseeds: [0]\nspecs:\n"
                   "  - {name: GRU-z, type: dl, configs: [gru], standardize: true, train: {epochs: 1, patience: 1, sched_patience: 1}}\n")
    env = dict(os.environ, FISM_GOES_POST=str(post), FISM_DEVICE_QUIET="1", OMP_NUM_THREADS="1", FISM_CONTEXT_INPUTS="f107_log,bg_goes_b_24h")
    for k in ("FISM_REQUIRE_GPU", "FISM_ISSUE_DELAY", "FISM_PREDICT_EXTRA", "FISM_INPUT", "FISM_PROTOCOL", "FISM_PREDICT_OPS",
              "FISM_GOES_OPS", "FISM_TRAIN_EXTRA_FOLD", "FISM_PREDICT_NEXT", "FISM_GOES_NEXT"):
        env.pop(k, None)
    made = "pytest_p16_full_p16"
    try:
        shutil.rmtree(ROOT / "results" / made, ignore_errors=True)
        r = subprocess.run([sys.executable, "run.py", "--exp", "pytest_p16", "--protocol", "full", "--events", str(npz), "--workers", "1",
                            "--tag", "p16"], env=env, cwd=ROOT, capture_output=True, text=True, timeout=900)
        assert r.returncode == 0, r.stderr[-3000:]
        assert "[run] context inputs ['f107_log', 'bg_goes_b_24h'] added to ['GRU-z']" in r.stdout
        assert np.isfinite(np.load(ROOT / "results" / made / "oofL_GRU-z_s0.npy")).all()
    finally:
        cfg.unlink(missing_ok=True)
        shutil.rmtree(ROOT / "results" / made, ignore_errors=True)
