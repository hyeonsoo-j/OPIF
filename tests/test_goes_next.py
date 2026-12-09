"""paper-1 P13 (patch_v19, 2026-11-27): windows ending at the next declared maximum (scripts/build_goes_next.py) and the rows
predicted from them (FISM_PREDICT_NEXT, run.py --predict-next)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/download"))
from test_delay_extra import _dataset, _env  # noqa: E402

PRE = 60


def _streams(tmp_path, d, rows_next, t_max_rel=90, rise=4.0):
    """Streams that reproduce the input windows; a second flare (maximum rise x the post-peak level) at t_max_rel in rows_next."""
    n = len(d["event_id"]); keep = np.arange(n)
    xb, xa = np.full((n, 240), np.nan), np.full((n, 240), np.nan)
    for arr, win, f in ((xb, d["X_goes_b"], 1.15), (xa, d["X_goes_a"], 0.1)):
        arr[:, 1:61] = win; arr[:, 0] = win[:, 0]
        arr[:, 61:240] = f * d["Y"][:, 1:180, 0]
    for i in rows_next:                                            # a second flare: triangle up to t_max_rel, then decay
        base = xb[i, PRE + t_max_rel - 20]
        bump = np.interp(np.arange(240), [PRE + t_max_rel - 20, PRE + t_max_rel, PRE + t_max_rel + 30], [0, (rise - 1) * base, 0], left=0, right=0)
        top = max(1.2e-5, 1.5 * np.nanmax(xb[i]))                  # above the threshold and above the first maximum
        bump *= top / max(base * rise, 1e-30)
        xb[i] = xb[i] + bump
    st = tmp_path / "streams.npz"
    np.savez_compressed(st, xrsb=xb, xrsa=xa, row=keep, event_id=d["event_id"], cls=d["cls"], sat=np.full(n, 15), is_test=d["is_test"],
                        pre=np.int64(PRE), post=np.int64(180))
    return st, xb, xa


def test_build_goes_next(tmp_path):
    import build_goes_next
    npz, _, d, not_iso = _dataset(tmp_path)
    rows = [int(not_iso[0]), int(np.where(d["is_test"])[0][2])]
    st, xb, xa = _streams(tmp_path, d, rows)
    out = tmp_path / "next.npz"
    assert build_goes_next.main(["--events", str(npz), "--streams", str(st), "--out", str(out)]) == 0
    g = np.load(out, allow_pickle=False)
    assert g["xrsb_next"].shape == (len(d["event_id"]), 60)
    for i in rows:
        assert bool(g["has_next"][i]) and g["t_decl"][i] - g["t_max"][i] >= 2 and g["t_max"][i] > 5
        tm = int(g["t_max"][i]) + PRE
        assert np.allclose(g["xrsb_next"][i], xb[i, tm - 59:tm + 1]) and np.allclose(g["xrsa_next"][i], xa[i, tm - 59:tm + 1])
    pdet = build_goes_next._pdet()                                 # same rule as notebooks/analyze_p7_p8.next_declaration
    for i in rows:
        later = [q["t"] - PRE for q in pdet.detect_all(xb[i], 2, 1e-5, rise_factor=2.0) if q["t_max"] > PRE + 5]
        assert min(later) == int(g["t_decl"][i])
    bad = tmp_path / "bad.npz"                                     # streams of another dataset are refused
    z = dict(np.load(st, allow_pickle=False)); z["event_id"] = z["event_id"][::-1]; np.savez_compressed(bad, **z)
    assert build_goes_next.main(["--events", str(npz), "--streams", str(bad), "--out", str(tmp_path / "x.npz")]) == 1


@pytest.mark.parametrize("inp", ["goes_b", "goes_convnn"])
def test_pool_next_rows(tmp_path, monkeypatch, inp):
    import build_goes_next
    npz, post, d, not_iso = _dataset(tmp_path, n_not_isolated=30)
    rows = [int(not_iso[0]), int(not_iso[4]), int(np.where(d["is_test"])[0][2])]
    st, xb, xa = _streams(tmp_path, d, rows)
    out = tmp_path / "next.npz"
    assert build_goes_next.main(["--events", str(npz), "--streams", str(st), "--out", str(out)]) == 0
    g = np.load(out, allow_pickle=False)
    monkeypatch.setenv("FISM_GOES_NEXT", str(out)); monkeypatch.delenv("FISM_PREDICT_OPS", raising=False)
    monkeypatch.delenv("FISM_TRAIN_EXTRA_FOLD", raising=False); monkeypatch.delenv("FISM_PREDICT_NEXT", raising=False)
    pool = _env(monkeypatch, npz, post, inp=inp, extra=1)
    X0, Y0, names0, meta0, tr0, va0, te0, teL0 = pool.load_full()
    assert len(pool.next_index()["idx"]) == 0
    monkeypatch.setenv("FISM_PREDICT_NEXT", "1"); pool.load_full.cache_clear()
    X, Y, names, meta, tr, va, te, teL = pool.load_full()
    nx = pool.next_index(); k = len(X0)
    assert np.array_equal(X[:k], X0) and names[:k] == names0 and len(meta) == len(X) == len(Y) == len(names)
    assert np.array_equal(tr, tr0) and np.array_equal(va, va0) and np.array_equal(te, te0) and np.array_equal(teL, teL0)
    expect = set(int(r) for r in np.where(g["has_next"])[0]) & (set(int(r) for r in not_iso) | set(int(r) for r in np.where(d["is_test"])[0]))
    assert set(nx["rows"].tolist()) == expect and np.array_equal(nx["idx"], k + np.arange(len(nx["rows"])))
    assert not set(nx["idx"]) & (set(tr) | set(va))
    assert np.array_equal(nx["t_decl"], g["t_decl"][nx["rows"]]) and all(names[i].endswith("|next") for i in nx["idx"])
    if inp == "goes_b":
        assert np.allclose(X[nx["idx"]], g["xrsb_next"][nx["rows"]], rtol=1e-12)
    else:                                                          # converted with the converter fitted on the training rows
        assert np.all(np.isfinite(X[nx["idx"]]) & (X[nx["idx"]] > 0))
    monkeypatch.setenv("FISM_INPUT", "default"); pool.load_full.cache_clear()
    with pytest.raises(ValueError):
        pool.load_full()


def test_run_py_predict_next(tmp_path):
    """run.py --predict-next: folder name, oofX / next_rows.csv, and a next window equal to a flare's own window gives its forecast."""
    import os
    import shutil
    import subprocess
    import pandas as pd
    import build_goes_next
    npz, post, d, not_iso = _dataset(tmp_path, n_not_isolated=30)
    rows = [int(not_iso[0]), int(not_iso[4]), int(np.where(d["is_test"])[0][2])]
    st, xb, xa = _streams(tmp_path, d, rows)
    out = tmp_path / "next.npz"
    assert build_goes_next.main(["--events", str(npz), "--streams", str(st), "--out", str(out)]) == 0
    g = dict(np.load(out, allow_pickle=False))
    r0 = rows[0]                                                   # the next window of r0 := r0's own input window
    g["xrsb_next"][r0], g["xrsa_next"][r0] = d["X_goes_b"][r0], d["X_goes_a"][r0]
    np.savez_compressed(out, **g)
    cfg = ROOT / "configs" / "pytest_p13.yaml"
    cfg.write_text("exp_id: pytest_p13\nseeds: [0]\nspecs:\n"
                   "  - {name: GRU-z, type: dl, configs: [gru], standardize: true, train: {epochs: 1, patience: 1, sched_patience: 1}}\n")
    env = dict(os.environ, FISM_GOES_POST=str(post), FISM_DEVICE_QUIET="1", OMP_NUM_THREADS="1")
    for k in ("FISM_REQUIRE_GPU", "FISM_ISSUE_DELAY", "FISM_PREDICT_EXTRA", "FISM_INPUT", "FISM_PROTOCOL", "FISM_PREDICT_OPS", "FISM_GOES_OPS",
              "FISM_TRAIN_EXTRA_FOLD", "FISM_PREDICT_NEXT", "FISM_GOES_NEXT"):
        env.pop(k, None)
    base = [sys.executable, "run.py", "--exp", "pytest_p13", "--protocol", "full", "--events", str(npz), "--workers", "1"]
    made = "pytest_p13_full_in-goes_convnn_next_p13"
    try:
        shutil.rmtree(ROOT / "results" / made, ignore_errors=True)
        r = subprocess.run(base + ["--input", "goes_convnn", "--predict-extra", "--predict-next", "--goes-next", str(out), "--tag", "p13"],
                           env=env, cwd=ROOT, capture_output=True, text=True, timeout=900)
        assert r.returncode == 0, r.stderr[-3000:]
        assert "window ending at the next declared maximum" in r.stdout
        res = ROOT / "results" / made
        N = pd.read_csv(res / "next_rows.csv"); E = pd.read_csv(res / "extra_rows.csv")
        X = np.load(res / "oofX_GRU-z_s0.npy"); Nout = np.load(res / "oofN_GRU-z_s0.npy")
        assert X.shape == (len(N), 180, 4) and np.isfinite(X).all() and set(N.kind) <= {"test", "outside"}
        assert set(N.dataset_row) >= set(rows) and (N.t_decl - N.t_max >= 2).all()
        j = int(np.where(N.dataset_row == r0)[0][0]); i = int(np.where(E.dataset_row == r0)[0][0])
        assert np.allclose(X[j], Nout[i], atol=2e-5)              # same input -> same forecast
        r = subprocess.run(base + ["--predict-next", "--tag", "p13"], env=env, cwd=ROOT, capture_output=True, text=True, timeout=300)
        assert r.returncode != 0 and "--predict-next needs" in r.stderr
    finally:
        cfg.unlink(missing_ok=True)
        shutil.rmtree(ROOT / "results" / made, ignore_errors=True)
