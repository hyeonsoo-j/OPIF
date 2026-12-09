"""Paper-1 P17 (patch_v23): forward flares of a separate events file are appended to the full-protocol pool, predicted only.
No neural training here: pool checks, the forward catalogue (isolation rule across the 2023-03-31 boundary), the 'forward' download
stage and the run.py argument check. The baseline-model check of cv.run_specs needs torch (skipped without it)."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from test_pool_full import _synthetic_npz  # noqa: E402


def _forward_npz(path: Path, n: int = 12, seed: int = 3):
    """Forward file in the layout of build_events.py --stage forward; rows deliberately not in time order, two invalid rows."""
    z = np.load(ROOT / "data/processed/zenodo_test_xy.npz")
    rng = np.random.default_rng(seed)
    src = rng.integers(0, 96, n)
    X = z["X_real"][src].astype(float) * 1.3
    Y = z["Y_true"][src].astype(float)
    Xb = 1.15 * X
    Xb[4, 10] = np.nan                                    # invalid GOES window -> dropped for GOES inputs only
    Y[7, 50, 2] = -1.0                                    # invalid target -> dropped for every input
    peaks = pd.Timestamp("2023-04-01") + pd.to_timedelta(rng.permutation(n) * 3 + 1, unit="D")
    np.savez_compressed(
        path, X=X, Y=Y, X_fism=X, X_goes_b=Xb, X_goes_a=0.1 * Xb,
        bg_goes_b_24h=10 ** rng.uniform(-6.5, -5.5, n), f107_adj=rng.uniform(120, 250, n),
        goes_sat=np.full(n, 18), shift=np.zeros(n, int), peak=peaks.strftime("%Y-%m-%dT%H:%M").values.astype(str),
        row=10000 + np.arange(n), key=np.array([f"r{10000 + i}_f" for i in range(n)]),
        event_id=np.array([f"{p:%Y%m%d}_M{1 + i % 5}.0" for i, p in enumerate(peaks)]).astype(str),
        cls=np.array([f"M{1 + i % 5}.0" for i in range(n)]).astype(str), selected=np.arange(n) % 3 != 0,
        test_k=-np.ones(n, int), is_test=np.zeros(n, bool))
    return peaks


def _load(monkeypatch, npz, fwd, inp, forward):
    monkeypatch.setenv("FISM_PROTOCOL", "full")
    monkeypatch.setenv("FISM_EVENTS", str(npz))
    monkeypatch.setenv("FISM_INPUT", inp)
    monkeypatch.setenv("FISM_EXCLUDE_NEAR_TEST_H", "0")
    monkeypatch.setenv("FISM_ISSUE_DELAY", "0")
    monkeypatch.setenv("FISM_PREDICT_FORWARD", "1" if forward else "0")
    monkeypatch.setenv("FISM_FORWARD_EVENTS", str(fwd))
    from src.data import pool
    pool.load_full.cache_clear()
    return pool, pool.load_full()


@pytest.mark.parametrize("inp", ["default", "goes_b"])
def test_forward_rows_in_pool(tmp_path, monkeypatch, inp):
    npz, fwd = tmp_path / "events.npz", tmp_path / "events_forward.npz"
    _synthetic_npz(npz)
    peaks = _forward_npz(fwd)
    pool, (X0, Y0, n0, m0, tr0, va0, te0, tl0) = _load(monkeypatch, npz, fwd, inp, False)
    assert len(pool.forward_index()["idx"]) == 0
    pool, (X, Y, names, meta, tr, va, te, tl) = _load(monkeypatch, npz, fwd, inp, True)
    f = pool.forward_index()
    bad = {7} | ({4} if inp == "goes_b" else set())
    want = [i for i in np.argsort(peaks.values, kind="stable") if i not in bad]          # valid rows in time order
    assert list(f["rows"]) == want
    assert list(f["idx"]) == list(range(len(X0), len(X0) + len(want)))                   # appended after every other row
    assert np.array_equal(X[:len(X0)], X0) and np.array_equal(Y[:len(X0)], Y0)           # nothing else changes
    assert list(tr) == list(tr0) and list(va) == list(va0) and list(te) == list(te0)    # never fitted, never validated
    d = np.load(fwd)
    xk = "X" if inp == "default" else "X_goes_b"
    assert np.allclose(X[f["idx"]], d[xk][want]) and np.allclose(Y[f["idx"]], d["Y"][want])
    assert np.allclose(meta["f107_adj"].values[f["idx"]], d["f107_adj"][want])
    assert np.allclose(meta["bg_goes_b_24h"].values[f["idx"]], d["bg_goes_b_24h"][want])
    assert np.isfinite(meta["f107_adj"].values[:len(X0)]).all()                           # earlier rows keep their own values
    assert np.array_equal(f["selected"], d["selected"][want])
    assert names[f["idx"][0]] == f"{d['event_id'][want[0]]}|forward" and len(names) == len(X) == len(meta)
    assert "forward flares" in pool.describe()
    monkeypatch.setenv("FISM_PREDICT_FORWARD", "0")
    pool.load_full.cache_clear()


def test_forward_needs_issue_at_peak(tmp_path, monkeypatch):
    npz, fwd = tmp_path / "events.npz", tmp_path / "events_forward.npz"
    _synthetic_npz(npz); _forward_npz(fwd)
    monkeypatch.setenv("FISM_ISSUE_DELAY", "2")
    monkeypatch.setenv("FISM_PROTOCOL", "full"); monkeypatch.setenv("FISM_EVENTS", str(npz)); monkeypatch.setenv("FISM_INPUT", "fism")
    monkeypatch.setenv("FISM_PREDICT_FORWARD", "1"); monkeypatch.setenv("FISM_FORWARD_EVENTS", str(fwd))
    from src.data import pool
    pool.load_full.cache_clear()
    with pytest.raises(Exception):
        pool.load_full()
    monkeypatch.setenv("FISM_PREDICT_FORWARD", "0"); monkeypatch.setenv("FISM_ISSUE_DELAY", "0")
    pool.load_full.cache_clear()


def test_forward_catalogue_boundary(tmp_path, monkeypatch):
    from src.data import flare_list as FL
    old = pd.DataFrame(dict(start=pd.to_datetime(["2023-03-30 22:00", "2023-03-30 23:20"]),
                            peak=pd.to_datetime(["2023-03-30 22:10", "2023-03-30 23:30"]),
                            end=pd.to_datetime(["2023-03-30 22:20", "2023-03-30 23:40"]), cls=["M1.0", "M2.0"],
                            location="", ar="", src="hek"))
    old["peak_flux"] = old.cls.map(FL.class_value)
    old["event_id"] = old.peak.dt.strftime("%Y%m%d") + "_" + old.cls
    monkeypatch.setattr(FL, "build_catalogue", lambda: old)
    rows = [("202303302320", "202303302330", "202303302340", "M2.0"),     # already in the old catalogue (peak <= END_DATE): ignored
            ("202303310000", "202303310010", "202303310020", "M1.5"),     # 40 min after an old M flare -> fails the rule
            ("202304050000", "202304050100", "202304050130", "C9.9"),     # C class: not in the catalogue
            ("202304060000", "202304060100", "202304060130", "X1.1"),
            ("202304060000", "202304060101", "202304060130", "X1.1"),     # duplicate (same class, 1 min) -> dropped
            ("202304060300", "202304060330", "202304060400", "M1.0"),     # 150 min after the X flare -> the X flare fails the rule
            ("202304101000", "202304101010", "202304101020", "M3.0"),
            ("202610312330", "202610312350", "202611010010", "M1.0"),     # last forward day
            ("202611010100", "202611010130", "202611010140", "M1.1")]     # after FORWARD_END: only used for the rule of the one before
    ext = tmp_path / "ext"; ext.mkdir()
    pd.DataFrame(rows, columns=["start", "peak", "end", "class"]).assign(hgs_lon=0, hgs_lat=0, ar=0).to_csv(ext / "fwd.csv", index=False)
    monkeypatch.setattr(FL, "EXT", str(ext))
    c = FL.build_forward_catalogue("fwd.csv")
    assert list(c.peak.dt.strftime("%Y%m%d%H%M")) == ["202303310010", "202304060100", "202304060330", "202304101010", "202610312350"]
    assert list(c.selected) == [False, False, True, True, False]


def test_load_events_forward_stage(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts/download"))
    import common as C
    (tmp_path / "data/processed").mkdir(parents=True)
    pd.DataFrame(dict(start=["2023-04-06 00:00"], peak=["2023-04-06 01:00"], end=["2023-04-06 01:30"], cls=["X1.1"],
                      event_id=["20230406_X1.1"], selected=[True])).to_csv(tmp_path / "data/processed/flare_catalogue_forward.csv", index=False)
    monkeypatch.setattr(C, "ROOT", tmp_path)
    ev = C.load_events("forward")
    assert list(ev.key) == ["r10000_20230406_X1.1"] and int(ev.test_k.iloc[0]) == -1 and int(ev.row.iloc[0]) == C.FORWARD_ROW0


def test_run_rejects_forward_with_delay():
    pytest.importorskip("torch")                          # run.py imports the training code
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--exp", "p2_zscore", "--protocol", "full", "--predict-forward",
                        "--issue-delay", "2"], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "--predict-forward needs" in r.stderr


def test_run_specs_forward_baseline(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    npz, fwd = tmp_path / "events.npz", tmp_path / "events_forward.npz"
    _synthetic_npz(npz); _forward_npz(fwd)
    pool, _ = _load(monkeypatch, npz, fwd, "default", True)
    from src.experiments.cv import run_specs
    exp = "pytest_p23_forward"
    out = ROOT / "results" / exp
    shutil.rmtree(out, ignore_errors=True)
    try:
        run_specs(exp, [{"name": "Power-law", "type": "baseline", "baseline": "powerlaw"}], seeds=(0,), workers=1)
        fr = pd.read_csv(out / "forward_rows.csv")
        f = pool.forward_index()
        assert list(fr.pool_index) == list(f["idx"]) and list(fr.forward_row) == list(f["rows"])
        p = np.load(out / "oofF_Power-law_s0.npy")
        assert p.shape == (len(f["idx"]), 180, 4) and np.isfinite(p).all()
    finally:
        shutil.rmtree(out, ignore_errors=True)
        monkeypatch.setenv("FISM_PREDICT_FORWARD", "0")
        pool.load_full.cache_clear()
