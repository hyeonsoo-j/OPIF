"""X6 (= P20, patch_v28): scripts/x_fetch_euv.py on synthetic SDO/EVE and GOES-R EUVS files served from memory (no network),
notebooks/x_euv_analysis.py on synthetic result folders, and the parser of scripts/x_fism2_latency.py."""
import gzip
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests", ROOT / "scripts", ROOT / "scripts/download", ROOT / "notebooks"):
    sys.path.insert(0, str(p))
from test_x_extra import _tree  # noqa: E402

import x_fetch_euv as XF  # noqa: E402
import x_fism2_latency as XL  # noqa: E402

WL = np.round(np.arange(3.01, 107.0, 0.02), 2)


def _mval(minute):
    """Synthetic observed value of a minute epoch (so the alignment can be checked)."""
    return 1e-4 * (1.0 + (int(minute) % 997) / 997.0)


def _evs_bytes(day: str, hour: int, bad=(), short_minute=None):
    """One hour of synthetic EVS spectra: irradiance = _mval(minute) at every wavelength; `bad` spectra carry -1 in 9.0-9.9 nm."""
    fits = pytest.importorskip("astropy.io.fits")
    d0 = np.datetime64(day); sod = hour * 3600 + 10.0 * np.arange(360); minute = d0.astype("datetime64[m]").astype(np.int64) + (sod // 60).astype(np.int64)
    irr = np.repeat(np.array([_mval(m) for m in minute])[:, None], len(WL), axis=1).astype(np.float32)
    for j in bad:
        irr[j, (WL >= 9.0) & (WL < 9.9)][:3] = -1.0; irr[j, np.where((WL >= 9.0) & (WL < 9.9))[0][:3]] = -1.0
    if short_minute is not None:                                    # only 2 valid spectra in this minute of the hour
        rows = np.where((sod // 60).astype(int) % 60 == short_minute)[0]; irr[rows[2:]] = -1.0
    doy = (d0 - d0.astype("datetime64[Y]")).astype(int) + 1; yd = int(str(d0)[:4]) * 1000 + doy
    meta = fits.BinTableHDU.from_columns([fits.Column(name="WAVELENGTH", format="E", array=WL), fits.Column(name="ACCURACY", format="E", array=np.zeros(len(WL)))], name="SpectrumMeta")
    spec = fits.BinTableHDU.from_columns([fits.Column(name="TAI", format="D", array=sod), fits.Column(name="YYYYDOY", format="J", array=np.full(360, yd)),
                                          fits.Column(name="SOD", format="D", array=sod), fits.Column(name="FLAGS", format="J", array=np.zeros(360, int)),
                                          fits.Column(name="IRRADIANCE", format=f"{len(WL)}E", array=irr)], name="Spectrum")
    bio = io.BytesIO(); fits.HDUList([fits.PrimaryHDU(), meta, spec]).writeto(bio)
    return gzip.compress(bio.getvalue()), minute


def _euvs_bytes(tmp_path, day: str, flagged=(), fill=()):
    netCDF4 = pytest.importorskip("netCDF4")
    f = tmp_path / f"euvs_{day}_{len(flagged)}_{len(fill)}.nc"; d0 = np.datetime64(day); minute = d0.astype("datetime64[m]").astype(np.int64) + np.arange(1440)
    with netCDF4.Dataset(f, "w") as ds:
        ds.createDimension("time", 1440)
        t = ds.createVariable("time", "f8", ("time",)); t.units = "seconds since 2000-01-01 12:00:00"
        t[:] = (minute * 60 - XF.EPOCH_2000.astype("datetime64[s]").astype(np.int64)).astype(float)
        v = ds.createVariable("irr_304", "f4", ("time",), fill_value=-9999.0); x = np.array([_mval(m) for m in minute], np.float32); x[list(fill)] = -9999.0; v[:] = x
        fl = ds.createVariable("irr_304_flag", "u1", ("time",), fill_value=255); a = np.zeros(1440, np.uint8); a[list(flagged)] = 1; fl[:] = a
    return f.read_bytes(), minute


def test_reducers(tmp_path):
    raw, minute = _evs_bytes("2011-02-15", 1, bad=(0, 1, 2, 3), short_minute=7)
    um, band, flagged = XF.eve_reduce(raw)
    assert len(um) == 60 and um[0] == np.datetime64("2011-02-15T01:00").astype("datetime64[m]").astype(np.int64) and flagged == 0.0
    n = [int(((WL >= lo) & (WL < hi)).sum()) for lo, hi in XF.BANDS]
    assert np.allclose(band[10], [_mval(um[10]) * k * 0.02 for k in n], rtol=1e-4)           # band integral = sum(irradiance) x bin width
    assert np.isnan(band[0, 0]) and np.isfinite(band[0, 1:]).all()                           # 4 of 6 spectra of minute 0 are missing in 9.0-9.9 nm only
    assert np.isnan(band[7]).all() and np.isfinite(band[8]).all()                            # fewer than 3 valid spectra in a minute -> no value
    raw, minute = _euvs_bytes(tmp_path, "2024-05-10", flagged=(5, 6), fill=(9,))
    m, v = XF.euvs_reduce(raw)
    assert np.array_equal(m, minute) and np.isnan(v[[5, 6, 9]]).all() and np.isclose(v[100], _mval(minute[100]), rtol=1e-6)
    assert int(np.isfinite(v).sum()) == 1437


def test_fetch_assembles_minutes_around_the_peak(tmp_path, monkeypatch):
    """Hourly EVE files and daily EUVS files are found through the listings, reduced, cached and aligned to the peak; a missing
    satellite falls back to the next one; a missing file leaves NaN and an error line."""
    store, calls = {}, []
    for hh in (22, 23):
        store[f"{XF.EVE_BASE}/2011/046/EVS_L2_2011046_{hh:02d}_008_01.fit.gz"] = _evs_bytes("2011-02-15", hh)[0]
    for hh in (0, 1):
        store[f"{XF.EVE_BASE}/2011/047/EVS_L2_2011047_{hh:02d}_008_02.fit.gz"] = _evs_bytes("2011-02-16", hh)[0]
    for day in ("2024-05-10", "2024-05-11"):                         # GOES-18 science files; GOES-16 has nothing on these days
        store[f"{XF.NGDC}/goes18/l2/data/euvs-l2-avg1m_science/2024/05/sci_euvs-l2-avg1m_g18_d{day.replace('-', '')}_v1-0-7.nc"] = _euvs_bytes(tmp_path, day)[0]
    store[f"{XF.NGDC}/goes19/l2/data/euvs-l2-avg1m/2026/03/dn_euvs-l2-avg1m_g19_d20260302_v1-0-7.nc"] = _euvs_bytes(tmp_path, "2026-03-02")[0]   # operational only

    def fake_fetch(url, timeout=300.0):
        calls.append(url)
        if url.endswith("/"):
            names = [k[len(url):] for k in store if k.startswith(url) and "/" not in k[len(url):]]
            return ("".join(f'<a href="{n}">{n}</a>\n' for n in names)).encode() if names else None
        return store.get(url)
    monkeypatch.setattr(XF, "fetch", fake_fetch); monkeypatch.setattr(XF, "_LIST", {})
    T = pd.DataFrame([dict(key="T001", group="test", idx=1, peak="2011-02-15T23:30", goes_sat=15, cls="X2.2", selected=True, eve=True, euvs=False),
                      dict(key="F00001", group="fwd", idx=1, peak="2024-05-10T22:10", goes_sat=16, cls="M1.0", selected=True, eve=False, euvs=True),
                      dict(key="F00002", group="fwd", idx=2, peak="2026-03-02T10:00", goes_sat=19, cls="M2.0", selected=False, eve=False, euvs=True)])
    fl = tmp_path / "flares.csv"; T.to_csv(fl, index=False); cache = tmp_path / "cache"
    assert XF.main(["eve", "--flares", str(fl), "--cache", str(cache), "--out", str(tmp_path / "eve.npz")]) == 0
    z = np.load(tmp_path / "eve.npz", allow_pickle=False); pm = XF.minute_of("2011-02-15T23:30"); nb = int(((WL >= 30.0) & (WL < 30.9)).sum())
    assert z["obs"].shape == (1, 240, 3) and int(z["pre"]) == 60 and z["key"][0] == "T001"
    o = z["obs"][0]; assert np.isfinite(o[:, 2]).sum() == 210                                # 22:30 .. 01:59 are covered; 02:00 .. 02:29 are not (no file)
    for j in (0, 60, 90, 200):                                                               # minute j of the array = peak - 60 + j
        assert np.isclose(o[j, 2], _mval(pm - 60 + j) * nb * 0.02, rtol=1e-4)
    assert np.isnan(o[210:]).all() and "no EVS file listed" in (cache / "errors.csv").read_text()
    n_calls = len(calls)
    assert XF.main(["eve", "--flares", str(fl), "--cache", str(cache), "--out", str(tmp_path / "eve2.npz")]) == 0 and len(calls) == n_calls   # all from the cache
    assert XF.main(["euvs", "--flares", str(fl), "--cache", str(cache), "--out", str(tmp_path / "euvs.npz")]) == 0
    z = np.load(tmp_path / "euvs.npz", allow_pickle=False); pm = XF.minute_of("2024-05-10T22:10")
    assert z["obs"].shape == (2, 240) and z["sat"].tolist() == [18, 19] and z["source"].tolist() == ["science", "operational"]
    assert np.isfinite(z["obs"][0]).all() and np.isclose(z["obs"][0, 60], _mval(pm), rtol=1e-6) and np.isclose(z["obs"][0, 239], _mval(pm + 179), rtol=1e-6)   # crosses midnight
    assert np.isclose(z["obs"][1, 0], _mval(XF.minute_of("2026-03-02T10:00") - 60), rtol=1e-6)
    S = XF.pick(T, "euvs", "fwd", 1); assert len(S) == 1 and S.key[0] == "F00001"


def test_fism2_latency_parser():
    def row(prefix, y, doy, stamp):
        n = f"{prefix}_{y}{doy:03d}_v02_01.sav"; return f'<tr><td><a href="{n}">{n}</a></td><td align="right">{stamp}  </td><td align="right"> 17M</td></tr>\n'
    html = '<a href="?C=N;O=D">Name</a>' + "".join(row("FISM_60sec", 2026, d, "2026-06-10 03:03" if d < 175 else "2026-12-01 03:09") for d in range(1, 328))
    html = html.replace("2026-06-10 03:03", "2026-06-10 03:03", 1) + row("FISM_daily", 2026, 334, "2026-12-01 02:05")
    T = XL.parse(html, "FISM_60sec"); assert len(T) == 327 and str(T.data_date.max())[:10] == "2026-11-23"
    s = XL.summarize(T, np.datetime64("2026-12-02T01:00:00"))
    assert s["newest_data_date"] == "2026-11-23" and s["lag_days"] == 9 and s["rewritten_from"] == "2026-06-24" and s["rewritten_days"] == 153 and s["files"] == 327
    assert len(XL.parse(html, "FISM_daily")) == 1 and XL.summarize(XL.parse("", "FISM_daily"), np.datetime64("2026-12-02")) == dict(files=0)


def test_euv_analysis_on_synthetic_results(tmp_path, monkeypatch):
    import x_euv_analysis as XE
    import x_extra_analysis as XA
    t = _tree(tmp_path, monkeypatch, paper="merged"); proc = t["ctx"] / "data/processed"; out = t["out"]; rng = np.random.default_rng(3)
    fl = tmp_path / "flares.csv"
    assert XF.main(["flares", "--orig", str(t["orig"]), "--ctx", str(t["ctx"]), "--out", str(fl)]) == 0
    T = pd.read_csv(fl); assert {"test", "val", "fwd"} <= set(T.group) and (T.group == "fwd").sum() == t["nF"] and T[T.group == "fwd"].euvs.all()
    D = XA.Data(XE.argparse.Namespace(orig=str(t["orig"]), ctx=str(t["ctx"]), events=None, forward=None, tag="x4", n_boot=10))
    va, Yp, _ = XA.pool_val(proc / "events_latis.npz")

    def obs_of(Y, scale):                                           # the observation = the target shape x a constant, with small noise; 30 minutes missing
        o = np.full((len(Y), 240) + Y.shape[2:], np.nan); o[:, 60:] = Y * scale * 10 ** rng.normal(0, 0.003, Y.shape); o[:, 100:130] = np.nan
        return o
    S = T[T.group.isin(["test", "val"])].reset_index(drop=True)
    Y = np.stack([D.yL[i] if g == "test" else Yp[i] for g, i in zip(S.group, S.idx)])[:, :, 1:]
    XF.save_obs(proc / "x_euvobs_eve.npz", S, obs_of(Y, 0.5), bands=np.array(XF.BANDS))
    S2 = T[T.group == "fwd"].reset_index(drop=True); o2 = obs_of(D.YF[S2.idx.values][:, :, 3], 0.2); o2[0] = np.nan   # one flare without observation
    o2[~np.isfinite(o2) & np.isnan(D.YF[S2.idx.values][:, :, 3]).any(1)[:, None]] = np.nan
    XF.save_obs(proc / "x_euvobs_euvs.npz", S2, o2, sat=np.full(len(S2), 18), source=np.array(["science"] * len(S2)))
    assert XE.main(["--orig", str(t["orig"]), "--ctx", str(t["ctx"]), "--out", str(out), "--n-boot", "200"]) == 0
    R = pd.read_csv(out / "x6_euv_observation.csv"); P = pd.read_csv(out / "x6_euv_flares.csv")
    assert {"X6 EVE", "X6 EUVS"} == set(R.part) and {"SDO/EVE", "GOES-R"} <= {c.split("(")[1][:7].strip() for c in R.comparison if c.startswith("FISM2 target vs observation")}
    f = R[R.comparison.str.startswith("FISM2 target vs observation")]
    assert len(f) >= 3 * 2 + 2 and (f.a.dropna() < 0.01).all() and (f.b.dropna() > 0.2).all()                     # FISM2 has the observed shape by construction (flat profiles: low correlation)
    assert np.allclose(f[f.part == "X6 EVE"].d.dropna(), np.log10(1 / 0.5), atol=0.01)                            # and a constant level offset
    main = R[R.comparison.str.startswith("shape error against the observation (dex): OPIF forecast (a) - FISM2 target")]
    assert len(main) >= 2 * 4 and (main.dropna(subset=["d"]).d > 0).all() and (main.dropna(subset=["lo"]).lo > 0).all()   # a forecast with noise is farther from it
    arms = R[R.comparison.str.contains(r"OPIF forecast \(a\) - (?:Kim setting|Kim et al. model with GOES input|OPIF without the context inputs)")]
    assert len(arms) >= 6 and (arms.dropna(subset=["d"]).d < 0).all()                                             # the fakes of the other arms are noisier
    assert R.comparison.str.startswith("decay amplitude (dex): FISM2 target (a) - observation").sum() >= 4
    assert R.set.str.startswith("validation").any() and R.set.str.startswith("forward isolated, 30.0-30.9 nm").any() and R.set.str.startswith("forward outside the rule").any()
    assert {"shape_fism2", "amp_obs", "shape_opif_GRU-z", "corr_opif_FCN-z"} <= set(P.columns) and set(P.source) == {"EVE", "EUVS"} and P.n_minutes.max() == 150
    # without observation files the script stops quietly
    assert XE.main(["--orig", str(t["orig"]), "--ctx", str(t["ctx"]), "--out", str(tmp_path / "o2"), "--obs-dir", str(tmp_path), "--n-boot", "50"]) == 0
    assert not (tmp_path / "o2" / "x6_euv_observation.csv").exists()
