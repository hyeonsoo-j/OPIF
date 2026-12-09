"""patch_v29: notebooks/x_euv_level.py on synthetic result folders and synthetic observation files (no network, no training).
X6b removes eclipse minutes, X6L compares the level of the forecasts with the observation, X1c gives the cost of the real-time input."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests", ROOT / "scripts", ROOT / "scripts/download", ROOT / "notebooks"):
    sys.path.insert(0, str(p))
from test_x_extra import _tree  # noqa: E402

import x_fetch_euv as XF  # noqa: E402


def test_eclipse_minutes_rule():
    import x_euv_level as XV
    rng = np.random.default_rng(1); o = 1e-4 * 10 ** rng.normal(0, 0.002, (4, 240))
    o[0, 60 + 100:60 + 110] *= 1e-2                                  # an eclipse: 10 minutes two orders of magnitude down
    o[1, 60 + 20:60 + 180] *= 10 ** -0.2                             # a real change of 0.2 dex is kept
    o[2, 60 + 170:] = np.nan; o[2, 60 + 165:60 + 170] *= 1e-3        # an eclipse at the end of the window, then missing
    o[3] = np.nan                                                    # no observation at all
    rem, low, depth = XV.eclipse_minutes(o, 60)
    assert low[0, 160:170].all() and low[0].sum() == 10 and rem[0, 155:175].all() and rem[0].sum() == 20 and abs(depth[0] + 2) < 0.02
    assert not rem[1].any() and np.isnan(depth[1])
    assert rem[2, 60 + 160:60 + 175].all() and rem[2].sum() == 15 and not rem[3].any()
    # the level of the window, not of the minutes before it, is the reference
    o2 = 1e-4 * np.ones((1, 240)); o2[0, :60] *= 1e-2
    rem2, _, _ = XV.eclipse_minutes(o2, 60)
    assert rem2[0, :60].all() and rem2[0, 60 + 5:].sum() == 0


def test_scale_constants_fall_back_for_small_satellites():
    import x_euv_level as XV
    off = np.r_[np.full(6, 0.70), np.full(3, 0.10), np.nan]; sat = np.r_[np.full(6, 18), np.full(3, 17), 18]
    c, rows = XV.scale_constants(off, sat); R = pd.DataFrame(rows)
    assert np.allclose(c[:6], 0.70) and np.allclose(c[6:9], 0.70) and c[9] == 0.70          # GOES-17 has 3 flares: the median of the group is used
    assert not R[R.satellite == 17].own_constant.iloc[0] and R[R.satellite == 18].own_constant.iloc[0] and np.isclose(R[R.satellite == 17].constant.iloc[0], 0.10)
    c0, r0 = XV.scale_constants(np.full(3, np.nan), np.zeros(3, int)); assert np.isnan(c0).all() and r0 == []


def _shift_level(folder, pre, models, rng, sd):
    """Adds one level offset per row (the same for the 5 seeds) to the forecasts pre_<model>_s*.npy of a folder."""
    for m in models:
        off = None
        for f in sorted(folder.glob(f"{pre}_{m}_s*.npy")):
            a = np.load(f); off = rng.normal(0, sd, len(a)).astype(np.float32) if off is None else off
            np.save(f, a + off[:, None, None])


def test_level_analysis_on_synthetic_results(tmp_path, monkeypatch):
    import x_euv_analysis as XE
    import x_euv_level as XV
    import x_extra_analysis as XA
    t = _tree(tmp_path, monkeypatch, paper="merged", x10=True); proc = t["ctx"] / "data/processed"; out = t["out"]; rng = np.random.default_rng(4)
    ro, rc = t["orig"] / "results", t["ctx"] / "results"
    # the Kim et al. models with GOES input carry a level error per flare (forward: merged file; test), the other arms do not
    _shift_level(ro / "repro_cv96_full_in-goes_b_x1m", "oofN", XA.ARCHS, rng, 0.15)
    for d in (ro / "repro_cv96_full_in-goes_b_x1m", ro / "repro_cv96_full_in-goes_b_fwd_x1"):
        _shift_level(d, "oofL", XA.ARCHS, np.random.default_rng(8), 0.06)
    fl = tmp_path / "flares.csv"
    assert XF.main(["flares", "--orig", str(t["orig"]), "--ctx", str(t["ctx"]), "--out", str(fl)]) == 0
    T = pd.read_csv(fl)
    D = XA.Data(XE.argparse.Namespace(orig=str(t["orig"]), ctx=str(t["ctx"]), events=None, forward=None, tag="x4", n_boot=10))
    va, Yp, _ = XA.pool_val(proc / "events_latis.npz")

    def obs_of(Y, scale):                                           # the observation = the target x a constant per flare, with small noise
        sc = np.asarray(scale, float).reshape((-1,) + (1,) * (Y.ndim - 1)) * np.ones((len(Y),) + (1,) * (Y.ndim - 1))
        o = np.full((len(Y), 240) + Y.shape[2:], np.nan); o[:, 60:] = Y * sc * 10 ** rng.normal(0, 0.002, Y.shape); o[:, :60] = o[:, 60:61]
        return o
    S = T[T.group.isin(["test", "val"])].reset_index(drop=True)
    Y = np.stack([D.yL[i] if g == "test" else Yp[i] for g, i in zip(S.group, S.idx)])[:, :, 1:]
    oe = obs_of(Y, 0.5); it = int(np.where(S.group.values == "test")[0][2]); oe[it, 60 + 150:60 + 171] *= 1e-3      # SDO in the shadow of the Earth
    XF.save_obs(proc / "x_euvobs_eve.npz", S, oe, bands=np.array(XF.BANDS))
    S2 = T[T.group == "fwd"].reset_index(drop=True); n2 = len(S2); sat = np.where(np.arange(n2) % 2 == 0, 18, 16)
    Y2 = D.YF[S2.idx.values][:, :, 3]; o2 = obs_of(Y2, np.where(sat == 18, 0.2, 0.25)); o2[0] = np.nan
    o2[np.isnan(Y2).any(1)] = np.nan; ok2 = np.where(np.isfinite(o2).all(1))[0]; ie = int(ok2[1]); o2[ie, 60 + 150:60 + 171] *= 1e-3
    XF.save_obs(proc / "x_euvobs_euvs.npz", S2, o2, sat=sat, source=np.array(["science"] * n2))

    monkeypatch.setattr(XV, "MIN_SAT", 2)                           # the synthetic forward set is small: a satellite has only a few flares
    assert XV.main(["--orig", str(t["orig"]), "--ctx", str(t["ctx"]), "--out", str(out), "--n-boot", "300"]) == 0
    # ---- X6b
    E = pd.read_csv(out / "x6b_eclipse_minutes.csv")
    assert set(E.source) == {"EVE", "EUVS"} and len(E) == 2 and (E.minutes_removed == 31).all() and (E.first_minute == 145).all() and (E.last_minute == 175).all()
    assert (E.minutes_low == 21).all() and np.allclose(E.lowest_dex_below_median, -3, atol=0.05) and (E.observed_after == 180 - 31).all()
    assert E[E.source == "EVE"].key.iloc[0] == S.key.iloc[it] and E[E.source == "EUVS"].key.iloc[0] == S2.key.iloc[ie]
    R = pd.read_csv(out / "x6b_euv_observation.csv"); f = R[R.comparison.str.startswith("FISM2 target vs observation")]
    assert len(f) >= 3 * 2 + 2 and (f.a.dropna() < 0.01).all()                                # without the eclipse minutes FISM2 has the observed shape
    assert (out / "x6b_euv_flares.csv").exists() and not (out / "x6b_tmp").exists()
    assert XE.main(["--orig", str(t["orig"]), "--ctx", str(t["ctx"]), "--out", str(tmp_path / "raw"), "--n-boot", "50"]) == 0
    R0 = pd.read_csv(tmp_path / "raw" / "x6_euv_observation.csv"); f0 = R0[R0.comparison.str.startswith("FISM2 target vs observation") & R0.set.str.startswith("rebuilt test")]
    fc = f[(f.part == "X6 EVE") & f.set.str.startswith("rebuilt test")]
    assert len(fc) == 3 and (f0[f0.part == "X6 EVE"].a.values > 3 * fc.a.values).all()         # with them one flare dominates the mean
    cz = np.load(out / "obs_clean" / "x_euvobs_eve.npz", allow_pickle=False)
    assert np.isnan(cz["obs"][it, 60 + 145:60 + 176]).all() and np.isfinite(cz["obs"][it, 60:60 + 145]).all() and int(cz["pre"]) == 60
    # ---- X6L
    C = pd.read_csv(out / "x6l_scale_constants.csv"); cf = C[(C.source == "EUVS") & (C.group == "fwd")].set_index("satellite")
    assert np.isclose(cf.loc[18, "used"], -np.log10(0.2), atol=0.01) and np.isclose(cf.loc[16, "used"], -np.log10(0.25), atol=0.01)
    assert np.allclose(C[(C.source == "EVE") & (C.satellite == 0)].used, -np.log10(0.5), atol=0.01)
    L = pd.read_csv(out / "x6l_level.csv"); dec = pd.read_csv(out / "x6l_level_decisions.csv")
    assert dec.family.str.startswith("X6L-A").all() and len(dec) == 1 and dec.answer.iloc[0] == XV.S_BETTER
    fz = L[L.comparison.str.startswith("FISM2 target, level against the observation")]
    assert len(fz) >= 3 * 2 + 3 and (fz.a.dropna() < 0.003).all()                              # the constant removes the scale of each satellite
    main = L[L.family.fillna("").str.startswith("X6L-A")]
    assert len(main) == 2 and set(main.model) == set(XA.MODELS) and (main.d < 0).all() and (main.hi < 0).all() and (main.p_holm < 0.05).all()
    assert main.set.str.startswith("forward isolated, 30.0-30.9 nm").all()
    pg = L[L.comparison.str.startswith("mean absolute level error against the observation (dex): OPIF (a) - Kim et al. model with GOES input (b)")]
    assert (pg.d < 0).all() and pg.set.str.startswith("rebuilt test, 9.0-9.9 nm").any() and pg.set.str.startswith("forward outside the rule").any()
    ff = L[L.comparison.str.startswith("the same, flare-to-flare part") & L.comparison.str.endswith("Kim et al. model with GOES input (b)")]
    assert len(ff) >= len(pg) - 4 and (ff[ff.set.str.startswith("forward isolated, 30")].d < 0).all()
    other = L[L.comparison.str.startswith("mean absolute level error against the observation (dex): OPIF (a) - OPIF without the context inputs (b)")
              & L.set.str.startswith("forward isolated, 30.0-30.9 nm (")]
    assert len(other) == 2 and (other.d.abs() < 0.01).all()                                    # arms without a level error do not differ
    assert L.comparison.str.contains("Kim et al. model with GOES input and the context inputs").any()   # the X10 arm is read when its folder exists
    arm = L[L.comparison.str.startswith("Kim et al. model with GOES input: level against the observation") & L.set.str.startswith("forward isolated, 30.0-30.9 nm (")]
    assert len(arm) == 2 and (arm.a > 0.01).all() and arm.note.str.contains("against FISM2 on the same minutes").all()
    P = pd.read_csv(out / "x6l_level_flares.csv")
    assert {"level_fism2", "scale_constant", "level_OPIF_GRU-z", "level_PAPER-GOES_FCN-z", "satellite", "isolated"} <= set(P.columns) and set(P.source) == {"EVE", "EUVS"}
    assert np.isnan(P[(P.source == "EUVS") & (P.key == S2.key.iloc[0])].level_fism2).all()     # the flare without observation has no level
    # ---- X1c
    X = pd.read_csv(out / "x1c_realtime_cost.csv"); dx = pd.read_csv(out / "x1c_realtime_cost_decisions.csv")
    assert len(dx) == 1 and dx.answer.iloc[0] == XV.C_COST
    a5 = X[X.part == "X1c-A"]; assert len(a5) == 5 and set(a5.model) == set(XA.ARCHS) and (a5.d > 0).all() and (a5.lo > 0).all()
    assert X.set.str.startswith("forward isolated, rule D").sum() >= 5 + 5 and X.set.str.startswith("rebuilt test").sum() >= 5 + 5
    pooled = X[(X.model == "five architectures") & X.comparison.str.contains("25 seeds")]
    assert len(pooled) == 3 and (pooled.d > 0).all() and X.comparison.str.contains("seed-mean MAPE of 30.0-30.9 nm").sum() == 3
    # ---- parts can be run alone, and missing observations stop only the parts that need them
    o3 = tmp_path / "o3"
    assert XV.main(["--orig", str(t["orig"]), "--ctx", str(t["ctx"]), "--out", str(o3), "--part", "x6l", "--n-boot", "50"]) == 0
    assert (o3 / "x6l_level.csv").exists() and (o3 / "obs_clean" / "x_euvobs_euvs.npz").exists() and not (o3 / "x6b_euv_observation.csv").exists()
    o4 = tmp_path / "o4"; empty = tmp_path / "empty"; empty.mkdir()
    assert XV.main(["--orig", str(t["orig"]), "--ctx", str(t["ctx"]), "--out", str(o4), "--obs-dir", str(empty), "--n-boot", "50"]) == 0
    assert (o4 / "x1c_realtime_cost.csv").exists() and not (o4 / "x6l_level.csv").exists() and not (o4 / "x6b_euv_observation.csv").exists()
