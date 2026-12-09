"""EUV observations for X6 (= P20; design: docs/decisions.md 2026-11-30 P20 and docs/decisions_append_x28.md).

Downloads public files, reduces every file to one-minute values and keeps only the reduced values (the raw files are not
stored). Nothing here is used for training.

  flares   Table of the flares to look at: rebuilt test flares, validation flares, forward flares; which of them lie in the
           SDO/EVE MEGS-A period (2010-05-01 .. 2014-05-26) and in the GOES-R EUVS period (from 2017-02-07).

               python scripts/x_fetch_euv.py flares --orig <fism2_repro> --ctx <fism2_repro_ctx> --out data/processed/x_euv_flares.csv

  eve      SDO/EVE Level 2 spectra (EVS, 10 s, 0.02 nm; LASP) integrated over 9.0-9.9, 13.0-13.9 and 30.0-30.9 nm, one-minute
           means, minutes -60 .. +179 from the peak.

               python scripts/x_fetch_euv.py eve --flares data/processed/x_euv_flares.csv --cache data/download_euv \
                   --out data/processed/x_euvobs_eve.npz [--groups test,val] [--limit N]

  euvs     GOES-R EXIS EUVS Level 2 one-minute irradiance of the He II 30.4 nm line (irr_304, NOAA NCEI; science-quality files,
           operational files where no science file exists), minutes -60 .. +179 from the peak.

               python scripts/x_fetch_euv.py euvs --flares data/processed/x_euv_flares.csv --cache data/download_euv \
                   --out data/processed/x_euvobs_euvs.npz [--groups test,val,fwd] [--limit N]

A rerun reuses the reduced values in --cache. A file that is missing or cannot be read leaves NaN and a line in
<cache>/errors.csv; the run goes on.
"""
from __future__ import annotations

import argparse
import gzip
import io
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts/download", ROOT / "notebooks"):
    sys.path.insert(0, str(p))
import common as C  # noqa: E402

EVE_BASE = "https://lasp.colorado.edu/eve/data_access/eve_data/products/level2"
NGDC = "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes"
BANDS = ((9.0, 9.9), (13.0, 13.9), (30.0, 30.9))          # nm, the three EUV bands of the benchmark
EVE_T0, EVE_T1 = np.datetime64("2010-05-01T00:00"), np.datetime64("2014-05-26T00:00")   # MEGS-A
EUVS_T0 = np.datetime64("2017-02-07T00:00")
PRE, POST = 60, 180                                       # minutes before / from the peak
EVE_MISSING = -0.5                                        # EVE marks missing irradiance with -1
EUVS_SATS = (16, 18, 19, 17)
EPOCH_2000 = np.datetime64("2000-01-01T12:00:00")
_THR = C.Throttle(float(os.environ.get("X_EUV_INTERVAL", "0.3")))
_LIST: dict = {}


def fetch(url, timeout=300.0):
    _THR.wait()
    return C.fetch_bytes(url, timeout=timeout)


def listing(url):
    """Names linked from a directory page ('' -> []); cached for the run."""
    if url not in _LIST:
        b = fetch(url, 120.0)
        _LIST[url] = [] if b is None else sorted(set(re.findall(r'href="([^"?/][^"?]*)"', b.decode("utf-8", "replace"))))
    return _LIST[url]


def log_err(cache: Path, **rec):
    f = cache / "errors.csv"; rec = {"utc": pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%M:%S"), **rec}
    pd.DataFrame([rec]).to_csv(f, mode="a", header=not f.exists(), index=False)


def minute_of(ts) -> int:
    return int(np.datetime64(ts, "m").astype(np.int64))


# ---------------------------------------------------------------------------------------------------------------- flares
def val_rows(events):
    """Pool indices, peak times and satellites of the validation flares (GOES-input pools; no training, no converter)."""
    os.environ.update(FISM_PROTOCOL="full", FISM_EVENTS=str(events), FISM_INPUT="goes_b", FISM_EXCLUDE_NEAR_TEST_H="0", FISM_ISSUE_DELAY="0",
                      FISM_PREDICT_EXTRA="0", FISM_PREDICT_OPS="0", FISM_PREDICT_NEXT="0", FISM_PREDICT_FORWARD="0", FISM_SPLIT_LIKE_GOES="0")
    from src.data import pool
    pool.load_full.cache_clear()
    X, Y, names, meta, tr, va, te, tl = pool.load_full()
    va = np.asarray(va); return va, pd.to_datetime(meta["peak_time"].values[va])


def cmd_flares(a) -> int:
    import x_extra_analysis as XA
    D = XA.Data(argparse.Namespace(orig=a.orig, ctx=a.ctx, events=a.events, forward=a.forward, tag="x4", n_boot=100))
    E, F = D.E, D.F; rows = []
    ev = a.events or Path(a.ctx) / "data/processed/events_latis.npz"
    peakE = pd.to_datetime(pd.Series(E["peak"].astype(str))).dt.floor("min"); sat_by_peak = dict(zip(peakE, E["goes_sat"].astype(int)))
    for k in np.where(D.rowL >= 0)[0]:
        r = int(D.rowL[k]); rows.append(dict(key=f"T{k:03d}", group="test", idx=int(k), peak=str(E["peak"][r]), goes_sat=int(E["goes_sat"][r]), cls=str(E["cls"][r]), selected=True))
    try:
        va, pk = val_rows(ev)
        for i, t in zip(va, pk):
            rows.append(dict(key=f"V{int(i):05d}", group="val", idx=int(i), peak=t.strftime("%Y-%m-%dT%H:%M"), goes_sat=int(sat_by_peak.get(t.floor("min"), -1)), cls="", selected=True))
    except Exception as e:  # noqa: BLE001 - the validation flares are an extra group
        print(f"validation flares not added ({type(e).__name__}: {e})")
    for j in range(D.nF):
        rows.append(dict(key=f"F{j:05d}", group="fwd", idx=j, peak=str(F["peak"][j]), goes_sat=int(F["goes_sat"][j]), cls=str(F["cls"][j]), selected=bool(D.selF[j])))
    T = pd.DataFrame(rows); pk = pd.to_datetime(T.peak).values
    T["eve"] = (pk >= EVE_T0) & (pk < EVE_T1); T["euvs"] = pk >= EUVS_T0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); T.to_csv(a.out, index=False)
    print(f"written: {a.out}  ({len(T)} flares: " + ", ".join(f"{g} {int((T.group == g).sum())}" for g in ("test", "val", "fwd"))
          + f"; in the EVE MEGS-A period {int(T.eve.sum())} (test {int((T.eve & (T.group == 'test')).sum())}, validation {int((T.eve & (T.group == 'val')).sum())}); "
          f"in the GOES-R EUVS period {int(T.euvs.sum())})")
    return 0


def pick(T, flag, groups, limit):
    S = T[T[flag] & T.group.isin([g.strip() for g in groups.split(",") if g.strip()])].reset_index(drop=True)
    return S if not limit else S.iloc[:limit]


def assemble(per_minute: dict, peak_min: int, shape_tail=()):
    """Values of the minutes peak-60 .. peak+179 from a {minute: value} mapping (NaN where absent)."""
    out = np.full((PRE + POST,) + tuple(shape_tail), np.nan)
    for j, m in enumerate(range(peak_min - PRE, peak_min + POST)):
        v = per_minute.get(m)
        if v is not None:
            out[j] = v
    return out


def save_obs(out, S, obs, **extra):
    C.save_npz_atomic(Path(out), key=S.key.values.astype(str), group=S.group.values.astype(str), idx=S.idx.values.astype(np.int64),
                      peak=S.peak.values.astype(str), obs=obs, pre=np.int64(PRE), **extra)


# ---------------------------------------------------------------------------------------------------------------- SDO/EVE
def eve_reduce(raw: bytes):
    """EVS Level 2 file (one hour of 10-s spectra) -> minute epochs (n,), band irradiances (n, 3) in W m-2 (NaN = fewer than 3
    valid spectra in the minute), share of spectra with FLAGS != 0."""
    from astropy.io import fits
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    with fits.open(io.BytesIO(raw), memmap=False) as h:
        wl = np.asarray(h["SpectrumMeta"].data["WAVELENGTH"], float); d = h["Spectrum"].data
        irr = np.asarray(d["IRRADIANCE"], float); yd = np.asarray(d["YYYYDOY"]).astype(np.int64); sod = np.asarray(d["SOD"], float)
        flags = np.asarray(d["FLAGS"]) if "FLAGS" in d.columns.names else np.zeros(len(sod), int)
    dw = float(np.median(np.diff(wl)))
    day = np.array([np.datetime64(f"{y // 1000:04d}-01-01") + np.timedelta64(int(y % 1000) - 1, "D") for y in yd])
    minute = day.astype("datetime64[m]").astype(np.int64) + (sod // 60).astype(np.int64)
    band = np.full((len(sod), len(BANDS)), np.nan)
    for b, (lo, hi) in enumerate(BANDS):
        k = (wl >= lo) & (wl < hi); x = irr[:, k]
        ok = np.isfinite(x).all(1) & (x > EVE_MISSING).all(1); band[ok, b] = x[ok].sum(1) * dw
    um = np.unique(minute); out = np.full((len(um), len(BANDS)), np.nan)
    for i, m in enumerate(um):
        v = band[minute == m]
        for b in range(len(BANDS)):
            g = v[np.isfinite(v[:, b]) & (v[:, b] > 0), b]
            if len(g) >= 3:
                out[i, b] = g.mean()
    return um, out, float((flags != 0).mean()) if len(flags) else float("nan")


def eve_hour(cache: Path, t_hour: np.datetime64):
    """Reduced values of one hour (cached). -> {minute: (3,) array}"""
    ts = pd.Timestamp(t_hour); tag = f"{ts.year:04d}{ts.dayofyear:03d}_{ts.hour:02d}"; f = cache / "eve" / f"EVS_{tag}.npz"
    if not f.exists():
        url = f"{EVE_BASE}/{ts.year:04d}/{ts.dayofyear:03d}/"
        names = sorted(n for n in listing(url) if re.fullmatch(rf"EVS_L2_{tag}_\d+_\d+\.fit(\.gz)?", n))
        if not names:
            C.save_npz_atomic(f, minute=np.array([], np.int64), band=np.zeros((0, len(BANDS))), name="", flagged=np.nan)
            log_err(cache, source="eve", item=tag, problem=f"no EVS file listed in {url}")
        else:
            try:
                raw = fetch(url + names[-1])
                if raw is None:
                    raise FileNotFoundError(names[-1])
                m, b, fl = eve_reduce(raw); C.save_npz_atomic(f, minute=m, band=b, name=names[-1], flagged=fl)
            except Exception as e:  # noqa: BLE001 - one bad file must not stop the run
                log_err(cache, source="eve", item=tag, problem=f"{type(e).__name__}: {e}"[:300]); return {}
    z = np.load(f, allow_pickle=False)
    return {int(m): z["band"][i] for i, m in enumerate(z["minute"])}


def cmd_eve(a) -> int:
    T = pd.read_csv(a.flares); S = pick(T, "eve", a.groups, a.limit); cache = Path(a.cache); (cache / "eve").mkdir(parents=True, exist_ok=True)
    obs = np.full((len(S), PRE + POST, len(BANDS)), np.nan)
    for i, r in enumerate(S.itertuples()):
        pm = minute_of(r.peak); h0 = np.datetime64(pm - PRE, "m").astype("datetime64[h]"); h1 = np.datetime64(pm + POST - 1, "m").astype("datetime64[h]")
        per = {}
        for hh in np.arange(h0, h1 + np.timedelta64(1, "h"), np.timedelta64(1, "h")):
            per.update(eve_hour(cache, hh))
        obs[i] = assemble(per, pm, (len(BANDS),))
        print(f"[eve] {i + 1}/{len(S)} {r.key} {r.peak}: valid minutes from the peak " + " / ".join(str(int(np.isfinite(obs[i, PRE:, b]).sum())) for b in range(len(BANDS))), flush=True)
    save_obs(a.out, S, obs, bands=np.array(BANDS, float))
    full = np.isfinite(obs[:, PRE:]).sum(1) >= 150
    print(f"written: {a.out}  ({len(S)} flares; with at least 150 of 180 observed minutes per band: " + " / ".join(str(int(full[:, b].sum())) for b in range(len(BANDS))) + ")")
    return 0


# ---------------------------------------------------------------------------------------------------------------- GOES-R EUVS
def euvs_reduce(raw: bytes):
    """EUVS L2 avg1m daily file -> minute epochs (n,), irr_304 in W m-2 with NaN where the flag is not 'good_quality' (0)."""
    import netCDF4
    with netCDF4.Dataset("euvs", mode="r", memory=raw) as ds:
        t = np.ma.filled(ds["time"][:].astype(float), np.nan); units = str(getattr(ds["time"], "units", ""))
        v = np.ma.filled(ds["irr_304"][:].astype(float), np.nan)
        fl = np.ma.filled(ds["irr_304_flag"][:], 255).astype(int) if "irr_304_flag" in ds.variables else np.zeros(len(v), int)
    m = re.search(r"since\s+(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})", units)
    base = np.datetime64(f"{m.group(1)}T{m.group(2)}") if m else EPOCH_2000
    ok = np.isfinite(t); minute = np.full(len(t), -1, np.int64)
    minute[ok] = (base.astype("datetime64[s]").astype(np.int64) + np.round(t[ok]).astype(np.int64)) // 60
    v = np.where((fl == 0) & np.isfinite(v) & (v > 0), v, np.nan)
    return minute[ok], v[ok]


def euvs_day(cache: Path, sat: int, day: np.datetime64):
    """Reduced values of one satellite and day (cached). -> ({minute: value}, source)"""
    ds = pd.Timestamp(day).strftime("%Y%m%d"); f = cache / "euvs" / f"g{sat}_{ds}.npz"
    if not f.exists():
        got = None
        for sub, src, pre in (("euvs-l2-avg1m_science", "science", "sci"), ("euvs-l2-avg1m", "operational", "dn")):
            url = f"{NGDC}/goes{sat}/l2/data/{sub}/{ds[:4]}/{ds[4:6]}/"
            try:
                names = sorted(n for n in listing(url) if re.fullmatch(rf"{pre}_euvs-l2-avg1m_g{sat}_d{ds}_v[\d-]+\.nc", n))
                if names:
                    raw = fetch(url + names[-1])
                    if raw is not None:
                        m, v = euvs_reduce(raw); got = (m, v, src, names[-1]); break
            except Exception as e:  # noqa: BLE001
                log_err(cache, source="euvs", item=f"g{sat}_{ds}", problem=f"{src}: {type(e).__name__}: {e}"[:300])
        if got is None:
            got = (np.array([], np.int64), np.array([]), "none", "")
        C.save_npz_atomic(f, minute=got[0], irr304=got[1], source=got[2], name=got[3])
    z = np.load(f, allow_pickle=False)
    return {int(m): float(v) for m, v in zip(z["minute"], z["irr304"]) if np.isfinite(v)}, str(z["source"])


def cmd_euvs(a) -> int:
    T = pd.read_csv(a.flares); S = pick(T, "euvs", a.groups, a.limit); cache = Path(a.cache); (cache / "euvs").mkdir(parents=True, exist_ok=True)
    obs = np.full((len(S), PRE + POST), np.nan); sat_used = np.full(len(S), -1, np.int64); src_used = np.array([""] * len(S), dtype="U12")
    for i, r in enumerate(S.itertuples()):
        pm = minute_of(r.peak); d0 = np.datetime64(pm - PRE, "m").astype("datetime64[D]"); d1 = np.datetime64(pm + POST - 1, "m").astype("datetime64[D]")
        order = ([int(r.goes_sat)] if int(r.goes_sat) in EUVS_SATS else []) + [s for s in EUVS_SATS if s != int(r.goes_sat)]
        best = None
        for sat in order:
            per, srcs = {}, []
            for dd in np.arange(d0, d1 + np.timedelta64(1, "D"), np.timedelta64(1, "D")):
                p, s = euvs_day(cache, sat, dd); per.update(p); srcs.append(s)
            x = assemble(per, pm); n = int(np.isfinite(x[PRE:]).sum())
            if best is None or n > best[0]:
                best = (n, x, sat, "+".join(sorted(set(srcs))))
            if n >= 150:
                break
        obs[i], sat_used[i], src_used[i] = best[1], best[2], best[3][:12]
        if (i + 1) % 25 == 0 or i + 1 == len(S):
            print(f"[euvs] {i + 1}/{len(S)} flares; last {r.key} {r.peak}: GOES-{best[2]} ({best[3]}), valid minutes from the peak {best[0]}", flush=True)
    save_obs(a.out, S, obs, sat=sat_used, source=src_used)
    print(f"written: {a.out}  ({len(S)} flares; with at least 150 of 180 observed minutes: {int((np.isfinite(obs[:, PRE:]).sum(1) >= 150).sum())}; "
          "by source " + ", ".join(f"{k} {int((src_used == k).sum())}" for k in sorted(set(src_used))) + ")")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("flares"); f.add_argument("--orig", required=True); f.add_argument("--ctx", required=True); f.add_argument("--out", required=True)
    f.add_argument("--events", default=None); f.add_argument("--forward", default=None)
    for name, groups in (("eve", "test,val"), ("euvs", "test,val,fwd")):
        p = sub.add_parser(name); p.add_argument("--flares", required=True); p.add_argument("--cache", required=True); p.add_argument("--out", required=True)
        p.add_argument("--groups", default=groups); p.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    return {"flares": cmd_flares, "eve": cmd_eve, "euvs": cmd_euvs}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
