"""Paper-1 stage A probe (2026-11-30): what the public servers offer for P17 (forward test), P19 (real-time archive) and P20 (EUV
observations). Small requests only; writes results/probe_p23/report.txt and a few sample files for the next patch.

    python scripts/probe_p23.py
"""
from __future__ import annotations

import json
import re
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "download"))
import common as C  # noqa: E402

OUT = C.ROOT / "results" / "probe_p23"
OUT.mkdir(parents=True, exist_ok=True)
REP = open(OUT / "report.txt", "w", encoding="utf-8")
NGDC = "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes"


def say(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True); REP.write(msg + "\n"); REP.flush()


def get(url, timeout=120):
    try:
        b = C.fetch_bytes(url, timeout=timeout)
        say(f"  GET {url} -> {'404' if b is None else f'{len(b)} bytes'}")
        return b
    except Exception as e:  # noqa: BLE001
        say(f"  GET {url} -> ERROR {type(e).__name__}: {e}")
        return None


def listing(url, pat=r'href="([^"?]+)"', show=60):
    b = get(url)
    if b is None:
        return []
    names = sorted(set(re.findall(pat, b.decode("utf-8", "replace"))))
    say(f"    {len(names)} entries: " + ", ".join(names[:show]))
    return names


def nc_vars(path):
    try:
        import netCDF4
        with netCDF4.Dataset(path) as ds:
            say(f"    netCDF variables of {path.name}:")
            for k, v in ds.variables.items():
                say(f"      {k} {v.dimensions} {v.shape} {getattr(v, 'units', '')} | {getattr(v, 'long_name', '')}"[:200])
    except Exception as e:  # noqa: BLE001
        say(f"    cannot read {path.name}: {type(e).__name__}: {e}")


def fits_info(path):
    try:
        from astropy.io import fits
        with fits.open(path) as h:
            for i, hdu in enumerate(h):
                cols = getattr(getattr(hdu, "columns", None), "names", None)
                say(f"    HDU {i} {hdu.name} {type(hdu).__name__} shape={getattr(hdu.data, 'shape', None)} cols={cols}"[:400])
    except Exception as e:  # noqa: BLE001
        say(f"    cannot read FITS {path.name}: {type(e).__name__}: {e} (pip install astropy?)")


def section(t):
    say("=" * 100); say(t)


def run(fn):
    try:
        fn()
    except Exception:  # noqa: BLE001
        say(traceback.format_exc())


def p17():
    section("P17: HEK SWPC records (how recent), FISM2 fism_flare_hr latest minutes, GOES-19 XRS science files, GOES-R flare summary")
    import pandas as pd
    import fetch_hek_forward as H
    for m in ("2023-04-01", "2024-05-01", "2026-08-01", "2026-09-01", "2026-10-01"):
        t0 = pd.Timestamp(m); t1 = t0 + pd.offsets.MonthBegin(1)
        try:
            r = H.query(t0, t1, 1)
            rr = r.get("result", [])
            mx = [e for e in rr if str(e.get("fl_goescls") or "")[:1] in ("M", "X")]
            last = max((str(e.get("event_peaktime")) for e in rr), default="-")
            say(f"  HEK SWPC {m[:7]}: {len(rr)} records on page 1 (M/X {len(mx)}), overmax={r.get('overmax')}, latest peak {last}")
        except Exception as e:  # noqa: BLE001
            say(f"  HEK SWPC {m[:7]}: ERROR {type(e).__name__}: {e}")
    for day in ("2026-10-31", "2026-11-10", "2026-11-20"):
        b = get(f"https://lasp.colorado.edu/lisird/latis/dap/fism_flare_hr.csv?time,wavelength,irradiance&time>={day}T12:00"
                f"&time<{day}T12:02&wavelength>=0.1&wavelength<0.3")
        if b:
            say("    " + b.decode()[:300].replace("\n", " | "))
    get("https://lasp.colorado.edu/lisird/latis/dap/fism_flare_hr.info", timeout=60)
    for sat, ym in ((19, "2025/06"), (19, "2026/10"), (18, "2026/10"), (16, "2025/03")):
        listing(f"{NGDC}/goes{sat}/l2/data/xrsf-l2-avg1m_science/{ym}/", show=3)
    names = listing(f"{NGDC}/goes16/l2/data/", show=80)
    for sat in (16, 18, 19):
        prods = [n for n in listing(f"{NGDC}/goes{sat}/l2/data/", show=0) if "flsum" in n or "euvs" in n]
        say(f"    goes{sat} flare-summary / EUVS products: {prods}")
    fl = listing(f"{NGDC}/goes16/l2/data/xrsf-l2-flsum_science/2024/05/", show=3)
    if fl:
        p = OUT / fl[-1]
        b = get(f"{NGDC}/goes16/l2/data/xrsf-l2-flsum_science/2024/05/{fl[-1]}")
        if b:
            p.write_bytes(b); nc_vars(p)


def p20():
    section("P20: GOES-R EXIS EUVS Level 2 products and SDO/EVE Level 2")
    for sat in (16, 18, 19):
        prods = [n.strip("/") for n in listing(f"{NGDC}/goes{sat}/l2/data/", show=0) if "euvs" in n.lower()]
        say(f"  goes{sat}: {prods}")
        for prod in prods[:4]:
            yrs = listing(f"{NGDC}/goes{sat}/l2/data/{prod}/", show=12)
            if yrs:
                y = [v for v in yrs if re.fullmatch(r"20\d\d/?", v)]
                if y:
                    ms = listing(f"{NGDC}/goes{sat}/l2/data/{prod}/{y[-1].strip('/')}/", show=12)
                    if ms:
                        fs = listing(f"{NGDC}/goes{sat}/l2/data/{prod}/{y[-1].strip('/')}/{ms[0].strip('/')}/", show=3)
                        if fs and sat == 16:
                            b = get(f"{NGDC}/goes{sat}/l2/data/{prod}/{y[-1].strip('/')}/{ms[0].strip('/')}/{fs[0]}")
                            if b:
                                p = OUT / fs[0]; p.write_bytes(b); nc_vars(p)
    for base in ("https://lasp.colorado.edu/eve/data_access/eve_data/products/level2/2011/046/",
                 "https://lasp.colorado.edu/eve/data_access/evewebdataproducts/level2/2011/046/",
                 "https://lasp.colorado.edu/eve/data_access/eve_data/products/level2/",
                 "https://lasp.colorado.edu/eve/data_access/"):
        names = listing(base, show=40)
        evs = [n for n in names if n.startswith("EVS_L2") or n.startswith("EVL_L2")]
        if evs:
            for n in (sorted(x for x in evs if x.startswith("EVS"))[:1] + sorted(x for x in evs if x.startswith("EVL"))[:1]):
                b = get(base + n, timeout=300)
                if b:
                    p = OUT / n; p.write_bytes(b); fits_info(p)
            break


def p19():
    section("P19: SWPC real-time JSON")
    for u in ("https://services.swpc.noaa.gov/json/goes/primary/xrays-6-hour.json",
              "https://services.swpc.noaa.gov/json/goes/primary/xrays-7-day.json",
              "https://services.swpc.noaa.gov/json/goes/primary/xray-flares-7-day.json",
              "https://services.swpc.noaa.gov/json/f107_cm_flux.json",
              "https://services.swpc.noaa.gov/json/goes/instrument-sources.json"):
        b = get(u, timeout=60)
        if b:
            try:
                j = json.loads(b)
                say(f"    {len(j)} records; first: {json.dumps(j[0])[:300]}; last: {json.dumps(j[-1])[:300]}")
            except Exception as e:  # noqa: BLE001
                say(f"    not JSON: {e}")


for f in (p17, p20, p19):
    run(f)
say("probe finished"); REP.close()
