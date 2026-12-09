"""Probe sources of the daily F10.7 solar radio flux for 2003-01 .. 2004-10 (paper-1 P14 preparation, 2026-11-27). No training.

The NRCan table used so far (fluxtable.txt) starts on 2004-10-28, so 'f107_adj' is missing for 283 flares of 2003-2004. Before a
parser is written for an older source, this script fetches each candidate once and saves what it got, so that the format can be
read offline. Nothing in data/ is changed.

    python scripts/download/probe_f107.py --out results/full_server/f107_probe
Outputs: <out>/<name>.txt.gz (whole response if < 30 MB), <out>/<name>.head.txt (first 80 lines), <out>/probe_summary.csv
"""
from __future__ import annotations

import argparse
import gzip
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

CANDIDATES = [
    ("lisird_penticton_csv", "https://lasp.colorado.edu/lisird/latis/dap/penticton_radio_flux.csv?time%3E=2002-12-01&time%3C2005-01-01"),
    ("lisird_penticton_info", "https://lasp.colorado.edu/lisird/latis/dap/penticton_radio_flux.info"),
    ("lisird_catalog", "https://lasp.colorado.edu/lisird/latis/dap/catalog.csv"),
    ("ngdc_adjusted_listing", "https://www.ngdc.noaa.gov/stp/space-weather/solar-data/solar-features/solar-radio/noontime-flux/penticton/penticton_adjusted/listings/listing_drao_noontime-flux-adjusted_daily.txt"),
    ("ngdc_adjusted_dir", "https://www.ngdc.noaa.gov/stp/space-weather/solar-data/solar-features/solar-radio/noontime-flux/penticton/penticton_adjusted/listings/"),
    ("umbra_adjusted_yearly_dir", "https://umbra.nascom.nasa.gov/sdb/ydb/indices_flux_raw/Penticton_Adjusted/yearly/"),
    ("nrcan_fluxtable", "https://spaceweather.gc.ca/solar_flux_data/daily_flux_values/fluxtable.txt"),
]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/full_server/f107_probe")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, url in CANDIDATES:
        t0 = time.time()
        try:
            b = C.fetch_bytes(url, 120.0)
            status = "ok" if b is not None else "not found (404)"
        except Exception as e:  # noqa: BLE001
            b, status = None, f"error: {type(e).__name__}: {str(e)[:160]}"
        n = 0 if b is None else len(b)
        if b:
            txt = b.decode("utf-8", errors="replace")
            (out / f"{name}.head.txt").write_text("\n".join(txt.splitlines()[:80]), encoding="utf-8")
            if n < 30_000_000:
                with gzip.open(out / f"{name}.txt.gz", "wb") as f:
                    f.write(b)
        rows.append(dict(name=name, url=url, status=status, bytes=n, seconds=round(time.time() - t0, 1)))
        print(f"[probe] {name:28s} {status:20s} {n:>10d} bytes")
    pd.DataFrame(rows).to_csv(out / "probe_summary.csv", index=False)
    print(f"written: {out}/probe_summary.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
