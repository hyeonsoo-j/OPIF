"""Fill the daily F10.7 feature 'f107_adj' of an events file for the flares before 2004-10-28 (paper-1 P14, 2026-11-29).

scripts/download/fetch_extras.py reads the NRCan table (fluxtable.txt), which starts on 2004-10-28, so 'f107_adj' is missing for
the flares of 2003-2004. The Penticton observed / adjusted flux of LISIRD (LASP, dataset penticton_radio_flux, 2-3 measurements per
day) for 2002-12-01 .. 2004-12-31 is shipped as data/extras/f107_lisird_2002-12_2004-12.csv (fetched 2026-11-28 from
https://lasp.colorado.edu/lisird/latis/dap/penticton_radio_flux.csv; columns: time as Julian date, observed flux, adjusted flux).
In the 165 measurements that both tables contain (2004-10-28 .. 2004-12-31) the adjusted flux is identical.
Rule as in scripts/download/build_events.py: adjusted flux of the last measurement before the flare day (no look-ahead).
Existing values are kept and must agree with LISIRD wherever LISIRD has them (|diff| <= 0.05 sfu), otherwise the script stops.
Only 'f107_adj' changes; every other array is copied unchanged.

    python scripts/add_f107_lisird.py --events data/processed/events_latis.npz \\
        --lisird data/extras/f107_lisird_2002-12_2004-12.csv --out data/processed/p14_events_f107.npz
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def read_lisird(path) -> pd.DataFrame:
    L = pd.read_csv(path)
    L = L.iloc[:, :3]; L.columns = ["jd", "obs_sfu", "adj_sfu"]
    L["datetime"] = pd.to_datetime((L.jd - 2440587.5) * 86400.0, unit="s").dt.round("min")
    L = L[(L.adj_sfu > 0) & (L.adj_sfu < 1000)].sort_values("datetime").reset_index(drop=True)
    return L


def last_before_day(L: pd.DataFrame, peaks) -> np.ndarray:
    """Adjusted flux of the last measurement before the day of each peak (NaN if the table does not reach back)."""
    t = L.datetime.values.astype("datetime64[m]"); v = L.adj_sfu.values
    day0 = pd.to_datetime(pd.Series(peaks)).dt.normalize().values.astype("datetime64[m]")
    j = np.searchsorted(t, day0, side="left") - 1
    out = np.where(j >= 0, v[np.clip(j, 0, None)], np.nan)
    # a measurement older than 3 days does not stand for the day before the flare
    age = (day0 - t[np.clip(j, 0, None)]).astype("timedelta64[h]").astype(float)
    return np.where((j >= 0) & (age <= 72), out, np.nan)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", default=str(ROOT / "data/processed/events_latis.npz"))
    ap.add_argument("--lisird", default=str(ROOT / "data/extras/f107_lisird_2002-12_2004-12.csv"))
    ap.add_argument("--out", default=str(ROOT / "data/processed/p14_events_f107.npz"))
    a = ap.parse_args(argv)
    d = dict(np.load(a.events, allow_pickle=False))
    L = read_lisird(a.lisird)
    peaks = pd.to_datetime(d["peak"].astype(str))
    f_old = d["f107_adj"].astype(float) if "f107_adj" in d else np.full(len(peaks), np.nan)
    f_new = last_before_day(L, peaks)
    inside = (peaks >= L.datetime.min().normalize() + pd.Timedelta(days=1)) & (peaks < L.datetime.max().normalize() + pd.Timedelta(days=1))
    both = np.isfinite(f_old) & np.isfinite(f_new) & np.asarray(inside)
    worst = float(np.abs(f_old[both] - f_new[both]).max()) if both.any() else 0.0
    print(f"LISIRD: {len(L)} measurements, {L.datetime.min()} .. {L.datetime.max()}")
    print(f"flares with an existing value inside the LISIRD period: {int(both.sum())}, max |diff| = {worst:.3f} sfu")
    if worst > 0.05:
        print("ERROR: LISIRD and the existing F10.7 disagree - nothing written"); return 1
    fill = ~np.isfinite(f_old) & np.isfinite(f_new) & np.asarray(inside)
    f = np.where(fill, f_new, f_old)
    sel = d["selected"].astype(bool) | d["is_test"].astype(bool)
    print(f"filled: {int(fill.sum())} flares; still missing: {int((~np.isfinite(f)).sum())} of {len(f)} "
          f"({int((~np.isfinite(f) & sel).sum())} of the isolated / test flares)")
    d["f107_adj"] = f
    if os.path.abspath(a.out) == os.path.abspath(a.events):
        print("ERROR: --out must differ from --events"); return 1
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **d); print(f"written: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
