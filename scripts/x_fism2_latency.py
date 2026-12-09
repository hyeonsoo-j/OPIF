"""How far behind real time are the FISM2 files on the LASP server, and how far back are they rewritten?

FISM2 documents give no publication delay (FISM2 ReadMe 2020, LASP space weather page; checked 2026-12-02). This script reads
the public directory listings of the daily files (FISM_daily_YYYYDDD_*.sav) and of the 60-second flare files
(FISM_60sec_YYYYDDD_*.sav) and appends one line per product to a CSV:

    utc, product, files, newest_data_date, newest_modified, lag_days, rewritten_from, rewritten_days, oldest_same_stamp_offset_days

  lag_days        = UTC date of the reading minus the newest data date (the publication delay seen at that moment);
  rewritten_from  = the oldest data date among the files that carry the newest modification DATE (the files that were written
                    again in the last run of the LASP pipeline); rewritten_days = how many days that window spans.
A single reading is one observation, not a specification; run it on several days (or with --loop-hours 24 in tmux).

    python scripts/x_fism2_latency.py --out results/fism2_latency_log.csv [--loop-hours 24]
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/download"))
import common as C  # noqa: E402

BASE = "https://lasp.colorado.edu/eve/data_access/evewebdata/fism"
PRODUCTS = (("flare", "flare_hr_data", "FISM_60sec"), ("daily", "daily_hr_data", "FISM_daily"))
ROW = re.compile(r'href="(FISM_(?:60sec|daily)_(\d{4})(\d{3})_[^"]*?\.sav)"(.{0,300}?)(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2})', re.S)


def parse(html: str, prefix: str) -> pd.DataFrame:
    """Rows of an 'Index of' page: file name, data date (from YYYYDDD), last-modified time."""
    rows = []
    for name, y, doy, _, d, hm in ROW.findall(html):
        if name.startswith(prefix) and 1 <= int(doy) <= 366:
            rows.append(dict(name=name, data_date=np.datetime64(f"{y}-01-01") + np.timedelta64(int(doy) - 1, "D"), modified=np.datetime64(f"{d}T{hm}")))
    return pd.DataFrame(rows).drop_duplicates("name") if rows else pd.DataFrame(columns=["name", "data_date", "modified"])


def read_product(sub: str, prefix: str) -> pd.DataFrame:
    top = C.fetch_text(f"{BASE}/{sub}/", 120.0) or ""
    years = sorted(set(re.findall(r'href="(\d{4})/"', top)))
    parts = [parse(top, prefix)]
    for y in years[-2:]:                                    # the newest year, and the one before it (around New Year)
        parts.append(parse(C.fetch_text(f"{BASE}/{sub}/{y}/", 300.0) or "", prefix))
    return pd.concat(parts, ignore_index=True)


def summarize(T: pd.DataFrame, now: np.datetime64) -> dict:
    if not len(T):
        return dict(files=0)
    T = T.sort_values("data_date"); new = T.iloc[-1]; stamp = T.modified.values.astype("datetime64[D]")
    same = T[stamp == stamp.max()]; first = same.data_date.min()
    older = T[stamp < stamp.max()]
    off = (older.modified.values.astype("datetime64[D]") - older.data_date.values.astype("datetime64[D]")).astype(int) if len(older) else np.array([], int)
    return dict(files=len(T), newest_data_date=str(np.datetime64(new.data_date, "D")), newest_modified=str(np.datetime64(new.modified, "m")),
                lag_days=int((now.astype("datetime64[D]") - np.datetime64(new.data_date, "D")).astype(int)),
                rewritten_from=str(np.datetime64(first, "D")), rewritten_days=int((np.datetime64(new.data_date, "D") - np.datetime64(first, "D")).astype(int)) + 1,
                oldest_same_stamp_offset_days=int(np.median(off[-30:])) if len(off) else -1)


def once(out: Path) -> int:
    now = np.datetime64(pd.Timestamp.now("UTC").tz_localize(None), "s"); recs = []
    for product, sub, prefix in PRODUCTS:
        try:
            recs.append(dict(utc=str(now), product=product, **summarize(read_product(sub, prefix), now)))
        except Exception as e:  # noqa: BLE001 - a reading that fails is recorded as such
            recs.append(dict(utc=str(now), product=product, files=-1, newest_data_date=f"ERROR {type(e).__name__}: {e}"[:200]))
    R = pd.DataFrame(recs); out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["utc", "product", "files", "newest_data_date", "newest_modified", "lag_days", "rewritten_from", "rewritten_days", "oldest_same_stamp_offset_days"]
    R.reindex(columns=cols).to_csv(out, mode="a", header=not out.exists(), index=False)
    for r in recs:
        print("FISM2 " + " | ".join(f"{k} {v}" for k, v in r.items()), flush=True)
    return 0 if all(r.get("files", 0) > 0 for r in recs) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "results/fism2_latency_log.csv")); ap.add_argument("--loop-hours", type=float, default=0.0)
    a = ap.parse_args(argv); rc = once(Path(a.out))
    while a.loop_hours > 0:
        time.sleep(a.loop_hours * 3600.0); rc = once(Path(a.out))
    return rc


if __name__ == "__main__":
    sys.exit(main())
