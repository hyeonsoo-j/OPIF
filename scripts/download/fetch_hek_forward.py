"""Paper-1 P17 (decisions.md 2026-11-30): M/X flares of the HEK SWPC records after the dataset, for the solar cycle 25 forward test.
Writes external/flare_list/hek_swpc_mx_2023_2026.csv in the format of hek_swpc_mx_2017_2023.csv
(start, peak, end as YYYYMMDDhhmm; class; hgs_lon; hgs_lat; ar), month by month with paging, and a log of every request.

    python scripts/download/fetch_hek_forward.py --start 2023-03-25 --end 2026-11-02
Then: python -m src.data.flare_list --forward   (-> data/processed/flare_catalogue_forward.csv)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

HEK = "https://www.lmsal.com/hek/her"
RETURN = "event_starttime,event_peaktime,event_endtime,fl_goescls,hgs_x,hgs_y,ar_noaanum,frm_name"


def query(t0: pd.Timestamp, t1: pd.Timestamp, page: int, limit: int = 500) -> dict:
    q = dict(cosec=2, cmd="search", type="column", event_type="fl", event_starttime=t0.strftime("%Y-%m-%dT%H:%M:%S"),
             event_endtime=t1.strftime("%Y-%m-%dT%H:%M:%S"), event_coordsys="helioprojective", x1=-5000, x2=5000, y1=-5000, y2=5000,
             param0="FRM_NAME", op0="=", value0="SWPC", result_limit=limit, page=page, **{"return": RETURN})
    txt = C.fetch_text(f"{HEK}?{urlencode(q)}", timeout=180)
    if txt is None:
        raise RuntimeError("HEK returned 404")
    return json.loads(txt)


def compact(ts: str) -> str:
    return pd.Timestamp(ts).strftime("%Y%m%d%H%M")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2023-03-25"); ap.add_argument("--end", default="2026-11-02")
    ap.add_argument("--out", default=str(C.ROOT / "external/flare_list/hek_swpc_mx_2023_2026.csv"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        print(f"[hek] {out} exists - kept (delete it to fetch again)")
        return 0
    rows, log = [], []
    months = pd.date_range(pd.Timestamp(a.start).normalize().replace(day=1), pd.Timestamp(a.end), freq="MS")
    for m0 in months:
        t0, t1 = max(m0, pd.Timestamp(a.start)), min(m0 + pd.offsets.MonthBegin(1), pd.Timestamp(a.end))
        page, n_m = 1, 0
        while True:
            res = query(t0, t1, page)
            rr = res.get("result", [])
            log.append(dict(month=m0.strftime("%Y-%m"), page=page, n=len(rr), overmax=res.get("overmax")))
            for e in rr:
                cls = str(e.get("fl_goescls") or "").strip()
                if not cls or cls[0] not in "MX" or str(e.get("frm_name", "SWPC")).upper() != "SWPC":
                    continue
                rows.append(dict(start=compact(e["event_starttime"]), peak=compact(e["event_peaktime"]), end=compact(e["event_endtime"]),
                                 **{"class": cls}, hgs_lon=int(round(float(e.get("hgs_x") or 0))), hgs_lat=int(round(float(e.get("hgs_y") or 0))),
                                 ar=int(e.get("ar_noaanum") or 0)))
                n_m += 1
            if len(rr) < 500:
                break
            page += 1
        print(f"  {m0:%Y-%m}: {n_m} M/X records ({page} page(s))", flush=True)
    df = pd.DataFrame(rows).drop_duplicates().sort_values("peak")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    pd.DataFrame(log).to_csv(out.with_suffix(".log.csv"), index=False)
    print(f"[hek] wrote {out}: {len(df)} M/X records ({(df['class'].str[0] == 'X').sum()} X)")
    return 0 if len(df) else 1


if __name__ == "__main__":
    sys.exit(main())
