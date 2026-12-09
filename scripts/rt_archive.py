"""Paper-1 P19 (decisions.md 2026-11-30): archive the SWPC real-time GOES X-ray feed for a later shadow-run replay of OPIF.

Every minute (at second --second) the GOES primary 1-min X-ray JSON of the last 6 hours is fetched and appended, with the fetch time,
as one gzip member (one JSON line) to <out>/xrays6h/YYYYMMDD.jsonl.gz. Once per UTC day (first loop after 00:10 UTC, or at start
when the day's files are missing) the 7-day X-ray file, the X-ray flare list, the F10.7 list and the instrument-source list are stored
in <out>/daily/YYYYMMDD_<name>.json.gz. Every request is logged in <out>/fetch_log_YYYYMM.csv; <out>/status.txt holds the last
state. Nothing is forecast here. A later replay uses for minute t only lines with fetch_utc <= t.

    python scripts/rt_archive.py --out /path/rt_archive              # runs until --until (default 2027-03-31T23:59Z)
    python scripts/rt_archive.py --out /tmp/rt_test --once           # one fetch of everything, then exit (check)
    python scripts/rt_archive.py --read /path/rt_archive/xrays6h/20261201.jsonl.gz   # summary of one day file

Size: about 10-20 MB per day. Robust to network errors (logged; next minute tries again). Stop with Ctrl+C or tmux kill-session.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

BASE = "https://services.swpc.noaa.gov/json"
MINUTE = {"xrays6h": f"{BASE}/goes/primary/xrays-6-hour.json"}
DAILY = {"xrays7d": f"{BASE}/goes/primary/xrays-7-day.json",
         "flares7d": f"{BASE}/goes/primary/xray-flares-7-day.json",
         "f107": f"{BASE}/f107_cm_flux.json",
         "sources": f"{BASE}/goes/instrument-sources.json"}
UA = "OPIF-P19-shadow-archive/1.0 (research; one request per minute)"


def now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def iso(t: dt.datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S.%fZ")[:-4] + "Z"


def fetch(url: str, timeout: float = 25.0):
    t0 = now()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Cache-Control": "no-cache"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            b = r.read()
            return dict(t=t0, status=int(r.status), body=b, err="", last_modified=r.headers.get("Last-Modified", ""))
    except Exception as e:  # noqa: BLE001
        code = getattr(e, "code", 0) or 0
        return dict(t=t0, status=int(code), body=b"", err=f"{type(e).__name__}: {e}"[:300], last_modified="")


class Log:
    def __init__(self, out: Path):
        self.out = out

    def write(self, kind: str, r: dict, n: int = -1, last: str = "", note: str = ""):
        f = self.out / f"fetch_log_{r['t']:%Y%m}.csv"
        new = not f.exists()
        with open(f, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["fetch_utc", "kind", "status", "bytes", "n_records", "last_time_tag", "sha1", "last_modified", "error", "note"])
            w.writerow([iso(r["t"]), kind, r["status"], len(r["body"]), n, last, hashlib.sha1(r["body"]).hexdigest()[:12] if r["body"] else "",
                        r["last_modified"], r["err"], note])


def parse(body: bytes):
    try:
        j = json.loads(body)
        last = max((str(x.get("time_tag", "")) for x in j if isinstance(x, dict)), default="") if isinstance(j, list) else ""
        return j, (len(j) if isinstance(j, list) else -1), last
    except Exception:  # noqa: BLE001
        return None, -1, ""


def minute_fetch(out: Path, log: Log, state: dict):
    for name, url in MINUTE.items():
        r = fetch(url)
        j, n, last = parse(r["body"]) if r["body"] else (None, -1, "")
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        line = json.dumps(dict(fetch_utc=iso(r["t"]), status=r["status"], error=r["err"], last_modified=r["last_modified"],
                               data=j if j is not None else None,
                               raw=None if (j is not None or not r["body"]) else r["body"].decode("utf-8", "replace")),
                          separators=(",", ":")) + "\n"
        with gzip.open(d / f"{r['t']:%Y%m%d}.jsonl.gz", "ab", compresslevel=6) as fh:   # one gzip member per fetch
            fh.write(line.encode("utf-8"))
        log.write(name, r, n, last)
        state.update({f"{name}_last_fetch": iso(r["t"]), f"{name}_status": r["status"], f"{name}_last_time_tag": last,
                      f"{name}_n": state.get(f"{name}_n", 0) + 1, f"{name}_errors": state.get(f"{name}_errors", 0) + (0 if r["status"] == 200 else 1)})


def daily_fetch(out: Path, log: Log, state: dict, force: bool = False):
    day = now().strftime("%Y%m%d")
    d = out / "daily"
    d.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, url in DAILY.items():
        f = d / f"{day}_{name}.json.gz"
        if f.exists() and not force:
            continue
        r = fetch(url, timeout=60)
        j, n, last = parse(r["body"]) if r["body"] else (None, -1, "")
        if r["status"] == 200 and r["body"]:
            with gzip.open(f, "wb") as fh:
                fh.write(json.dumps(dict(fetch_utc=iso(r["t"]), last_modified=r["last_modified"], data=j,
                                         raw=None if j is not None else r["body"].decode("utf-8", "replace"))).encode("utf-8"))
        else:
            ok = False
        log.write(name, r, n, last, note="daily")
    if ok:
        state["daily_last"] = day
    else:                                   # a daily file is missing: try again in an hour
        state["daily_retry"] = iso(now() + dt.timedelta(hours=1))


def write_status(out: Path, state: dict):
    tmp = out / "status.txt.tmp"
    tmp.write_text("\n".join(f"{k}: {v}" for k, v in sorted(state.items())) + "\n", encoding="utf-8")
    tmp.replace(out / "status.txt")


def read_day(path: Path):
    n, ok, first, last, tags = 0, 0, None, None, set()
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for ln in fh:
                n += 1
                rec = json.loads(ln)
                first = first or rec["fetch_utc"]; last = rec["fetch_utc"]
                if rec.get("data"):
                    ok += 1
                    tags.update(str(x.get("time_tag")) for x in rec["data"] if isinstance(x, dict))
    except (EOFError, OSError) as e:
        print(f"  (file ends with an incomplete member: {e})")
    print(f"{path}: {n} fetches ({ok} with data), {first} .. {last}; distinct minutes seen: {len(tags)}"
          f" ({min(tags) if tags else '-'} .. {max(tags) if tags else '-'})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None)
    ap.add_argument("--until", default="2027-03-31T23:59:00Z")
    ap.add_argument("--second", type=int, default=20, help="second of the minute at which to fetch (default 20)")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--read", default=None)
    a = ap.parse_args(argv)
    if a.read:
        read_day(Path(a.read)); return 0
    if not a.out:
        ap.error("--out is required")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log, state = Log(out), dict(started=iso(now()), pid=os.getpid(), until=a.until)
    until = dt.datetime.fromisoformat(a.until.replace("Z", "+00:00"))
    print(f"[rt] archive -> {out} until {a.until}; minute fetch at second {a.second}", flush=True)
    daily_fetch(out, log, state)
    minute_fetch(out, log, state)
    write_status(out, state)
    if a.once:
        print(open(out / "status.txt").read()); return 0
    while now() < until:
        t = now()
        nxt = (t.replace(second=0, microsecond=0) + dt.timedelta(minutes=1)).replace(second=a.second)
        if nxt - t > dt.timedelta(seconds=60):
            nxt -= dt.timedelta(minutes=1)
        time.sleep(max(0.5, (nxt - now()).total_seconds()))
        try:
            minute_fetch(out, log, state)
            t = now()
            if t.strftime("%Y%m%d") != state.get("daily_last") and t.hour * 60 + t.minute >= 10 \
                    and iso(t) >= state.get("daily_retry", ""):
                daily_fetch(out, log, state)
            write_status(out, state)
            if t.minute == 0:
                print(f"[rt] {iso(t)} fetches {state.get('xrays6h_n')} errors {state.get('xrays6h_errors')} "
                      f"last minute {state.get('xrays6h_last_time_tag')}", flush=True)
        except Exception as e:  # noqa: BLE001  (disk full etc.: report and keep trying)
            print(f"[rt] {iso(now())} ERROR {type(e).__name__}: {e}", flush=True)
            time.sleep(5)
    print("[rt] reached --until; stopped", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
