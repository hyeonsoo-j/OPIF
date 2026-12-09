"""GOES XRS windows ending at the NEXT declared maximum after each flare (paper-1 P13, design: docs/decisions.md, 2026-11-27).

OPIF ends a forecast when the armed detector declares the next flare and issues a new one. The new forecast is made by the
same peak-issued models from the 60 GOES minutes that end at the newly declared maximum. This script finds, for every event
with a GOES stream (results/full_server/peak_detector_streams.npz: XRS-A/B for [peak-60, peak+180)), the first declaration of
the armed detector (k = 2, rise factor 2, threshold 1e-5 W m-2; notebooks/peak_detector.detect_all) whose maximum lies more than
5 minutes after the dataset peak - exactly notebooks/analyze_p7_p8.next_declaration - and cuts the XRS-B and XRS-A minutes
t_max-59 .. t_max with the short-gap rule of the input windows (log-linear interpolation over <= 5 missing minutes).

    python scripts/build_goes_next.py --events data/processed/events_latis.npz \
        --streams results/full_server/peak_detector_streams.npz --out data/processed/events_goes_next.npz

Output (all events of the dataset, in dataset order): has_next (N,), t_decl and t_max (N,) minutes after the dataset peak of the
declaration and of the declared maximum (-1 if none), xrsb_next and xrsa_next (N, 60) (NaN where unavailable), event_id.
The script checks that the streams reproduce the input windows of the dataset and stops if they do not.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/download"))
THR, K, RISE, TOL = 1e-5, 2, 2.0, 5


def _pdet():
    spec = importlib.util.spec_from_file_location("pdet", ROOT / "notebooks/peak_detector.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def next_declared(b: np.ndarray, pre: int, pdet, k: int = K, thr: float = THR, rise: float = RISE, tol: int = TOL):
    """(t_decl, t_max) stream indices of the first declaration whose maximum lies more than tol minutes after index pre, or None."""
    later = [q for q in pdet.detect_all(b, k, thr, rise_factor=rise) if q["t_max"] > pre + tol]
    if not later:
        return None
    q = min(later, key=lambda q: q["t"])
    return int(q["t"]), int(q["t_max"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", default=str(ROOT / "data/processed/events_latis.npz"))
    ap.add_argument("--streams", default=str(ROOT / "results/full_server/peak_detector_streams.npz"))
    ap.add_argument("--out", default=str(ROOT / "data/processed/events_goes_next.npz"))
    ap.add_argument("--max-gap", type=int, default=5)
    a = ap.parse_args(argv)
    from build_events import fill_short_gaps
    pdet = _pdet()
    d = np.load(a.events, allow_pickle=False)
    st = np.load(a.streams, allow_pickle=False)
    row, pre = st["row"].astype(int), int(st["pre"])
    n = len(d["event_id"])
    if row.max() >= n or not (st["event_id"] == d["event_id"][row]).all():
        print("ERROR: the streams were exported from another dataset (event ids differ)")
        return 1
    worst, n_cmp = 0.0, 0
    for j, i in enumerate(row):                     # the streams must reproduce the dataset's input windows
        for key, dkey in (("xrsb", "X_goes_b"), ("xrsa", "X_goes_a")):
            seg, w = st[key][j, pre - 59:pre + 1].astype(float), d[dkey][i].astype(float)
            both = np.isfinite(w) & (w > 0) & np.isfinite(seg) & (seg > 0)
            if both.any():
                worst = max(worst, float(np.abs(np.log10(w[both] / seg[both])).max())); n_cmp += int(both.sum())
    print(f"streams vs dataset input windows: {n_cmp} samples compared, max |dlog10| = {worst:.2e}")
    if worst > 1e-6:
        print("ERROR: the exported streams do not reproduce the input windows of the dataset")
        return 1
    has = np.zeros(n, bool); t_decl = np.full(n, -1, np.int64); t_max = np.full(n, -1, np.int64)
    xb_n, xa_n = np.full((n, 60), np.nan), np.full((n, 60), np.nan)
    for j, i in enumerate(row):
        r = next_declared(st["xrsb"][j].astype(float), pre, pdet)
        if r is None:
            continue
        td, tm = r
        has[i], t_decl[i], t_max[i] = True, td - pre, tm - pre
        for arr, key in ((xb_n, "xrsb"), (xa_n, "xrsa")):
            w = fill_short_gaps(st[key][j, tm - 59:tm + 1].astype(float), a.max_gap)
            arr[i] = np.where(np.isfinite(w) & (w > 0), w, np.nan)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, has_next=has, t_decl=t_decl, t_max=t_max, xrsb_next=xb_n, xrsa_next=xa_n, event_id=d["event_id"].astype(str))
    okb = has & np.isfinite(xb_n).all(1)
    print(f"written: {a.out}  ({n} events, {len(row)} with a stream; next declaration in the window: {int(has.sum())}; "
          f"complete XRS-B window: {int(okb.sum())}; complete XRS-A window: {int((has & np.isfinite(xa_n).all(1)).sum())})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
