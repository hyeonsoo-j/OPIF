"""Events file of X12 (design: docs/decisions_append_x27.md): retraining with the recent flares.

The dataset rows are followed by the forward flares, as in scripts/x_build_inputs.py (merge_events). The forward flares that
pass the isolation rule, peak before --before and are not flares that FISM2 lacks (rule D) are marked selected = True, so the
pool of run.py puts them into the training / validation rows by its usual rule (flares in time order per class, every 9th one
to validation). Every other forward flare stays selected = False and is only predicted (run.py --predict-extra).

    python scripts/x_build_recent.py --events data/processed/events_latis.npz --forward <fism2_repro>/data/processed/events_forward.npz \
        --out-dir data/processed [--before 2025-01-01] [--tag ""]

Output: x_events_recent<tag>.npz and x_recent_rows<tag>.csv (the columns of x_merged_rows.csv + 'added').
The added flares must all peak after the last selected dataset flare; then the training / validation assignment of the dataset
flares is the one of every earlier run (the script stops otherwise). No existing file is changed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import x_build_inputs as XB  # noqa: E402

SCALE_B = 0.7       # GOES 8-15 science-quality values -> GOES-R scale (as notebooks/x_extra_analysis.py)
RULE_D = -0.5       # dex


def defect(x_fism, x_goes_b, sat, thr: float = RULE_D) -> np.ndarray:
    """Rule D (fixed 2026-11-30; the same as notebooks/x_extra_analysis.defect): FISM2 0.1-0.8 nm at the peak more than 0.5 dex
    below the harmonized GOES XRS-B."""
    s = np.asarray(sat).astype(int); f = np.where((s > 0) & (s <= 15), SCALE_B, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.log10(np.asarray(x_fism, float)[:, -1]) - np.log10(f * np.asarray(x_goes_b, float)[:, -1])
    return np.nan_to_num(g, nan=0.0) < thr


def recent_events(E: dict, F: dict, before: str):
    """Merged arrays with the recent isolated forward flares selected, and the row table."""
    nE, nF = len(E["event_id"]), len(F["event_id"])
    M, sel_orig = XB.merge_events(E, F)
    peakF = pd.to_datetime(pd.Series(F["peak"].astype(str))).values
    selF = F["selected"].astype(bool); dF = defect(F["X_fism"], F["X_goes_b"], F["goes_sat"])
    add = selF & (peakF < np.datetime64(before)) & ~dF
    if add.any():
        peakE = pd.to_datetime(pd.Series(E["peak"].astype(str))).values
        last = peakE[E["selected"].astype(bool) & ~E["is_test"].astype(bool)].max()
        if peakF[add].min() <= last:
            raise SystemExit(f"ERROR: an added flare peaks at {peakF[add].min()}, not after the last selected dataset flare ({last}); "
                             "the training / validation assignment of the dataset flares would change")
    sel = M["selected"].astype(bool).copy(); sel[nE:] = add; M["selected"] = sel
    T = XB._row_table(E, M, sel_orig, nE, nF); T["added"] = np.r_[np.zeros(nE, bool), add]
    info = dict(n_dataset=nE, n_forward=nF, isolated=int(selF.sum()), isolated_before=int((selF & (peakF < np.datetime64(before))).sum()),
                rule_d_removed=int((selF & (peakF < np.datetime64(before)) & dF).sum()), added=int(add.sum()))
    return M, T, info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", required=True); ap.add_argument("--forward", required=True)
    ap.add_argument("--out-dir", required=True); ap.add_argument("--tag", default="")
    ap.add_argument("--before", default="2025-01-01", help="forward isolated flares peaking before this instant (UT) join the training pool")
    a = ap.parse_args(argv)
    E, F = dict(np.load(a.events, allow_pickle=False)), dict(np.load(a.forward, allow_pickle=False))
    M, T, info = recent_events(E, F, a.before)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    f = out / f"x_events_recent{a.tag}.npz"
    if f.resolve() in (Path(a.events).resolve(), Path(a.forward).resolve()):
        raise SystemExit("ERROR: the output would overwrite an input")
    np.savez_compressed(f, **M); pd.DataFrame(T).to_csv(out / f"x_recent_rows{a.tag}.csv", index=False)
    print(f"written: {f} and x_recent_rows{a.tag}.csv  ({info['n_dataset']} dataset + {info['n_forward']} forward rows; forward isolated "
          f"{info['isolated']}, of these before {a.before}: {info['isolated_before']}, removed by rule D: {info['rule_d_removed']}, "
          f"added to the training pool: {info['added']}; selected rows now {int(M['selected'].sum())})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
