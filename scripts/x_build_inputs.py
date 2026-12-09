"""Inputs of the extra experiments X1, X3-X5 (design: docs/decisions_append_x24.md), built from existing files only.

No existing file is changed and no module of src/ is touched: the files written here are passed to run.py through switches
that already exist (--events, --predict-extra, --predict-next, --goes-next, --issue-delay, FISM_GOES_POST).

  harm    Events file with the science-quality GOES 8-15 values put on the GOES-R scale (X3, arm 'scale'):
          X_goes_b x 0.7, X_goes_a x 0.85, bg_goes_b_24h x 0.7 for goes_sat <= 15. Everything else is copied.

              python scripts/x_build_inputs.py harm --events data/processed/events_latis.npz --out data/processed/x_events_harm.npz

  merged  Dataset events + forward flares in ONE events file. The forward flares are appended as rows that fail the isolation
          rule (selected = False, is_test = False), so run.py --predict-extra predicts them and never fits them; this also
          works with --issue-delay and --predict-next, which --predict-forward does not support. Written together with the
          post-peak GOES minutes (FISM_GOES_POST) and the next-declaration windows (--goes-next) of ALL rows, and a table that
          maps every row back to its source. The train / validation / test assignment of the pool does not change, because it
          is made among the rows with selected = True.

              python scripts/x_build_inputs.py merged --events data/processed/events_latis.npz \
                  --forward data/processed/events_forward.npz --streams results/full_server/peak_detector_streams.npz \
                  --fwd-streams results/full_server_fwd/peak_detector_streams.npz --out-dir data/processed [--tag h --harmonize]

          Output: x_events_merged<tag>.npz, x_goes_post_merged<tag>.npz, x_goes_next_merged<tag>.npz, x_merged_rows<tag>.csv.
          The file names do not start with 'events_latis', so deploy/server/env.sh:latest_events never picks them up.

  append  The merged events file alone (no streams needed): x_events_merged<tag>.npz and x_merged_rows<tag>.csv. Used for the
          models of Kim et al. (X1, patch_v25), whose forward forecasts are then made with run.py --predict-extra:

              python scripts/x_build_inputs.py append --events data/processed/events_latis.npz \
                  --forward data/processed/events_forward.npz --out-dir data/processed --tag o

The next declarations are found on the unscaled streams (the detector and its threshold are not part of X3); --harmonize then
scales the stored GOES values of the dataset rows with goes_sat <= 15.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/download"))
SCALE_B, SCALE_A = 0.7, 0.85        # SWPC operational scaling of GOES 8-15 (XRS-B, XRS-A); GOES-R carries no such factor
FWD_ROW0 = 10_000_000               # 'row' of the appended forward flares (never an index of data/processed/flare_catalogue.csv)


def legacy(sat) -> np.ndarray:
    """True for GOES 8-15 (science-quality values 1/0.7 above the scale of GOES-R and of FISM2)."""
    s = np.asarray(sat).astype(np.int64)
    return (s > 0) & (s <= 15)


def _pdet():
    spec = importlib.util.spec_from_file_location("pdet", ROOT / "notebooks/peak_detector.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def _check_streams(st, d) -> float:
    """The streams must belong to this events file and reproduce its input windows (as build_goes_post / build_goes_next)."""
    row, pre = st["row"].astype(int), int(st["pre"])
    if row.max() >= len(d["event_id"]) or not (st["event_id"].astype(str) == d["event_id"].astype(str)[row]).all():
        raise SystemExit("ERROR: the streams were exported from another events file (event ids differ)")
    worst = 0.0
    for key, dkey in (("xrsb", "X_goes_b"), ("xrsa", "X_goes_a")):
        seg, w = st[key][:, pre - 59:pre + 1].astype(float), d[dkey][row].astype(float)
        both = np.isfinite(w) & (w > 0) & np.isfinite(seg) & (seg > 0)
        if both.any():
            worst = max(worst, float(np.abs(np.log10(w[both] / seg[both])).max()))
    if worst > 1e-6:
        raise SystemExit(f"ERROR: the streams do not reproduce the input windows (max |dlog10| = {worst:.2e})")
    return worst


def post_minutes(st, n: int, n_post: int, max_gap: int = 5):
    """XRS-B / XRS-A minutes 1..n_post after the peak for the n rows of an events file (NaN where unavailable).
    Same cut and gap rule as scripts/build_goes_post.py."""
    from build_events import fill_short_gaps
    row, pre = st["row"].astype(int), int(st["pre"])
    if int(st["post"]) < n_post + max_gap + 1:
        raise SystemExit("ERROR: the streams are too short after the peak")
    hi = pre + n_post + max_gap + 2
    out = {k: np.full((n, n_post), np.nan) for k in ("xrsb", "xrsa")}
    for j, i in enumerate(row):
        for key in ("xrsb", "xrsa"):
            post = fill_short_gaps(st[key][j, pre - 59:hi].astype(float), max_gap)[60:60 + n_post]
            out[key][i] = np.where(np.isfinite(post) & (post > 0), post, np.nan)
    return out["xrsb"], out["xrsa"]


def next_windows(st, n: int, max_gap: int = 5):
    """First declaration of the armed detector whose maximum lies more than 5 min after the peak, and the 60-min windows ending
    at that maximum (same rule as scripts/build_goes_next.py). Also the number of such declarations in the 180 minutes."""
    from build_events import fill_short_gaps
    import build_goes_next as G
    pdet = _pdet()
    row, pre = st["row"].astype(int), int(st["pre"])
    has = np.zeros(n, bool); td = np.full(n, -1, np.int64); tm = np.full(n, -1, np.int64); nd = np.zeros(n, np.int64)
    xb, xa = np.full((n, 60), np.nan), np.full((n, 60), np.nan)
    for j, i in enumerate(row):
        b = st["xrsb"][j].astype(float)
        later = [q for q in pdet.detect_all(b, G.K, G.THR, rise_factor=G.RISE) if q["t_max"] > pre + G.TOL]
        nd[i] = len(later)
        r = G.next_declared(b, pre, pdet)
        if r is None:
            continue
        has[i], td[i], tm[i] = True, r[0] - pre, r[1] - pre
        for arr, key in ((xb, "xrsb"), (xa, "xrsa")):
            w = fill_short_gaps(st[key][j, r[1] - 59:r[1] + 1].astype(float), max_gap)
            arr[i] = np.where(np.isfinite(w) & (w > 0), w, np.nan)
    return has, td, tm, xb, xa, nd


def cmd_harm(a) -> int:
    d = dict(np.load(a.events, allow_pickle=False))
    if "goes_sat" not in d:
        raise SystemExit("ERROR: the events file has no goes_sat array")
    old = legacy(d["goes_sat"])
    for key, f in (("X_goes_b", SCALE_B), ("X_goes_a", SCALE_A), ("bg_goes_b_24h", SCALE_B)):
        v = d[key].astype(np.float64); v[old] = v[old] * f; d[key] = v
    if Path(a.out).resolve() == Path(a.events).resolve():
        raise SystemExit("ERROR: --out must differ from --events")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **d)
    print(f"written: {a.out}  ({len(old)} events; GOES 8-15: {int(old.sum())} scaled by {SCALE_B} (XRS-B, 24-h background) and "
          f"{SCALE_A} (XRS-A); GOES-R: {int((np.asarray(d['goes_sat']) >= 16).sum())} unchanged)")
    return 0


def merge_events(E: dict, F: dict):
    """Dataset rows followed by the forward rows; the forward rows fail the isolation rule and are never test rows.
    Returns the merged arrays and the isolation flags of the sources (kept for the row table)."""
    nE, nF = len(E["event_id"]), len(F["event_id"])
    missing = sorted(set(E) - set(F))
    if missing:
        raise SystemExit(f"ERROR: the forward file lacks the arrays {missing}")
    if set(E["event_id"].astype(str)) & set(F["event_id"].astype(str)):
        raise SystemExit("ERROR: the dataset and the forward file share event ids")
    M = {}
    for k in E:
        e, f = E[k], F[k]
        if e.ndim == 0:
            M[k] = e; continue
        M[k] = np.concatenate([e.astype(str), f.astype(str)]) if e.dtype.kind in "USO" else np.concatenate([e, f.astype(e.dtype)])
    sel_orig = M["selected"].astype(bool).copy()
    M["selected"] = np.concatenate([E["selected"].astype(bool), np.zeros(nF, bool)])
    M["is_test"] = np.concatenate([E["is_test"].astype(bool), np.zeros(nF, bool)])
    M["test_k"] = np.concatenate([E["test_k"].astype(np.int64), -np.ones(nF, np.int64)])
    M["row"] = np.concatenate([E["row"].astype(np.int64), FWD_ROW0 + np.arange(nF, dtype=np.int64)])
    return M, sel_orig


def _row_table(E, M, sel_orig, nE, nF) -> dict:
    return dict(merged_row=np.arange(nE + nF), src=np.r_[np.zeros(nE, int), np.ones(nF, int)], src_row=np.r_[np.arange(nE), np.arange(nF)],
                event_id=M["event_id"].astype(str), selected=sel_orig, is_test=np.r_[E["is_test"].astype(bool), np.zeros(nF, bool)],
                goes_sat=M["goes_sat"].astype(int), cls=M["cls"].astype(str), peak=M["peak"].astype(str))


def cmd_append(a) -> int:
    E, F = dict(np.load(a.events, allow_pickle=False)), dict(np.load(a.forward, allow_pickle=False))
    nE, nF = len(E["event_id"]), len(F["event_id"])
    M, sel_orig = merge_events(E, F)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True); t = a.tag
    if (out / f"x_events_merged{t}.npz").resolve() == Path(a.events).resolve():
        raise SystemExit("ERROR: the output would overwrite --events")
    np.savez_compressed(out / f"x_events_merged{t}.npz", **M)
    pd.DataFrame(_row_table(E, M, sel_orig, nE, nF)).to_csv(out / f"x_merged_rows{t}.csv", index=False)
    print(f"written: {out}/x_events_merged{t}.npz and x_merged_rows{t}.csv  ({nE} dataset + {nF} forward rows; "
          f"selected {int(M['selected'].sum())}, test {int(M['is_test'].sum())} - as in the dataset)")
    return 0


def cmd_merged(a) -> int:
    E, F = dict(np.load(a.events, allow_pickle=False)), dict(np.load(a.forward, allow_pickle=False))
    nE, nF = len(E["event_id"]), len(F["event_id"])
    M, sel_orig = merge_events(E, F)                              # 1. the merged events file
    stE, stF = np.load(a.streams, allow_pickle=False), np.load(a.fwd_streams, allow_pickle=False)
    w1, w2 = _check_streams(stE, E), _check_streams(stF, F)
    print(f"streams vs input windows: max |dlog10| dataset {w1:.2e}, forward {w2:.2e}")
    # 2. post-peak minutes and next-declaration windows of all rows (detector on the unscaled streams)
    pbE, paE = post_minutes(stE, nE, a.n_post); pbF, paF = post_minutes(stF, nF, a.n_post)
    hE, tdE, tmE, xbE, xaE, ndE = next_windows(stE, nE); hF, tdF, tmF, xbF, xaF, ndF = next_windows(stF, nF)
    for path, keys, mine in ((a.check_post, ("xrsb_post", "xrsa_post"), (pbE, paE)), (a.check_next, ("xrsb_next", "xrsa_next"), (xbE, xaE))):
        if path and Path(path).exists():                      # the dataset part must equal the files of the earlier runs
            g = np.load(path, allow_pickle=False)
            for key, v in zip(keys, mine):
                ref = g[key].astype(float); k = min(ref.shape[1], v.shape[1])
                same = np.array_equal(np.isfinite(ref[:, :k]), np.isfinite(v[:, :k])) and np.allclose(ref[:, :k], v[:, :k], rtol=1e-12, equal_nan=True)
                print(f"check {Path(path).name}:{key} (first {k} columns): {'identical' if same else 'DIFFERENT'}")
                if not same:
                    raise SystemExit("ERROR: the rebuilt dataset part differs from the existing file")
            if "t_decl" in g.files and not (np.array_equal(g["t_decl"], tdE) and np.array_equal(g["t_max"], tmE)):
                raise SystemExit("ERROR: the next declarations of the dataset differ from the existing file")
    pb, pa = np.concatenate([pbE, pbF]), np.concatenate([paE, paF])
    xb, xa = np.concatenate([xbE, xbF]), np.concatenate([xaE, xaF])
    if a.harmonize:                                           # X3 'scale': GOES 8-15 values on the GOES-R scale
        old = legacy(M["goes_sat"])
        for arr, f in ((pb, SCALE_B), (pa, SCALE_A), (xb, SCALE_B), (xa, SCALE_A)):
            arr[old] *= f
        for key, f in (("X_goes_b", SCALE_B), ("X_goes_a", SCALE_A), ("bg_goes_b_24h", SCALE_B)):
            v = M[key].astype(np.float64); v[old] = v[old] * f; M[key] = v
        print(f"harmonized: {int(old.sum())} rows of GOES 8-15 scaled")
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True); t = a.tag
    eid = M["event_id"].astype(str)
    np.savez_compressed(out / f"x_events_merged{t}.npz", **M)
    np.savez_compressed(out / f"x_goes_post_merged{t}.npz", xrsb_post=pb, xrsa_post=pa, n_post=np.int64(a.n_post), event_id=eid)
    np.savez_compressed(out / f"x_goes_next_merged{t}.npz", has_next=np.concatenate([hE, hF]), t_decl=np.concatenate([tdE, tdF]),
                        t_max=np.concatenate([tmE, tmF]), xrsb_next=xb, xrsa_next=xa, event_id=eid)
    pd.DataFrame(dict(_row_table(E, M, sel_orig, nE, nF), has_next=np.r_[hE, hF], t_decl=np.r_[tdE, tdF],
                      t_max=np.r_[tmE, tmF], n_later_declarations=np.r_[ndE, ndF])).to_csv(out / f"x_merged_rows{t}.csv", index=False)
    okp = np.isfinite(pb).all(1)
    print(f"written: {out}/x_events_merged{t}.npz and companions  ({nE} dataset + {nF} forward rows; post minutes 1..{a.n_post} "
          f"complete: {int(okp[:nE].sum())} + {int(okp[nE:].sum())}; next declaration: {int(hE.sum())} + {int(hF.sum())}; "
          f"more than one later declaration: {int((ndE > 1).sum())} + {int((ndF > 1).sum())})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("harm"); h.add_argument("--events", required=True); h.add_argument("--out", required=True)
    m = sub.add_parser("merged")
    m.add_argument("--events", required=True); m.add_argument("--forward", required=True)
    m.add_argument("--streams", required=True); m.add_argument("--fwd-streams", required=True)
    m.add_argument("--out-dir", required=True); m.add_argument("--tag", default="")
    m.add_argument("--n-post", type=int, default=30); m.add_argument("--harmonize", action="store_true")
    m.add_argument("--check-post", default=None, help="existing events_goes_post.npz of the dataset (must agree)")
    m.add_argument("--check-next", default=None, help="existing events_goes_next.npz of the dataset (must agree)")
    p = sub.add_parser("append")
    p.add_argument("--events", required=True); p.add_argument("--forward", required=True)
    p.add_argument("--out-dir", required=True); p.add_argument("--tag", default="o")
    a = ap.parse_args(argv)
    return {"harm": cmd_harm, "merged": cmd_merged, "append": cmd_append}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
