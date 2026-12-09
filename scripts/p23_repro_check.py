"""Paper-1 P17 (decisions.md 2026-11-30): do the retrained models with forward rows reproduce the earlier predictions?
Compares oof_ (Zenodo test) and oofL_ (rebuilt test) of a new results folder with a reference folder, per model and seed
(log10 predictions; 0 = identical). The pre-registered criterion (seed-mean MAPE4 within 0.01 pt) is computed in the analysis.

    python scripts/p23_repro_check.py --pair NEW_DIR=REF_DIR [--pair ...] --out run_logs/p23_repro_check.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", action="append", default=[], help="NEW_DIR=REF_DIR")
    ap.add_argument("--models", default="GRU-z,FCN-z")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rows = []
    for pr in a.pair:
        new, ref = (Path(x) for x in pr.split("=", 1))
        for m in a.models.split(","):
            for s in a.seeds.split(","):
                for kind in ("oof", "oofL"):
                    fn, fr = new / f"{kind}_{m}_s{s}.npy", ref / f"{kind}_{m}_s{s}.npy"
                    r = dict(new=f"{new.parent.parent.name}/{new.name}", ref=f"{ref.parent.parent.name}/{ref.name}", model=m, seed=int(s), kind=kind)
                    if not (fn.exists() and fr.exists()):
                        r.update(status="missing " + ("new" if not fn.exists() else "ref"))
                    else:
                        x, y = np.load(fn).astype(float), np.load(fr).astype(float)
                        ok = np.isfinite(x) & np.isfinite(y)
                        dd = np.abs(x - y)[ok]
                        r.update(status="ok", n=int(ok.sum()), max_abs_dlog=float(dd.max()) if dd.size else np.nan,
                                 median_abs_dlog=float(np.median(dd)) if dd.size else np.nan,
                                 identical=bool(dd.size and dd.max() < 1e-6))
                    rows.append(r)
    df = pd.DataFrame(rows)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(a.out, index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        g = df[df.status == "ok"].groupby(["new", "ref", "kind"]).agg(n=("seed", "size"), identical=("identical", "sum"),
                                                                       max_abs_dlog=("max_abs_dlog", "max"))
        print(g.to_string())
        miss = df[df.status != "ok"]
        if len(miss):
            print(f"{len(miss)} comparisons not made:"); print(miss[["new", "ref", "model", "seed", "kind", "status"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
