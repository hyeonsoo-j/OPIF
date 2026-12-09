"""Refit the GOES -> FISM2 0.1-0.8 nm FCN converter on CPU exactly as src/data/pool.py does for FISM_INPUT=goes_convnn
(issued at the peak, same train/val rule, FCNConverter seed 0), for the paper figures only (2026-11-27).
Saves the weights, the standardisation, and the GOES / converted / FISM2 windows of every usable flare.

    python refit_converter.py --repo <OPIF code> --events data/processed/events_latis.npz --out <dir>
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True); ap.add_argument("--events", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
sys.path.insert(0, a.repo)
os.environ.setdefault("OMP_NUM_THREADS", "1")
from src.models.converter import FCNConverter, LinearConverter
from src.data.pool import load_test96

d = np.load(a.events, allow_pickle=False)
_, _, ev96 = load_test96()
eid = d["event_id"].astype(str)
is_test = d["is_test"] if "is_test" in d.files else np.isin(eid, ev96)
peak = pd.to_datetime(d["peak"].astype(str))
B, A, F = (d[k].astype(np.float64) for k in ("X_goes_b", "X_goes_a", "X_fism"))
x0 = B
y_ok = np.all(np.isfinite(d["Y"]) & (d["Y"] > 0), axis=(1, 2))
valid0 = np.all(np.isfinite(x0) & (x0 > 0), axis=1) & y_ok
valid_c = np.all(np.isfinite(B) & (B > 0), axis=1) & np.all(np.isfinite(F) & (F > 0), axis=1)
valid_c0 = valid0 & np.all(np.isfinite(F) & (F > 0), axis=1)
rest_c = np.where(d["selected"] & ~is_test & ~np.isin(eid, ev96) & valid_c0)[0]
rest_c = rest_c[np.argsort(peak.values[rest_c], kind="stable")]
tr, va = [], []
for c in ("M", "X"):
    oc = [i for i in rest_c if str(d["cls"][i]).startswith(c)]
    for j, i in enumerate(oc):
        (va if j % 9 == 8 else tr).append(i)
tr, va = [i for i in tr if valid_c[i]], [i for i in va if valid_c[i]]
t0 = time.time()
cv = FCNConverter(seed=0)._fit_inproc(B[tr], A[tr], F[tr], B[va], A[va], F[va])
dt = time.time() - t0
lin = LinearConverter().fit(B[tr], A[tr], F[tr])
ok = np.all(np.isfinite(B) & (B > 0), axis=1)
LC = np.full_like(B, np.nan); LL = np.full_like(B, np.nan)
LC[ok] = cv.predict_log(B[ok], A[ok]); LL[ok] = lin.predict_log(B[ok], A[ok])
rm = lambda r: float(np.sqrt(np.mean(r ** 2)))
lf = np.log10(F)
res = dict(n_train=len(tr), n_val=len(va), epochs_run=cv.fit_info["epochs_run"], best_val_mse=cv.fit_info["best_val_mse"],
           fit_seconds_cpu=round(dt, 1), torch_threads=os.environ.get("OMP_NUM_THREADS"),
           rmse_val_fcn=rm(LC[va] - lf[va]), rmse_val_linear=rm(LL[va] - lf[va]), rmse_val_raw=rm(np.log10(B[va]) - lf[va]),
           n_weights=int(sum(v.size for v in cv._state_np.values())))
te = np.where(is_test & valid_c)[0]
res.update(n_test=len(te), rmse_test_fcn=rm(LC[te] - lf[te]), rmse_test_linear=rm(LL[te] - lf[te]), rmse_test_raw=rm(np.log10(B[te]) - lf[te]))
# timing of one conversion (forward pass, NumPy) for the operational argument
t0 = time.perf_counter(); [cv.predict_log(B[va[:1]], A[va[:1]]) for _ in range(200)]; res["ms_per_conversion"] = (time.perf_counter() - t0) / 200 * 1e3
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out / "converter_fcn_seed0.npz", mu=cv.mu, sd=cv.sd, **{k.replace(".", "_"): v for k, v in cv._state_np.items()})
role = np.full(len(eid), "", dtype=object); role[tr] = "train"; role[va] = "val"; role[te] = "test"
rows = np.where(valid_c)[0]
np.savez_compressed(out / "windows_converted.npz", row=rows, event_id=eid[rows], peak=d["peak"].astype(str)[rows], cls=d["cls"].astype(str)[rows],
                    role=role[rows].astype(str), logB=np.log10(B[rows]), logA=np.log10(np.where(A[rows] > 0, A[rows], np.nan)),
                    logF=lf[rows], logC_fcn=LC[rows], logC_lin=LL[rows])
json.dump(res, open(out / "refit_summary.json", "w"), indent=1)
print(json.dumps(res, indent=1))
