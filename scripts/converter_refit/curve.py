"""Learning curve of the converter refit (same fit as refit_converter.py, loss recorded per epoch).

    python curve.py <repo> <events.npz> <out_dir>
"""
import os, sys, json, numpy as np
REPO, EVENTS, OUT = sys.argv[1:4]
sys.path.insert(0, REPO); os.environ["OMP_NUM_THREADS"] = "1"
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "refit_converter.py")).read().split("t0 = time.time()")[0].replace('a = ap.parse_args()', 'a = ap.parse_args(["--repo", REPO, "--events", EVENTS, "--out", OUT])'))
import torch
from src.train.trainer import set_seed
c = FCNConverter(seed=0); Xb, Xa, Xf, Xbv, Xav, Xfv = B[tr], A[tr], F[tr], B[va], A[va], F[va]
c._L = 60; set_seed(0); Z = c._inputs(Xb, Xa); c.mu, c.sd = Z.mean(0), Z.std(0) + 1e-6
net = c._build(60); x = torch.tensor((Z - c.mu) / c.sd); y = torch.tensor(np.log10(Xf) - np.log10(Xb), dtype=torch.float32)
xv = torch.tensor((c._inputs(Xbv, Xav) - c.mu) / c.sd); yv = torch.tensor(np.log10(Xfv) - np.log10(Xbv), dtype=torch.float32)
opt = torch.optim.Adam(net.parameters(), lr=1e-3); g = torch.Generator().manual_seed(0)
best, bad, H = np.inf, 0, []
for ep in range(300):
    net.train(); perm = torch.randperm(len(x), generator=g)
    for i in range(0, len(x), 32):
        idx = perm[i:i + 32]; opt.zero_grad(); loss = ((net(x[idx]) - y[idx]) ** 2).mean(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        vl = ((net(xv) - yv) ** 2).mean().item(); tl = ((net(x) - y) ** 2).mean().item()
    H.append((ep + 1, tl, vl))
    if vl < best - 1e-9: best, bad, bep = vl, 0, ep + 1
    else:
        bad += 1
        if bad >= 30: break
H = np.array(H); np.savetxt(os.path.join(OUT, "learning_curve.csv"), H, delimiter=",", header="epoch,train_mse,val_mse", comments="", fmt="%.8g")
print(len(H), bep, best, np.sqrt(best), json.load(open(os.path.join(OUT, "refit_summary.json")))["best_val_mse"])
