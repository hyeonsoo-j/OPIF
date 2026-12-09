#!/usr/bin/env python3
"""
v16_style.py - Shared publication styling, TikZ compiler, and verified data hub
for OPIF Paper-1 figures v16 (10 Main + 14 SI = 24 figures, _figure_guide standard).

Design system (01_논문작성/_figure_guide/SKILL.md):
  - Typography   : 100% English Times New Roman + STIX math (pdf.fonttype=42, svg.fonttype='none').
  - Palette      : Orange (#DF7329) = OPIF (Ours / primary proposed);
                   Green (#3C7659)  = Secondary / FISM2 target / nominal budget / variant;
                   Gray (#B0B0B0 / #8A8A8A / #F2F2F2) = Baselines & raw inputs.
  - Multi-channel: Color + hatch + marker + line style + 0.6 pt black borders on every bar/shape.
  - De-boxed     : Top & right spines disabled, legend frame off, borderless white HALO callouts.
  - Hygiene      : allow_pickle=False everywhere; sealed flares (>= 2026-11-01) never scored.
"""
from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from cycler import cycler
import numpy as np
import pandas as pd

# ------------------------------------------------------------------ Paths
V16_SRC = Path(__file__).resolve().parent
FIG_ROOT = V16_SRC.parent                          # 01_논문작성/그림_원본
PAPER_DIR = FIG_ROOT.parent                        # 01_논문작성
PROJ = PAPER_DIR.parent                            # Solar Flare AI
EXP = PROJ / "03_연구_실험" / "repro_Kim2026"
ZENODO_DS = PROJ / "04_코드공개" / "zenodo_dataset"
KIM_ZENODO = PROJ / "03_연구_실험" / "Kim2026_Zenodo"
OPIF_REPO = PROJ / "04_코드공개" / "OPIF"
V14_NUMS = V16_SRC / "fig_numbers_v14.json"
V15_NUMS = V16_SRC / "fig_numbers_v15.json"

if str(OPIF_REPO) not in sys.path:
    sys.path.insert(0, str(OPIF_REPO))

from src.eval.drap import SITE_KOREA, absorption_db, solar_zenith_deg  # noqa: E402

# ------------------------------------------------------------------ Signature 3-Color Palette
ORANGE      = "#DF7329"   # Proposed method (OPIF) / primary highlight
ORANGE_40   = "#F2C7A9"   # Light tint (40%)
ORANGE_20   = "#F9E3D4"   # Pale shading (20%)
ORANGE_DARK = "#C8621A"   # High-contrast text & arrows (>= 4.0:1 on white)

AMBER       = "#FFB703"   # Detected FISM2 defect highlight (Fig 7a, 7d)
AMBER_DARK  = "#9A5B00"   # High-contrast amber text / arrow

ORANGE_MID      = "#EB9254"   # Medium-rich orange (OPIF FCN-z sibling)
OPIF_NOCTX      = "#F5C29B"   # OPIF Without Background (soft apricot-orange)
OPIF_NOCTX_40   = "#FBE3CF"   # Pale apricot tint (FCN-z in P18 None)
OPIF_NOCTX_BD   = "#E59860"   # Crisp matching apricot-orange border on white
OPIF_NOCTX_DARK = "#9E531B"   # High-contrast warm orange-brown text
OPIF_KIM        = "#F0A830"   # OPIF (Kim Setting, FISM2) (warm amber-orange)
OPIF_KIM_BD     = "#DE9218"   # Crisp matching amber-orange border on white
OPIF_KIM_DARK   = "#9A6208"   # High-contrast dark amber-orange text & curve

GREEN       = "#3C7659"   # Solar background indicators (F10.7, 24-h XRS-B)
GREEN_40    = "#B1C8BD"   # Light tint (40%)
GREEN_20    = "#D8E4DE"   # Pale shading (20%)
GREEN_DARK  = "#34604A"   # High-contrast text (>= 7.2:1 on white)

GRAY        = "#B0B0B0"   # Baseline 1 (pair with '//' hatch)
GRAY2       = "#8A8A8A"   # Baseline 2 (pair with dashed/dotted or 'xx'/'..')
GRAY_BG     = "#F2F2F2"   # Soft neutral fill / input window backdrop
GRAY_DARK   = "#333333"   # Dark gray text / raw stream / hatch stroke
INK         = "#181818"   # Primary ink

HALO = dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.88)

SEAL = np.datetime64("2026-11-01T00:00")
ARCHS = ["FCN", "RNN", "LSTM", "GRU", "Transformer"]
BANDS = ["0.1–0.8 nm", "9.0–9.9 nm", "13.0–13.9 nm", "30.0–30.9 nm"]


def apply_pub_style(base_font_pt: float = 8.2):
    """Apply consistent Times New Roman + de-boxed publication rcParams."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "font.size": base_font_pt,
        "axes.titlesize": base_font_pt + 0.5,
        "axes.titleweight": "bold",
        "axes.labelsize": base_font_pt,
        "xtick.labelsize": base_font_pt - 0.7,
        "ytick.labelsize": base_font_pt - 0.7,
        "legend.fontsize": base_font_pt - 1.1,
        "axes.prop_cycle": cycler(color=[ORANGE, GREEN, GRAY, GRAY2]),
        "axes.linewidth": 0.7,
        "axes.edgecolor": "black",
        "axes.axisbelow": True,
        "hatch.linewidth": 0.45,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#E2E2E2",
        "grid.linewidth": 0.5,
        "grid.linestyle": "--",
        "legend.frameon": False,
        "lines.linewidth": 1.65,
        "lines.markeredgecolor": "black",
        "lines.markeredgewidth": 0.55,
        "patch.edgecolor": "black",
        "patch.linewidth": 0.6,
        "patch.force_edgecolor": True,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "axes.labelcolor": INK,
        "text.color": INK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def style_deboxed(ax, grid_axis: str = "y"):
    """Ensure top/right spines are off and subtle dashed grid is applied."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.7)
    ax.spines["bottom"].set_linewidth(0.7)
    if grid_axis == "both":
        ax.grid(True, axis="both", linestyle="--", color="#E2E2E2", linewidth=0.5)
    elif grid_axis in ("x", "y"):
        ax.grid(False, axis="both")
        ax.grid(True, axis=grid_axis, linestyle="--", color="#E2E2E2", linewidth=0.5)
    else:
        ax.grid(False, axis="both")


def panel_title(ax, title: str, pad: float = 5.0, fontsize: float = 8.7):
    ax.set_title(title, loc="center", fontweight="bold", fontsize=fontsize, pad=pad, color=INK)


def row_major(items: list, ncol: int) -> list:
    """Permute items so Matplotlib's column-first legend(ncol=ncol) reads left-to-right row-by-row."""
    n = len(items)
    if ncol <= 1 or n <= ncol:
        return list(items)
    nrows = (n + ncol - 1) // ncol
    out = []
    for c in range(ncol):
        for r in range(nrows):
            idx = r * ncol + c
            if idx < n:
                out.append(items[idx])
    return out


def save_pub_figure(fig, out_dir: Path, stem: str, dpi: int = 300, export_svg: bool = True):
    """Export vector PDF, 300-DPI PNG preview, and editable-text SVG."""
    out = Path(out_dir)
    prev = out / "preview"
    out.mkdir(parents=True, exist_ok=True)
    prev.mkdir(parents=True, exist_ok=True)
    pdf_p = out / f"{stem}.pdf"
    png_p = prev / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_p, dpi=dpi, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    if export_svg:
        svg_p = out / f"{stem}.svg"
        with plt.rc_context({"svg.fonttype": "none"}):
            fig.savefig(svg_p, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[{stem}] saved PDF + 300-DPI PNG" + (" + SVG" if export_svg else ""))
    return pdf_p, png_p


def compile_tikz(tex_path: Path, out_dir: Path, stem: str, dpi: int = 300):
    """Compile a standalone XeLaTeX TikZ figure in $env:TEMP and export PDF + 300-DPI PNG."""
    tex_path = Path(tex_path).resolve()
    style_path = tex_path.parent / "tikz_common_style.tex"
    out = Path(out_dir)
    prev = out / "preview"
    out.mkdir(parents=True, exist_ok=True)
    prev.mkdir(parents=True, exist_ok=True)

    tmp = Path(tempfile.mkdtemp(prefix=f"opif_tikz_{stem}_"))
    try:
        shutil.copy2(style_path, tmp / "tikz_common_style.tex")
        shutil.copy2(tex_path, tmp / f"{stem}.tex")
        res = subprocess.run(
            ["xelatex", "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"],
            cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        )
        if res.returncode != 0:
            raise RuntimeError(f"XeLaTeX failed on {stem}.tex:\n{res.stdout[-2000:]}")
        pdf_src = tmp / f"{stem}.pdf"
        assert pdf_src.exists(), f"Missing compiled PDF: {pdf_src}"
        r_ppm = subprocess.run(
            ["pdftoppm", "-png", "-r", str(dpi), "-singlefile", str(pdf_src), str(tmp / stem)],
            cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        )
        if r_ppm.returncode != 0:
            raise RuntimeError(f"pdftoppm failed on {stem}.pdf:\n{r_ppm.stdout}")
        shutil.copy2(pdf_src, out / f"{stem}.pdf")
        shutil.copy2(tmp / f"{stem}.png", prev / f"{stem}.png")
        print(f"[{stem}] TikZ compiled -> PDF + {dpi}-DPI PNG")
        return out / f"{stem}.pdf", prev / f"{stem}.png"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------ Helper Math & Formatting
def evname(e: str) -> str:
    s, c = str(e).split("_")
    return f"{s[:4]}-{s[4:6]}-{s[6:]} {c}"


def s_sat(sat: np.ndarray) -> np.ndarray:
    s = np.asarray(sat).astype(int)
    return np.where((s > 0) & (s <= 15), 0.7, 1.0)


def ev_mape4(P: np.ndarray, Y: np.ndarray) -> np.ndarray:
    return 100.0 * (np.abs(P - Y) / Y).mean(axis=(1, 2))


def fill_short_gaps(v: np.ndarray, max_gap: int = 5) -> np.ndarray:
    v = np.array(v, dtype=float)
    bad = ~(np.isfinite(v) & (v > 0))
    if not bad.any() or bad.all():
        return v
    v[bad] = np.nan
    i, n = 0, len(v)
    while i < n:
        if not bad[i]:
            i += 1
            continue
        j = i
        while j < n and bad[j]:
            j += 1
        if i > 0 and j < n and j - i <= max_gap:
            v[i:j] = 10.0 ** np.interp(np.arange(i, j), [i - 1, j], np.log10([v[i - 1], v[j]]))
        i = j
    return v


def kst_str(peak_utc: str) -> str:
    return (pd.Timestamp(peak_utc) + pd.Timedelta(hours=9)).strftime("%H:%M")


# ------------------------------------------------------------------ Verified Data Hub
class DataHub:
    """Lazy, read-only accessor for all verified local datasets, archives, and CSV tables."""

    def __init__(self):
        self._ctx_tar: tarfile.TarFile | None = None
        self._old_tar: tarfile.TarFile | None = None
        self._tbl_zip: zipfile.ZipFile | None = None
        self._fwd: dict | None = None
        self._v14_nums: dict | None = None
        self._v15_nums: dict | None = None

    def close(self):
        for attr in ("_ctx_tar", "_old_tar", "_tbl_zip"):
            obj = getattr(self, attr)
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
                setattr(self, attr, None)

    @property
    def v14_nums(self) -> dict:
        if self._v14_nums is None:
            self._v14_nums = json.loads(V14_NUMS.read_text(encoding="utf-8"))
        return self._v14_nums

    @property
    def v15_nums(self) -> dict:
        if self._v15_nums is None:
            self._v15_nums = json.loads(V15_NUMS.read_text(encoding="utf-8"))
        return self._v15_nums

    def zenodo_npz(self, name: str):
        return np.load(ZENODO_DS / name, allow_pickle=False)

    def flare_list(self) -> pd.DataFrame:
        return pd.read_csv(ZENODO_DS / "flare_list.csv")

    def ztable(self, name: str) -> pd.DataFrame:
        """Read a CSV from 04_코드공개/zenodo_dataset/tables.zip."""
        if self._tbl_zip is None:
            self._tbl_zip = zipfile.ZipFile(ZENODO_DS / "tables.zip", "r")
        key = name if name.startswith("tables/") else f"tables/{name}"
        return pd.read_csv(self._tbl_zip.open(key))

    def ctx_csv(self, rel: str) -> pd.DataFrame:
        return pd.read_csv(EXP / "E09_P16_맥락입력_재계산/p16_ctx_analysis_v1" / rel)

    def ctx_npy(self, member: str) -> np.ndarray:
        if self._ctx_tar is None:
            self._ctx_tar = tarfile.open(EXP / "E09_P16_맥락입력_재계산/ctx_results.tar.gz", "r:gz")
        raw = self._ctx_tar.extractfile(member).read()
        return np.load(io.BytesIO(raw), allow_pickle=False)

    def ctx_stack(self, exp_dir: str, model: str, prefix: str = "oofL") -> np.ndarray:
        return np.stack([
            self.ctx_npy(f"results/{exp_dir}/{prefix}_{model}_s{s}.npy").astype(np.float64)
            for s in range(5)
        ])

    def ctx_val_stack(self, exp_dir: str, model: str):
        arrs = []
        idx = None
        for s in range(5):
            z = self.ctx_npy(f"results/{exp_dir}/val_{model}_s{s}.npz")
            key = "pred_log" if "pred_log" in z else "L"
            arrs.append(z[key].astype(np.float64))
            if idx is None:
                idx = z["idx"].astype(int)
        return np.stack(arrs), idx

    def kim_eval_npz(self):
        with zipfile.ZipFile(KIM_ZENODO / "2_evaluation.zip") as zf:
            return np.load(io.BytesIO(zf.read("3_evaluation/all_model_predictions_same_ytrue.npz")), allow_pickle=False)

    def converter_files(self):
        cdir = EXP / "E07_변환기재학습_그림용/converter_refit_v1"
        w = np.load(cdir / "windows_converted.npz", allow_pickle=False)
        s = np.load(cdir / "converter_fcn_seed0.npz", allow_pickle=False)
        lc = pd.read_csv(cdir / "learning_curve.csv")
        summ = json.loads((cdir / "refit_summary.json").read_text(encoding="utf-8"))
        return w, s, lc, summ

    def x_csv(self, rel_under_exp: str) -> pd.DataFrame:
        return pd.read_csv(EXP / rel_under_exp)

    def forward_cache(self) -> dict:
        if self._fwd is not None:
            return self._fwd
        p23 = EXP / "E11_P17-P21_앞날실험/p23_stageA_results.tar.gz"
        with tarfile.open(p23, "r:gz") as tf:
            ef = np.load(io.BytesIO(tf.extractfile("fism2_repro/data/processed/events_forward.npz").read()), allow_pickle=False)
            cat = pd.read_csv(tf.extractfile("fism2_repro/data/processed/flare_catalogue_forward.csv"))
        peaks = np.asarray(ef["peak"].astype(str), dtype="datetime64[m]")
        assert (peaks < SEAL).all(), "Found sealed flare (>= 2026-11-01) in forward archive!"
        Y = ef["Y"].astype(np.float64)
        sel = ef["selected"].astype(bool)
        sat = ef["goes_sat"].astype(int)
        with np.errstate(invalid="ignore", divide="ignore"):
            gap = np.log10(ef["X_fism"].astype(float)[:, -1]) - np.log10(s_sat(sat) * ef["X_goes_b"].astype(float)[:, -1])
        defect = np.isfinite(gap) & (gap < -0.5)
        self._fwd = dict(ef=ef, cat=cat, Y=Y, sel=sel, sat=sat, defect=defect)
        return self._fwd

    def conformal_split_norm(self, Lv: np.ndarray, yv: np.ndarray, Lt: np.ndarray, alpha: float = 0.10):
        """Exact split-conformal normalized residual interval (band × 30-min block)."""
        mv = Lv.mean(0)
        sv = Lv.std(0)
        mt = Lt.mean(0)
        st = Lt.std(0)
        lyv = np.log10(yv)
        n = mv.shape[0]
        lo = np.empty_like(mt)
        hi = np.empty_like(mt)
        k_idx = int(np.ceil((n + 1) * (1.0 - alpha))) - 1
        k_idx = min(max(k_idx, 0), n - 1)
        for b in range(4):
            for blk in range(6):
                sl = slice(blk * 30, (blk + 1) * 30)
                s0 = float(np.median(sv[:, sl, b]))
                res = np.abs(lyv[:, sl, b] - mv[:, sl, b]) / (sv[:, sl, b] + s0)
                # per-flare max or pooled? Wait: check paper1_figures_v6.py conf_norm!
                q = np.sort(res.ravel())[int(np.ceil((res.size + 1) * (1.0 - alpha))) - 1]
                lo[:, sl, b] = mt[:, sl, b] - q * (st[:, sl, b] + s0)
                hi[:, sl, b] = mt[:, sl, b] + q * (st[:, sl, b] + s0)
        return mt, lo, hi


HUB = DataHub()
