#!/usr/bin/env python3
"""
draw_tgrs_plots_v1.py - Generates all 16 IEEE TGRS main-text figures (v13):
  - 7 TikZ diagrams (tikz/*.tex, compiled via XeLaTeX):
      fig01a_ionosphere_v4      (Fig. 1, Sec I)
      fig01b_timeline_v4        (Fig. 2, Sec I)
      fig03_overview_arch_v10   (Fig. 4, Sec III-A, two-column)
      fig04_issue_method_v6     (Fig. 5, Sec III-B)
      fig_m32_converter         (Fig. 6, Sec III-B)
      fig_m33_sla_v9            (Fig. 7, Sec III-C)
      fig_m34_model_v7          (Fig. 8, Sec III-D)
  - 9 Native One-Column Matplotlib figures (figsize width = 3.48 in, 1:1 print scale):
      fig02_motivation_hero_v4   (Fig. 3,  Sec I)
      fig05_vs_authors_v3        (Fig. 9,  Sec IV-B)
      fig06a_converter_nonlinear (Fig. 10, Sec IV-C, 2x1)
      fig06b_sla_ablation_v2     (Fig. 11, Sec IV-D, 1x1)
      fig09_detector_audit       (Fig. 12, Sec IV-E, 2x1)
      fig10_reissue              (Fig. 13, Sec IV-E, 1x1)
      fig11_consecutive_v2       (Fig. 14, Sec IV-F, 1x1)
      fig07_forward_acc          (Fig. 15, Sec IV-G, 2x1)
      fig12_obs_xray             (Fig. 16, Sec IV-H, 1x1)

Visual grammar (docs/figure_style.md + v16_style.py):
  - Monochrome (Black/Gray): Observed waveforms, FISM2 target, Kim et al. (2026) baselines (fine '//' hatch), 5-seed ensemble cards
  - Green (#3C7659 / #8CC5A6 / #2E6B4E): Solar Level Anchor (F10.7 + 24-h GOES XRS-B median)
  - Orange (#DF7329): Proposed OPIF converter, forecasts, and operational issue/reissue/replace rules
  - Amber (#F0A830 / #FFB703): OPIF (Kim Setting, FISM2) reference & detected FISM2 defect highlights (Fig. 15a)
"""
from __future__ import annotations

import io
import json
import sys
import tarfile
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
FIG_ROOT = SRC_DIR.parent
V16_SRC = FIG_ROOT / "v16_src"
if str(V16_SRC) not in sys.path:
    sys.path.insert(0, str(V16_SRC))

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd

from v16_style import (
    AMBER, AMBER_DARK, ARCHS, EXP, GRAY, GRAY2, GRAY_BG, GRAY_DARK, GREEN,
    GREEN_20, GREEN_40, GREEN_DARK, HALO, HUB, INK, OPIF_KIM, OPIF_KIM_BD, OPIF_KIM_DARK,
    OPIF_NOCTX, OPIF_NOCTX_40, OPIF_NOCTX_BD, OPIF_NOCTX_DARK,
    ORANGE, ORANGE_20, ORANGE_40, ORANGE_DARK, ORANGE_MID,
    apply_pub_style, compile_tikz, evname, panel_title, row_major,
    save_pub_figure, style_deboxed,
)

W1 = 3.48  # Native IEEE TGRS single-column width (inches)
BASE_PT = 7.6
TITLE_PT = 8.0
NUM_TGRS: dict = {}


# ================================================================== TikZ Figures (01, 03, 04)
def build_tikz_figs(out: Path, targets: set[str] | None = None):
    tdir = SRC_DIR / "tikz"
    for stem in (
        "fig01a_ionosphere_v4",
        "fig01b_timeline_v4",
        "fig03_overview_arch_v10",
        "fig04_issue_method_v6",
        "fig_m32_converter",
        "fig_m33_sla_v9",
        "fig_m34_model_v7",
    ):
        if targets is None or any(stem.startswith(t) for t in targets):
            compile_tikz(tdir / f"{stem}.tex", out, stem, dpi=300)


# ================================================================== Fig 02: Motivation Hero (Sec I, 2x1)
def draw_fig02_motivation_hero(out: Path):
    apply_pub_style(BASE_PT)
    fwd = HUB.forward_cache()
    df1c = HUB.x_csv("E16_EUV수준비교_X6L/x29_tables/results_x29/x1c_realtime_cost.csv")
    df1 = HUB.x_csv("E12_추가실험_X1-X5/x25_tables/results_x24/x1_paper_goes.csv")
    df18 = HUB.x_csv("E11_P17-P21_앞날실험/p23_stageB_analysis_v1/p23_stageB_p18.csv")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(W1, 3.45), gridspec_kw={"height_ratios": [1.05, 1.0]})

    # (a) Post-peak decay trajectories across 886 non-defect isolated Cycle-25 flares (no callouts/arrows)
    Y0 = fwd["Y"][:, :, 0]
    cat = fwd["cat"]
    ok_mask = fwd["sel"] & ~fwd["defect"] & np.all(np.isfinite(Y0) & (Y0 > 0), axis=1)
    pk = Y0[ok_mask, 0]
    half = Y0[ok_mask] <= 0.5 * pk[:, None]
    th = np.where(half.any(1), half.argmax(1), 195.0).astype(float)
    never = ~half.any(1)
    m12 = (pk >= 1e-5) & (pk < 2e-5)
    p10, p50, p90 = [float(np.percentile(th[m12], q)) for q in (10, 50, 90)]

    t_dec = np.arange(121)
    norm_all = Y0[ok_mask, :121] / pk[:, None]
    q10_c = np.percentile(norm_all, 10, axis=0)
    q50_c = np.percentile(norm_all, 50, axis=0)
    q90_c = np.percentile(norm_all, 90, axis=0)

    ev_ids = cat["event_id"].astype(str).values if "event_id" in cat.columns else np.array([""] * len(cat))
    i_fast = int(np.where(ev_ids == "20230530_M1.4")[0][0]) if "20230530_M1.4" in ev_ids else int(np.where(ok_mask)[0][0])
    i_slow = int(np.where(ev_ids == "20231101_M1.4")[0][0]) if "20231101_M1.4" in ev_ids else int(np.where(ok_mask)[0][-1])
    y_fast = Y0[i_fast, :121] / Y0[i_fast, 0]
    y_slow = Y0[i_slow, :121] / Y0[i_slow, 0]

    ax1.fill_between(t_dec, q10_c, q90_c, color="#EAEAEA", alpha=0.82, lw=0, zorder=1,
                     label=f"10–90% range ({int(ok_mask.sum())} flares)")
    ax1.plot(t_dec, y_slow, "--", color="#2B2B2B", lw=1.55, zorder=4,
             label="Slow M1.4 (2023-11-01, 66 min)")
    ax1.plot(t_dec, q50_c, "-", color=INK, lw=1.85, zorder=3,
             label=f"Median (half in {p50:.0f} min)")
    ax1.plot(t_dec, y_fast, "--", color="#7F7F7F", lw=1.55, zorder=4,
             label="Fast M1.4 (2023-05-30, 4 min)")

    ax1.axhline(0.5, color="black", lw=0.75, ls=":", zorder=2)

    ax1.set(xlim=(0, 120), ylim=(0.0, 1.08),
            xlabel="Minutes After Flare Peak",
            ylabel="Normalized X-Ray Flux ($F / F_{\\mathrm{peak}}$)")
    ax1.set_xticks([0, 20, 40, 60, 80, 100, 120])
    ax1.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    style_deboxed(ax1, "both")
    h1, l1 = ax1.get_legend_handles_labels()
    ax1.legend([h1[1], h1[2], h1[3], h1[0]], [l1[1], l1[2], l1[3], l1[0]],
               loc="upper right", fontsize=5.6, handlelength=1.55, borderaxespad=0.12)
    panel_title(ax1, "(a) Same Peak, 12$\\times$ Decay Spread (886 Flares)", fontsize=TITLE_PT)

    # (b) GOES Input Penalty & OPIF Recovery (Test 95 & Forward 905, GRU / GRU-z)
    def _val_1c(set_s, col):
        return float(df1c[(df1c["model"] == "GRU") & (df1c["set"] == set_s)].iloc[0][col])

    def _val_noctx(set_s):
        return float(df18[(df18["model"] == "GRU-z") & (df18["set"] == set_s) & df18["comparison"].str.startswith("before context")].iloc[0]["a"])

    r_op = df1[(df1["model"] == "GRU-z") & df1["comparison"].str.startswith("OPIF: seed-mean")].iloc[0]

    v_fism  = [_val_1c("rebuilt test (95)", "b"), _val_1c("forward isolated (905)", "b")]
    v_goes  = [_val_1c("rebuilt test (95)", "a"), _val_1c("forward isolated (905)", "a")]
    v_noctx = [_val_noctx("rebuilt test (95)"),   _val_noctx("forward isolated (905)")]
    v_opif  = [float(r_op["b"]), float(r_op["a"])]

    x = np.arange(2)
    bw = 0.19
    b_fism = ax2.bar(x - 1.5 * bw, v_fism, bw, color=GRAY_BG, hatch="//", edgecolor="black", lw=0.6,
                     label="Kim Net (FISM2)")
    b_goes = ax2.bar(x - 0.5 * bw, v_goes, bw, color=GRAY, hatch="//", edgecolor="black", lw=0.6,
                     label="Kim Net (GOES)")
    b_noct = ax2.bar(x + 0.5 * bw, v_noctx, bw, color=OPIF_NOCTX, edgecolor="black", lw=0.6,
                     label="OPIF Without SLA")
    b_opif = ax2.bar(x + 1.5 * bw, v_opif, bw, color=ORANGE, edgecolor="black", lw=0.65,
                     label="OPIF (GOES + SLA)")

    for bars, vals, col, bold in [
        (b_fism, v_fism, GRAY_DARK, False),
        (b_goes, v_goes, INK, True),
        (b_noct, v_noctx, OPIF_NOCTX_DARK, False),
        (b_opif, v_opif, ORANGE_DARK, True),
    ]:
        for r, v in zip(bars, vals):
            ax2.text(r.get_x() + r.get_width() / 2, v + 0.35, f"{v:.1f}",
                     ha="center", va="bottom", fontsize=6.5, color=col,
                     fontweight="bold" if bold else "normal")

    ax2.set_xticks(x)
    ax2.set_xticklabels(["Test Flares\n(95, 2003–2023)", "New Cycle-25 Flares\n(905, 2023–2026)"])
    ax2.set(ylim=(0, 29.8), ylabel="$\\mathrm{MAPE}_4$ (%)")
    style_deboxed(ax2, "y")
    h2, l2 = ax2.get_legend_handles_labels()
    ax2.legend(row_major(h2, 2), row_major(l2, 2),
               loc="upper left", ncol=2, fontsize=5.2, columnspacing=0.60, handlelength=1.2, borderaxespad=0.12)
    panel_title(ax2, "(b) GOES Input Penalty & OPIF Recovery", fontsize=TITLE_PT)

    fig.tight_layout(h_pad=1.0)
    NUM_TGRS["fig02_motivation_hero"] = dict(
        n_decay=int(ok_mask.sum()), n_never=int(never.sum()), m12_p10_p50_p90=[p10, p50, p90],
        fism=v_fism, goes=v_goes, noctx=v_noctx, opif=v_opif,
    )
    save_pub_figure(fig, out, "fig02_motivation_hero")


# ================================================================== Fig 02 v4: Post-Peak Decay Spread Only (Sec I, 1x1, title-free)
def draw_fig02_motivation_hero_v4(out: Path):
    apply_pub_style(BASE_PT)
    fwd = HUB.forward_cache()

    fig, ax1 = plt.subplots(1, 1, figsize=(W1, 1.98))

    Y0 = fwd["Y"][:, :, 0]
    cat = fwd["cat"]
    ok_mask = fwd["sel"] & ~fwd["defect"] & np.all(np.isfinite(Y0) & (Y0 > 0), axis=1)
    pk = Y0[ok_mask, 0]
    half = Y0[ok_mask] <= 0.5 * pk[:, None]
    th = np.where(half.any(1), half.argmax(1), 195.0).astype(float)
    never = ~half.any(1)
    m12 = (pk >= 1e-5) & (pk < 2e-5)
    p10, p50, p90 = [float(np.percentile(th[m12], q)) for q in (10, 50, 90)]

    t_dec = np.arange(121)
    norm_all = Y0[ok_mask, :121] / pk[:, None]
    q10_c = np.percentile(norm_all, 10, axis=0)
    q50_c = np.percentile(norm_all, 50, axis=0)
    q90_c = np.percentile(norm_all, 90, axis=0)

    ev_ids = cat["event_id"].astype(str).values if "event_id" in cat.columns else np.array([""] * len(cat))
    i_fast = int(np.where(ev_ids == "20230530_M1.4")[0][0]) if "20230530_M1.4" in ev_ids else int(np.where(ok_mask)[0][0])
    i_slow = int(np.where(ev_ids == "20231101_M1.4")[0][0]) if "20231101_M1.4" in ev_ids else int(np.where(ok_mask)[0][-1])
    y_fast = Y0[i_fast, :121] / Y0[i_fast, 0]
    y_slow = Y0[i_slow, :121] / Y0[i_slow, 0]

    ax1.fill_between(t_dec, q10_c, q90_c, color="#EAEAEA", alpha=0.82, lw=0, zorder=1,
                     label=f"10–90% range ({int(ok_mask.sum())} flares)")
    ax1.plot(t_dec, y_slow, "--", color="#2B2B2B", lw=1.55, zorder=4,
             label="Slow M1.4 (2023-11-01, 66 min)")
    ax1.plot(t_dec, q50_c, "-", color=INK, lw=1.85, zorder=3,
             label=f"Median (half in {p50:.0f} min)")
    ax1.plot(t_dec, y_fast, "--", color="#7F7F7F", lw=1.55, zorder=4,
             label="Fast M1.4 (2023-05-30, 4 min)")

    ax1.axhline(0.5, color="black", lw=0.75, ls=":", zorder=2)

    ax1.set(xlim=(0, 120), ylim=(0.0, 1.08),
            xlabel="Minutes After Flare Peak",
            ylabel="Normalized X-Ray Flux ($F / F_{\\mathrm{peak}}$)")
    ax1.set_xticks([0, 20, 40, 60, 80, 100, 120])
    ax1.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    style_deboxed(ax1, "both")
    h1, l1 = ax1.get_legend_handles_labels()
    ax1.legend([h1[1], h1[2], h1[3], h1[0]], [l1[1], l1[2], l1[3], l1[0]],
               loc="upper right", fontsize=6.1, handlelength=1.55, borderaxespad=0.18)

    fig.tight_layout()
    NUM_TGRS["fig02_motivation_hero_v4"] = dict(
        n_decay=int(ok_mask.sum()), n_never=int(never.sum()), m12_p10_p50_p90=[p10, p50, p90],
    )
    save_pub_figure(fig, out, "fig02_motivation_hero_v4")


# ================================================================== Fig 05: Five Architectures vs Kim et al. (Sec IV-B, 2x1)
def draw_fig05_vs_authors(out: Path):
    apply_pub_style(BASE_PT)
    df1c = HUB.x_csv("E16_EUV수준비교_X6L/x29_tables/results_x29/x1c_realtime_cost.csv")
    df10 = HUB.x_csv("E13_추가실험_X8-X10/x26_tables/results_x26/x10_attribution.csv")
    df1 = HUB.x_csv("E12_추가실험_X1-X5/x25_tables/results_x24/x1_paper_goes.csv")
    v14 = HUB.v14_nums["fig07a"]

    f_fism, f_goes, f_gctx = [], [], []
    for a in ARCHS:
        r1 = df1c[(df1c["model"] == a) & (df1c["set"] == "forward isolated (905)")].iloc[0]
        r2 = df10[(df10["model"] == a) & (df10["set"] == "forward isolated (905)")].iloc[0]
        f_fism.append(float(r1["b"]))
        f_goes.append(float(r1["a"]))
        f_gctx.append(float(r2["a"]))
    op_fwd_gru = float(df1[(df1["model"] == "GRU-z") & df1["comparison"].str.startswith("OPIF: seed-mean")].iloc[0]["a"])
    op_fwd_fcn = float(df1[(df1["model"] == "FCN-z") & df1["comparison"].str.startswith("OPIF: seed-mean")].iloc[0]["a"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(W1, 3.55), gridspec_kw={"height_ratios": [1.04, 1.0]})
    short_arch = ["FCN", "RNN", "LSTM", "GRU", "Trans."]
    x = np.arange(len(ARCHS))

    # (a) Forward 905 GOES input cost across 5 Kim benchmark nets + OPIF
    bw = 0.34
    ax1.bar(x - bw / 2, f_fism, bw * 0.92, color=GRAY_BG, hatch="//", edgecolor="black", lw=0.6)
    ax1.bar(x + bw / 2, f_goes, bw * 0.92, color=GRAY, hatch="//", edgecolor="black", lw=0.6)
    x_op = 5.38
    ax1.plot([4.66, 4.66], [0, 23.0], color=GRAY2, lw=0.75, ls=":")
    ax1.bar(x_op - 0.21, op_fwd_gru, 0.34, color=ORANGE, edgecolor="black", lw=0.65)
    ax1.bar(x_op + 0.21, op_fwd_fcn, 0.34, color=ORANGE_40, edgecolor="black", lw=0.65)
    ax1.axhline(op_fwd_gru, color=ORANGE_DARK, lw=0.90, ls="--", alpha=0.75, zorder=2)

    for i in range(len(ARCHS)):
        ax1.text(i - bw / 2, f_fism[i] + 0.35, f"{f_fism[i]:.1f}", ha="center", va="bottom",
                 fontsize=5.5, color=GRAY_DARK)
        ax1.text(i + bw / 2, f_goes[i] + 0.35, f"{f_goes[i]:.1f}", ha="center", va="bottom",
                 fontsize=5.7, fontweight="bold", color=INK)
    ax1.text(x_op - 0.21, op_fwd_gru + 0.40, f"{op_fwd_gru:.1f}", ha="center", va="bottom",
             fontsize=5.7, fontweight="bold", color=ORANGE_DARK)
    ax1.text(x_op + 0.21, op_fwd_fcn + 0.40, f"{op_fwd_fcn:.1f}", ha="center", va="bottom",
             fontsize=5.6, fontweight="bold", color=ORANGE_DARK)

    ax1.set_xticks(list(x) + [x_op])
    ax1.set_xticklabels(short_arch + ["OPIF\n(GRU / FCN)"], fontsize=6.0)
    ax1.set(xlim=(-0.55, 6.12), ylim=(0, 27.6), ylabel="$\\mathrm{MAPE}_4$ (%)")
    style_deboxed(ax1, "y")
    hh1 = [
        Patch(facecolor=GRAY_BG, hatch="//", edgecolor="black", lw=0.6, label="Kim Net (FISM2)"),
        Patch(facecolor=GRAY, hatch="//", edgecolor="black", lw=0.6, label="Kim Net (GOES)"),
        Patch(facecolor=ORANGE, edgecolor="black", lw=0.6, label="OPIF (GRU-z / FCN-z)"),
    ]
    ax1.legend(handles=hh1, loc="upper center", ncol=3, fontsize=5.1, columnspacing=0.60, handlelength=1.15, borderaxespad=0.08)
    panel_title(ax1, "(a) GOES Input Cost Across 5 Models (905 Flares)", fontsize=TITLE_PT)

    # (b) 5-Seed ensembles vs Kim et al. predictions on 96 test flares
    bw2 = 0.26
    stages = [
        ("kim",         "Kim et al. (FISM2)",       GRAY,       "//",  INK, False),
        ("op_before",   "OPIF Without SLA",  OPIF_NOCTX, None,  OPIF_NOCTX_DARK, False),
        ("operational", "OPIF (GOES + SLA)", ORANGE,     None,  ORANGE_DARK, True),
    ]
    for si, (key, lab, col, hch, tcol, bld) in enumerate(stages):
        vals = [float(v14[a][key]) for a in ARCHS]
        xx = x + (si - 1.0) * bw2
        ax2.bar(xx, vals, bw2 * 0.92, color=col, hatch=hch, edgecolor="black", lw=0.6, label=lab)
        for xi, vi in zip(xx, vals):
            dx = -0.02 if si == 0 else (0.02 if si == 2 else 0.0)
            fs = 5.3 if key == "op_before" else 5.6
            ax2.text(xi + dx, vi + 0.30, f"{vi:.1f}", ha="center", va="bottom", fontsize=fs,
                     color=tcol, fontweight="bold" if bld else "normal")

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_arch)
    ax2.set(ylim=(0, 26.0), ylabel="Ensemble $\\mathrm{MAPE}_4$ (%)")
    style_deboxed(ax2, "y")
    h2, l2 = ax2.get_legend_handles_labels()
    ax2.legend(row_major(h2, 2), row_major(l2, 2),
               loc="upper left", ncol=2, fontsize=5.0, columnspacing=0.55, handlelength=1.15, borderaxespad=0.08)
    panel_title(ax2, "(b) 5-Seed Ensembles vs Kim et al. (96 Test Flares)", fontsize=TITLE_PT)

    fig.tight_layout(h_pad=1.0)
    NUM_TGRS["fig05_vs_authors"] = dict(fwd_fism=f_fism, fwd_goes=f_goes, fwd_gctx=f_gctx,
                                        op_fwd=[op_fwd_gru, op_fwd_fcn])
    save_pub_figure(fig, out, "fig05_vs_authors")


# ================================================================== Fig 06: P18 Solar Background Ablation (Sec IV-C, 1x1)
def draw_fig06_converter_eval(out: Path):
    apply_pub_style(BASE_PT)
    p18 = HUB.x_csv("E11_P17-P21_앞날실험/p23_stageB_analysis_v1/p23_stageB_p18.csv")

    fig, ax2 = plt.subplots(1, 1, figsize=(W1, 2.02))

    def _p18(mod, pref):
        r = p18[(p18["model"] == mod) & (p18["set"] == "validation (122)") & p18["comparison"].str.startswith(pref)].iloc[0]
        return float(r["a"]), float(r["b"])

    g_none, g_both = _p18("GRU-z", "before context")
    g_bg, _        = _p18("GRU-z", "24-h background")
    g_f107, _      = _p18("GRU-z", "F10.7 only")
    f_none, f_both = _p18("FCN-z", "before context")
    f_bg, _        = _p18("FCN-z", "24-h background")
    f_f107, _      = _p18("FCN-z", "F10.7 only")

    vals_g = [g_none, g_bg, g_f107, g_both]
    vals_f = [f_none, f_bg, f_f107, f_both]
    x2 = np.arange(4)
    bw2 = 0.39
    cols_g = [OPIF_NOCTX, GREEN_40, GREEN, ORANGE]
    cols_f = [OPIF_NOCTX_40, GREEN_20, GREEN_40, ORANGE_MID]
    for i in range(4):
        ax2.bar(i - bw2 / 2, vals_g[i], bw2 * 0.88, color=cols_g[i], edgecolor="black", lw=0.6)
        ax2.bar(i + bw2 / 2, vals_f[i], bw2 * 0.88, color=cols_f[i], edgecolor="black", lw=0.6)
        tcol_i = ORANGE_DARK if i == 3 else (GREEN_DARK if i == 2 else (OPIF_NOCTX_DARK if i == 0 else GRAY_DARK))
        ax2.text(i - bw2 / 2 - 0.012, vals_g[i] + 0.32, f"{vals_g[i]:.1f}", ha="center", va="bottom", fontsize=5.8,
                 color=tcol_i, fontweight="bold" if i >= 2 else "normal")
        ax2.text(i - bw2 / 2 - 0.012, vals_g[i] + 1.85, "GRU-z", ha="center", va="bottom", fontsize=4.8,
                 color=GRAY_DARK, fontweight="normal")
        ax2.text(i + bw2 / 2 + 0.012, vals_f[i] + 0.32, f"{vals_f[i]:.1f}", ha="center", va="bottom", fontsize=5.8,
                 color=tcol_i, fontweight="bold" if i >= 2 else "normal")
        ax2.text(i + bw2 / 2 + 0.012, vals_f[i] + 1.85, "FCN-z", ha="center", va="bottom", fontsize=4.8,
                 color=GRAY_DARK, fontweight="normal")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(["No SLA", "+24-h\nXRS-B", "+F10.7", "Full SLA\n(OPIF)"], fontsize=6.4)
    ax2.set(ylim=(0, 24.8), ylabel="$\\mathrm{MAPE}_4$ (%)")
    style_deboxed(ax2, "y")
    hh2 = [
        Patch(facecolor=OPIF_NOCTX, edgecolor="black", lw=0.6, label="Without SLA"),
        Patch(facecolor=GREEN, edgecolor="black", lw=0.6, label="+1 SLA Input"),
        Patch(facecolor=ORANGE, edgecolor="black", lw=0.6, label="Full SLA (OPIF)"),
    ]
    ax2.legend(handles=hh2, loc="upper right", ncol=3, fontsize=5.0,
               columnspacing=0.55, handlelength=1.05, borderaxespad=0.10)

    fig.tight_layout()
    NUM_TGRS["fig06_converter_eval"] = dict(p18_val_gru=vals_g, p18_val_fcn=vals_f)
    save_pub_figure(fig, out, "fig06_converter_eval")


# ================================================================== Fig 05 v3: 5-Seed Ensembles vs Kim et al. (Sec IV-B, 1x1, title-free)
def draw_fig05_vs_authors_v3(out: Path):
    apply_pub_style(BASE_PT)
    v14 = HUB.v14_nums["fig07a"]

    fig, ax = plt.subplots(1, 1, figsize=(W1, 2.05))
    short_arch = ["FCN", "RNN", "LSTM", "GRU", "Trans."]
    x = np.arange(len(ARCHS))
    bw2 = 0.26
    stages = [
        ("kim",         "Kim et al. (FISM2)", GRAY,       "//", INK,             False),
        ("op_before",   "OPIF Without SLA",   OPIF_NOCTX, None, OPIF_NOCTX_DARK, False),
        ("operational", "OPIF (GOES + SLA)",  ORANGE,     None, ORANGE_DARK,     True),
    ]
    summary = {}
    for si, (key, lab, col, hch, tcol, bld) in enumerate(stages):
        vals = [float(v14[a][key]) for a in ARCHS]
        summary[key] = vals
        xx = x + (si - 1.0) * bw2
        ax.bar(xx, vals, bw2 * 0.92, color=col, hatch=hch, edgecolor="black", lw=0.6, label=lab)
        for xi, vi in zip(xx, vals):
            dx = -0.02 if si == 0 else (0.02 if si == 2 else 0.0)
            fs = 5.4 if key == "op_before" else 5.7
            ax.text(xi + dx, vi + 0.30, f"{vi:.1f}", ha="center", va="bottom", fontsize=fs,
                    color=tcol, fontweight="bold" if bld else "normal")

    ax.set_xticks(x)
    ax.set_xticklabels(short_arch)
    ax.set(ylim=(0, 25.8), ylabel="Ensemble $\\mathrm{MAPE}_4$ (%)")
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    style_deboxed(ax, "y")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h, l, loc="upper center", bbox_to_anchor=(0.50, 0.945), ncol=3, fontsize=5.35,
              columnspacing=0.58, handlelength=1.10, borderaxespad=0.0)

    fig.tight_layout()
    NUM_TGRS["fig05_vs_authors_v3"] = summary
    save_pub_figure(fig, out, "fig05_vs_authors_v3")


# ================================================================== Fig 06 v3: Converter Scale RMS + SLA Ablation (Sec IV-C, 2x1)
def draw_fig06_converter_eval_v3(out: Path):
    apply_pub_style(BASE_PT)
    w, _, _, _ = HUB.converter_files()
    p18 = HUB.x_csv("E11_P17-P21_앞날실험/p23_stageB_analysis_v1/p23_stageB_p18.csv")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(W1, 3.50), gridspec_kw={"height_ratios": [0.92, 1.08]})

    # (a) Input Scale Error vs FISM2 (0.1-0.8 nm) on Validation (122) & Test (95)
    roles = [("val", "Validation\n(122 Flares)"), ("test", "Test\n(95 Flares)")]
    meths = [
        ("logB",     "Raw GOES XRS-B",      GRAY,    INK,         False),
        ("logC_lin", "Linear Converter",    GRAY_BG, GRAY_DARK,   False),
        ("logC_fcn", "Residual FCN (Ours)", ORANGE,  ORANGE_DARK, True),
    ]
    x1 = np.arange(len(roles))
    bw1 = 0.24
    rms_dict = {}
    for mi, (key, lab, col, tcol, bld) in enumerate(meths):
        vals = []
        for role, _ in roles:
            m = w["role"].astype(str) == role
            rms_all = float(np.sqrt(np.mean((w[key][m] - w["logF"][m]) ** 2)))
            vals.append(rms_all)
        rms_dict[key] = vals
        xx = x1 + (mi - 1.0) * bw1
        ax1.bar(xx, vals, bw1 * 0.88, color=col, edgecolor="black", lw=0.6, label=lab)
        for xi, vi in zip(xx, vals):
            ax1.text(xi, vi + 0.005, f"{vi:.3f}", ha="center", va="bottom",
                     fontsize=6.1, color=tcol, fontweight="bold" if bld else "normal")

    ax1.set_xticks(x1)
    ax1.set_xticklabels([rlab for _, rlab in roles], fontsize=6.6)
    ax1.set(xlim=(-0.55, 1.55), ylim=(0, 0.275), ylabel="Input RMS Error (dex)")
    style_deboxed(ax1, "y")
    ax1.legend(loc="upper center", ncol=3, fontsize=4.9,
               columnspacing=0.45, handlelength=1.05, borderaxespad=0.08)
    panel_title(ax1, "(a) Input Scale Error vs FISM2 (0.1–0.8 nm)", fontsize=TITLE_PT)

    # (b) Solar Level Anchor (SLA) Ablation (122 Val Flares)
    def _p18(mod, pref):
        r = p18[(p18["model"] == mod) & (p18["set"] == "validation (122)") & p18["comparison"].str.startswith(pref)].iloc[0]
        return float(r["a"]), float(r["b"])

    g_none, g_both = _p18("GRU-z", "before context")
    g_bg, _        = _p18("GRU-z", "24-h background")
    g_f107, _      = _p18("GRU-z", "F10.7 only")
    f_none, f_both = _p18("FCN-z", "before context")
    f_bg, _        = _p18("FCN-z", "24-h background")
    f_f107, _      = _p18("FCN-z", "F10.7 only")

    vals_g = [g_none, g_bg, g_f107, g_both]
    vals_f = [f_none, f_bg, f_f107, f_both]
    x2 = np.arange(4)
    bw2 = 0.39
    cols_g = [OPIF_NOCTX, GREEN_40, GREEN, ORANGE]
    cols_f = [OPIF_NOCTX_40, GREEN_20, GREEN_40, ORANGE_MID]
    for i in range(4):
        ax2.bar(i - bw2 / 2, vals_g[i], bw2 * 0.88, color=cols_g[i], edgecolor="black", lw=0.6)
        ax2.bar(i + bw2 / 2, vals_f[i], bw2 * 0.88, color=cols_f[i], edgecolor="black", lw=0.6)
        tcol_i = ORANGE_DARK if i == 3 else (GREEN_DARK if i == 2 else (OPIF_NOCTX_DARK if i == 0 else GRAY_DARK))
        ax2.text(i - bw2 / 2 - 0.012, vals_g[i] + 0.32, f"{vals_g[i]:.1f}", ha="center", va="bottom", fontsize=5.8,
                 color=tcol_i, fontweight="bold" if i >= 2 else "normal")
        ax2.text(i - bw2 / 2 - 0.012, vals_g[i] + 1.95, "GRU-z", ha="center", va="bottom", fontsize=4.7,
                 color=GRAY_DARK, fontweight="normal")
        ax2.text(i + bw2 / 2 + 0.012, vals_f[i] + 0.32, f"{vals_f[i]:.1f}", ha="center", va="bottom", fontsize=5.8,
                 color=tcol_i, fontweight="bold" if i >= 2 else "normal")
        ax2.text(i + bw2 / 2 + 0.012, vals_f[i] + 1.95, "FCN-z", ha="center", va="bottom", fontsize=4.7,
                 color=GRAY_DARK, fontweight="normal")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(["No SLA", "+24-h\nXRS-B", "+F10.7", "Full SLA\n(OPIF)"], fontsize=6.4)
    ax2.set(ylim=(0, 26.0), ylabel="$\\mathrm{MAPE}_4$ (%)")
    style_deboxed(ax2, "y")
    hh2 = [
        Patch(facecolor=OPIF_NOCTX, edgecolor="black", lw=0.6, label="Without SLA"),
        Patch(facecolor=GREEN, edgecolor="black", lw=0.6, label="+1 SLA Input"),
        Patch(facecolor=ORANGE, edgecolor="black", lw=0.6, label="Full SLA (OPIF)"),
    ]
    ax2.legend(handles=hh2, loc="upper right", ncol=3, fontsize=5.0,
               columnspacing=0.55, handlelength=1.05, borderaxespad=0.10)
    panel_title(ax2, "(b) Solar Level Anchor (SLA) Ablation (122 Val Flares)", fontsize=TITLE_PT)

    fig.tight_layout(h_pad=1.0)
    NUM_TGRS["fig06_converter_eval_v3"] = dict(converter_rms=rms_dict, p18_val_gru=vals_g, p18_val_fcn=vals_f)
    save_pub_figure(fig, out, "fig06_converter_eval_v3")


# ================================================================== Fig 07: Cycle-25 Forward Confirmation (Sec IV-D, merged 2x1)
def draw_fig07_forward_acc(out: Path):
    apply_pub_style(BASE_PT)
    dfx = HUB.x_csv("E17_그림표추출_X30/x30_tables/results_x30/x30_forward_flares.csv")
    df9c = HUB.x_csv("E13_추가실험_X8-X10/x26_tables/results_x26/x9_lead_curves.csv")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(W1, 3.55), gridspec_kw={"height_ratios": [1.05, 1.0]})

    # (a) Flare-by-flare scatter (905 isolated flares, Golden-Amber Detected FISM2 defect)
    iso = dfx[dfx["selected"] & dfx["ok_goes"] & dfx["mape4_OPIF_GRU"].notna() & dfx["mape4_PAPER_GOES_GRU"].notna()]
    px = iso["mape4_PAPER_GOES_GRU"].values
    py = iso["mape4_OPIF_GRU"].values
    dfct = iso["defect"].values.astype(bool)
    nd = ~dfct
    bet = nd & (py < px)
    wrs = nd & (py >= px)
    lo, hi = 2.8, 1950.0

    ax1.fill_between([lo, hi], [lo, hi], [lo, lo], color=ORANGE_20, alpha=0.55, lw=0, zorder=0)
    ax1.plot([lo, hi], [lo, hi], color="black", lw=0.80, ls="--", zorder=1)
    ax1.scatter(px[bet], py[bet], s=7.5, color=ORANGE, edgecolor="black", lw=0.25, alpha=0.78, zorder=3,
                label=f"OPIF lower error ({int(bet.sum())})")
    ax1.scatter(px[wrs], py[wrs], s=7.5, marker="s", facecolor="white", edgecolor=GRAY_DARK, lw=0.50, alpha=0.88, zorder=3,
                label=f"Kim Net lower error ({int(wrs.sum())})")
    ax1.scatter(px[dfct], py[dfct], s=22.0, marker="^", facecolor=AMBER, edgecolor=INK, lw=0.85, zorder=5,
                label=f"FISM2 target defect ({int(dfct.sum())})")

    win_all = int((py < px).sum())
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    for axis in (ax1.xaxis, ax1.yaxis):
        axis.set_ticks([3, 10, 30, 100, 300, 1000])
        axis.set_ticklabels(["3", "10", "30", "100", "300", "1000"])
        axis.set_minor_formatter(NullFormatter())
    ax1.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="Kim Net (GOES) $\\mathrm{MAPE}_4$ (%)", ylabel="OPIF (Ours) $\\mathrm{MAPE}_4$ (%)")
    style_deboxed(ax1, "both")
    h1, l1 = ax1.get_legend_handles_labels()
    ax1.legend([h1[1], h1[2], h1[0]], [l1[1], l1[2], l1[0]], loc="upper left", fontsize=5.8,
               handletextpad=0.25, borderaxespad=0.16)
    panel_title(ax1, "(a) Flare-by-Flare Comparison (905 New Flares)", fontsize=TITLE_PT)

    # (b) Band-by-band MAPE: 3 issue-time GOES-input models only (OPIF (Kim Setting, FISM2) reported in Table 1)
    sub = df9c[df9c["set"] == "forward isolated"]
    bcols = ["mape_0.1-0.8", "mape_9.0-9.9", "mape_13.0-13.9", "mape_30.0-30.9"]
    xb = np.arange(4)
    wb = 0.25
    band_arms = [
        ("PAPER-GOES", "GRU",   "Kim Net (GOES)",          GRAY,       "//", INK, False),
        ("NOCTX",      "GRU-z", "OPIF Without SLA", OPIF_NOCTX, None, OPIF_NOCTX_DARK, False),
        ("OPIF",       "GRU-z", "OPIF GRU-z (Ours)",       ORANGE,     None, ORANGE_DARK, True),
    ]
    for si, (arm, mod, lab, col, hch, tcol, bld) in enumerate(band_arms):
        q = sub[(sub["arm"] == arm) & (sub["model"] == mod)]
        vals = [float(q[c].mean()) for c in bcols]
        xx = xb + (si - 1) * wb
        ax2.bar(xx, vals, wb * 0.90, color=col, hatch=hch, edgecolor="black", lw=0.6, label=lab)
        for xi, vi in zip(xx, vals):
            ax2.text(xi, vi + 0.65, f"{vi:.1f}", ha="center", va="bottom", fontsize=5.6,
                     color=tcol, fontweight="bold" if bld else "normal")

    ax2.set_xticks(xb)
    ax2.set_xticklabels(["0.1–0.8\nnm", "9.0–9.9\nnm", "13.0–13.9\nnm", "30.0–30.9\nnm"])
    ax2.set(ylim=(0, 47.0), ylabel="Band MAPE (%)")
    style_deboxed(ax2, "y")
    ax2.legend(loc="upper right", fontsize=6.0, handlelength=1.30, borderaxespad=0.16)
    panel_title(ax2, "(b) Error by Wavelength Band (905 New Flares)", fontsize=TITLE_PT)

    fig.tight_layout(h_pad=1.0)
    NUM_TGRS["fig07_forward_acc"] = dict(
        n_iso=len(iso), mean_all=[float(px.mean()), float(py.mean())],
        mean_nd=[float(px[nd].mean()), float(py[nd].mean())], win_all=win_all,
    )
    save_pub_figure(fig, out, "fig07_forward_acc")


# ================================================================== Fig 09: Peak Detector & 2-Year Audit (Sec IV-E split 1/2, 2x1)
def draw_fig09_detector_audit(out: Path):
    apply_pub_style(BASE_PT)
    dr = HUB.ztable("peak_detector_rules.csv")
    cd = HUB.ztable("continuous_detector_declarations.csv")
    cl = HUB.ztable("continuous_detector_listed.csv")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(W1, 3.55), gridspec_kw={"height_ratios": [0.85, 1.15]})

    # (a) 3-Step Detector Rule Progression (no callout/arrow)
    r_all = dr[dr["group"] == "all"].copy()
    specs = [
        ("first",      "Stop at 1st peak"),
        ("first_rise", "Stop ($2\\times$ rise)"),
        ("armed2",     "Stay armed\n(OPIF, $2\\times$)"),
    ]
    rows_pick = []
    for key, lab in specs:
        hit = r_all[r_all["rule"] == key]
        if not len(hit):
            hit = r_all.iloc[[0]]
        rows_pick.append((lab, hit.iloc[0]))

    y_pos = np.arange(len(rows_pick))
    for i, (lab, row) in enumerate(rows_pick):
        p1 = 100.0 * float(row["own_first"])
        p2 = 100.0 * float(row["own_after"])
        p3 = 100.0 * float(row["other_only"] + row["none"])
        is_adopt = "OPIF" in lab
        c_main = ORANGE if is_adopt else GRAY2
        c_aft  = ORANGE_40 if is_adopt else GRAY_BG
        ax1.barh(i, p1, height=0.55, color=c_main, edgecolor="black", lw=0.65 if is_adopt else 0.55,
                 label="Detected (1st)" if i == 2 else None)
        ax1.barh(i, p2, left=p1, height=0.55, color=c_aft, edgecolor="black", lw=0.55,
                 label="Detected (later)" if i == 2 else None)
        ax1.barh(i, p3, left=p1 + p2, height=0.55, color="white", edgecolor="black", lw=0.55,
                 label="Missed" if i == 2 else None)
        tot_own = p1 + p2
        ax1.text(101.8, i, f"{tot_own:.1f}%", ha="left", va="center", fontsize=6.4,
                 fontweight="bold" if is_adopt else "normal",
                 color=ORANGE_DARK if is_adopt else GRAY_DARK)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([s[0] for s in rows_pick], fontsize=6.1)
    ax1.set_ylim(2.60, -0.52)
    ax1.set(xlim=(0, 120), xlabel="Catalog M/X Flares Detected (%)")
    ax1.set_xticks([0, 25, 50, 75, 100])
    style_deboxed(ax1, "x")
    ax1.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.01), ncol=3, fontsize=5.5,
               columnspacing=0.55, handlelength=1.05, borderaxespad=0.05)
    panel_title(ax1, "(a) Peak Detection Rate by Rule (1,604 Flares)", pad=15.0, fontsize=TITLE_PT)

    # (b) 2-Year Continuous 1-Min Stream Audit (concise year headers)
    xm1 = np.arange(1, 13)
    xm2 = np.arange(14, 26)
    for xm_arr, sat in [(xm1, 15), (xm2, 16)]:
        ql = cl[(cl["sat"] == sat) & (cl["product"] == "science") & (cl["threshold"] == "1e-5")].copy()
        qd = cd[(cd["sat"] == sat) & (cd["product"] == "science") & (cd["threshold"] == "1e-5")].copy()
        ql["mo"] = pd.to_datetime(ql["peak"]).dt.month
        qd["mo"] = pd.to_datetime(qd["t"]).dt.month
        dec = np.array([int(((ql["mo"] == m) & ql["declared"].astype(bool)).sum()) for m in range(1, 13)])
        mis = np.array([int(((ql["mo"] == m) & ~ql["declared"].astype(bool)).sum()) for m in range(1, 13)])
        c_blw = np.array([int(((qd["mo"] == m) & (qd["cls"] == "below_list_M1")).sum()) for m in range(1, 13)])
        c_oth = np.array([int(((qd["mo"] == m) & qd["cls"].isin(["near_listed", "gap", "spike", "other"])).sum()) for m in range(1, 13)])
        ax2.bar(xm_arr, dec, width=0.76, color=ORANGE, edgecolor="black", lw=0.45,
                label="Catalog M/X detected" if sat == 15 else None)
        ax2.bar(xm_arr, mis, bottom=dec, width=0.76, facecolor="white", edgecolor="black", lw=0.45,
                label="Catalog M/X missed" if sat == 15 else None)
        ax2.bar(xm_arr, -c_blw, width=0.76, color=ORANGE_40, edgecolor="black", lw=0.45,
                label="Unlisted C7–C9 flare" if sat == 15 else None)
        ax2.bar(xm_arr, -c_oth, bottom=-c_blw, width=0.76, color=GRAY2, edgecolor="black", lw=0.45,
                label="Secondary peak / gap" if sat == 15 else None)

    ax2.axhline(0, color="black", lw=0.8)
    ax2.axvline(13.0, color=GRAY2, lw=0.75, ls=":")
    ax2.text(6.5, 58.5, "2014 (GOES-15)", ha="center", va="top",
             fontsize=6.0, fontweight="bold", color=INK, bbox=HALO)
    ax2.text(19.5, 58.5, "2022 (GOES-16)", ha="center", va="top",
             fontsize=6.0, fontweight="bold", color=INK, bbox=HALO)
    ax2.set_xticks([1, 4, 7, 10, 14, 17, 20, 23])
    ax2.set_xticklabels(["Jan", "Apr", "Jul", "Oct", "Jan", "Apr", "Jul", "Oct"], fontsize=5.8)
    ax2.set(xlim=(0.2, 25.8), ylim=(-38, 65), xlabel="Month in 2014 and 2022")
    ax2.set_ylabel("Monthly Count")
    style_deboxed(ax2, "y")
    hb2, lb2 = ax2.get_legend_handles_labels()
    ord_b2 = [hb2[1], hb2[0], hb2[2], hb2[3]]
    lbl_b2 = [lb2[1], lb2[0], lb2[2], lb2[3]]
    ax2.legend(row_major(ord_b2, 2), row_major(lbl_b2, 2), loc="lower left", bbox_to_anchor=(-0.03, 1.01), ncol=2,
               fontsize=5.3, columnspacing=0.62, handlelength=1.05, borderaxespad=0.05)
    panel_title(ax2, "(b) 2-Year Continuous 1-Min Stream Audit", pad=23.0, fontsize=TITLE_PT)

    fig.tight_layout(h_pad=0.95)
    NUM_TGRS["fig09_detector_audit"] = dict(rules=[r["rule"] for _, r in rows_pick])
    save_pub_figure(fig, out, "fig09_detector_audit")


# ================================================================== Fig 10: Progressive +2 / +5 / +10 min Reissue Gain (Sec IV-E split 2/2, 1x1)
def draw_fig10_reissue(out: Path):
    apply_pub_style(BASE_PT)
    dp7 = HUB.ctx_csv("ctx/paper1_p7_delay_hboot.csv")

    fig, ax2 = plt.subplots(1, 1, figsize=(W1, 2.00))

    sub7 = dp7[(dp7["test"] == "rebuilt96") & (dp7["input"] == "goes_convnn") & (dp7["family"] == "delayed_vs_peak")]
    ks = [2, 5, 10]
    xk = np.arange(3)
    bw3 = 0.34
    g_d, g_lo, g_hi, g_p = [], [], [], []
    f_d, f_lo, f_hi, f_p = [], [], [], []
    g_pk, g_dl, f_dl = [], [], []
    for kv in ks:
        rg = sub7[(sub7["model"] == "GRU-z") & (sub7["k"] == kv)].iloc[0]
        rf = sub7[(sub7["model"] == "FCN-z") & (sub7["k"] == kv)].iloc[0]
        g_d.append(float(rg["d_w0"])); g_lo.append(float(rg["lo_w0"])); g_hi.append(float(rg["hi_w0"])); g_p.append(float(rg["p_holm_w0"]))
        f_d.append(float(rf["d_w0"])); f_lo.append(float(rf["lo_w0"])); f_hi.append(float(rf["hi_w0"])); f_p.append(float(rf["p_holm_w0"]))
        g_pk.append(float(rg["MAPE_w0_peak_issued_same_leads"]))
        g_dl.append(float(rg["MAPE_w0_delayed"]))
        f_dl.append(float(rf["MAPE_w0_delayed"]))

    err_g = np.array([[g_d[i] - g_lo[i], g_hi[i] - g_d[i]] for i in range(3)]).T
    err_f = np.array([[f_d[i] - f_lo[i], f_hi[i] - f_d[i]] for i in range(3)]).T

    ax2.axhline(0.0, color=INK, lw=0.95, ls="--", zorder=2)
    ax2.bar(xk - bw3 / 2, g_d, bw3 * 0.90, yerr=err_g, color=ORANGE, edgecolor="black", lw=0.65,
            error_kw=dict(ecolor=INK, lw=0.85, capsize=2.2), label="OPIF GRU-z", zorder=3)
    ax2.bar(xk + bw3 / 2, f_d, bw3 * 0.90, yerr=err_f, color=ORANGE_40, edgecolor="black", lw=0.65,
            error_kw=dict(ecolor=INK, lw=0.85, capsize=2.2), label="OPIF FCN-z", zorder=3)
    for i in range(3):
        ax2.text(i - bw3 / 2 - 0.01, g_lo[i] - 0.32, f"{g_d[i]:.1f}{'*' if g_p[i] < 0.05 else ''}",
                 ha="center", va="top", fontsize=5.8,
                 fontweight="bold" if g_p[i] < 0.05 else "normal",
                 color=ORANGE_DARK if g_p[i] < 0.05 else GRAY_DARK)
        ax2.text(i + bw3 / 2 + 0.01, f_lo[i] - 0.32, f"{f_d[i]:.1f}{'*' if f_p[i] < 0.05 else ''}",
                 ha="center", va="top", fontsize=5.8,
                 fontweight="bold" if f_p[i] < 0.05 else "normal",
                 color=ORANGE_DARK if f_p[i] < 0.05 else GRAY_DARK)

    ax2.set_xticks(xk)
    ax2.set_xticklabels(["+2 min", "+5 min", "+10 min (OPIF)"], fontsize=6.4)
    ax2.set(ylim=(-11.9, 2.3), xlabel="Reissue Time After Flare Peak", ylabel="X-Ray MAPE Change vs 1st (pp)")
    ax2.set_yticks([0, -2, -4, -6, -8, -10])
    style_deboxed(ax2, "y")
    ax2.legend(loc="lower left", fontsize=6.0, handlelength=1.25, borderaxespad=0.18)

    fig.tight_layout()
    NUM_TGRS["fig10_reissue"] = dict(peak_w0=g_pk, gru_w0=g_dl, fcn_w0=f_dl, gru_dw0=g_d, fcn_dw0=f_d)
    save_pub_figure(fig, out, "fig10_reissue")


# ================================================================== Fig 11: Consecutive Coverage & Replacement (Sec IV-F, 2x1)
def draw_fig11_consecutive(out: Path):
    apply_pub_style(BASE_PT)
    p8_re = HUB.ctx_csv("ctx/paper1_p8_reissue.csv")
    p13_st = HUB.ctx_csv("kim_mix/paper1_p13_stitch.csv")
    p13_ph = HUB.ctx_csv("kim_mix/paper1_p13_posthoc.csv")

    fig, (ax2, ax3) = plt.subplots(2, 1, figsize=(W1, 3.35), gridspec_kw={"height_ratios": [1.0, 1.02]})

    # (a) Next-Declaration Validity Restores 90% Coverage
    s_re = p8_re[(p8_re["input"] == "goes_convnn") & (p8_re["model"] == "GRU-z") & (p8_re["rise_factor"] == 2.0)]
    grps = [
        ("Isolated\n(95)",       "test flares (isolated)"),
        ("Consecutive\n(393)",   "outside the rule: all"),
        ("All Flares\n(Weighted)", "all flares (population-weighted)"),
    ]
    c_all, c_inf, e_all, e_inf = [], [], [], []
    for _, gkey in grps:
        ra = s_re[(s_re["scoring"] == "all 180 min") & (s_re["group"] == gkey)].iloc[0]
        ri = s_re[(s_re["scoring"] == "minutes in force") & (s_re["group"] == gkey)].iloc[0]
        c_all.append(float(ra["cov_w0"])); e_all.append([float(ra["cov_w0"]) - float(ra["cov_w0_lo"]), float(ra["cov_w0_hi"]) - float(ra["cov_w0"])])
        c_inf.append(float(ri["cov_w0"])); e_inf.append([float(ri["cov_w0"]) - float(ri["cov_w0_lo"]), float(ri["cov_w0_hi"]) - float(ri["cov_w0"])])

    x2 = np.arange(len(grps))
    bw2 = 0.32
    ax2.bar(x2 - bw2 / 2, c_all, bw2 * 0.92, yerr=np.array(e_all).T, color=ORANGE_20, edgecolor="black", lw=0.6,
            error_kw=dict(ecolor=INK, lw=0.85, capsize=2.2), label="Full 180 min")
    ax2.bar(x2 + bw2 / 2, c_inf, bw2 * 0.92, yerr=np.array(e_inf).T, color=ORANGE, edgecolor="black", lw=0.65,
            error_kw=dict(ecolor=INK, lw=0.85, capsize=2.2), label="Until next flare (OPIF)")
    ax2.axhline(0.90, color=INK, lw=1.25, ls="--", zorder=4, label="0.90 target")

    for i in range(len(grps)):
        ax2.text(i - bw2 / 2, c_all[i] + e_all[i][1] + 0.015, f"{c_all[i]:.2f}", ha="center", va="bottom",
                 fontsize=5.8, color=GRAY_DARK,
                 bbox=dict(fc="white", ec="none", pad=0.30, alpha=0.88), zorder=5)
        ax2.text(i + bw2 / 2, c_inf[i] + e_inf[i][1] + 0.015, f"{c_inf[i]:.2f}", ha="center", va="bottom",
                 fontsize=5.9, fontweight="bold", color=ORANGE_DARK,
                 bbox=dict(fc="white", ec="none", pad=0.30, alpha=0.88), zorder=5)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([g[0] for g in grps], fontsize=6.4)
    ax2.set(ylim=(0.50, 1.15), ylabel="Interval Coverage (Target 0.90)")
    style_deboxed(ax2, "y")
    h2, l2 = ax2.get_legend_handles_labels()
    ord_h2 = [h2[1], h2[2], h2[0]]
    ord_l2 = [l2[1], l2[2], l2[0]]
    ax2.legend(ord_h2, ord_l2, loc="upper center", ncol=3,
               fontsize=5.1, columnspacing=0.55, handlelength=1.15, borderaxespad=0.08)
    panel_title(ax2, "(a) 90% Interval Coverage on Consecutive Flares", fontsize=TITLE_PT)

    # (b) Direct Post-Declaration MAPE4 (%) for GRU-z & FCN-z (276 Consecutive Flares, P13)
    def _p13_vals(mod):
        st_m = p13_st[(p13_st["set"] == "outside the rule, next declaration") & (p13_st["model"] == mod)]
        r_aft = st_m[st_m["comparison"] == "stitched - single (minutes from t_decl)"].iloc[0]
        kim_v = float(p13_ph[(p13_ph["model"] == mod) & (p13_ph["quantity"] == "MAPE4 from t_decl: stitched - Kim setting")].iloc[0]["b"])
        return [kim_v, float(r_aft["MAPE4_b"]), float(r_aft["MAPE4_a"])]

    vg = _p13_vals("GRU-z")
    vf = _p13_vals("FCN-z")

    x3 = np.arange(2)
    bw3 = 0.24
    labels3 = ["OPIF (Kim Setting, FISM2)", "No Replace (Single)", "Replace at Next Flare (OPIF)"]
    cols3 = [OPIF_KIM, ORANGE_20, ORANGE]
    htch3 = [None, None, None]
    tcols3 = [OPIF_KIM_DARK, GRAY_DARK, ORANGE_DARK]
    for si in range(3):
        yy = [vg[si], vf[si]]
        ax3.bar(x3 + (si - 1) * bw3, yy, bw3 * 0.90, color=cols3[si], hatch=htch3[si],
                edgecolor="black", lw=0.6, label=labels3[si])
        for xi, val in enumerate(yy):
            ax3.text(xi + (si - 1) * bw3, val + 0.45, f"{val:.1f}%", ha="center", va="bottom",
                     fontsize=5.9, color=tcols3[si],
                     fontweight="bold" if si == 2 else "normal")

    ax3.set_xticks(x3)
    ax3.set_xticklabels(["GRU-z", "FCN-z"], fontsize=6.8)
    ax3.set(ylim=(0, 31.5), ylabel="$\\mathrm{MAPE}_4$ After Next Flare (%)")
    style_deboxed(ax3, "y")
    h3, l3 = ax3.get_legend_handles_labels()
    ax3.legend(row_major(h3, 2), row_major(l3, 2), loc="upper left", ncol=2, fontsize=4.9,
               columnspacing=0.55, handlelength=1.10, borderaxespad=0.08)
    panel_title(ax3, "(b) Error After Next Flare (276 Consecutive)", fontsize=TITLE_PT)

    fig.tight_layout(h_pad=1.0)
    NUM_TGRS["fig11_consecutive"] = dict(cov_all=c_all, cov_inf=c_inf, post_decl_gru=vg, post_decl_fcn=vf)
    save_pub_figure(fig, out, "fig11_consecutive")


def draw_fig11_consecutive_v2(out: Path):
    apply_pub_style(BASE_PT)
    p13_st = HUB.ctx_csv("kim_mix/paper1_p13_stitch.csv")
    p13_ph = HUB.ctx_csv("kim_mix/paper1_p13_posthoc.csv")

    fig, ax3 = plt.subplots(1, 1, figsize=(W1, 1.74))

    def _p13_vals(mod):
        st_m = p13_st[(p13_st["set"] == "outside the rule, next declaration") & (p13_st["model"] == mod)]
        r_aft = st_m[st_m["comparison"] == "stitched - single (minutes from t_decl)"].iloc[0]
        kim_v = float(p13_ph[(p13_ph["model"] == mod) & (p13_ph["quantity"] == "MAPE4 from t_decl: stitched - Kim setting")].iloc[0]["b"])
        return [kim_v, float(r_aft["MAPE4_b"]), float(r_aft["MAPE4_a"])]

    vg = _p13_vals("GRU-z")
    vf = _p13_vals("FCN-z")

    y3 = np.arange(2)
    bw3 = 0.24
    labels3 = ["OPIF (Kim Setting, FISM2)", "No Replace (Single)", "Replace at Next Flare (OPIF)"]
    cols3 = [OPIF_KIM, ORANGE_20, ORANGE]
    tcols3 = [OPIF_KIM_DARK, GRAY_DARK, ORANGE_DARK]
    for si in range(3):
        xx = [vg[si], vf[si]]
        yy = y3 + (si - 1) * bw3
        ax3.barh(yy, xx, height=bw3 * 0.88, color=cols3[si],
                 edgecolor="black", lw=0.6, label=labels3[si], zorder=3)
        for yi, val in zip(yy, xx):
            ax3.text(val + 0.28, yi, f"{val:.1f}%", va="center", ha="left",
                     fontsize=5.8, color=tcols3[si],
                     fontweight="bold" if si == 2 else "normal")

    ax3.axhline(0.50, color="#D4D4D4", lw=0.6, ls=":", zorder=1)
    ax3.set_yticks(y3)
    ax3.set_yticklabels(["GRU-z", "FCN-z"], fontsize=6.8)
    ax3.invert_yaxis()
    ax3.set_ylim(1.48, -0.48)
    ax3.set_xticks([0, 5, 10, 15, 20])
    ax3.set(xlim=(0, 24.6), xlabel="$\\mathrm{MAPE}_4$ After Next Flare (%)")
    style_deboxed(ax3, "x")
    h3, l3 = ax3.get_legend_handles_labels()
    ax3.legend(
        row_major(h3, 2), row_major(l3, 2),
        loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2,
        fontsize=5.4, columnspacing=0.72, handlelength=1.10,
        labelspacing=0.32, borderaxespad=0.0,
    )

    fig.tight_layout()
    NUM_TGRS["fig11_consecutive_v2"] = dict(post_decl_gru=vg, post_decl_fcn=vf)
    save_pub_figure(fig, out, "fig11_consecutive_v2")


# ================================================================== Fig 12 (TGRS Fig. 14): GOES-R 30.4 nm EUV Error (Sec IV-G, 1x1)
def draw_fig12_obs_xray(out: Path):
    apply_pub_style(BASE_PT)
    df6l = HUB.x_csv("E16_EUV수준비교_X6L/x29_tables/results_x29/x6l_level.csv")

    fig, ax = plt.subplots(1, 1, figsize=(W1, 2.14))

    # GOES-R EUVS He II 30.4 nm Level Error (904 isolated flares, 8 prediction models, % scale)
    sub6 = df6l[df6l["set"].str.startswith("forward isolated, 30.0-30.9 nm (90", na=False)]

    def _g6(mod, pref):
        return float(sub6[(sub6["model"] == mod) & sub6["comparison"].str.startswith(pref)].iloc[0]["a"])

    items6 = [
        ("Kim Net (GOES) GRU",        _g6("GRU-z", "Kim et al. model with GOES input:"),                 GRAY,       "//", INK,             False),
        ("Kim Net (GOES) FCN",        _g6("FCN-z", "Kim et al. model with GOES input:"),                 GRAY,       "//", INK,             False),
        ("Kim Net (FISM2) GRU",       _g6("GRU-z", "Kim et al. model with FISM2 input:"),                GRAY2,      "//", GRAY_DARK,       False),
        ("OPIF Without SLA",          _g6("GRU-z", "OPIF without"),                                      OPIF_NOCTX, None, OPIF_NOCTX_DARK, False),
        ("OPIF (Kim Setting, FISM2)", _g6("GRU-z", "Kim setting"),                                       OPIF_KIM,   None, OPIF_KIM_DARK,   False),
        ("Kim Net (GOES + SLA)",      _g6("GRU-z", "Kim et al. model with GOES input and the context"),  GREEN_40,   "//", GREEN_DARK,      False),
        ("OPIF FCN-z (Ours)",         _g6("FCN-z", "OPIF:"),                                             ORANGE_MID, None, ORANGE_DARK,     True),
        ("OPIF GRU-z (Ours)",         _g6("GRU-z", "OPIF:"),                                             ORANGE,     None, ORANGE_DARK,     True),
    ]
    yy = np.arange(len(items6))
    for yi, (lab, dex, col, hch, tcol, bld) in enumerate(items6):
        pct = (10.0 ** dex - 1.0) * 100.0
        ax.barh(yi, pct, height=0.66, color=col, hatch=hch, edgecolor="black", lw=0.6)
        ax.text(pct + 0.25, yi, f"{pct:.1f}%", va="center", ha="left", fontsize=5.8,
                color=tcol, fontweight="bold" if bld else "normal")

    ax.set_yticks(yy)
    ax.set_yticklabels([x[0] for x in items6], fontsize=5.7)
    ax.invert_yaxis()
    ax.set_xticks([0, 5, 10, 15])
    ax.set(xlim=(0, 16.2), xlabel="Mean 30.4 nm Level Error (%)")
    style_deboxed(ax, "x")

    fig.tight_layout()
    NUM_TGRS["fig12_obs_xray"] = dict(
        euvs_dex={k: v for k, v, *_ in items6},
        euvs_pct={k: round((10.0 ** v - 1.0) * 100.0, 2) for k, v, *_ in items6},
    )
    save_pub_figure(fig, out, "fig12_obs_xray")


# ================================================================== Reviewer Reserve: Former Fig. 14(a) 0.1-0.8 nm Rank Reversal
def draw_reviewer_obs_xray_rank_reversal(out: Path):
    """Archived standalone 0.1-0.8 nm Rank Reversal panel for reviewer response if requested."""
    apply_pub_style(BASE_PT)
    df2c = HUB.x_csv("E13_추가실험_X8-X10/x26_tables/results_x26/x2c_obs_paper.csv")

    fig, ax1 = plt.subplots(1, 1, figsize=(W1, 2.05))
    arm_specs = [
        ("Kim Net\n(GOES)",            "PAPER-GOES", "GRU",   GRAY,       "//", INK,             False, "black",       0.75),
        ("OPIF Without\nSLA",          "NOCTX",      "GRU-z", OPIF_NOCTX, None, OPIF_NOCTX_DARK, False, OPIF_NOCTX_BD, 1.25),
        ("OPIF\n(Ours)",               "OPIF",       "GRU-z", ORANGE,     None, ORANGE_DARK,     True,  ORANGE,        1.25),
        ("Kim Net\n(FISM2)",           "PAPER-FISM", "GRU",   GRAY2,      "//", INK,             False, "black",       0.75),
        ("OPIF\n(Kim Setting,\nFISM2)","KIM",        "GRU-z", OPIF_KIM,   None, OPIF_KIM_DARK,   False, OPIF_KIM_BD,   1.25),
    ]
    xa = np.arange(len(arm_specs))
    wa = 0.36
    obs_g, fism_g = [], []
    for _, key, mg, *_ in arm_specs:
        rg = df2c[(df2c["model"] == mg) & df2c["comparison"].str.startswith(f"{key}:")].iloc[0]
        obs_g.append(float(rg["a"])); fism_g.append(float(rg["b"]))

    for i, (lbl, _, _, col, hch, tcol, bld, ec_fism, lw_fism) in enumerate(arm_specs):
        ax1.bar(i - wa / 2, obs_g[i], wa * 0.90, color=col, hatch=hch, edgecolor="black", lw=0.6)
        ax1.bar(i + wa / 2, fism_g[i], wa * 0.90, facecolor="white", edgecolor=ec_fism, lw=lw_fism)
        ax1.text(i - wa / 2, obs_g[i] + 1.4, f"{obs_g[i]:.1f}", ha="center", va="bottom",
                 fontsize=5.8, color=tcol, fontweight="bold" if bld else "normal")
        ax1.text(i + wa / 2, fism_g[i] + 1.4, f"{fism_g[i]:.1f}", ha="center", va="bottom",
                 fontsize=5.7, color=GRAY_DARK)

    ax1.set_xticks(xa)
    ax1.set_xticklabels([s[0] for s in arm_specs], fontsize=5.6)
    ax1.set(ylim=(0, 82.0), ylabel="0.1–0.8 nm MAPE (%)")
    style_deboxed(ax1, "y")
    hh1 = [
        Patch(facecolor=GRAY, edgecolor="black", lw=0.6, label="vs GOES Observation (filled; // = Kim Net)"),
        Patch(facecolor="white", edgecolor="black", lw=0.75, label="vs FISM2 Target (open)"),
    ]
    ax1.legend(handles=hh1, loc="upper left", fontsize=5.2, handlelength=1.25, borderaxespad=0.08)
    panel_title(ax1, "0.1–0.8 nm Rank Reversal (840 Flares)", fontsize=TITLE_PT)
    fig.tight_layout()
    save_pub_figure(fig, out, "fig_rev_obs_xray_rank_reversal")


# ================================================================== Fig 06a (v11): Nonlinear Scale Converter Evaluation (Sec IV-C, 2x1)
def draw_fig06a_converter_nonlinear(out: Path):
    apply_pub_style(BASE_PT)
    w, _, _, _ = HUB.converter_files()

    roles = w["role"].astype(str)
    cls = w["cls"].astype(str)
    logB, logF = w["logB"], w["logF"]
    lin, fcn = w["logC_lin"], w["logC_fcn"]
    ok_base = np.isfinite(logB).all(1) & np.isfinite(logF).all(1) & np.isfinite(lin).all(1) & np.isfinite(fcn).all(1)
    ho = ok_base & (roles != "train")
    vt = ok_base & np.isin(roles, ["val", "test"])
    def _cat_mag(c: str) -> float:
        try:
            return (1e-5 if c[0] == "M" else 1e-4 if c[0] == "X" else np.nan) * float(c[1:])
        except Exception:
            return np.nan

    cat_mg = np.array([_cat_mag(c) for c in cls])
    is_m59 = (cat_mg >= 5e-5) & (cat_mg < 1e-4)
    is_x = np.char.startswith(cls, "X")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(W1, 2.98), gridspec_kw={"height_ratios": [1.02, 0.98]})

    # (a) Progressive Regime & Peak RMS Error (dex): 60-min avg vs Strong M5-M9.9 Peak vs X-Class Win & Peak
    groups = [
        ("Val & Test\n60-min (217)", vt,                                       "all"),
        ("M5–M9.9\nPeak (62)",     ho & is_m59,                              "peak"),
        ("X-Class\n60-min (42)",     ho & is_x,                                "all"),
        ("X-Class\nPeak (42)",     ho & is_x,                                "peak"),
    ]
    meths = [
        ("logB",     "Raw GOES XRS-B",      GRAY,    INK,         False),
        ("logC_lin", "Linear Converter",    GRAY_BG, GRAY_DARK,   False),
        ("logC_fcn", "Residual FCN (Ours)", ORANGE,  ORANGE_DARK, True),
    ]
    x1 = np.arange(len(groups))
    bw1 = 0.255
    rms_summary = {}
    for mi, (key, lab, col, tcol, bld) in enumerate(meths):
        vals = []
        for _, m, mode in groups:
            diff = (w[key][m] - logF[m]) if mode == "all" else (w[key][m, -1] - logF[m, -1])
            vals.append(float(np.sqrt(np.mean(diff ** 2))))
        rms_summary[key] = [round(v, 4) for v in vals]
        xx = x1 + (mi - 1.0) * bw1
        ax1.bar(xx, vals, bw1 * 0.88, color=col, edgecolor="black", lw=0.6, label=lab)
        for gi, (xi, vi) in enumerate(zip(xx, vals)):
            dx = -0.025 if mi == 0 else (0.025 if mi == 2 else 0.0)
            is_lin_xpk = (key == "logC_lin" and gi == 3)
            ax1.text(xi + dx, vi + 0.005, f"{vi:.3f}", ha="center", va="bottom",
                     fontsize=5.25, color=INK if is_lin_xpk else tcol,
                     fontweight="bold" if (bld or is_lin_xpk) else "normal")

    ax1.set_xticks(x1)
    ax1.set_xticklabels([g[0] for g in groups], fontsize=6.0)
    ax1.set(xlim=(-0.52, 3.52), ylim=(0, 0.282), ylabel="Input RMS Error (dex)")
    style_deboxed(ax1, "y")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.50, 0.965), ncol=3, fontsize=5.2,
               columnspacing=0.45, handlelength=1.05, borderaxespad=0.0)
    panel_title(ax1, "(a) Scale Error Across Regimes", fontsize=TITLE_PT)

    # (b) Nonlinear Flux-Regime Bias Curve across 6 log10(XRS-B) bins (36,900 held-out 1-min samples)
    B_ho, F_ho, L_ho, N_ho = logB[ho], logF[ho], lin[ho], fcn[ho]
    edges = [-7.5, -6.0, -5.5, -5.0, -4.5, -4.0, -2.5]
    blabs = ["<C1", "C1–C3", "C3–M1", "M1–M3", "M3–X1", "≥X1"]
    xb = np.arange(len(blabs))
    b_raw, b_lin, b_fcn = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mb = (B_ho >= lo) & (B_ho < hi)
        b_raw.append(float(np.mean(B_ho[mb] - F_ho[mb])))
        b_lin.append(float(np.mean(L_ho[mb] - F_ho[mb])))
        b_fcn.append(float(np.mean(N_ho[mb] - F_ho[mb])))

    ax2.axhline(0.0, color="black", lw=0.85, ls=":", zorder=1)
    ax2.plot(xb, b_raw, "--^", color=GRAY_DARK, mfc="white", mec=GRAY_DARK, ms=4.0, lw=1.25, zorder=2,
             label="Raw GOES XRS-B")
    ax2.plot(xb, b_lin, "-s", color=INK, mfc="white", mec=INK, ms=3.9, lw=1.35, zorder=3,
             label="Linear Converter")
    ax2.plot(xb, b_fcn, "-o", color=ORANGE, mfc=ORANGE, mec="black", mew=0.55, ms=4.4, lw=1.75, zorder=5,
             label="Residual FCN (Ours)")

    # Endpoint numeric callouts (zero arrows)
    ax2.text(5.12, b_raw[-1] + 0.005, f"{b_raw[-1]:+.2f}", ha="left", va="center", fontsize=5.6, color=GRAY_DARK)
    ax2.text(5.12, b_fcn[-1] + 0.012, f"{b_fcn[-1]:+.2f}", ha="left", va="center", fontsize=5.8,
             color=ORANGE_DARK, fontweight="bold")
    ax2.text(5.12, b_lin[-1] - 0.005, f"{b_lin[-1]:+.2f}", ha="left", va="center", fontsize=5.8,
             color=INK, fontweight="bold")
    ax2.text(0.14, b_raw[0] - 0.008, f"{b_raw[0]:+.2f}", ha="left", va="center", fontsize=5.5, color=GRAY_DARK)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(blabs, fontsize=6.1)
    ax2.set(xlim=(-0.30, 5.68), ylim=(-0.34, 0.275),
            xlabel="GOES XRS-B Flux Regime", ylabel="Mean Scale Bias (dex)")
    ax2.set_yticks([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2])
    style_deboxed(ax2, "y")
    ax2.legend(loc="upper left", ncol=1, fontsize=5.45, handlelength=1.45, borderaxespad=0.15)
    panel_title(ax2, "(b) Flux-Regime Bias Curve", fontsize=TITLE_PT)

    fig.tight_layout(h_pad=0.95)
    NUM_TGRS["fig06a_converter_nonlinear"] = dict(
        rms_groups=rms_summary,
        bias_raw=[round(v, 4) for v in b_raw],
        bias_lin=[round(v, 4) for v in b_lin],
        bias_fcn=[round(v, 4) for v in b_fcn],
    )
    save_pub_figure(fig, out, "fig06a_converter_nonlinear")


# ================================================================== Fig 06b (v11): Standalone SLA Single-Component Ablation (Sec IV-D, 1x1)
def draw_fig06b_sla_ablation(out: Path):
    apply_pub_style(BASE_PT)
    p18 = HUB.x_csv("E11_P17-P21_앞날실험/p23_stageB_analysis_v1/p23_stageB_p18.csv")

    fig, ax2 = plt.subplots(1, 1, figsize=(W1, 1.84))

    def _p18(mod, pref):
        r = p18[(p18["model"] == mod) & (p18["set"] == "validation (122)") & p18["comparison"].str.startswith(pref)].iloc[0]
        return float(r["a"]), float(r["b"])

    g_none, g_both = _p18("GRU-z", "before context")
    g_bg, _        = _p18("GRU-z", "24-h background")
    g_f107, _      = _p18("GRU-z", "F10.7 only")
    f_none, f_both = _p18("FCN-z", "before context")
    f_bg, _        = _p18("FCN-z", "24-h background")
    f_f107, _      = _p18("FCN-z", "F10.7 only")

    vals_g = [g_none, g_bg, g_f107, g_both]
    vals_f = [f_none, f_bg, f_f107, f_both]
    x2 = np.arange(4)
    bw2 = 0.39
    cols_g = [OPIF_NOCTX, GREEN_40, GREEN, ORANGE]
    cols_f = [OPIF_NOCTX_40, GREEN_20, GREEN_40, ORANGE_MID]
    for i in range(4):
        ax2.bar(i - bw2 / 2, vals_g[i], bw2 * 0.88, color=cols_g[i], edgecolor="black", lw=0.6)
        ax2.bar(i + bw2 / 2, vals_f[i], bw2 * 0.88, color=cols_f[i], edgecolor="black", lw=0.6)
        tcol_i = ORANGE_DARK if i == 3 else (GREEN_DARK if i == 2 else (OPIF_NOCTX_DARK if i == 0 else GRAY_DARK))
        ax2.text(i - bw2 / 2 - 0.012, vals_g[i] + 0.32, f"{vals_g[i]:.1f}", ha="center", va="bottom", fontsize=5.8,
                 color=tcol_i, fontweight="bold" if i >= 2 else "normal")
        ax2.text(i - bw2 / 2 - 0.012, vals_g[i] + 1.85, "GRU-z", ha="center", va="bottom", fontsize=4.8,
                 color=GRAY_DARK, fontweight="normal")
        ax2.text(i + bw2 / 2 + 0.012, vals_f[i] + 0.32, f"{vals_f[i]:.1f}", ha="center", va="bottom", fontsize=5.8,
                 color=tcol_i, fontweight="bold" if i >= 2 else "normal")
        ax2.text(i + bw2 / 2 + 0.012, vals_f[i] + 1.85, "FCN-z", ha="center", va="bottom", fontsize=4.8,
                 color=GRAY_DARK, fontweight="normal")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(["No SLA", "+24-h\nXRS-B", "+F10.7", "Full SLA\n(OPIF)"], fontsize=6.4)
    ax2.set(ylim=(0, 24.8), ylabel="$\\mathrm{MAPE}_4$ (%)")
    style_deboxed(ax2, "y")
    hh2 = [
        Patch(facecolor=OPIF_NOCTX, edgecolor="black", lw=0.6, label="Without SLA"),
        Patch(facecolor=GREEN, edgecolor="black", lw=0.6, label="+1 SLA Input"),
        Patch(facecolor=ORANGE, edgecolor="black", lw=0.6, label="Full SLA (OPIF)"),
    ]
    ax2.legend(handles=hh2, loc="upper right", ncol=3, fontsize=5.0,
               columnspacing=0.55, handlelength=1.05, borderaxespad=0.10)

    fig.tight_layout()
    NUM_TGRS["fig06b_sla_ablation"] = dict(p18_val_gru=vals_g, p18_val_fcn=vals_f)
    save_pub_figure(fig, out, "fig06b_sla_ablation")


def draw_fig06b_sla_ablation_v2(out: Path):
    apply_pub_style(BASE_PT)
    p18 = HUB.x_csv("E11_P17-P21_앞날실험/p23_stageB_analysis_v1/p23_stageB_p18.csv")

    fig, ax2 = plt.subplots(1, 1, figsize=(W1, 1.94))

    def _p18(mod, pref):
        r = p18[(p18["model"] == mod) & (p18["set"] == "validation (122)") & p18["comparison"].str.startswith(pref)].iloc[0]
        return float(r["a"]), float(r["b"])

    g_none, g_both = _p18("GRU-z", "before context")
    g_bg, _        = _p18("GRU-z", "24-h background")
    g_f107, _      = _p18("GRU-z", "F10.7 only")
    f_none, f_both = _p18("FCN-z", "before context")
    f_bg, _        = _p18("FCN-z", "24-h background")
    f_f107, _      = _p18("FCN-z", "F10.7 only")

    vals_g = [g_none, g_bg, g_f107, g_both]
    vals_f = [f_none, f_bg, f_f107, f_both]
    x2 = np.arange(4)
    bw2 = 0.39
    cols_g = ["#9E9E9E", "#8CC5A6", "#2E6B4E", ORANGE]
    cols_f = ["#CFCFCF", "#B8DEC8", "#539173", "#F09D63"]
    tcols = [GRAY_DARK, "#3D6E55", "#23533C", ORANGE_DARK]
    for i in range(4):
        ax2.bar(i - bw2 / 2, vals_g[i], bw2 * 0.88, color=cols_g[i], edgecolor="black", lw=0.6)
        ax2.bar(i + bw2 / 2, vals_f[i], bw2 * 0.88, color=cols_f[i], edgecolor="black", lw=0.6)
        tcol_i = tcols[i]
        ax2.text(i - bw2 / 2 - 0.012, vals_g[i] + 0.32, f"{vals_g[i]:.1f}", ha="center", va="bottom", fontsize=5.8,
                 color=tcol_i, fontweight="bold" if i >= 2 else "normal")
        ax2.text(i - bw2 / 2 - 0.012, vals_g[i] + 1.85, "GRU-z", ha="center", va="bottom", fontsize=4.8,
                 color=GRAY_DARK, fontweight="normal")
        ax2.text(i + bw2 / 2 + 0.012, vals_f[i] + 0.32, f"{vals_f[i]:.1f}", ha="center", va="bottom", fontsize=5.8,
                 color=tcol_i, fontweight="bold" if i >= 2 else "normal")
        ax2.text(i + bw2 / 2 + 0.012, vals_f[i] + 1.85, "FCN-z", ha="center", va="bottom", fontsize=4.8,
                 color=GRAY_DARK, fontweight="normal")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(["No SLA", "+24-h\nXRS-B", "+F10.7", "Full SLA\n(OPIF)"], fontsize=6.4)
    ax2.set(ylim=(0, 25.8), ylabel="$\\mathrm{MAPE}_4$ (%)")
    ax2.set_yticks([0, 5, 10, 15, 20, 25])
    style_deboxed(ax2, "y")
    hh2 = [
        Patch(facecolor="#9E9E9E", edgecolor="black", lw=0.6, label="No SLA"),
        Patch(facecolor="#2E6B4E", edgecolor="black", lw=0.6, label="+F10.7"),
        Patch(facecolor="#8CC5A6", edgecolor="black", lw=0.6, label="+24-h XRS-B"),
        Patch(facecolor=ORANGE, edgecolor="black", lw=0.6, label="Full SLA (OPIF)"),
    ]
    ax2.legend(handles=hh2, loc="upper right", bbox_to_anchor=(0.985, 0.938), ncol=2, fontsize=5.45,
               columnspacing=0.70, handlelength=1.10, labelspacing=0.36, borderaxespad=0.0)

    fig.tight_layout()
    NUM_TGRS["fig06b_sla_ablation_v2"] = dict(p18_val_gru=vals_g, p18_val_fcn=vals_f)
    save_pub_figure(fig, out, "fig06b_sla_ablation_v2")


PLOT_FUNCS = [
    ("fig02_motivation_hero",    draw_fig02_motivation_hero),
    ("fig02_motivation_hero_v4", draw_fig02_motivation_hero_v4),
    ("fig05_vs_authors",         draw_fig05_vs_authors),
    ("fig05_vs_authors_v3",     draw_fig05_vs_authors_v3),
    ("fig06_converter_eval",    draw_fig06_converter_eval),
    ("fig06_converter_eval_v3", draw_fig06_converter_eval_v3),
    ("fig06a_converter_nonlinear", draw_fig06a_converter_nonlinear),
    ("fig06b_sla_ablation",      draw_fig06b_sla_ablation),
    ("fig06b_sla_ablation_v2",   draw_fig06b_sla_ablation_v2),
    ("fig07_forward_acc",       draw_fig07_forward_acc),
    ("fig09_detector_audit",    draw_fig09_detector_audit),
    ("fig10_reissue",           draw_fig10_reissue),
    ("fig11_consecutive",       draw_fig11_consecutive),
    ("fig11_consecutive_v2",    draw_fig11_consecutive_v2),
    ("fig12_obs_xray",          draw_fig12_obs_xray),
]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out_dir = FIG_ROOT / "tgrs_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = set(sys.argv[1:]) if len(sys.argv) > 1 else None

    try:
        if targets is not None and "reviewer_xray" in targets:
            rev_dir = FIG_ROOT / "tgrs_v1_reviewer_reserve"
            rev_dir.mkdir(parents=True, exist_ok=True)
            draw_reviewer_obs_xray_rank_reversal(rev_dir)
            targets = targets - {"reviewer_xray"}
            if not targets:
                return
        build_tikz_figs(out_dir, targets)
        for stem, fn in PLOT_FUNCS:
            if targets is None or any(stem.startswith(t) for t in targets):
                fn(out_dir)
        if targets is None:
            (out_dir / "fig_numbers_tgrs_v1.json").write_text(
                json.dumps(NUM_TGRS, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(f"[DONE] All 11 plot/tikz figures generated into {out_dir}")
    finally:
        HUB.close()


if __name__ == "__main__":
    main()
