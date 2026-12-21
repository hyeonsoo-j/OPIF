# Figure style (IEEE TGRS)

All 16 main-text figures share one color grammar and typography system.
Shared styling hub: `notebooks/tgrs_figures/v16_style.py`; quantitative Matplotlib generator: `notebooks/tgrs_figures/draw_tgrs_plots_v1.py`; TikZ diagrams: `notebooks/tgrs_figures/tikz/*.tex` (shared definitions in `tikz_common_style.tex`).

| color | meaning | used for |
|---|---|---|
| grey / black (`#B0B0B0`, `#8A8A8A`, `#333333`, `#181818`) | data, baselines, and shared backbone | observed waveforms, raw GOES inputs, Kim et al. (2026) benchmark models (paired with fine `//` hatch on bar plots), and neutral cool-grey 5-seed ensemble cards in architecture diagrams |
| green (`#3C7659`, `#8CC5A6`, `#2E6B4E`) | Solar Level Anchor (SLA) | prior-day `F10.7` solar radio flux, 24-h GOES XRS-B background median, SLA single-component ablations, and `Kim Net (GOES + SLA)` comparison bars |
| orange (`#DF7329`, `#EB9254`, `#F2C7A9`, `#F9E3D4`) | proposed OPIF method and operational rules | Residual FCN GOES→FISM2 scale converter, OPIF (`GRU-z`, `FCN-z`) forecasts, split-conformal 90 % prediction intervals, armed peak detector (`+2 min` first issue), `+10 min` X-ray re-issue, and next-declaration replacement |
| amber (`#F0A830`, `#FFB703`) | FISM2 reference and target defects | `OPIF (Kim Setting, FISM2)` post-hoc reference bars and detected FISM2 flat-target defect markers (`^` triangles in Cycle-25 forward scatter) |

## Typography and layout rules

- **Font**: 100 % English Times New Roman with STIX math (`pdf.fonttype = 42`, `svg.fonttype = 'none'`); TikZ diagrams compile with XeLaTeX and `\setmainfont{Times New Roman}`.
- **Axes and borders**: de-boxed axes (top and right spines disabled, 0.6–0.7 pt black left/bottom spines and bar edges), subtle dashed gridlines, and borderless legends.
- **Native print widths**: Matplotlib plots are rendered 1:1 at IEEE TGRS single-column width (`3.48 in`); overview architecture (`fig03_overview_arch_v10.tex`) uses two-column width (`~7.15 in`).
