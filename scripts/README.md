# scripts/ — data, training helpers and probes

Experiment IDs refer to [`docs/decisions.md`](../docs/decisions.md).

## Data (open-data rebuild & forward evaluation)

| script | what it does |
|---|---|
| `download/run_all.py` | whole pipeline: smoke test, calibration on the 96 test flares, full download, `events_latis.npz` |
| `download/fetch_fism2.py`, `download/fetch_goes_xrs.py`, `download/fetch_extras.py` | FISM2 fism_flare_hr (LASP LISIRD), GOES XRS 1-min science files (NOAA NCEI), daily F10.7 (NRCan); `--stage test / all / forward` |
| `download/calibrate.py`, `download/build_events.py`, `download/common.py` | reconstruction rules fixed on the test flares; event dataset; shared helpers and event lists |
| `download/fetch_goes_xrs_ops.py` | operational (archived real-time) GOES XRS files (P11) |
| `download/probe_f107.py`, `add_f107_lisird.py` | F10.7 sources before 2004-10-28 and filled feature (P14) |
| `download/fetch_hek_forward.py` | HEK SWPC M/X records for Solar Cycle 25 forward confirmation (P17; then `python -m src.data.flare_list --forward`) |
| `build_goes_post.py`, `build_goes_ops.py`, `build_goes_next.py` | GOES windows after the peak (P7), operational windows (P11), windows ending at the next declared maximum (P13) |
| `x_build_inputs.py` | builds combined events inputs for forward baseline / ablation runs (`patch_v24`–`v25`) |
| `x_build_recent.py` | builds recent-2-year retraining inputs (`X12`, `patch_v27`) |
| `x_fetch_euv.py` | downloads and reduces SDO/EVE and GOES-R EUVS 30.4 nm satellite observations (`X6` / `X6b` / `X6L`, `patch_v28`) |
| `x_fism2_latency.py` | logs empirical FISM2 public release latency (`patch_v28`) |
| `zenodo_xy_from_package.py`, `decode_zenodo_xy.py`, `assemble_zenodo_event_metrics.py`, `make_events_nc.py` | authors' test arrays and metrics from their Zenodo package |
| `build_zenodo_dataset.py` | data record of the paper for Zenodo (no training) |

## Training and model helpers

| script | what it does |
|---|---|
| `tune_optuna.py` | Optuna re-tuning (`I-10`; `P21` with `--exp-id` and forward flares) |
| `make_p3_configs.py`, `run_queue.sh`, `run_full_suite.sh`, `run_full_suite.ps1` | Phase-3 configs and run helpers |
| `converter_refit/` | CPU refit of the Residual FCN & Linear GOES → FISM2 converters for figure diagnostics |
| `arch_costs.py` | parameter count, training time and inference latency of the architectures |

## Reports, checks and probes

| script | what it does |
|---|---|
| `report_repro.py`, `ledger.py`, `final_compare.py` | Phase 1 reproduction tables, Phase 3 ledger, final comparison (CV96) |
| `validate_metrics_authors.py`, `validate_metrics_powerlaw.py` | evaluation code check against the authors' metrics |
| `continuous_detector.py` | armed detector on two continuous years of GOES XRS-B (analysis A1) |
| `probe_goes_operational.py`, `probe_fism2_latest.py`, `probe_p23.py` | public archive availability probes (P10, P12, stage A of P17–P21) |
| `p23_repro_check.py` | checks that retrained models reproduce frozen predictions (P17) |
| `rt_archive.py` | archives the SWPC real-time GOES X-ray feed for the deferred shadow run (P19) |
