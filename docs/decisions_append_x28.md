
## 2026-12-02 — patch_v28: X6 (= P20) fixed in detail before any EUV observation is downloaded; reading of the FISM2 publication delay; results of patch_v27 recorded
Written by the monitor session after the results of patch_v27 (results_x27/, 2026-12-02 10:47 server time) and appended here
before the downloads of this patch. The author asked for the next experiment (2026-12-02); X6 is the P20 entry of 2026-11-30
with the additions of the design file of 2026-11-30 (X6). Nothing here changes OPIF. Descriptive only: no
family, no adoption rule. No flare with a catalogue peak from 2026-11-01 on is scored.

### Results of patch_v27 (for the record; tables in results_x27/)
- X11-A (level calibration with recent flares, exploratory): -1.88 [-2.18, -1.61] / -1.87 [-2.13, -1.62] pt -> "reduces".
  X11-B (OPIF vs Kim et al. models with GOES input, both calibrated): -2.47 [-3.06, -1.64] / -2.72 [-3.20, -2.25] -> "OPIF is
  more accurate". X11-C (calibrated OPIF vs Kim setting): no statement.
- X12 (retraining with 563 forward isolated flares of 2023-04..2024-12): X12-A +0.51 [-0.10, +1.20] / +0.26 [-0.15, +0.70],
  X12-B +0.73 [-0.11, +1.63] / +1.33 [+0.67, +2.11] -> no statement holds; by the reading fixed in advance, two more years of
  flares did not help and periodic retraining is not recommended.
- X13 (other networks): X13-A +0.15 [+0.07, +0.23] / -0.05 [-0.33, +0.38], X13-B -0.05 / -0.08 -> no statement holds; OPIF stays
  GRU-z / FCN-z; S-F is not run.

### FISM2 publication delay (evidence collected 2026-12-02; no experiment)
- No document read states a delay: FISM2 ReadMe (2020), the LASP space weather page, the README of github.com/sdo-eve/FISM, the
  abstract of Chamberlin et al. (2020). The full text of that paper could not be retrieved.
- Directory listings of the LASP server (lasp.colorado.edu/eve/data_access/evewebdata/fism/, read 2026-12-02): newest daily file
  FISM_daily_2026334 (2026-11-30), newest 60-second flare file FISM_60sec_2026327 (2026-11-23), both written 2026-12-01. Every
  2026 file from day 175 (2026-06-24) on carries the stamp 2026-12-01; older files carry a stamp exactly 160 days after their
  data date. Reading: the daily product is about 1 day and the flare product about 8 days behind real time, and the last ~160
  days are written again every day, so recent values are provisional.
- Own probe of 2026-11-30 10:06 (run_logs, probe_p23_report.txt): fism_flare_hr returned values for 2026-11-20 12:00, i.e. the
  flare product was at most 10 days behind.
- Consequences noted for later decisions: (1) the latency of 7 days assumed in X11 is shorter than the delay seen (about 8
  days); the monitor proposes 14 days for S-E (X11 with 14 days on the forward flares: -1.84 [-2.14, -1.57] / -1.84 [-2.10,
  -1.59]); the author decides. (2) The FISM2 targets of the forward flares peaking after about 2026-06-22 were provisional when
  downloaded (2026-11-30). A re-download after 2027-04-09 (160 days after 2026-10-31) and a comparison with the stored targets
  is proposed (not designed yet). (3) scripts/x_fism2_latency.py records the same reading on every run (step LATENCY).

### X6 - EUV bands against observations (P20 of 2026-11-30, details fixed here)
- Seen before this was written: no EUV observation of any flare (the probe of 2026-11-30 listed file names and one file
  header only). Known from earlier experiments: in the EUV bands the forecast error against FISM2 is almost entirely a level
  per flare (shape error 0.8 / 2.8 / 0.4 % after removing it).
- Observations and reduction (scripts/x_fetch_euv.py):
  (a) SDO/EVE Level 2 spectra, files EVS_L2_YYYYDDD_HH_vvv_rr.fit.gz (10 s, 0.02 nm), MEGS-A period 2010-05-01 .. 2014-05-26.
      Band irradiance = sum of the irradiance over the bins with lo <= wavelength < hi, times the bin width, for 9.0-9.9,
      13.0-13.9 and 30.0-30.9 nm. A spectrum counts for a band when every bin of the band is finite and not the missing value
      (-1); a minute has a value when at least 3 of its spectra count (mean of them). The FLAGS column is recorded, not used.
  (b) GOES-R EXIS EUVS Level 2 one-minute files (euvs-l2-avg1m_science; euvs-l2-avg1m where no science file exists), variable
      irr_304 (He II 30.4 nm line) with irr_304_flag = 0 (good_quality), for the 30.0-30.9 nm band, from 2017-02-07. Satellite =
      the one of the flare's XRS input when it is GOES-16/17/18/19, otherwise or with fewer than 150 good minutes the next of
      16, 18, 19, 17; the one with the most good minutes is used. Source (science / operational) is recorded per flare.
  Minutes -60 .. +179 from the catalogue peak minute are stored; minute 0 is the peak minute, as for the targets.
- Flares: (a) EVE - the rebuilt test flares (31 in the period) and the validation flares in the period (reported separately;
  the validation flares were used for early stopping and for the intervals, never for fitting); (b) EUVS - the forward flares
  (isolated; isolated without the flares of rule D; outside the rule) and the test / validation flares from 2017-02-07.
  A flare and band enter with at least 150 observed minutes of the 180 and finite values on both sides.
- Quantities per flare and band, log10, on the observed minutes (notebooks/x_euv_analysis.py):
  shape error = RMS of (A - observation) after removing its mean (dex); correlation of the two log profiles; offset = mean of
  (A - observation) (for EUVS a line is compared with a band, so only the spread of the offset is read); decay amplitude =
  maximum of the 5-min running mean minus the mean of minutes 150-179 (dex). The P20 entry named "relative enhancement (peak /
  pre-flare)"; the events files hold no FISM2 EUV values before the peak, so the amplitude inside the 180 minutes replaces it.
  A = FISM2 target; OPIF forecast (mean of the 5 seeds; GRU-z and FCN-z); forecasts of the Kim setting, of the Kim et al. model
  with GOES input (same architecture) and of OPIF without the context inputs.
- Reported (flare bootstrap, 10,000): the main descriptive comparison of P20 - shape error OPIF-vs-observation minus
  FISM2-vs-observation; the same for the correlation; shape error OPIF minus each comparison arm (design file addition);
  decay amplitude FISM2 - observation and OPIF - observation; the level offset and its spread. The level calibration of X11
  does not enter: a constant per flare and band cancels in every quantity except the offset.
- How it will be read (fixed now): if FISM2 itself is far from the observed shape (shape error of FISM2 against the observation
  comparable to or larger than that of the forecast against FISM2), the EUV skill of every model in this benchmark is a
  statement about reproducing FISM2, and the paper says so with these numbers; if FISM2 is close to the observed shape, the
  forecast-against-observation numbers are reported as the independent check that Kim et al. list as future work.
- Volume: about 70 flares x 4-5 hourly EVE files of about 20 MB (not kept), about 650 daily EUVS files.
