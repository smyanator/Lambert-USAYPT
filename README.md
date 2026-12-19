# USAYPT 2027 — Friction On a Roll & Standing Waves

This repository contains the raw experimental data, processing & regression scripts, and publication-style (`/pro-figures`) figures for two USAYPT 2027 problems:
1. **Friction On a Roll** — front-braked ("Reverse") bicycle braking slip ratio & direct surface friction measurements (`133` PocketLab CSVs in `raw_data/`, `fig1`–`fig11` in `figures/`).
2. **Standing Waves** — Mersenne scaling laws (mass/tension, linear mass density, length) and guitar fretting tension analysis (original Excel/Word files in `raw_data/standing_waves/`, `sw1`–`sw6` in `figures/standing_waves/`).

## Repository Structure

- `raw_data/`:
  - `*.csv`: All `133` original PocketLab CSVs (`50 Hz`, byte-for-byte unchanged, mapped and renamed to their trial IDs; mapping logged in `data/raw_filename_mapping.csv`).
  - `standing_waves/`: Original Standing Waves Excel workbooks and `Frequency Parameters Data.docx`.
- `code/`:
  - **Friction On a Roll:** `process_raw_csvs.py`, `fit_slip_model.py`, `make_figures.py`, `make_mu_relationship_figures.py`, `make_pressure_speed_model_figures.py`, `fit_burckhardt_fig7_9_11.py`, `draw_pull_setup.py`, plus legacy `braking_slip_model.py` & `digitize_plots.py`.
  - **Standing Waves:** `make_sw_mass_vs_f0.py`, `make_sw_mass_density_vs_f0.py`, `make_sw_inv_length_vs_freq.py`, `make_sw_guitar_pct_dev.py`, `make_sw_fret_vs_pct_dev_base.py`, `make_sw_length_vs_f0_range.py`.
- `data/`: Processed Friction On a Roll CSVs (`raw_braking_*.csv`, `measured_surface_mu.csv`, `burckhardt_*.csv`) and `data/standing_waves/` (cleaned CSVs for `sw1`–`sw6`).
- `figures/`:
  - `fig1`–`fig11` + `pull_test_setup` (300 dpi PNG + TrueType PDF) and `CAPTIONS.md` for Friction On a Roll.
  - `standing_waves/`: `sw1`–`sw6` (300 dpi PNG + TrueType PDF) and `CAPTIONS.md` for Standing Waves.

## Summary of Proper Burckhardt Nonlinear Regressions (`data/burckhardt_regression_summary.csv`)

All three models use the Burckhardt curve with braking-onset baseline $a_{\text{base}} \approx 1.01\text{ m/s}^2$ ($C \to 0$ limit, every parameter $p < 7\times 10^{-15}$):

| Factor | Burckhardt Regression Equation | $R^2$ (Adj $R^2$) | CV $R^2$ | RMSE (m/s²) | Samples (Runs) |
|---|---|---:|---:|---:|---|
| **Surface ($\mu_k$)** | $a(s,\mu_k) = 1.022 + 1.850(1 - e^{-B\max(s - s_0,\,0)})$, rigid: $(36.31,\, 0.0265 - 0.0264\,\mu_k)$, Turf: $(14.08,\, 0.0365)$ | `0.633` (`0.631`) | `0.600` | `0.446` | `1,360` (`25`) |
| **Tire Pressure ($P$)** | $a(s,P) = 1.015 + 1.812(1 - e^{-48.44\max(s - s_0(P),\,0)})$, $s_0(P) = -0.0236 + 0.00306\,P - 4.10\times 10^{-5}\,P^2$ | `0.747` (`0.746`) | `0.729` | `0.383` | `1,562` (`28`) |
| **Initial Speed ($\omega_0$)** | $a(s,\omega_0) = 1.014 + 2.598(1 - e^{-23.46\max(s - s_0(\omega_0),\,0)})$, $s_0(\omega_0) = 0.2700 - 0.0778\,\omega_0 + 0.00583\,\omega_0^2$ | `0.861` (`0.860`) | `0.839` | `0.386` | `594` (`13`) |

See [REPORT.md](REPORT.md) for the complete analysis and [figures/CAPTIONS.md](figures/CAPTIONS.md) for figure captions and the colour/marker key.

## Reproducing Everything

```bash
pip install numpy pandas scipy matplotlib seaborn pillow
python3 code/process_raw_csvs.py
python3 code/fit_slip_model.py
python3 code/make_figures.py
python3 code/make_mu_relationship_figures.py
python3 code/make_pressure_speed_model_figures.py
```
