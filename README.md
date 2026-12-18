# USAYPT 2027: Friction On a Roll — Braking Slip Ratio & Friction Analysis

All primary braking data are the **front-braked ("Reverse")** bicycle trials at wheel radius $R = 0.33\text{ m}$, processed directly from the `133` original PocketLab CSVs (`65` synchronized Front/Back wheel pairs plus `3` unpaired single-wheel files) in `raw_data/`, paired with direct static and kinetic friction pull tests (`n = 3` per surface) in `data/measured_surface_mu.csv`.

## Repository Structure

- `raw_data/`: All `133` original PocketLab CSVs (`50 Hz`, byte-for-byte unchanged, mapped and renamed to their trial IDs; mapping logged in `data/raw_filename_mapping.csv`).
- `code/`:
  - `process_raw_csvs.py`: Synchronizes Front and Back wheels on pre-peak spin-up, applies a zero-phase 4th-order Butterworth low-pass filter (`fc = 4.0 Hz`, `fs = 50 Hz`), identifies per-trial braking windows, and writes `data/raw_braking_windows.csv`, `data/raw_braking_points.csv`, and `data/raw_aggregated_means.csv`.
  - `fit_slip_model.py`: Fits per-run Burckhardt curves to `data/raw_braking_points.csv` and writes `data/per_run_fits.csv` and `data/condition_summary.csv`.
  - `make_figures.py`: Generates `figures/fig1_pressure`, `figures/fig2_speed`, and `figures/fig3_surface` (PNG + PDF) using `pro-figures` (`pubstyle.py`).
  - `make_mu_relationship_figures.py`: Fits and generates the friction-relationship figures (`figures/fig4_mu_vs_decel`, `figures/fig5_mu_vs_slip`, `figures/fig6_combined_mu_slip_model`, `figures/fig7_combined_law_vs_data`).
  - `make_pressure_speed_model_figures.py`: Fits and generates the pressure and initial-speed braking-law figures (`figures/fig8_pressure_model`, `figures/fig9_pressure_law_vs_data`, `figures/fig10_speed_model`, `figures/fig11_speed_law_vs_data`).
  - `draw_pull_setup.py`: Generates the 1-person friction pull-test schematic (`figures/pull_test_setup.{png,pdf}`).
  - `braking_slip_model.py` & `digitize_plots.py`: Legacy single-pair CLI and earlier PNG-digitizer (`data/digitized_braking_points.csv` retained for `S6` `T6-1`, which has no Back Wheel CSV in `raw_data/`).
- `data/`: Processed braking windows, point-level braking samples, `0.010`-slip binned means, per-run Burckhardt fits, condition summary, filename mapping, and direct pull-test friction measurements (`measured_surface_mu.csv`).
- `figures/`: All 11 publication figures (`fig1`–`fig11`, 300 dpi PNG + TrueType PDF), `pull_test_setup.{png,pdf}`, `CAPTIONS.md`, and archived prior figure sets (`_superseded_*`).

## Summary of Fitted Laws (Selected by Highest $R^2$ & Leave-One-Run-Out CV)

| Factor | Selected Functional Form | $R^2$ ($r$) | CV $R^2$ | RMSE (m/s²) | Samples (Runs) |
|---|---|---:|---:|---:|---|
| **Surface ($\mu_k$)** | $a(s,\mu_k) = \frac{2.840}{1 + e^{-B(s - s_0)}}$, rigid: $(50.34,\, 0.0400 - 0.0390\,\mu_k)$, Turf: $(25.16,\, 0.0567)$ | `0.625` (`0.791`) | `0.594` | `0.451` | `1,360` (`25`) |
| **Tire Pressure ($P$)** | $a(s,P) = \frac{2.851}{1 + e^{-61.73(s - s_0(P))}}$, $s_0(P) = -0.0180 + 0.00288\,P - 3.65\times 10^{-5}\,P^2$ | `0.723` (`0.851`) | `0.706` | `0.400` | `1,562` (`28`) |
| **Initial Speed ($\omega_0$)** | $a(s,\omega_0) = \frac{3.558}{1 + e^{-40.15(s - s_0(\omega_0))}}$, $s_0(\omega_0) = 0.2777 - 0.0756\,\omega_0 + 0.00570\,\omega_0^2$ | `0.852` (`0.923`) | `0.826` | `0.398` | `594` (`13`) |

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
