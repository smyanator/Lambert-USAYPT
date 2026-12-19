# USAYPT 2027: Friction On a Roll & Standing Waves

This repository contains the raw experimental data, processing & regression scripts, and figures for two USAYPT 2027 problems:
1. **Friction On a Roll**: front-braked ("Reverse") bicycle braking slip ratio & direct surface friction measurements (`133` PocketLab CSVs in `raw_data/`, `fig1`–`fig11` in `figures/`).
2. **Standing Waves**: Mersenne scaling laws (mass/tension, linear mass density, length) and guitar fretting tension analysis (original Excel/Word files in `raw_data/standing_waves/`, `sw1`–`sw6` in `figures/standing_waves/`).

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

## Reproducing Everything

```bash
pip install numpy pandas scipy matplotlib seaborn pillow
python3 code/process_raw_csvs.py
python3 code/fit_slip_model.py
python3 code/make_figures.py
python3 code/make_mu_relationship_figures.py
python3 code/make_pressure_speed_model_figures.py
```
