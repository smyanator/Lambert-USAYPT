# USAYPT 2027: Friction On a Roll & Standing Waves

This repository contains the experimental data, plotting & regression scripts, and figures for two USAYPT 2027 problems:
1. **Friction On a Roll**: front-braked ("Reverse") bicycle braking slip ratio & direct surface friction measurements (`data/`, `fig1`–`fig11` in `figures/`).
2. **Standing Waves**: Mersenne scaling laws (mass/tension, linear mass density, length) and guitar fretting tension analysis (`data/standing_waves/`, `sw1`–`sw6` in `figures/standing_waves/`).

## Repository Structure

- `code/`:
  - **Friction On a Roll:** `make_figures.py` (`fig1`–`fig3`), `make_mu_relationship_figures.py` (`fig4`–`fig6`), `make_pressure_speed_model_figures.py` (`fig8`, `fig10`), `fit_burckhardt_fig7_9_11.py` (`fig7`, `fig9`, `fig11`).
  - **Standing Waves:** `make_sw_mass_vs_f0.py` (`sw1`), `make_sw_mass_density_vs_f0.py` (`sw2`), `make_sw_inv_length_vs_freq.py` (`sw3`), `make_sw_guitar_pct_dev.py` (`sw4`), `make_sw_fret_vs_pct_dev_base.py` (`sw5`), `make_sw_length_vs_f0_range.py` (`sw6`).
- `data/`:
  - `friction_on_a_roll/`: Friction On a Roll CSVs needed to generate `fig1`–`fig11` (`raw_braking_points.csv`, `raw_braking_windows.csv`, `raw_aggregated_means.csv`, `per_run_fits.csv`, `digitized_braking_points.csv`, `measured_surface_mu.csv`, `burckhardt_regression_summary.csv`, `burckhardt_fig7_9_11_metrics.csv`).
  - `standing_waves/`: The 4 Excel workbooks and 6 cleaned CSVs needed to generate `sw1`–`sw6`.
- `figures/`:
  - `friction_on_a_roll/`: `fig1`–`fig11` (300 dpi PNG) for Friction On a Roll.
  - `standing_waves/`: `sw1`–`sw6` (300 dpi PNG) for Standing Waves.

## Reproducing Figures

```bash
pip install numpy pandas scipy matplotlib openpyxl
python3 code/make_figures.py
python3 code/make_mu_relationship_figures.py
python3 code/make_pressure_speed_model_figures.py
python3 code/fit_burckhardt_fig7_9_11.py
for s in code/make_sw_*.py; do python3 "$s"; done
```
