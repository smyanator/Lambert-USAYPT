# USAYPT 2027: Friction On a Roll & Standing Waves

This repository contains the experimental data, plotting & regression scripts, and figures for two USAYPT 2027 problems:
1. **Friction On a Roll**: front-braked ("Reverse") bicycle braking slip ratio, rolling-friction ramp tests, tire deflection retests, & direct surface friction measurements (`data/friction_on_a_roll/`, `fig1`–`fig17`, `fig19` in `figures/friction_on_a_roll/`).
2. **Standing Waves**: Mersenne scaling laws (mass/tension, linear mass density, length) and guitar fretting tension analysis (`data/standing_waves/`, `sw1`–`sw6` in `figures/standing_waves/`).

## Repository Structure

- `code/`:
  - **Friction On a Roll:** `fit_burckhardt_fig1_2_3.py` (`fig1_surface`, `fig2_pressure`, `fig3_speed`), `make_rolling_friction_figures.py` (`fig4_rolling_height`, `fig5_rolling_pressure`, `fig6_rolling_surface`), `make_tire_deflection_figures.py` (`fig7_deflection_pressure_vs_lnp`, `fig8_deflection_pressure_vs_vdef`, `fig9_deflection_vdef_vs_aa`, `fig10_deflection_def2_vs_aa`), `make_combined_braking_trends.py` (`fig11_combined_braking_trends`), `make_combined_rolling_friction.py` (`fig12_combined_rolling_friction`), `make_braking_3d_figures.py` (`fig13_pressure_3d`, `fig16_surface_3d`, `fig17_speed_3d`), `make_combined_deformation.py` (`fig14_combined_deformation`, `fig15_deformation_3d`), `make_rolling_regimes.py` (`fig19_rolling_regimes`), `animate_pressure_3d.py` (`fig13_pressure_3d_*.gif`), `animate_remaining_friction_3d.py` (`fig15`, `fig16`, `fig17` sweep GIFs).
  - **Standing Waves:** `make_sw_mass_vs_f0.py` (`sw1`), `make_sw_mass_density_vs_f0.py` (`sw2`), `make_sw_inv_length_vs_freq.py` (`sw3`), `make_sw_guitar_pct_dev.py` (`sw4`), `make_sw_fret_vs_pct_dev_base.py` (`sw5`), `make_sw_length_vs_f0_range.py` (`sw6`), `make_sw_3d_and_animate.py` (`sw1`, `sw3`, `sw4` 3D PNGs + sweep GIFs).
- `data/`:
  - `friction_on_a_roll/`: Friction On a Roll CSVs and workbooks needed to generate `fig1`–`fig10` (`raw_braking_points.csv`, `raw_braking_windows.csv`, `raw_aggregated_means.csv`, `digitized_braking_points.csv`, `measured_surface_mu.csv`, `burckhardt_fits_fig1_2_3.csv`, `Linear Regression.xlsx`, `Tire Deflections.xlsx`).
  - `standing_waves/`: The 4 Excel workbooks and 6 cleaned CSVs needed to generate `sw1`–`sw6`.
- `figures/`:
  - `friction_on_a_roll/`: `fig1`–`fig17`, `fig19` (300 dpi PNG) and slow play-once 3D sweep GIFs for Friction On a Roll.
  - `standing_waves/`: `sw1`–`sw6` (300 dpi PNG), plus 3D PNGs and sweep GIFs for `sw1`, `sw3`, and `sw4`.

## Reproducing Figures

```bash
pip install numpy pandas scipy matplotlib openpyxl
python3 code/fit_burckhardt_fig1_2_3.py
python3 code/make_rolling_friction_figures.py
python3 code/make_tire_deflection_figures.py
python3 code/make_combined_braking_trends.py
python3 code/make_combined_rolling_friction.py
python3 code/make_braking_3d_figures.py
python3 code/make_combined_deformation.py
python3 code/make_rolling_regimes.py
python3 code/animate_pressure_3d.py
python3 code/animate_remaining_friction_3d.py
for s in code/make_sw_*.py; do python3 "$s"; done
```
