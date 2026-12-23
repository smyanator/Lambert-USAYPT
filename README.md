# USAYPT 2027: Friction On a Roll & Standing Waves

This repository contains the experimental data, plotting & regression scripts, and **animated GIF figures only** (zero PNGs, zero duplicate animations) for two USAYPT 2027 problems:
1. **Friction On a Roll**: front-braked ("Reverse") bicycle braking slip ratio, rolling-friction ramp tests, tire deflection retests, & direct surface friction measurements (`data/friction_on_a_roll/`, **18 animated GIFs** in `figures/friction_on_a_roll/`).
2. **Standing Waves**: Mersenne scaling laws (mass/tension, linear mass density, length) and guitar fretting tension analysis (`data/standing_waves/`, **12 animated GIFs** in `figures/standing_waves/`).

All 3D figures use a **simultaneous progressive sweep + 1×360° cosine-eased turntable revolution** (`play-once`, `loop=None`). All 2D figures use a **clean left-to-right progressive sweep** (`play-once`, `loop=None`).

## Repository Structure

- `code/`:
  - **Friction On a Roll:** `fit_burckhardt_fig1_2_3.py` (`fig1`–`fig3`), `make_rolling_friction_figures.py` (`fig4`–`fig6`), `make_tire_deflection_figures.py` (`fig7`–`fig10`), `make_combined_braking_3d.py` (`fig11_combined_braking_3d`), `make_combined_rolling_friction.py` (`fig12_combined_rolling_friction`), `make_braking_3d_figures.py` (`fig13`, `fig16`, `fig17`), `make_combined_deformation.py` (`fig14`, `fig15`), `make_rolling_regimes.py` (`fig19`).
  - **Standing Waves:** `make_sw_mass_vs_f0.py` (`sw1`), `make_sw_mass_density_vs_f0.py` (`sw2`), `make_sw_inv_length_vs_freq.py` (`sw3`), `make_sw_guitar_pct_dev.py` (`sw4`), `make_sw_fret_vs_pct_dev_base.py` (`sw5`), `make_sw_length_vs_f0_range.py` (`sw6`), `make_sw_single_harmonic.py` (`*_n3`), `make_sw_3d_figures.py` (`sw1`, `sw3`, `sw4` 3D).
  - **Unified Animation Generators:** `animate_all_3d.py` (all 7 individual 3D GIFs) and `animate_all_2d.py` (all 22 2D sweep GIFs).
- `data/`:
  - `friction_on_a_roll/`: CSVs and workbooks (`raw_braking_points.csv`, `raw_braking_windows.csv`, `raw_aggregated_means.csv`, `digitized_braking_points.csv`, `measured_surface_mu.csv`, `burckhardt_fits_fig1_2_3.csv`, `Linear Regression.xlsx`, `Tire Deflections.xlsx`).
  - `standing_waves/`: The 4 Excel workbooks and 6 cleaned CSVs.
- `figures/`:
  - `friction_on_a_roll/`: **18 animated GIFs** (no PNGs).
  - `standing_waves/`: **12 animated GIFs** (no PNGs).

## Reproducing All 30 Animated GIFs

```bash
pip install numpy pandas scipy matplotlib openpyxl pillow
python3 code/fit_burckhardt_fig1_2_3.py
python3 code/make_rolling_friction_figures.py
python3 code/make_tire_deflection_figures.py
python3 code/make_combined_rolling_friction.py
python3 code/make_combined_deformation.py
python3 code/make_rolling_regimes.py
python3 code/make_braking_3d_figures.py
for s in code/make_sw_*.py; do python3 "$s"; done
python3 code/make_combined_braking_3d.py
python3 code/animate_all_3d.py
python3 code/animate_all_2d.py
find figures -name "*.png" -delete
```
