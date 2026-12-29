# Lambert High School | USAYPT 2027

Experimental datasets, physical modeling scripts, and presentation figures for Lambert High School's **2027 United States Invitational Young Physicists Tournament (USAYPT)** investigations.

---

## Problems Investigated

### 1. Friction On a Roll

An experimental and modeling study of rolling resistance, tire hysteresis deformation, and longitudinal braking slip on a front-braked bicycle across tire pressures, approach speeds, and six surfaces.

**Experimental Methods**
- **Braking Slip Tests:** Paired front and rear wheel angular velocity measurements recorded with PocketLab sensors across varying tire pressures, initial speeds, and surfaces.
- **Rolling Friction Ramp Tests:** Linear regression coast-down trials evaluating rolling resistance as a function of release height, tire pressure, and surface condition.
- **Tire Deformation Retests:** Static deflection measurements paired with PocketLab coast-down CSVs (`0-24 psi`) to quantify rotational deceleration and work lost against motion.
- **Surface Friction Pull Tests:** Direct static ($\mu_s$) and kinetic ($\mu_k$) coefficient measurements across six surfaces (3 pulls each; Vernier GDX-FOR or luggage scale when force exceeded 50 N):
  - School hallway ($\mu_s = 0.495 \pm 0.034$, $\mu_k = 0.446 \pm 0.021$)
  - Classroom floor ($\mu_s = 0.655 \pm 0.003$, $\mu_k = 0.584 \pm 0.007$)
  - Artificial turf ($\mu_s = 0.690 \pm 0.011$, $\mu_k = 0.636 \pm 0.008$)
  - Gravel/Asphalt ($\mu_s = 0.720 \pm 0.025$, $\mu_k = 0.665 \pm 0.023$)
  - Concrete sidewalk ($\mu_s = 0.816 \pm 0.015$, $\mu_k = 0.766 \pm 0.018$)
  - Grass ($\mu_s = 0.846 \pm 0.032$, $\mu_k = 0.770 \pm 0.000$)

**Physical Models**
- **Burckhardt Braking Friction Law:** Multi-start nonlinear least-squares fits modeling braking acceleration as a function of slip ratio $s$ for each surface, pressure, and speed condition:

$$a(s) = A\left(1 - e^{-B(s - s_0)}\right) - C(s - s_0)$$

- **Tire Hysteresis Deformation Model:** Relating angular deceleration $\alpha$ to normal force $F_n$, energy loss fraction per revolution $\beta$, tire deflection $\delta$, and moment of inertia $I$:

$$\alpha = \frac{F_n \beta}{4\pi I}\,\delta$$

- **Numerical Slip Energy Loss:** Direct integration of braking force times relative wheel sliding velocity over each braking interval $[t_0, t_f]$:

$$E_{\text{slip}} = \int_{t_0}^{t_f} m\,a(t)\,v_{\text{slip}}(t)\,dt, \qquad v_{\text{slip}}(t) = \bigl(\omega_{\text{back}}(t) - \omega_{\text{front}}(t)\bigr)r$$

**Figures (`figures/friction_on_a_roll/`, 16:9)**

| Figure | Description | Format | Script |
| :--- | :--- | :--- | :--- |
| `fig1_rolling_friction.gif` | Combined rolling friction across height, pressure, and surface | 2D | `make_combined_rolling_friction.py` |
| `fig1a_rolling_friction_height.gif` | Rolling friction vs. release height | 2D | `make_separate_rolling_friction.py` |
| `fig1b_rolling_friction_pressure.gif` | Rolling friction vs. tire pressure | 2D | `make_separate_rolling_friction.py` |
| `fig2_braking_friction_3d.gif` | Braking friction Burckhardt fits (speed and pressure) | 3D | `make_combined_braking_3d.py` |
| `fig2_braking_friction_surface_3d.gif` | Braking friction Burckhardt fits across 6 surfaces | 3D | `make_combined_braking_3d.py` |
| `fig2a_braking_friction_speed.gif` | Braking friction vs. slip ratio by initial speed | 2D | `make_separate_braking_2d.py` |
| `fig2b_braking_friction_pressure.gif` | Braking friction vs. slip ratio by tire pressure | 2D | `make_separate_braking_2d.py` |
| `fig2c_braking_friction_surface.gif` | Braking friction vs. slip ratio by surface condition | 2D | `make_separate_braking_2d.py` |
| `fig3_deformation_dual_axis_3d.gif` | Dual-axis tire angular deceleration and work vs. deformation and pressure | 3D | `make_combined_deformation_work_3d.py` |
| `fig3b_deformation_energy_loss.gif` | Energy loss per revolution vs. tire deformation (linear fit and 95% CI) | 2D | `make_deformation_energy_loss.py` |
| `fig4_slip_energy_loss.gif` | Slip energy loss vs. average slip ratio across braking trials | 2D | `make_slip_energy_loss.py` |
| `fig5_slip_model_3d.gif` | Slip energy loss model across speed, surface, and pressure | 3D | `make_slip_model.py` |
| `fig6_error_analysis_3d.gif` | Rolling friction trial-by-trial repeatability | 3D | `make_error_analysis_3d.py` |
| `fig6b_rf_sd_summary_3d.gif` | Rolling friction standard deviation and % CV summary | 3D | `make_rf_sd_summary.py` |
| `fig7_braking_error_analysis_3d.gif` | Braking friction trial-by-trial variation (average acceleration) | 3D | `make_bf_error_analysis_3d.py` |
| `fig7b_bf_sd_summary_3d.gif` | Braking friction standard deviation and % CV summary | 3D | `make_bf_def_sd_summary_3d.py` |
| `fig8_deformation_error_analysis_3d.gif` | Deformation trial-by-trial variation (angular deceleration and work) | 3D | `make_def_error_analysis_3d.py` |
| `fig8b_def_sd_summary_3d.gif` | Deformation standard deviation and % CV summary | 3D | `make_bf_def_sd_summary_3d.py` |
| `fig9a_slip_error_propagation_3d.gif` | Slip ratio error propagation across speed, surface, and pressure | 3D | `make_error_propagation_fr.py` |
| `fig9b_accel_error_propagation.gif` | Angular acceleration error propagation across height, surface, and pressure | 2D | `make_error_propagation_fr.py` |
| `appendix/fig2_braking_friction_2d.gif` | Appendix 2D version of `fig2` | 2D | `make_fr_appendix_2d.py` |
| `appendix/fig3_deformation_dual_axis_2d.gif` | Appendix 2D version of `fig3` | 2D | `make_fr_appendix_2d.py` |
| `appendix/fig5_slip_model_2d.gif` | Appendix 2D version of `fig5` | 2D | `make_fr_appendix_2d.py` |

---

### 2. Standing Waves

An experimental verification of Mersenne's scaling laws for vibrating strings and a quantitative evaluation of equal-temperament guitar fretting deviation across six strings.

**Scaling Laws & Key Results**
- **Tension Scaling:** Linear fit of fundamental frequency $f_0$ against $\sqrt{T}$ ($f_0 \propto \sqrt{T}$), plus third-harmonic ($n = 3$) and 3D harmonic-surface analyses.
- **Linear Mass Density Scaling:** Fundamental and third-harmonic frequency dependence on $\mu$.
- **Length Scaling:** Fundamental and third-harmonic frequency dependence on $1/L$ ($f_0 \propto L^{-1}$), along with total frequency range vs. string length.
- **Guitar Fretting Accuracy:** Percent deviation from ideal equal-temperament frequencies across all 6 strings (E4, B3, G3, D3, A2, E2) and frets 1-12 yielded a mean deviation of $+0.042\%$, pooled standard deviation of $0.425\%$, and $p = 0.404$.

**Figures (`figures/standing_waves/`, 4:3)**

| Figure | Description | Format | Script |
| :--- | :--- | :--- | :--- |
| `sw1_mass_vs_base_freq.gif` | Base frequency vs. $\sqrt{T}$ linear fit | 2D | `make_sw_mass_vs_f0.py` |
| `sw1_mass_vs_base_freq_n3.gif` | Third harmonic ($n = 3$) frequency vs. tension | 2D | `make_sw_single_harmonic.py` |
| `sw1_mass_3d.gif` | Tension harmonic surface across mass and harmonic number | 3D | `animate_all_3d.py` |
| `sw2_mass_density2_vs_base_freq.gif` | Base frequency vs. linear mass density | 2D | `make_sw_mass_density_vs_f0.py` |
| `sw2_mass_density2_vs_base_freq_n3.gif` | Third harmonic ($n = 3$) frequency vs. linear mass density | 2D | `make_sw_single_harmonic.py` |
| `sw3_inv_length_vs_freq.gif` | Base frequency vs. inverse string length ($1/L$) | 2D | `make_sw_inv_length_vs_freq.py` |
| `sw3_inv_length_vs_freq_n3.gif` | Third harmonic ($n = 3$) frequency vs. inverse length | 2D | `make_sw_single_harmonic.py` |
| `sw3_inv_length_3d.gif` | Length harmonic surface across $1/L$ and harmonic number | 3D | `animate_all_3d.py` |
| `sw4_guitar_pct_dev.gif` | Grouped guitar fretting % deviation (frets 1-12, all strings) | 2D | `make_sw_guitar_pct_dev.py` |
| `sw4_guitar_pct_dev_3d.gif` | Grouped 3D bar chart of guitar fretting % deviation | 3D | `make_sw4_guitar_3d_bars.py` |
| `sw4_string1_E4.gif` - `sw4_string6_E2.gif` | Individual per-string fretting % deviation bar charts (6 figures) | 2D | `make_sw_guitar_per_string.py` |
| `sw5_fret_vs_pct_dev_base.gif` | Fret number vs. % deviation from baseline | 2D | `make_sw_fret_vs_pct_dev_base.py` |
| `sw6_length_vs_range_base_freq.gif` | String length vs. fundamental frequency range | 2D | `make_sw_length_vs_f0_range.py` |

---

## Repository Structure

```text
Lambert-USAYPT/
├── code/                               # 30 analysis, plotting, and animation scripts
│   ├── animate_all_2d.py               # Shared 2D progressive-sweep GIF generator
│   ├── animate_all_3d.py               # Shared 3D turntable GIF generator (SW)
│   ├── format_gif_16x9.py              # Exact 16:9 canvas formatter (Friction On a Roll)
│   ├── format_sw_3d_4x3.py             # Exact 4:3 canvas formatter (Standing Waves)
│   ├── trim_gif_whitespace.py          # Union-bbox whitespace trimmer
│   ├── fit_burckhardt_fig1_2_3.py      # Multi-start Burckhardt nonlinear fitting
│   ├── make_*                          # Figure-specific analysis and rendering scripts
├── data/
│   ├── friction_on_a_roll/             # Workbooks, processed CSVs, and 8 coast-down CSVs
│   └── standing_waves/                 # 4 scaling-law/fretting workbooks and 6 CSVs
├── figures/
│   ├── friction_on_a_roll/             # 20 main + 3 appendix animated GIFs (16:9)
│   └── standing_waves/                 # 18 animated GIFs (4:3)
└── README.md
```

---

## Reproducing the Figures

Install the required Python packages:

```bash
pip install numpy pandas scipy matplotlib openpyxl pillow
```

Run the analysis and figure scripts from the repository root:

```bash
# Friction On a Roll: fits and core figures
python3 code/fit_burckhardt_fig1_2_3.py
python3 code/make_combined_rolling_friction.py
python3 code/make_separate_rolling_friction.py
python3 code/make_combined_braking_3d.py
python3 code/make_separate_braking_2d.py
python3 code/make_combined_deformation_work_3d.py
python3 code/make_deformation_energy_loss.py
python3 code/make_slip_energy_loss.py
python3 code/make_slip_model.py

# Friction On a Roll: error analysis and 2D appendix
python3 code/make_error_analysis_3d.py
python3 code/make_rf_sd_summary.py
python3 code/make_bf_error_analysis_3d.py
python3 code/make_def_error_analysis_3d.py
python3 code/make_bf_def_sd_summary_3d.py
python3 code/make_error_propagation_fr.py
python3 code/make_fr_appendix_2d.py

# Standing Waves
python3 code/make_sw_mass_vs_f0.py
python3 code/make_sw_mass_density_vs_f0.py
python3 code/make_sw_inv_length_vs_freq.py
python3 code/make_sw_single_harmonic.py
python3 code/make_sw_guitar_pct_dev.py
python3 code/make_sw4_guitar_3d_bars.py
python3 code/make_sw_guitar_per_string.py
python3 code/make_sw_fret_vs_pct_dev_base.py
python3 code/make_sw_length_vs_f0_range.py
python3 code/animate_all_3d.py
```

All 3D figures render a 5.0 s progressive intro sweep followed by a continuous cosine-eased turntable revolution (55.8 s/turn, looping). All 2D figures render a 60-frame (6.04 s) left-to-right progressive sweep (play-once). Every output GIF is formatted to exact presentation aspect ratio (16:9 for Friction On a Roll, 4:3 for Standing Waves) and kept under 48 MB.
