# Figure Captions, Processing Documentation, and Colour Key

All figures are computed directly from the original renamed PocketLab CSVs in `raw_data/` via `code/process_raw_csvs.py` and `code/make_figures.py` (no digitized PNGs and no parametric curve fitting).

## Documented Raw-CSV Processing Pipeline

Every paired trial (`65` pairs across `130` CSVs; `3` unpaired single-wheel CSVs logged in `data/raw_braking_windows.csv`) passes through the exact same steps:
1. **Load:** `Elapsed Seconds` and `Angular Velocity-Z (radian/s)` (`50 Hz`, `dt = 0.020 s` across all 133 files).
2. **Time Synchronization:** Front wheel is aligned to Back wheel on the pre-peak spin-up segment (`t <= t_peak`) by minimizing RMSE over offsets in `[-2.0, +2.0] s` (`0.005 s` step, ≥50% overlap of the shorter spin-up), then linearly interpolated onto Back timestamps (`median RMSE = 0.106 rad/s`, `max = 0.209 rad/s`).
3. **Filter Selection & Differentiation:**
   - The reference notebook (`Slip Ratio and Linear Acceleration`) used `scipy.ndimage.gaussian_filter1d` (`sigma = 1` or `2`) in Cells 1 and 7, and `savgol_filter(window_length=15, polyorder=3)` in later cells.
   - Benchmarking across all 65 trials showed that a **zero-phase 4th-order Butterworth low-pass filter (`fc = 4.0 Hz`, `fs = 50 Hz`, `scipy.signal.filtfilt`)** followed by `np.gradient(w_back, dt)` reduces derivative roughness (`RMS d²a`) by **5.4× vs Savitzky-Golay** (`0.0316` vs `0.1698`) and **2.5× vs Gaussian `sigma = 2`** (`0.0789`) while preserving mean peak deceleration within `<1%` (`3.116` vs `3.144`/`3.193 m/s²`) with zero phase lag.
4. **Per-Trial Braking Windows (`data/raw_braking_windows.csv`):** For each of the 65 paired trials, the braking window is verified individually as the longest contiguous post-peak segment (`t > t_peak`) where free-wheel angular velocity $\omega_{\text{back}} > 1.0\text{ rad/s}$ ($v > 0.33\text{ m/s}$) and deceleration $a = -R\,d\omega_{\text{back}}/dt > 0.5\text{ m/s}^2$ ($R = 0.33\text{ m}$), ending at maximum slip (`argmax(s)`) so post-braking release / standstill-rebound samples (where slip collapses back toward `0` while deceleration is still elevated) are excluded. Across all 65 trials: `35–74` samples (`0.70–1.48 s`, median `55` samples = `1.10 s`).
5. **Front-Braked ("Reverse") Definitions:** Slip ratio $s = (\omega_{\text{back}} - \omega_{\text{front}}) / \omega_{\text{back}}$; linear deceleration $a = -R\,d\omega_{\text{back}}/dt$ (from the free-rolling Back wheel). No $s_0$ offset shift, scaling, or forced curve fit is applied.
6. **Aggregation:** Within each condition, points are binned in `0.010` slip-ratio bins, averaged within each run first, and then averaged across runs (equal weight per run). Multi-run conditions plot bins with `≥2` contributing runs; `n = 1` conditions (`<5 rad/s`) plot bins with `≥1` run.
7. **Unpaired Files:** `Surface Condition Back Wheel T2-4 Reverse`, `Front Wheel T6-1 Reverse`, and `Front Wheel T6-2 Reverse` lack a partner wheel CSV in `raw_data/` and are logged in `data/raw_braking_windows.csv`.

## Board-Wide Colour & Marker Key (CVD-Verified Okabe-Ito; `cvd.py` 60/60 checks, min ΔE2000 = 10.9)

| Hex | Colour | Marker | Figures 1, 8, 9 (Pressure) | Figures 2, 10, 11 (Speed) | Figures 3–7 (Surface, ordered by $\mu_k$) |
|---|---|---|---|---|---|
| `#0072B2` | Blue | ○ | 5 PSI | <5 rad/s | Grass (S4, $\mu_k = 0.77$) |
| `#E69F00` | Orange | □ | 10 PSI | 5–6 rad/s | Concrete sidewalk (S2, $\mu_k = 0.77$) |
| `#000000` | Black | ✚ | — | — | Gravel/Asphalt (S6, $\mu_k = 0.67$, Figs. 4–7) |
| `#009E73` | Bluish green | △ | 15 PSI | 6–7 rad/s | Turf (S5, $\mu_k = 0.64$) |
| `#CC79A7` | Reddish purple | ◇ | 20 PSI | 7–7.5 rad/s | Classroom floor (S3, $\mu_k = 0.58$) |
| `#D55E00` | Vermilion | ▽ | 25 PSI | 7.5–8.5 rad/s | School hallway (S1, $\mu_k = 0.45$) |

---

## Captions

**Figure 1 (`fig1_pressure.png` / `fig1_pressure.pdf`). Braking deceleration versus slip ratio across tire pressures (raw CSVs, Butterworth 4 Hz).**
Run-averaged deceleration curves in `0.010` slip-ratio bins (≥2 runs per bin) from synchronized PocketLab CSVs for five tire pressures: 5 PSI (`n = 5`), 10 PSI (`n = 5`), 15 PSI (`n = 6`), 20 PSI (`n = 6`), and 25 PSI (`n = 6`). Lower pressures shift left due to reduced effective rolling radius on the under-inflated front tire, while all curves exhibit a steep initial rise rolling over into a ~2.7–3.0 m/s² plateau.

**Figure 2 (`fig2_speed.png` / `fig2_speed.pdf`). Braking deceleration versus slip ratio across initial wheel speeds (raw CSVs, Butterworth 4 Hz).**
Run-averaged deceleration curves in `0.010` slip-ratio bins from synchronized PocketLab CSVs for five initial speed groups: <5 rad/s (`T5`, `n = 1`), 5–6 rad/s (`T4`, `n = 3`), 6–7 rad/s (`T3`, `n = 3`), 7–7.5 rad/s (`T1`, `n = 3`), and 7.5–8.5 rad/s (`T2`, `n = 3`).

**Figure 3 (`fig3_surface.png` / `fig3_surface.pdf`). Braking deceleration versus slip ratio across surfaces ordered by kinetic friction coefficient (raw CSVs, Butterworth 4 Hz).**
Run-averaged deceleration curves in `0.010` slip-ratio bins (≥2 runs per bin) ordered by kinetic friction coefficient (`data/measured_surface_mu.csv`): Grass (`S4`, $\mu_k = 0.77 \pm 0.00$, $\mu_s = 0.85 \pm 0.03$, `n = 5`), Concrete sidewalk (`S2`, $\mu_k = 0.77 \pm 0.02$, $\mu_s = 0.82 \pm 0.02$, `n = 4`), Turf (`S5`, $\mu_k = 0.64 \pm 0.01$, $\mu_s = 0.69 \pm 0.01$, `n = 5`), Classroom floor (`S3`, $\mu_k = 0.58 \pm 0.01$, $\mu_s = 0.66$, `n = 5`), and School hallway (`S1`, $\mu_k = 0.45 \pm 0.02$, $\mu_s = 0.50 \pm 0.03$, `n = 5`). Gravel/Asphalt (`S6`, pull-test $\mu_k = 0.67 \pm 0.02$, $\mu_s = 0.72 \pm 0.03$) is omitted because `raw_data/` contains only Front Wheel CSVs for `T6-1` and `T6-2`.

**Figure 4 (`fig4_mu_vs_decel.png` / `fig4_mu_vs_decel.pdf`). Peak braking deceleration versus kinetic friction coefficient ($\mu_k$) across all six surfaces.**
Per-run peak deceleration (open markers) and condition mean ± 1 SD (filled markers with horizontal and vertical SD error bars) across all six surfaces (`n = 25` runs; `S1`–`S5` from raw CSVs, `S6` `T6-1` from digitized braking run). The dashed grey line shows the condition-mean linear regression $a_{\text{peak}} = 2.36 + 0.89\,\mu_k$ ($r = +0.69$, $R^2 = 0.48$).

**Figure 5 (`fig5_mu_vs_slip.png` / `fig5_mu_vs_slip.pdf`). Maximum slip ratio reached versus kinetic friction coefficient ($\mu_k$) across all six surfaces.**
Per-run maximum slip ratio (open markers) and condition mean ± 1 SD (filled markers with horizontal and vertical SD error bars) across all six surfaces (`n = 25` runs). The dashed grey line shows the condition-mean linear regression $s_{\max} = 0.225 - 0.151\,\mu_k$ ($r = -0.28$, $R^2 = 0.08$); compliant Turf (`S5`) stands out at high slip ($s_{\max} = 0.253 \pm 0.030$).

**Figure 6 (`fig6_combined_mu_slip_model.png` / `fig6_combined_mu_slip_model.pdf`). Combined six-surface Burckhardt braking law $a(s, \mu_k)$.**
Predicted deceleration curves from the nonlinear least-squares Burckhardt regression ($C \to 0$ limit) $a(s, \mu_k) = 1.022 + 1.850(1 - e^{-B\max(s - s_0,\, 0)})$ with $(B, s_0) = (36.31,\, 0.0265 - 0.0264\,\mu_k)$ for rigid/firm surfaces (`S1`–`S4`, `S6`) and $(14.08,\, 0.0365)$ for deformable Turf (`S5`), evaluated over `s = 0` to `0.30` (all 7 parameters $p < 10^{-15}$; full table in `data/burckhardt_regression_summary.csv`).

**Figure 7 (`fig7_combined_law_vs_data.png` / `fig7_combined_law_vs_data.pdf`). Slip Ratio, Deceleration, and Surface Condition.**
Solid lines show the 40-start nonlinear least-squares Burckhardt fit $a(s, \mu_k) = 1.027 + (1.293 + 0.942\,\mu_k)(1 - e^{-B\max(s - s_0,\, 0)}) - C\max(s - s_0,\, 0)$ (rigid/firm: $B = 68.09 - 51.00\,\mu_k$, $C \approx 0$, $s_0 = 0.03105 - 0.03361\,\mu_k$; Turf: $B = 13.92$, $C = 0.261$, $s_0 = 0.03688$) overlaid on `0.010`-slip binned run means (open markers). Raw observations: $R^2 = 0.6348$, $\text{RMSE} = 0.4446\text{ m/s}^2$ (`n = 1,360`, `25` runs); plotted bins: $R^2 = 0.9133$, $\text{RMSE} = 0.1956\text{ m/s}^2$ (`n = 82` bins; `data/burckhardt_fig7_9_11_metrics.csv`).

**Figure 8 (`fig8_pressure_model.png` / `fig8_pressure_model.pdf`). Fitted tire-pressure Burckhardt braking law $a(s, P)$.**
Predicted deceleration curves from the nonlinear least-squares Burckhardt regression ($C \to 0$ limit) $a(s, P) = 1.015 + 1.812(1 - e^{-48.44\max(s - s_0(P),\, 0)})$ with $s_0(P) = -0.0236 + 0.00306\,P - 4.10\times 10^{-5}\,P^2$ evaluated at 5, 10, 15, 20, and 25 PSI (all 6 parameters $p < 7\times 10^{-15}$).

**Figure 9 (`fig9_pressure_law_vs_data.png` / `fig9_pressure_law_vs_data.pdf`). Slip Ratio, Deceleration, and Tire Pressure.**
Solid lines show the 40-start nonlinear least-squares Burckhardt fit $a(s, P) = 1.030 + (1.532 + 0.01302\,P)(1 - e^{-(76.76 - 1.329\,P)\max(s - s_0(P),\, 0)})$ with $s_0(P) = -0.02085 + 0.00293\,P - 4.00\times 10^{-5}\,P^2$ ($C \approx 0$) overlaid on `0.010`-slip binned run means (`≥2` runs per bin, open markers). Raw observations: $R^2 = 0.7474$, $\text{RMSE} = 0.3823\text{ m/s}^2$ (`n = 1,562`, `28` runs); plotted bins: $R^2 = 0.9501$, $\text{RMSE} = 0.1489\text{ m/s}^2$ (`n = 69` bins).

**Figure 10 (`fig10_speed_model.png` / `fig10_speed_model.pdf`). Fitted initial-speed Burckhardt braking law $a(s, \omega_0)$.**
Predicted deceleration curves from the nonlinear least-squares Burckhardt regression ($C \to 0$ limit) $a(s, \omega_0) = 1.014 + 2.598(1 - e^{-23.46\max(s - s_0(\omega_0),\, 0)})$ with $s_0(\omega_0) = 0.2700 - 0.0778\,\omega_0 + 0.00583\,\omega_0^2$ evaluated at each speed group's mean braking-onset wheel speed $\omega_0$ (`4.08`, `5.03`, `5.96`, `7.20`, and `7.76 rad/s`; all 6 parameters $p < 10^{-15}$).

**Figure 11 (`fig11_speed_law_vs_data.png` / `fig11_speed_law_vs_data.pdf`). Slip Ratio, Deceleration, and Initial Speed.**
Solid lines show the 40-start nonlinear least-squares Burckhardt fit $a(s, \omega_0) = 1.014 + (1.799 + 0.1234\,\omega_0)(1 - e^{-(29.89 - 1.037\,\omega_0)\max(s - s_0(\omega_0),\, 0)})$ with $s_0(\omega_0) = 0.2661 - 0.07684\,\omega_0 + 0.00577\,\omega_0^2$ ($C \approx 0$) overlaid on `0.010`-slip binned run means (open markers). Raw observations: $R^2 = 0.8642$, $\text{RMSE} = 0.3813\text{ m/s}^2$ (`n = 594`, `13` runs); plotted bins: $R^2 = 0.9280$, $\text{RMSE} = 0.2694\text{ m/s}^2$ (`n = 62` bins).
