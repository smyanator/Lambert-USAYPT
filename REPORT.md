# Slip Ratio, Friction, and Braking Deceleration: USAYPT 2027 ("Friction On a Roll")

## 1. Experimental Data & Raw-CSV Processing Pipeline

All primary curves and statistical models are computed directly from the `133` original PocketLab angular-velocity CSVs (`50 Hz`, $\Delta t = 0.020\text{ s}$, wheel radius $R = 0.33\text{ m}$) in `raw_data/`, mapped 1-to-1 to the team's collection log (`data/raw_filename_mapping.csv`):

- **65 synchronized Front/Back pairs** (`130` CSVs):
  - **Tire Pressure (`28` runs, `1,562` braking samples):** 5 PSI (`n = 5`), 10 PSI (`n = 5`), 15 PSI (`n = 6`), 20 PSI (`n = 6`), 25 PSI (`n = 6`).
  - **Initial Wheel Speed (`13` runs, `594` braking samples):** `<5 rad/s` (`n = 1`, $\omega_0 = 4.08$), `5–6 rad/s` (`n = 3`, mean `5.03`), `6–7 rad/s` (`n = 3`, mean `5.96`), `7–7.5 rad/s` (`n = 3`, mean `7.20`), `7.5–8.5 rad/s` (`n = 3`, mean `7.76 rad/s`).
  - **Surface Condition (`24` paired raw runs, `1,288` braking samples, plus `n = 1` digitized `S6` `T6-1` run with `72` samples):** School hallway (`S1`, `n = 5`), Concrete sidewalk (`S2`, `n = 4`), Classroom floor (`S3`, `n = 5`), Grass (`S4`, `n = 5`), Turf (`S5`, `n = 5`), and Gravel/Asphalt (`S6`, `n = 1`).
- **3 unpaired single-wheel CSVs** (logged in `data/raw_braking_windows.csv`): `Surface Condition Back Wheel T2-4 Reverse`, `Front Wheel T6-1 Reverse`, and `Front Wheel T6-2 Reverse`.

### Synchronization, Filtering, and Braking Definitions
1. **Spin-up Time Sync:** Each Front wheel trace is aligned to its partner Back wheel trace over the pre-peak spin-up segment ($t \le t_{\text{peak}}$) by minimizing RMSE over offsets in `[-2.0, +2.0] s` (`0.005 s` step), achieving a median RMSE of `0.106 rad/s` (`max = 0.209 rad/s`).
2. **Zero-Phase Filtering:** A 4th-order zero-phase Butterworth low-pass filter (`fc = 4.0 Hz`, `fs = 50 Hz`, `scipy.signal.filtfilt`) followed by `np.gradient` reduces derivative roughness (`RMS d²a`) by **5.4× vs. Savitzky-Golay (15, 3)** and **2.5× vs. Gaussian ($\sigma = 2$)** while preserving peak deceleration within `<1%` with zero phase lag.
3. **Front-Braked ("Reverse") Kinematics:** During braking, $\omega_{\text{front}}$ drops below $\omega_{\text{back}}$, confirming front-wheel braking. Slip ratio is $s = (\omega_{\text{back}} - \omega_{\text{front}}) / \omega_{\text{back}}$ and vehicle linear deceleration is measured from the free-rolling rear wheel, $a = -R\,d\omega_{\text{back}}/dt$. Front braking transfers weight *onto* the braked wheel:
   $$a = \frac{f_f\,g\,\mu}{1 - (h/L)\,\mu}$$
   which physically explains the observed `2.8–4.0 m/s²` decelerations.
4. **Per-Trial Braking Windows (`data/raw_braking_windows.csv`):** Longest contiguous post-peak segment with $\omega_{\text{back}} > 1.0\text{ rad/s}$ ($v > 0.33\text{ m/s}$) and $a > 0.5\text{ m/s}^2$, ending at $\arg\max(s)$ to exclude post-braking release/rebound.

---

## 2. Direct Friction Measurements (`data/measured_surface_mu.csv`)

Locked-front-wheel pull tests (`n = 3` pulls per surface) were performed on the level bicycle (empty bike mass `16.19 kg`, bike + rider `84.69 kg`, front-wheel static load $m_{\text{front}} = 7.92\text{ kg}$, $N = 77.695\text{ N}$) using a Vernier `GDX-FOR` sensor for indoor floors (`<50 N`) and a luggage scale for higher-friction outdoor surfaces:

| Surface | ID | Instrument | $\mu_s$ (mean ± SE) | $\mu_k$ (mean ± SE) | Braking Runs |
|---|---|---|---|---|---|
| Grass | `S4` | Luggage scale | `0.846 ± 0.032` | `0.770 ± 0.000` | `5` |
| Concrete sidewalk | `S2` | Luggage scale | `0.816 ± 0.015` | `0.766 ± 0.018` | `4` |
| Gravel/Asphalt | `S6` | Luggage scale | `0.720 ± 0.025` | `0.665 ± 0.023` | `1` *(digitized `T6-1`)* |
| Turf | `S5` | Luggage scale | `0.690 ± 0.011` | `0.636 ± 0.008` | `5` |
| Classroom floor | `S3` | Vernier GDX-FOR | `0.655 ± 0.003` *(Pulls 1–2)* | `0.584 ± 0.007` | `5` |
| School hallway | `S1` | Vernier GDX-FOR | `0.495 ± 0.034` | `0.446 ± 0.021` | `5` |

---

## 3. Per-Condition Summary (`data/condition_summary.csv`)

| Kind | Condition | Runs | Peak decel (m/s², mean ± SE) | Median $k_0$ (m/s²/slip) | Median $s^*$ (reaching peak) | Median $s_0$ |
|---|---|---:|---:|---:|---:|---:|
| Pressure | 5 PSI | 5 | 2.60 ± 0.14 | 83.7 | 0.061 (1) | −0.025 |
| Pressure | 10 PSI | 5 | 2.79 ± 0.15 | 66.1 | — (0) | −0.019 |
| Pressure | 15 PSI | 6 | 2.85 ± 0.12 | 77.2 | 0.094 (3) | −0.004 |
| Pressure | 20 PSI | 6 | 3.00 ± 0.14 | 92.1 | 0.123 (5) | +0.006 |
| Pressure | 25 PSI | 6 | 2.95 ± 0.07 | 86.4 | 0.122 (5) | +0.009 |
| Speed | <5 rad/s | 1 | 3.84 | 36.9 | 0.248 (1) | −0.003 |
| Speed | 5–6 rad/s | 3 | 3.45 ± 0.13 | 52.9 | — (0) | +0.002 |
| Speed | 6–7 rad/s | 3 | 3.38 ± 0.15 | 91.5 | 0.138 (3) | −0.005 |
| Speed | 7–7.5 rad/s | 3 | 4.01 ± 0.31 | 108.7 | 0.176 (2) | +0.003 |
| Speed | 7.5–8.5 rad/s | 3 | 3.65 ± 0.25 | 67.6 | — (0) | −0.004 |
| Surface | Grass (S4) | 5 | 3.10 ± 0.15 | 89.4 | 0.106 (1) | −0.009 |
| Surface | Concrete sidewalk (S2) | 4 | 2.94 ± 0.18 | 72.3 | 0.084 (2) | −0.016 |
| Surface | Turf (S5) | 5 | 2.85 ± 0.13 | 35.1 | 0.252 (3) | −0.002 |
| Surface | Classroom floor (S3) | 5 | 2.78 ± 0.07 | 93.7 | 0.074 (2) | −0.001 |
| Surface | School hallway (S1) | 5 | 2.78 ± 0.13 | 122.5 | 0.068 (4) | −0.001 |

---

## 4. Empirical Slip–Deceleration Laws

Candidate functional forms (Exponential, Burckhardt, 3- and 4-parameter Pacejka Magic Formula, Rational/Padé, Stretched Exponential/Weibull, Gompertz, and Logistic) were benchmarked on all three datasets using both in-sample correlation ($R^2$, $r$, RMSE, BIC) and **Leave-One-Run-Out Cross-Validation (LORO-CV $R^2$)** against each dataset's nonparametric binned ceiling (irreducible run-to-run variance). On **all three datasets**, a **logistic sigmoid** $a(s) = A / (1 + e^{-B(s - s_0)})$ achieved the highest correlation and best out-of-sample CV $R^2$, capturing the smooth S-shaped onset of braking engagement and plateau saturation better than kinked exponential or Burckhardt forms:

1. **Surface Condition & Kinetic Friction (`fig4`–`fig7`, nonparametric ceiling `R² = 0.681`):**
   - **Eq 1 (Peak deceleration vs. $\mu_k$, `fig4`):** $a_{\text{peak}} = 2.36 + 0.89\,\mu_k$ ($r = +0.69$, $R^2 = 0.48$, `6` surface means / `25` runs).
   - **Eq 2 (Maximum slip vs. $\mu_k$, `fig5`):** $s_{\max} = 0.225 - 0.151\,\mu_k$ ($r = -0.28$, $R^2 = 0.08$; deformable Turf stands out at $s_{\max} = 0.253 \pm 0.030$).
   - **Eq 3 (Combined 6-surface logistic law, `fig6` & `fig7`):**
     $$a(s, \mu_k) = \frac{2.840}{1 + e^{-B(s - s_0)}}, \qquad (B, s_0) = \begin{cases} (50.34,\; 0.0400 - 0.0390\,\mu_k) & \text{rigid/firm (S1–S4, S6)} \\ (25.16,\; 0.0567) & \text{Turf (S5)} \end{cases}$$
     $R^2 = 0.6249$ ($r = 0.7905$), $\text{RMSE} = 0.4506\text{ m/s}^2$, LORO-CV $R^2 = 0.5943$ (`CV RMSE = 0.4686`), $n = 1,360$ samples (`25` runs). Improves over the prior exponential fit (`R² = 0.588`, `CV R² = 0.550`) by `+0.037` $R^2$ and `+0.045` CV $R^2$.

2. **Tire Pressure (`fig8` & `fig9`, nonparametric ceiling `R² = 0.749`):**
   - **Selected law (Pressure-shifted Logistic):**
     $$a(s, P) = \frac{2.851}{1 + e^{-61.73\,(s - s_0(P))}}, \qquad s_0(P) = -0.0180 + 0.00288\,P - 3.65\times 10^{-5}\,P^2$$
     $R^2 = 0.7232$ ($r = 0.8505$), $\text{RMSE} = 0.4003\text{ m/s}^2$, LORO-CV $R^2 = 0.7063$ (`CV RMSE = 0.4123`), $n = 1,562$ samples (`28` runs). Improves over Burckhardt (`R² = 0.696`, `CV R² = 0.682`) by `+0.027` $R^2$, `+0.025` CV $R^2$, and `-144` BIC at the same 5 parameters.

3. **Initial Wheel Speed (`fig10` & `fig11`, nonparametric ceiling `R² = 0.899`):**
   - **Selected law (Speed-shifted Logistic):**
     $$a(s, \omega_0) = \frac{3.558}{1 + e^{-40.15\,(s - s_0(\omega_0))}}, \qquad s_0(\omega_0) = 0.2777 - 0.0756\,\omega_0 + 0.00570\,\omega_0^2$$
     $R^2 = 0.8518$ ($r = 0.9230$), $\text{RMSE} = 0.3983\text{ m/s}^2$, LORO-CV $R^2 = 0.8263$ (`CV RMSE = 0.4313`), $n = 594$ samples (`13` runs). Improves over Burckhardt (`R² = 0.826`, `CV R² = 0.796`) by `+0.026` $R^2$ and `+0.030` CV $R^2$ at the same 5 parameters.

---

## 5. Figures

All 11 publication figures (`figures/fig1_pressure` through `figures/fig11_speed_law_vs_data`, exported at 300 dpi PNG + TrueType PDF) pass `pubstyle.audit()` (`0` issues) and `check_export.py --poster`. Full captions and the CVD-verified Okabe-Ito colour/marker key are in [figures/CAPTIONS.md](figures/CAPTIONS.md).
