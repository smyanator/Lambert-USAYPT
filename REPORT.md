# Slip ratio vs deceleration: a fitted braking model for Friction On a Roll

## The model

For each braking run, deceleration *a* is modelled as a function of slip ratio *s* with a Burckhardt curve, the standard three-parameter tire friction-slip law, plus one offset term:

a(s) = A·(1 − e^(−B·(s − s₀))) − C·(s − s₀)

- **A** sets the friction ceiling, **B** how fast grip builds, **C** how much grip is lost past the peak.
- **s₀** is a slip offset. Physically it absorbs a mismatch between the two wheels' effective rolling radii or a small sensor time offset, so that "zero slip" lands where the tire actually stops slipping.
- Derived quantities: initial longitudinal stiffness k₀ = A·B − C (the slope of the linear "brush" region), slip at peak s* = ln(A·B/C)/B, and peak deceleration a(s*).

Deceleration converts to a tire friction coefficient through weight transfer onto the front wheel during rear-only braking:

μ = a / (g·f_r − a·h/L)

This uses an assumed rear static load share f_r = 0.6 and an assumed CG height over wheelbase h/L = 1.0. Both are placeholders until you measure them (two bathroom scales for f_r). The same relation gives the hard ceiling on rear-only deceleration: a_max = μ·g·f_r/(1 + μ·h/L), which is 1.96 m/s² at μ = 0.5 and 2.94 m/s² at μ = 1.0.

## Data

You don't have the raw front/back PocketLab CSVs any more (they were uploaded straight into Colab), so the points were **digitized from the team's 79 per-run PNG plots** in the Radius=0.33 folder: REVERSE-PRESSURE (28), REVERSE-SURFACE (25), REVERSE-SPEED (11) and the non-reverse REAL TRIALS plus T10 (15). That gave 4832 points. Axis ticks were read by OCR (4 to 9 ticks per axis, all plots calibrated). Spot checks match the plots, e.g. reverse-speed T1-2 peak 4.74 m/s² and T10 maximum slip 1.04. Overlapping markers were split by area, so dense clusters near zero slip are approximate. The early deg/s plots (T5 to T9) were left out. Pressure labels come from the aggregated filenames: T1 = 10, T2 = 5, T3 = 15, T4 = 20, T5 = 25 PSI.

Each run was fitted separately (robust soft-L1 least squares). For each condition, one curve was also fitted to all runs pooled, with 95% bands from resampling whole runs 200 times. Statistics treat **runs** as the unit, not points.

![Slip-ratio model summary](slip_model_summary.png)

(a) Fitted curves by tire pressure; open circles are binned medians. (b) Peak deceleration per run vs pressure. (c) Fitted slip offset s₀ vs pressure. (d) Fitted curves by surface. (e) All reverse vs all real points with pooled fits and the rear-only limits. (f) Peak deceleration vs braking speed. Bars are mean ± 1 SE across runs.

## Results by condition

| Condition | Runs | Peak decel (m/s², mean ± SE) | Implied rear-tire μ | Initial stiffness k₀ (m/s² per unit slip, median) | Slip at peak (median, runs reaching it) | Slip offset s₀ (median) |
|---|---|---|---|---|---|---|
| 5 PSI | 5 | 2.59 ± 0.06 | 0.79 | 71 | 0.095 (1) | -0.023 |
| 10 PSI | 5 | 2.69 ± 0.05 | 0.84 | 80 | 0.123 (4) | -0.017 |
| 15 PSI | 6 | 2.79 ± 0.13 | 0.92 | 64 | 0.116 (4) | -0.010 |
| 20 PSI | 6 | 2.95 ± 0.07 | 1.01 | 104 | 0.108 (4) | 0.007 |
| 25 PSI | 6 | 2.93 ± 0.07 | 1.00 | 82 | 0.141 (6) | 0.004 |
| 5+ rad/s | 3 | 3.43 ± 0.14 | 1.42 | 43 | 0.345 (1) | -0.009 |
| 6-7 rad/s | 3 | 3.51 ± 0.14 | 1.49 | 79 | 0.133 (3) | -0.012 |
| 7-7.5 rad/s | 3 | 3.96 ± 0.26 | 2.18 | 87 | 0.152 (2) | 0.003 |
| 7.5-8.5 rad/s | 2 | 3.65 ± 0.42 | 1.73 | 58 | 0.257 (2) | -0.024 |
| Surface 1 | 5 | 2.84 ± 0.12 | 0.95 | 99 | 0.103 (5) | -0.005 |
| Surface 2 | 4 | 3.16 ± 0.11 | 1.17 | 72 | 0.125 (4) | -0.015 |
| Surface 3 | 5 | 2.77 ± 0.04 | 0.89 | 87 | 0.112 (5) | 0.001 |
| Surface 4 | 5 | 2.87 ± 0.09 | 0.96 | 87 | 0.109 (3) | -0.016 |
| Surface 5 | 5 | 2.71 ± 0.09 | 0.86 | 37 | 0.210 (5) | -0.003 |
| Surface 6 | 1 | 2.96 (1 run) | 1.01 | 55 |  (0) | -0.025 |
| Real (non-reverse) | 15 | 1.97 ± 0.05 | 0.51 | 60 | 0.208 (7) | -0.010 |

## What the model says

1. **The shape is textbook tire physics.** Every run fits a rise, peak and gentle decline. Median slip at peak is 0.095 to 0.14 across pressures and 0.10 to 0.21 across surfaces, against 0.13 to 0.17 for the Burckhardt dry asphalt/concrete benchmark. Where runs reach high slip (s > 0.3), deceleration at the end is 0.80 to 0.91 of the peak, at the high end of the car-tire range (0.61 to 0.74). That is expected at your low sliding speeds.

2. **Pressure has a real, measurable effect on peak braking.** Peak deceleration rises by 0.019 m/s² per PSI (linear fit across 28 runs, p = 0.0017, r² = 0.32; Kruskal-Wallis across the five pressures p = 0.017). It goes from 2.59 ± 0.06 m/s² at 5 PSI to 2.95 ± 0.07 at 20 PSI, then flattens at 25 PSI (2.93 ± 0.07). Initial stiffness k₀ shows no trend with pressure (p = 0.41), and slip at peak only a weak one (p = 0.08). One caution: at 5 PSI only 1 of 5 runs got past its peak, so the 5 PSI "peak" is partly the highest deceleration reached, not a true maximum.

3. **The slip offset tracks pressure, and that is physics, not noise.** s₀ rises by 0.00134 per PSI (p = 0.0009), from about −0.023 at 5 PSI to about 0 at 20 to 25 PSI. A softer tire rolls on a smaller effective radius, so it spins faster at the same road speed, and the slip formula reads that as negative slip. This is the cause of the negative-slip points and part of the "vertical column" near zero. It is also a free measurement: Δs₀ ≈ 0.024 between 5 and 20 PSI corresponds to roughly a 2.4% (about 8 mm) change in effective rolling radius. Check that against a roll-out measurement.

4. **Surface changes the whole curve.** Across surfaces 1 to 5: peak deceleration p = 0.041 (one-way ANOVA), initial stiffness p = 0.017 and slip at peak p = 0.027 (Kruskal-Wallis). Surface 5 stands out. Its stiffness is about half that of the others (median k₀ 37 vs 72 to 99) and its peak comes later (s* ≈ 0.21 vs 0.10 to 0.13). That is the signature of a deformable or loose surface (grass, gravel or a soft track) and matches the Burckhardt cobblestone curve. Surface 2 gives the highest peak (3.16 ± 0.11 m/s²). **Name the surfaces before you present this.**

5. **No speed effect is resolved.** The slope of peak vs speed has p = 0.25 with 11 runs over only 1.8 to 2.6 m/s. Present it as "not resolved", which matches the literature (little speed dependence when dry).

6. **The reverse processing inflates deceleration by about 1.5 times, and the model says only the real version is physical for rear-only braking.** Mean per-run peak is 2.97 m/s² for reverse vs 1.97 m/s² for real (Welch t-test p ≈ 2e-18); pooled fits give 3.07 vs 2.04. Converted through weight transfer, real implies a rear-tire μ ≈ 0.50, which is very plausible for rubber on pavement. Reverse implies μ ≈ 1.02 on average, and up to 3.2 for the strongest run, which is physically impossible. Every reverse-speed run sits above the μ = 1 rear-only ceiling (2.94 m/s²). Unless the team braked the front wheel or both, the reverse numbers are inflated, most likely because deceleration is taken from the braked wheel (which adds −v·ds/dt while slip is rising). The relative trends above (pressure, surface) come from the reverse data. They hold as comparisons within one consistent processing, but the absolute deceleration values do not.

## Limits

- Digitized points, not raw data. Overlapping markers and sub-pixel positions add scatter, mainly near zero slip.
- f_r and h/L are assumed, so the μ values move about ±20% with them. The rear-only assumption comes from the team's plan doc.
- Many runs never pass their peak (only 1/5 at 5 PSI, 4/6 at 15 PSI). For those, the peak is a lower bound.
- Surfaces are unnamed in the plots; speed bins have only 2 to 3 runs each.
- Re-run `braking_slip_model.py` on the raw CSVs, if they can be recovered or re-recorded, to replace every number here with a direct one.

## Files

- `digitized_braking_points.csv`: every digitized point, with condition and run.
- `per_run_fits.csv`: model parameters (A, B, C, s₀, k₀, s*, peak) for each of the 79 runs.
- `condition_summary.csv`: the table above.
- `slip_model_summary.png`: the figure.
