"""
Step 2: fit the slip-ratio braking model to every reverse run and summarize by condition.

Model (Burckhardt tire-friction curve with a slip offset s0):
    a(s) = A * (1 - exp(-B * (s - s0))) - C * (s - s0)
  A  friction ceiling, B how fast grip builds, C grip lost past the peak,
  s0 slip offset (absorbs a rolling-radius mismatch / small sync offset).
Derived:
  k0      = A*B - C            initial slope ("slip stiffness"), m/s^2 per unit slip
  s_peak  = ln(A*B/C) / B      slip at peak (only if the run actually got there)
  a_peak  = a(s_peak)          peak deceleration
Tire mu for REAR-only braking (weight transfer onto the front wheel):
  mu = a / (g*f_r - a*h/L)     f_r and h/L are ASSUMED here: measure them.

Reads  data/digitized_braking_points.csv  (reverse runs only, radius 0.33 m)
Writes data/per_run_fits.csv, data/condition_summary.csv, and prints the tests.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
G = 9.81
F_R, H_L = None, None  # set to measured rear load fraction and CG height / wheelbase to compute mu_rear

ORDER = {"pressure": ["5 PSI", "10 PSI", "15 PSI", "20 PSI", "25 PSI"],
         "speed": ["<5 rad/s", "5-6 rad/s", "6-7 rad/s", "7-7.5 rad/s", "7.5-8.5 rad/s"],
         "surface": ["Concrete sidewalk (S2)", "Classroom floor (S3)",
                     "School hallway (S1)", "Turf (S5)", "Grass (S4)"]}
SPEED_RAD_S = {"<5 rad/s": 4.8, "5-6 rad/s": 5.9, "6-7 rad/s": 6.9, "7-7.5 rad/s": 8.0, "7.5-8.5 rad/s": 8.5}


def burck(s, A, B, C, s0):
    x = np.clip(s - s0, 0, None)
    return A * (1 - np.exp(-B * x)) - C * x


def fit_run(s, a):
    """Robust (soft-L1) least-squares fit; three starting guesses, keep the best."""
    m = (s > -0.05) & (s < 1.05)
    s, a = s[m], a[m]
    best = None
    for B0 in (10, 30, 80):
        r = least_squares(lambda p: burck(s, *p) - a, [a.max(), B0, 0.5, 0.0],
                          bounds=([0, 1, 0, -0.05], [15, 600, 20, 0.05]),
                          loss="soft_l1", f_scale=0.3)
        if best is None or r.cost < best.cost:
            best = r
    A, B, C, s0 = best.x
    sp = np.log(A * B / C) / B + s0 if (C > 0 and A * B > C) else np.inf
    reached = sp <= s.max()
    a_peak = float(burck(np.array([min(sp, s.max())]), A, B, C, s0)[0])
    hit_bound = bool((A >= 14.99) or (B <= 1.01) or (B >= 599.9) or (C <= 1e-3) or (C >= 19.99) or (abs(s0) >= 0.0499))
    return dict(A=A, B=B, C=C, s0=s0, k0=A * B - C, s_peak=sp if reached else np.nan,
                a_peak=a_peak, peak_reached=bool(reached), hit_bound=hit_bound, slip_span=s.max(),
                rmse=float(np.sqrt(np.mean((a - burck(s, A, B, C, s0)) ** 2))), n_points=len(s))


def mu_rear(a, f_r=F_R, h_l=H_L):
    if f_r is None or h_l is None:
        return np.full_like(a, np.nan, dtype=float)
    denom = G * f_r - a * h_l
    return np.where(denom > 0, a / denom, np.nan)


def main():
    pts = pd.read_csv(DATA / "raw_braking_points.csv")
    fits = []
    for (kind, cond_name, tid), d in pts.groupby(["kind", "condition", "trial_id"]):
        r = fit_run(d.slip.values, d.accel.values)
        r.update(kind=kind, condition=cond_name, trial_id=tid)
        fits.append(r)
    fits = pd.DataFrame(fits)
    fits["mu_rear"] = mu_rear(fits.a_peak)
    fits.to_csv(DATA / "per_run_fits.csv", index=False)

    rows = []
    for kind, order in ORDER.items():
        for c in order:
            d = fits[fits.condition == c]
            rows.append(dict(kind=kind, condition=c, runs=len(d),
                             a_peak_mean=d.a_peak.mean(),
                             a_peak_se=d.a_peak.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan,
                             mu_rear_mean=d.mu_rear.mean(), k0_median=d.k0.median(),
                             s_peak_median=d.s_peak.median(), runs_reaching_peak=int(d.peak_reached.sum()),
                             runs_hitting_bound=int(d.hit_bound.sum()), s0_median=d.s0.median()))
    summary = pd.DataFrame(rows)
    summary.to_csv(DATA / "condition_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))

    # tests: runs are the unit, not points
    pr = fits[fits.kind == "pressure"].copy()
    pr["psi"] = pr.condition.str.extract(r"(\d+)").astype(float)
    lr = stats.linregress(pr.psi, pr.a_peak)
    print(f"\nPressure: peak decel {lr.slope:+.4f} m/s^2 per PSI, p = {lr.pvalue:.4f}, r2 = {lr.rvalue**2:.2f}")
    print("Pressure Kruskal-Wallis p =", round(stats.kruskal(*[d.a_peak for _, d in pr.groupby("psi")]).pvalue, 4))
    ls = stats.linregress(pr.psi, pr.s0)
    print(f"Pressure: slip offset {ls.slope:+.5f} per PSI, p = {ls.pvalue:.4f}")
    sp = fits[fits.kind == "speed"].copy()
    sp["v"] = sp.condition.map(SPEED_RAD_S) * 0.33
    lv = stats.linregress(sp.v, sp.a_peak)
    print(f"Speed: peak decel {lv.slope:+.3f} per m/s, p = {lv.pvalue:.3f}")
    su = fits[fits.kind == "surface"]
    grp = [d for _, d in su.groupby("condition")]
    print("Surface: ANOVA peak p =", round(stats.f_oneway(*[d.a_peak for d in grp]).pvalue, 4),
          "| Kruskal k0 p =", round(stats.kruskal(*[d.k0 for d in grp]).pvalue, 4),
          "| Kruskal s_peak p =", round(stats.kruskal(*[d.s_peak.dropna() for d in grp if len(d.s_peak.dropna())]).pvalue, 4))


if __name__ == "__main__":
    main()
