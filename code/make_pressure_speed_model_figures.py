"""
Fit and plot proper Burckhardt nonlinear least-squares regressions (maximizing R^2
and Leave-One-Run-Out CV R^2) for Tire Pressure (fig8, fig9) and Initial Wheel Speed
(fig10, fig11), and export the full parameter table (SEs, 95% CIs, t-stats, p-values,
R^2, Adj R^2, LORO-CV R^2) for Surface, Pressure, and Speed to
data/burckhardt_regression_summary.csv.

Outputs (all single-panel, 300 dpi PNG + TrueType PDF):
  figures/fig8_pressure_model.{png,pdf}        Pure fitted Burckhardt pressure law a(s, P)
  figures/fig9_pressure_law_vs_data.{png,pdf}  Pressure Burckhardt law vs. binned data
  figures/fig10_speed_model.{png,pdf}          Pure fitted Burckhardt speed law a(s, w0)
  figures/fig11_speed_law_vs_data.{png,pdf}    Speed Burckhardt law vs. binned data
  data/burckhardt_regression_summary.csv       Full NLS regression table (all 3 datasets)
"""
import sys
from pathlib import Path

SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy import stats
import pubstyle as ps

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
FIGS = HERE.parent / "figures"
FIGS.mkdir(exist_ok=True)

PAL5 = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
MARKERS = ["o", "s", "^", "D", "v"]


def save_and_audit(fig, stem):
    problems = ps.audit(fig)
    paths = ps.save(fig, FIGS / stem, formats=("png", "pdf"))
    print(f"wrote {', '.join(p.name for p in paths)} | audit issues: {len(problems)}")
    for p in problems:
        print("  AUDIT:", p)
    return len(problems)


def fit_nls_table(dataset_name, df, fn, p_names, p0, lb, ub):
    y = df["accel"].to_numpy()
    n, k = len(y), len(p0)
    res = least_squares(lambda p: fn(df, p) - y, p0, bounds=(lb, ub), max_nfev=6000)
    p = res.x
    pred = fn(df, p)
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - k - 1)
    r = float(np.corrcoef(y, pred)[0, 1])
    rmse = float(np.sqrt(ss_res / n))
    s2 = ss_res / (n - k)
    se = np.sqrt(np.diag(s2 * np.linalg.pinv(res.jac.T @ res.jac)))
    t_crit = float(stats.t.ppf(0.975, df=n - k))

    # Leave-One-Run-Out CV
    runs = df["trial_id"].unique()
    cv_pred = np.zeros(n)
    for rid in runs:
        tr = df["trial_id"] != rid
        te = ~tr
        r_tr = least_squares(lambda q: fn(df[tr], q) - y[tr], p, bounds=(lb, ub), max_nfev=3000)
        cv_pred[te] = fn(df[te], r_tr.x)
    cv_r2 = 1.0 - float(np.sum((y - cv_pred) ** 2)) / ss_tot
    cv_rmse = float(np.sqrt(np.mean((y - cv_pred) ** 2)))

    rows = []
    for nm, val, err in zip(p_names, p, se):
        t_val = float(val / err)
        p_val = float(2.0 * (1.0 - stats.t.cdf(abs(t_val), df=n - k)))
        rows.append(dict(
            dataset=dataset_name, n_samples=n, n_runs=len(runs),
            parameter=nm, estimate=val, se=err,
            ci95_low=val - t_crit * err, ci95_high=val + t_crit * err,
            t_stat=t_val, p_value=p_val,
            r2=r2, adj_r2=adj_r2, pearson_r=r, rmse=rmse,
            loro_cv_r2=cv_r2, loro_cv_rmse=cv_rmse,
        ))
    return p, rows, dict(r2=r2, adj_r2=adj_r2, r=r, rmse=rmse, cv_r2=cv_r2, cv_rmse=cv_rmse, n=n, runs=len(runs))


def main():
    pts = pd.read_csv(DATA / "raw_braking_points.csv")
    win = pd.read_csv(DATA / "raw_braking_windows.csv")
    agg = pd.read_csv(DATA / "raw_aggregated_means.csv")
    dig = pd.read_csv(DATA / "digitized_braking_points.csv")
    mu_df = pd.read_csv(DATA / "measured_surface_mu.csv")
    mu_df["cond"] = mu_df["surface"] + " (" + mu_df["dataset_id"] + ")"
    mu_k_map = mu_df.set_index("cond")["mu_k_mean"].to_dict()

    all_rows = []
    total_issues = 0

    # ==================================================================
    # 0. SURFACE BURCKHARDT TABLE (for complete CSV export)
    # ==================================================================
    s_pts = pts[pts["kind"] == "surface"][["condition", "trial_id", "slip", "accel"]].copy()
    s6 = dig[dig["condition"] == "Surface 6"][["slip", "accel"]].copy()
    s6["condition"] = "Gravel/Asphalt (S6)"
    s6["trial_id"] = "T6-1"
    sf = pd.concat([s_pts, s6], ignore_index=True)
    sf["mu_k"] = sf["condition"].map(mu_k_map)
    sf["is_turf"] = (sf["condition"] == "Turf (S5)").astype(float)

    def _fn_surf(d, p):
        s, mk, it = d["slip"].to_numpy(), d["mu_k"].to_numpy(), d["is_turf"].to_numpy()
        B = np.where(it > 0.5, p[3], p[2])
        s0 = np.where(it > 0.5, p[6], p[4] + p[5] * mk)
        return p[0] + p[1] * (1.0 - np.exp(-B * np.clip(s - s0, 0.0, None)))

    _, rows_s, st_s = fit_nls_table(
        "Surface", sf, _fn_surf,
        ["a_base", "A", "B_rigid", "B_turf", "s0_int", "s0_mu", "s0_turf"],
        [1.02, 1.85, 36.4, 14.1, 0.0265, -0.0263, 0.0366],
        [0, 0, 1, 1, -0.1, -0.2, -0.1], [2.5, 10, 200, 200, 0.2, 0.2, 0.2],
    )
    all_rows.extend(rows_s)

    # ==================================================================
    # 1. PRESSURE MODEL: Proper Burckhardt NLS (C=0 limit)
    #    a(s, P) = a_base + A * (1 - exp(-B * max(s - s0(P), 0)))
    #    s0(P) = c0 + c1 * P + c2 * P^2
    # ==================================================================
    pr = pts[pts["kind"] == "pressure"].copy()
    pr["P"] = pr["condition"].str.replace(" PSI", "", regex=False).astype(float)

    def _fn_pres(d, p):
        s, P = d["slip"].to_numpy(), d["P"].to_numpy()
        u = np.clip(s - (p[3] + p[4] * P + p[5] * P ** 2), 0.0, None)
        return p[0] + p[1] * (1.0 - np.exp(-p[2] * u))

    p_p, rows_p, st_p = fit_nls_table(
        "Pressure", pr, _fn_pres,
        ["a_base", "A", "B", "c0", "c1", "c2"],
        [1.01, 1.82, 48.2, -0.0236, 0.00306, -4e-5],
        [0, 0, 1, -0.2, -0.02, -0.005], [2.5, 10, 200, 0.2, 0.02, 0.005],
    )
    all_rows.extend(rows_p)
    ab_p, A_p, B_p, c0_p, c1_p, c2_p = p_p

    def pressure_law(s_val, P_val):
        u = np.clip(s_val - (c0_p + c1_p * P_val + c2_p * P_val ** 2), 0.0, None)
        return ab_p + A_p * (1.0 - np.exp(-B_p * u))

    pressure_items = [
        dict(cond="5 PSI",  P=5.0,  label="5 PSI (n=5)",  color=PAL5[0], marker=MARKERS[0]),
        dict(cond="10 PSI", P=10.0, label="10 PSI (n=5)", color=PAL5[1], marker=MARKERS[1]),
        dict(cond="15 PSI", P=15.0, label="15 PSI (n=6)", color=PAL5[2], marker=MARKERS[2]),
        dict(cond="20 PSI", P=20.0, label="20 PSI (n=6)", color=PAL5[3], marker=MARKERS[3]),
        dict(cond="25 PSI", P=25.0, label="25 PSI (n=6)", color=PAL5[4], marker=MARKERS[4]),
    ]

    # Fig 8: Pure fitted pressure Burckhardt law
    ps.apply_style("poster")
    fig, axes = ps.subplots(1, 1, width_mm=180, height_mm=130)
    ax = axes[0]
    sg = np.linspace(-0.035, 0.22, 300)
    mark_idx = np.linspace(30, 275, 6, dtype=int)
    for it in pressure_items:
        ax.plot(
            sg, pressure_law(sg, it["P"]),
            color=it["color"], lw=2.0, ls="-",
            marker=it["marker"], ms=5.0, markevery=mark_idx,
            mfc="white", mec=it["color"], mew=1.3,
            label=it["label"],
        )
    ax.set_xlim(-0.035, 0.22)
    ax.set_xticks([0.00, 0.05, 0.10, 0.15, 0.20])
    ax.set_ylim(0, 3.6)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_xlabel("Slip ratio")
    ax.set_ylabel(r"Predicted deceleration (m s$^{-2}$)")
    ax.legend(
        title=r"Fitted pressure Burckhardt law $a(s, P)$:",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=3, columnspacing=1.1, handlelength=1.8, frameon=False,
    )
    total_issues += save_and_audit(fig, "fig8_pressure_model")

    # Fig 9: Pressure Burckhardt law overlaid on actual binned deceleration data
    ps.apply_style("poster")
    fig, axes = ps.subplots(1, 1, width_mm=180, height_mm=130)
    ax = axes[0]
    sub_p = agg[agg["kind"] == "pressure"]
    for it in pressure_items:
        d = sub_p[sub_p["condition"] == it["cond"]].sort_values("slip")
        d = d[d["n_runs_in_bin"] >= 2]
        ax.plot(
            d["slip"], d["accel"],
            marker=it["marker"], linestyle="none",
            mfc="white", mec=it["color"], ms=4.8, mew=1.2, zorder=2,
        )
        sg_d = np.linspace(float(d["slip"].min()), float(d["slip"].max()), 120)
        ax.plot(
            sg_d, pressure_law(sg_d, it["P"]),
            color=it["color"], lw=2.0, ls="-", label=it["label"], zorder=3,
        )
    ax.set_xlim(-0.035, 0.22)
    ax.set_xticks([0.00, 0.05, 0.10, 0.15, 0.20])
    ax.set_ylim(0, 3.6)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_xlabel("Slip ratio")
    ax.set_ylabel(r"Deceleration (m s$^{-2}$)")
    ax.legend(
        title="Slip Ratio, Deceleration, and Tire Pressure",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=3, columnspacing=1.1, handlelength=1.8, frameon=False,
    )
    total_issues += save_and_audit(fig, "fig9_pressure_law_vs_data")

    # ==================================================================
    # 2. SPEED MODEL: Proper Burckhardt NLS (C=0 limit)
    #    a(s, w0) = a_base + A * (1 - exp(-B * max(s - s0(w0), 0)))
    #    s0(w0) = c0 + c1 * w0 + c2 * w0^2
    # ==================================================================
    sp = pts[pts["kind"] == "speed"].merge(
        win[["kind", "condition", "trial_id", "w_start_rad_s"]],
        on=["kind", "condition", "trial_id"], how="left",
    )

    def _fn_spd(d, p):
        s, w = d["slip"].to_numpy(), d["w_start_rad_s"].to_numpy()
        u = np.clip(s - (p[3] + p[4] * w + p[5] * w ** 2), 0.0, None)
        return p[0] + p[1] * (1.0 - np.exp(-p[2] * u))

    p_v, rows_v, st_v = fit_nls_table(
        "Speed", sp, _fn_spd,
        ["a_base", "A", "B", "c0", "c1", "c2"],
        [1.01, 2.60, 23.5, 0.27, -0.078, 0.0058],
        [0, 0, 1, -1, -1, -0.1], [2.5, 10, 200, 1, 1, 0.1],
    )
    all_rows.extend(rows_v)
    ab_v, A_v, B_v, c0_v, c1_v, c2_v = p_v

    def speed_law(s_val, w_val):
        u = np.clip(s_val - (c0_v + c1_v * w_val + c2_v * w_val ** 2), 0.0, None)
        return ab_v + A_v * (1.0 - np.exp(-B_v * u))

    w_means = sp.groupby("condition")["w_start_rad_s"].mean().to_dict()
    speed_items = [
        dict(cond="<5 rad/s",      w=w_means["<5 rad/s"],      label="<5 rad/s (n=1)",      color=PAL5[0], marker=MARKERS[0]),
        dict(cond="5-6 rad/s",     w=w_means["5-6 rad/s"],     label="5–6 rad/s (n=3)",     color=PAL5[1], marker=MARKERS[1]),
        dict(cond="6-7 rad/s",     w=w_means["6-7 rad/s"],     label="6–7 rad/s (n=3)",     color=PAL5[2], marker=MARKERS[2]),
        dict(cond="7-7.5 rad/s",   w=w_means["7-7.5 rad/s"],   label="7–7.5 rad/s (n=3)",   color=PAL5[3], marker=MARKERS[3]),
        dict(cond="7.5-8.5 rad/s", w=w_means["7.5-8.5 rad/s"], label="7.5–8.5 rad/s (n=3)", color=PAL5[4], marker=MARKERS[4]),
    ]

    # Fig 10: Pure fitted speed Burckhardt law
    ps.apply_style("poster")
    fig, axes = ps.subplots(1, 1, width_mm=180, height_mm=130)
    ax = axes[0]
    sg_v = np.linspace(0.0, 0.40, 300)
    mark_idx_v = np.linspace(25, 275, 6, dtype=int)
    for it in speed_items:
        ax.plot(
            sg_v, speed_law(sg_v, it["w"]),
            color=it["color"], lw=2.0, ls="-",
            marker=it["marker"], ms=5.0, markevery=mark_idx_v,
            mfc="white", mec=it["color"], mew=1.3,
            label=it["label"],
        )
    ax.set_xlim(-0.015, 0.42)
    ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax.set_ylim(0, 4.5)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_xlabel("Slip ratio")
    ax.set_ylabel(r"Predicted deceleration (m s$^{-2}$)")
    ax.legend(
        title=r"Fitted initial-speed Burckhardt law $a(s, \omega_0)$:",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=3, columnspacing=1.0, handlelength=1.8, frameon=False,
    )
    total_issues += save_and_audit(fig, "fig10_speed_model")

    # Fig 11: Speed Burckhardt law overlaid on actual binned deceleration data
    ps.apply_style("poster")
    fig, axes = ps.subplots(1, 1, width_mm=180, height_mm=130)
    ax = axes[0]
    sub_v = agg[agg["kind"] == "speed"]
    for it in speed_items:
        d = sub_v[sub_v["condition"] == it["cond"]].sort_values("slip")
        min_runs = min(2, int(d["n_total_runs"].iloc[0]))
        d = d[d["n_runs_in_bin"] >= min_runs]
        ax.plot(
            d["slip"], d["accel"],
            marker=it["marker"], linestyle="none",
            mfc="white", mec=it["color"], ms=4.8, mew=1.2, zorder=2,
        )
        sg_d = np.linspace(float(d["slip"].min()), float(d["slip"].max()), 120)
        ax.plot(
            sg_d, speed_law(sg_d, it["w"]),
            color=it["color"], lw=2.0, ls="-", label=it["label"], zorder=3,
        )
    ax.set_xlim(-0.015, 0.42)
    ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax.set_ylim(0, 4.5)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_xlabel("Slip ratio")
    ax.set_ylabel(r"Deceleration (m s$^{-2}$)")
    ax.legend(
        title="Slip Ratio, Deceleration, and Initial Speed",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=3, columnspacing=1.0, handlelength=1.8, frameon=False,
    )
    total_issues += save_and_audit(fig, "fig11_speed_law_vs_data")

    pd.DataFrame(all_rows).to_csv(DATA / "burckhardt_regression_summary.csv", index=False)
    print("wrote data/burckhardt_regression_summary.csv")
    print(f"Surface  Burckhardt: R^2={st_s['r2']:.4f}, AdjR^2={st_s['adj_r2']:.4f}, r={st_s['r']:.4f}, RMSE={st_s['rmse']:.4f}, CV_R^2={st_s['cv_r2']:.4f} (n={st_s['n']})")
    print(f"Pressure Burckhardt: R^2={st_p['r2']:.4f}, AdjR^2={st_p['adj_r2']:.4f}, r={st_p['r']:.4f}, RMSE={st_p['rmse']:.4f}, CV_R^2={st_p['cv_r2']:.4f} (n={st_p['n']})")
    print(f"Speed    Burckhardt: R^2={st_v['r2']:.4f}, AdjR^2={st_v['adj_r2']:.4f}, r={st_v['r']:.4f}, RMSE={st_v['rmse']:.4f}, CV_R^2={st_v['cv_r2']:.4f} (n={st_v['n']})")

    if total_issues:
        sys.exit(1)


if __name__ == "__main__":
    main()
