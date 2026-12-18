"""
Fit and plot the highest-correlation (in-sample R^2 and Leave-One-Run-Out CV R^2)
slip-ratio vs. deceleration laws for Tire Pressure (fig8, fig9) and Initial Wheel
Speed (fig10, fig11) directly from raw PocketLab braking points using pro-figures
(pubstyle.py).

Outputs (all single-panel, 300 dpi PNG + TrueType PDF):
  figures/fig8_pressure_model.{png,pdf}        Pure fitted pressure law a(s, P)
  figures/fig9_pressure_law_vs_data.{png,pdf}  Pressure law overlaid on binned data
  figures/fig10_speed_model.{png,pdf}          Pure fitted speed law a(s, w0)
  figures/fig11_speed_law_vs_data.{png,pdf}    Speed law overlaid on binned data

Project colour & marker mapping (matches fig1_pressure and fig2_speed exactly;
Okabe-Ito 5-colour subset, cvd.py min dE2000 = 10.9):
  PAL5    = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
  MARKERS = ["o", "s", "^", "D", "v"]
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


def eval_metrics(y_true, y_pred):
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    r = float(np.corrcoef(y_true, y_pred)[0, 1])
    rmse = float(np.sqrt(ss_res / len(y_true)))
    return r2, r, rmse


def main():
    pts = pd.read_csv(DATA / "raw_braking_points.csv")
    win = pd.read_csv(DATA / "raw_braking_windows.csv")
    agg = pd.read_csv(DATA / "raw_aggregated_means.csv")
    total_issues = 0

    # ==================================================================
    # 1. PRESSURE MODEL (best R^2 & LORO-CV winner): Logistic + quad s0(P)
    #    a(s, P) = A / (1 + exp(-B * (s - (c0 + c1*P + c2*P^2))))
    # ==================================================================
    pr = pts[pts["kind"] == "pressure"].copy()
    pr["P"] = pr["condition"].str.replace(" PSI", "", regex=False).astype(float)
    s_p = pr["slip"].to_numpy()
    a_p = pr["accel"].to_numpy()
    P_arr = pr["P"].to_numpy()

    def _res_p(p):
        A_, B_, c0_, c1_, c2_ = p
        s0_ = c0_ + c1_ * P_arr + c2_ * P_arr ** 2
        return A_ / (1.0 + np.exp(-B_ * (s_p - s0_))) - a_p

    res_p = least_squares(
        _res_p, [2.85, 62.0, -0.018, 0.0029, -4e-5],
        bounds=([0.0, 1.0, -0.2, -0.02, -0.005], [10.0, 500.0, 0.2, 0.02, 0.005]),
    )
    A_p, B_p, c0_p, c1_p, c2_p = res_p.x
    r2_p, r_p, rmse_p = eval_metrics(a_p, res_p.fun + a_p)
    n_p = len(pr)
    n_runs_p = int(pr["trial_id"].nunique())

    def pressure_law(s_val, P_val):
        s0_ = c0_p + c1_p * P_val + c2_p * P_val ** 2
        return A_p / (1.0 + np.exp(-B_p * (s_val - s0_)))

    pressure_items = [
        dict(cond="5 PSI",  P=5.0,  label="5 PSI (n=5)",  color=PAL5[0], marker=MARKERS[0]),
        dict(cond="10 PSI", P=10.0, label="10 PSI (n=5)", color=PAL5[1], marker=MARKERS[1]),
        dict(cond="15 PSI", P=15.0, label="15 PSI (n=6)", color=PAL5[2], marker=MARKERS[2]),
        dict(cond="20 PSI", P=20.0, label="20 PSI (n=6)", color=PAL5[3], marker=MARKERS[3]),
        dict(cond="25 PSI", P=25.0, label="25 PSI (n=6)", color=PAL5[4], marker=MARKERS[4]),
    ]

    # Fig 8: Pure fitted pressure law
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
        title=r"Fitted pressure law $a(s, P)$:",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=3, columnspacing=1.1, handlelength=1.8, frameon=False,
    )
    total_issues += save_and_audit(fig, "fig8_pressure_model")

    # Fig 9: Pressure law overlaid on actual binned deceleration data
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
    # 2. SPEED MODEL (best R^2 & LORO-CV winner): Logistic + quad s0(w0)
    #    a(s, w0) = A / (1 + exp(-B * (s - (c0 + c1*w0 + c2*w0^2))))
    # ==================================================================
    sp = pts[pts["kind"] == "speed"].merge(
        win[["kind", "condition", "trial_id", "w_start_rad_s"]],
        on=["kind", "condition", "trial_id"], how="left",
    )
    s_v = sp["slip"].to_numpy()
    a_v = sp["accel"].to_numpy()
    w_v = sp["w_start_rad_s"].to_numpy()

    def _res_v(p):
        A_, B_, c0_, c1_, c2_ = p
        s0_ = c0_ + c1_ * w_v + c2_ * w_v ** 2
        return A_ / (1.0 + np.exp(-B_ * (s_v - s0_))) - a_v

    res_v = least_squares(
        _res_v, [3.56, 40.0, 0.28, -0.076, 0.0057],
        bounds=([0.0, 1.0, -1.0, -1.0, -0.1], [10.0, 500.0, 1.0, 1.0, 0.1]),
    )
    A_v, B_v, c0_v, c1_v, c2_v = res_v.x
    r2_v, r_v, rmse_v = eval_metrics(a_v, res_v.fun + a_v)
    n_v = len(sp)
    n_runs_v = int(sp["trial_id"].nunique())

    def speed_law(s_val, w_val):
        s0_ = c0_v + c1_v * w_val + c2_v * w_val ** 2
        return A_v / (1.0 + np.exp(-B_v * (s_val - s0_)))

    w_means = sp.groupby("condition")["w_start_rad_s"].mean().to_dict()
    speed_items = [
        dict(cond="<5 rad/s",      w=w_means["<5 rad/s"],      label="<5 rad/s (n=1)",      color=PAL5[0], marker=MARKERS[0]),
        dict(cond="5-6 rad/s",     w=w_means["5-6 rad/s"],     label="5–6 rad/s (n=3)",     color=PAL5[1], marker=MARKERS[1]),
        dict(cond="6-7 rad/s",     w=w_means["6-7 rad/s"],     label="6–7 rad/s (n=3)",     color=PAL5[2], marker=MARKERS[2]),
        dict(cond="7-7.5 rad/s",   w=w_means["7-7.5 rad/s"],   label="7–7.5 rad/s (n=3)",   color=PAL5[3], marker=MARKERS[3]),
        dict(cond="7.5-8.5 rad/s", w=w_means["7.5-8.5 rad/s"], label="7.5–8.5 rad/s (n=3)", color=PAL5[4], marker=MARKERS[4]),
    ]

    # Fig 10: Pure fitted speed law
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
        title=r"Fitted initial-speed law $a(s, \omega_0)$:",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=3, columnspacing=1.0, handlelength=1.8, frameon=False,
    )
    total_issues += save_and_audit(fig, "fig10_speed_model")

    # Fig 11: Speed law overlaid on actual binned deceleration data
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

    print(
        f"Pressure Logistic: a(s,P) = {A_p:.3f} / (1 + exp(-{B_p:.2f}*(s - ({c0_p:.4f}{c1_p:+.5f}*P{c2_p:+.2e}*P^2)))) "
        f"| R^2={r2_p:.4f}, r={r_p:.4f}, RMSE={rmse_p:.4f} m/s^2, n={n_p} samples ({n_runs_p} runs)"
    )
    print(
        f"Speed Logistic:    a(s,w0) = {A_v:.3f} / (1 + exp(-{B_v:.2f}*(s - ({c0_v:.4f}{c1_v:+.4f}*w0{c2_v:+.5f}*w0^2)))) "
        f"| R^2={r2_v:.4f}, r={r_v:.4f}, RMSE={rmse_v:.4f} m/s^2, n={n_v} samples ({n_runs_v} runs)"
    )

    if total_issues:
        sys.exit(1)


if __name__ == "__main__":
    main()
