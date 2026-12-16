"""
Fit and plot slip-ratio vs. deceleration equations for Tire Pressure (fig8, fig9)
and Initial Wheel Speed (fig10, fig11) directly from raw PocketLab braking points
(data/raw_braking_points.csv, data/raw_braking_windows.csv, data/raw_aggregated_means.csv)
using the pro-figures pubstyle.py helper.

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
    rmse = float(np.sqrt(ss_res / len(y_true)))
    return r2, rmse


def main():
    pts = pd.read_csv(DATA / "raw_braking_points.csv")
    win = pd.read_csv(DATA / "raw_braking_windows.csv")
    agg = pd.read_csv(DATA / "raw_aggregated_means.csv")
    total_issues = 0

    # ==================================================================
    # 1. PRESSURE MODEL: Burckhardt with pressure-dependent offset s0(P)
    #    a(s, P) = A * (1 - exp(-B * u)) - C * u,
    #    u = max(s - (c0 + c1 * P), 0)
    # ==================================================================
    pr = pts[pts["kind"] == "pressure"].copy()
    pr["P"] = pr["condition"].str.replace(" PSI", "", regex=False).astype(float)
    s_p = pr["slip"].to_numpy()
    a_p = pr["accel"].to_numpy()
    P_arr = pr["P"].to_numpy()

    def _res_p(p):
        A_, B_, c0_, c1_, C_ = p
        u = np.clip(s_p - (c0_ + c1_ * P_arr), 0.0, None)
        return A_ * (1.0 - np.exp(-B_ * u)) - C_ * u - a_p

    res_p = least_squares(
        _res_p, [5.0, 14.0, -0.04, 0.0017, 10.0],
        bounds=([0.0, 0.1, -0.2, -0.02, 0.0], [20.0, 200.0, 0.2, 0.02, 50.0]),
    )
    A_p, B_p, c0_p, c1_p, C_p = res_p.x
    r2_p, rmse_p = eval_metrics(a_p, res_p.fun + a_p)
    n_p = len(pr)
    n_runs_p = int(pr["trial_id"].nunique())

    def pressure_law(s_val, P_val):
        u = np.clip(s_val - (c0_p + c1_p * P_val), 0.0, None)
        return A_p * (1.0 - np.exp(-B_p * u)) - C_p * u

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
    mark_idx = np.linspace(35, 275, 6, dtype=int)
    for it in pressure_items:
        a_curve = pressure_law(sg, it["P"])
        mask = sg >= (c0_p + c1_p * it["P"])
        s_plot = sg[mask]
        a_plot = a_curve[mask]
        idx = np.linspace(max(1, len(s_plot) // 10), len(s_plot) - 10, 6, dtype=int)
        ax.plot(
            s_plot, a_plot,
            color=it["color"], lw=2.0, ls="-",
            marker=it["marker"], ms=5.0, markevery=idx,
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
    # 2. SPEED MODEL: Burckhardt with speed-dependent rise rate B(w0)
    #    a(s, w0) = A * (1 - exp(-(b0 + b1 * w0) * u)) - C * u,
    #    u = max(s - s0, 0)
    # ==================================================================
    sp = pts[pts["kind"] == "speed"].merge(
        win[["kind", "condition", "trial_id", "w_start_rad_s"]],
        on=["kind", "condition", "trial_id"], how="left",
    )
    s_v = sp["slip"].to_numpy()
    a_v = sp["accel"].to_numpy()
    w_v = sp["w_start_rad_s"].to_numpy()

    def _res_v(p):
        A_, b0_, b1_, s0_, C_ = p
        u = np.clip(s_v - s0_, 0.0, None)
        B_ = np.clip(b0_ + b1_ * w_v, 0.5, 200.0)
        return A_ * (1.0 - np.exp(-B_ * u)) - C_ * u - a_v

    res_v = least_squares(
        _res_v, [4.5, 5.0, 2.0, -0.01, 1.5],
        bounds=([0.0, -50.0, -10.0, -0.2, 0.0], [15.0, 200.0, 20.0, 0.1, 30.0]),
    )
    A_v, b0_v, b1_v, s0_v, C_v = res_v.x
    r2_v, rmse_v = eval_metrics(a_v, res_v.fun + a_v)
    n_v = len(sp)
    n_runs_v = int(sp["trial_id"].nunique())

    def speed_law(s_val, w_val):
        u = np.clip(s_val - s0_v, 0.0, None)
        return A_v * (1.0 - np.exp(-(b0_v + b1_v * w_val) * u)) - C_v * u

    w_means = sp.groupby("condition")["w_start_rad_s"].mean().to_dict()
    speed_items = [
        dict(cond="<5 rad/s",      w=w_means["<5 rad/s"],      label=f"<5 rad/s (n=1)",      color=PAL5[0], marker=MARKERS[0]),
        dict(cond="5-6 rad/s",     w=w_means["5-6 rad/s"],     label=f"5–6 rad/s (n=3)",     color=PAL5[1], marker=MARKERS[1]),
        dict(cond="6-7 rad/s",     w=w_means["6-7 rad/s"],     label=f"6–7 rad/s (n=3)",     color=PAL5[2], marker=MARKERS[2]),
        dict(cond="7-7.5 rad/s",   w=w_means["7-7.5 rad/s"],   label=f"7–7.5 rad/s (n=3)",   color=PAL5[3], marker=MARKERS[3]),
        dict(cond="7.5-8.5 rad/s", w=w_means["7.5-8.5 rad/s"], label=f"7.5–8.5 rad/s (n=3)", color=PAL5[4], marker=MARKERS[4]),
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
        f"Pressure Burckhardt: a(s,P) = {A_p:.2f}*(1 - exp(-{B_p:.2f}*u)) - {C_p:.2f}*u, "
        f"u = max(s - ({c0_p:.4f} + {c1_p:.5f}*P), 0) | R^2={r2_p:.4f}, RMSE={rmse_p:.4f} m/s^2, "
        f"n={n_p} samples ({n_runs_p} runs)"
    )
    print(
        f"Speed Burckhardt:    a(s,w0) = {A_v:.2f}*(1 - exp(-({b0_v:.2f} + {b1_v:.2f}*w0)*u)) - {C_v:.2f}*u, "
        f"u = max(s - ({s0_v:.4f}), 0) | R^2={r2_v:.4f}, RMSE={rmse_v:.4f} m/s^2, "
        f"n={n_v} samples ({n_runs_v} runs)"
    )
    print("Speed group mean onset w0 (rad/s):", {k: round(v, 2) for k, v in w_means.items()})

    if total_issues:
        sys.exit(1)


if __name__ == "__main__":
    main()
