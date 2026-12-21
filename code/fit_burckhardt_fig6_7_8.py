"""
Multi-start nonlinear least-squares Burckhardt regressions for ONLY Figures 6, 7, and 8:
  - Figure 7:  Surface condition (figures/fig6_combined_law_vs_data.{png,pdf})
  - Figure 9:  Tire pressure     (figures/fig7_pressure_law_vs_data.{png,pdf})
  - Figure 11: Initial speed     (figures/fig8_speed_law_vs_data.{png,pdf})

Reports both raw-observation metrics (R^2, RMSE, n_raw) and plotted-bin metrics
(R^2_bins, RMSE_bins, n_bins) separately, and saves them to
data/burckhardt_fig7_9_11_metrics.csv.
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
DATA = HERE.parent / "data" / "friction_on_a_roll"
FIGS = HERE.parent / "figures" / "friction_on_a_roll"
FIGS.mkdir(parents=True, exist_ok=True)

PAL5 = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
MARKERS = ["o", "s", "^", "D", "v"]

SURFACES = [
    dict(cond="Grass (S4)",             label=r"$\mu_1$ Grass",             color="#0072B2", marker="o"),
    dict(cond="Concrete sidewalk (S2)", label=r"$\mu_2$ Concrete sidewalk", color="#E69F00", marker="s"),
    dict(cond="Gravel/Asphalt (S6)",    label=r"$\mu_3$ Gravel/Asphalt",    color="#000000", marker="P"),
    dict(cond="Turf (S5)",              label=r"$\mu_4$ Turf",              color="#009E73", marker="^"),
    dict(cond="Classroom floor (S3)",   label=r"$\mu_5$ Classroom floor",   color="#CC79A7", marker="D"),
    dict(cond="School hallway (S1)",    label=r"$\mu_6$ School hallway",    color="#D55E00", marker="v"),
]


def save_and_audit(fig, stem):
    problems = ps.audit(fig)
    paths = ps.save(fig, FIGS / stem, formats=("png",))
    print(f"wrote {', '.join(p.name for p in paths)} | audit issues: {len(problems)}")
    for p in problems:
        print("  AUDIT:", p)
    return len(problems)


def multistart_nls(y, fn, p0_base, lb, ub, n_starts=40, seed=42):
    rng = np.random.default_rng(seed)
    lb = np.asarray(lb, dtype=float)
    ub = np.asarray(ub, dtype=float)
    p0_base = np.asarray(p0_base, dtype=float)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    best = None
    for i in range(n_starts):
        if i == 0:
            p0 = p0_base.copy()
        else:
            scale = np.minimum(np.abs(p0_base) * 0.5 + 0.05, (ub - lb) * 0.25)
            p0 = np.clip(p0_base + rng.normal(0.0, scale), lb + 1e-6, ub - 1e-6)
        try:
            res = least_squares(lambda p: fn(p) - y, p0, bounds=(lb, ub), max_nfev=5000)
            ss_res = float(np.sum(res.fun ** 2))
            if best is None or ss_res < best["ss_res"]:
                best = dict(
                    p=res.x,
                    ss_res=ss_res,
                    r2=1.0 - ss_res / ss_tot,
                    rmse=float(np.sqrt(ss_res / len(y))),
                )
        except Exception:
            pass
    return best


def eval_fit(y_true, y_pred):
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return 1.0 - ss_res / ss_tot, float(np.sqrt(ss_res / len(y_true)))


def main():
    pts = pd.read_csv(DATA / "raw_braking_points.csv")
    win = pd.read_csv(DATA / "raw_braking_windows.csv")
    agg = pd.read_csv(DATA / "raw_aggregated_means.csv")
    dig = pd.read_csv(DATA / "digitized_braking_points.csv")
    mu_df = pd.read_csv(DATA / "measured_surface_mu.csv")
    mu_df["cond"] = mu_df["surface"] + " (" + mu_df["dataset_id"] + ")"
    mu_k_map = mu_df.set_index("cond")["mu_k_mean"].to_dict()

    total_issues = 0
    metrics_rows = []

    # ==================================================================
    # FIGURE 6: Surface Condition (n_raw = 1,360 across 25 runs)
    # Full Burckhardt: a(s, mu_k) = a_base + (a0 + a1*mu_k)*(1 - exp(-B*u)) - C*u
    # ==================================================================
    s_pts = pts[pts["kind"] == "surface"][["condition", "trial_id", "slip", "accel"]].copy()
    s6_pts = dig[dig["condition"] == "Surface 6"][["slip", "accel"]].copy()
    s6_raw = s6_pts.copy()
    s6_raw["condition"] = "Gravel/Asphalt (S6)"
    s6_raw["trial_id"] = "T6-1"
    sf = pd.concat([s_pts, s6_raw], ignore_index=True)
    sf["mu_k"] = sf["condition"].map(mu_k_map)
    sf["is_turf"] = (sf["condition"] == "Turf (S5)").astype(float)
    s_s, a_s, mk_s, it_s = (
        sf["slip"].to_numpy(), sf["accel"].to_numpy(),
        sf["mu_k"].to_numpy(), sf["is_turf"].to_numpy(),
    )

    def pred_surf(s_val, mk_val, turf_val, p):
        ab, a0, a1, br0, br1, bt, cr, ct, s00, s01, s0t = p
        A = a0 + a1 * mk_val
        B = np.where(turf_val > 0.5, bt, np.clip(br0 + br1 * mk_val, 0.5, 200.0))
        C = np.where(turf_val > 0.5, ct, cr)
        s0 = np.where(turf_val > 0.5, s0t, s00 + s01 * mk_val)
        u = np.clip(s_val - s0, 0.0, None)
        return ab + A * (1.0 - np.exp(-B * u)) - C * u

    best_s = multistart_nls(
        a_s, lambda p: pred_surf(s_s, mk_s, it_s, p),
        [1.0, 1.8, 0.2, 40.0, -5.0, 14.0, 0.5, 0.5, 0.026, -0.026, 0.036],
        [0.0, 0.0, -5.0, -50.0, -100.0, 1.0, 0.0, 0.0, -0.1, -0.2, -0.1],
        [2.0, 10.0, 10.0, 200.0, 100.0, 200.0, 30.0, 30.0, 0.2, 0.2, 0.2],
        n_starts=40, seed=42,
    )
    p_s = best_s["p"]

    ps.apply_style("poster")
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"
    fig, axes = ps.subplots(1, 1, width_mm=180, height_mm=130)
    ax = axes[0]
    sub_agg = agg[agg["kind"] == "surface"]
    bin_y_true_s, bin_y_pred_s = [], []

    for it in SURFACES:
        c = it["cond"]
        mk_val = mu_k_map[c]
        turf_flag = 1.0 if c == "Turf (S5)" else 0.0
        if c != "Gravel/Asphalt (S6)":
            d = sub_agg[sub_agg["condition"] == c].sort_values("slip")
            d = d[d["n_runs_in_bin"] >= 2]
        else:
            bins = np.arange(-0.02, 0.12, 0.010)
            d = s6_pts.groupby(pd.cut(s6_pts["slip"], bins, include_lowest=True), observed=True)[["slip", "accel"]].mean().dropna()
        sl_b = d["slip"].to_numpy()
        ac_b = d["accel"].to_numpy()
        bin_y_true_s.append(ac_b)
        bin_y_pred_s.append(pred_surf(sl_b, np.full_like(sl_b, mk_val), np.full_like(sl_b, turf_flag), p_s))

        ax.plot(sl_b, ac_b, marker=it["marker"], linestyle="none",
                mfc="white", mec=it["color"], ms=4.8, mew=1.2, zorder=2)
        sg_d = np.linspace(float(sl_b.min()), float(sl_b.max()), 120)
        a_d = pred_surf(sg_d, np.full_like(sg_d, mk_val), np.full_like(sg_d, turf_flag), p_s)
        ax.plot(sg_d, a_d, color=it["color"], lw=2.0, ls="-", label=it["label"], zorder=3)

    r2_bin_s, rmse_bin_s = eval_fit(np.concatenate(bin_y_true_s), np.concatenate(bin_y_pred_s))
    n_bin_s = int(sum(len(x) for x in bin_y_true_s))

    ax.set_xlim(-0.02, 0.285)
    ax.set_xticks([0.00, 0.05, 0.10, 0.15, 0.20, 0.25])
    ax.set_ylim(0, 3.6)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_xlabel("Slip ratio")
    ax.set_ylabel(r"Deceleration ($m\,s^{-2}$)")
    ax.legend(
        title="Slip Ratio, Deceleration, and Surface Condition",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=3, columnspacing=1.0, handlelength=1.6, frameon=False,
    )
    total_issues += save_and_audit(fig, "fig6_combined_law_vs_data")
    metrics_rows.append(dict(
        figure="Figure 6 (Surface)", n_raw=len(sf), n_runs=int(sf["trial_id"].nunique()),
        r2_raw=best_s["r2"], rmse_raw=best_s["rmse"],
        n_bins=n_bin_s, r2_bins=r2_bin_s, rmse_bins=rmse_bin_s,
        params=str(np.round(p_s, 5).tolist()),
    ))

    # ==================================================================
    # FIGURE 7: Tire Pressure (n_raw = 1,562 across 28 runs)
    # Full Burckhardt: a(s, P) = a_base + (a0 + a1*P)*(1 - exp(-(b0 + b1*P)*u)) - C*u
    # ==================================================================
    pr = pts[pts["kind"] == "pressure"].copy()
    pr["P"] = pr["condition"].str.replace(" PSI", "", regex=False).astype(float)
    s_p, a_p, P_p = pr["slip"].to_numpy(), pr["accel"].to_numpy(), pr["P"].to_numpy()

    def pred_pres(s_val, P_val, p):
        ab, a0, a1, b0, b1, C, c0, c1, c2 = p
        A = a0 + a1 * P_val
        B = np.clip(b0 + b1 * P_val, 0.5, 200.0)
        s0 = c0 + c1 * P_val + c2 * P_val ** 2
        u = np.clip(s_val - s0, 0.0, None)
        return ab + A * (1.0 - np.exp(-B * u)) - C * u

    best_p = multistart_nls(
        a_p, lambda p: pred_pres(s_p, P_p, p),
        [1.0, 1.8, 0.005, 48.0, 0.0, 0.5, -0.024, 0.003, -4e-5],
        [0.0, 0.0, -0.5, 1.0, -5.0, 0.0, -0.2, -0.02, -0.005],
        [2.0, 10.0, 0.5, 200.0, 5.0, 30.0, 0.2, 0.02, 0.005],
        n_starts=40, seed=42,
    )
    p_p = best_p["p"]

    pressure_items = [
        dict(cond="5 PSI",  P=5.0,  label=r"$p_1$",  color=PAL5[0], marker=MARKERS[0]),
        dict(cond="10 PSI", P=10.0, label=r"$p_2$", color=PAL5[1], marker=MARKERS[1]),
        dict(cond="15 PSI", P=15.0, label=r"$p_3$", color=PAL5[2], marker=MARKERS[2]),
        dict(cond="20 PSI", P=20.0, label=r"$p_4$", color=PAL5[3], marker=MARKERS[3]),
        dict(cond="25 PSI", P=25.0, label=r"$p_5$", color=PAL5[4], marker=MARKERS[4]),
    ]

    ps.apply_style("poster")
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"
    fig, axes = ps.subplots(1, 1, width_mm=180, height_mm=130)
    ax = axes[0]
    sub_p = agg[agg["kind"] == "pressure"]
    bin_y_true_p, bin_y_pred_p = [], []

    for it in pressure_items:
        d = sub_p[sub_p["condition"] == it["cond"]].sort_values("slip")
        d = d[d["n_runs_in_bin"] >= 2]
        sl_b = d["slip"].to_numpy()
        ac_b = d["accel"].to_numpy()
        bin_y_true_p.append(ac_b)
        bin_y_pred_p.append(pred_pres(sl_b, np.full_like(sl_b, it["P"]), p_p))

        ax.plot(sl_b, ac_b, marker=it["marker"], linestyle="none",
                mfc="white", mec=it["color"], ms=4.8, mew=1.2, zorder=2)
        sg_d = np.linspace(float(sl_b.min()), float(sl_b.max()), 120)
        ax.plot(sg_d, pred_pres(sg_d, np.full_like(sg_d, it["P"]), p_p),
                color=it["color"], lw=2.0, ls="-", label=it["label"], zorder=3)

    r2_bin_p, rmse_bin_p = eval_fit(np.concatenate(bin_y_true_p), np.concatenate(bin_y_pred_p))
    n_bin_p = int(sum(len(x) for x in bin_y_true_p))

    ax.set_xlim(-0.035, 0.22)
    ax.set_xticks([0.00, 0.05, 0.10, 0.15, 0.20])
    ax.set_ylim(0, 3.6)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_xlabel("Slip ratio")
    ax.set_ylabel(r"Deceleration ($m\,s^{-2}$)")
    ax.legend(
        title="Slip Ratio, Deceleration, and Tire Pressure",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=5, columnspacing=1.1, handlelength=1.8, frameon=False,
    )
    total_issues += save_and_audit(fig, "fig7_pressure_law_vs_data")
    metrics_rows.append(dict(
        figure="Figure 7 (Pressure)", n_raw=len(pr), n_runs=int(pr["trial_id"].nunique()),
        r2_raw=best_p["r2"], rmse_raw=best_p["rmse"],
        n_bins=n_bin_p, r2_bins=r2_bin_p, rmse_bins=rmse_bin_p,
        params=str(np.round(p_p, 5).tolist()),
    ))

    # ==================================================================
    # FIGURE 8: Initial Wheel Speed (n_raw = 594 across 13 runs)
    # Full Burckhardt: a(s, w0) = a_base + (a0 + a1*w0)*(1 - exp(-(b0 + b1*w0)*u)) - C*u
    # ==================================================================
    sp = pts[pts["kind"] == "speed"].merge(
        win[["kind", "condition", "trial_id", "w_start_rad_s"]],
        on=["kind", "condition", "trial_id"], how="left",
    )
    s_v, a_v, w_v = sp["slip"].to_numpy(), sp["accel"].to_numpy(), sp["w_start_rad_s"].to_numpy()

    def pred_spd(s_val, w_val, p):
        ab, a0, a1, b0, b1, C, c0, c1, c2 = p
        A = a0 + a1 * w_val
        B = np.clip(b0 + b1 * w_val, 0.5, 200.0)
        s0 = c0 + c1 * w_val + c2 * w_val ** 2
        u = np.clip(s_val - s0, 0.0, None)
        return ab + A * (1.0 - np.exp(-B * u)) - C * u

    best_v = multistart_nls(
        a_v, lambda p: pred_spd(s_v, w_v, p),
        [1.0, 2.5, 0.02, 20.0, 1.0, 0.5, 0.27, -0.078, 0.0058],
        [0.0, 0.0, -2.0, -50.0, -10.0, 0.0, -1.0, -1.0, -0.1],
        [2.0, 10.0, 2.0, 200.0, 20.0, 30.0, 1.0, 1.0, 0.1],
        n_starts=40, seed=42,
    )
    p_v = best_v["p"]

    w_means = sp.groupby("condition")["w_start_rad_s"].mean().to_dict()
    speed_items = [
        dict(cond="<5 rad/s",      w=w_means["<5 rad/s"],      label=r"$v_1$",      color=PAL5[0], marker=MARKERS[0]),
        dict(cond="5-6 rad/s",     w=w_means["5-6 rad/s"],     label=r"$v_2$",     color=PAL5[1], marker=MARKERS[1]),
        dict(cond="6-7 rad/s",     w=w_means["6-7 rad/s"],     label=r"$v_3$",     color=PAL5[2], marker=MARKERS[2]),
        dict(cond="7-7.5 rad/s",   w=w_means["7-7.5 rad/s"],   label=r"$v_4$",   color=PAL5[3], marker=MARKERS[3]),
        dict(cond="7.5-8.5 rad/s", w=w_means["7.5-8.5 rad/s"], label=r"$v_5$", color=PAL5[4], marker=MARKERS[4]),
    ]

    ps.apply_style("poster")
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"
    fig, axes = ps.subplots(1, 1, width_mm=180, height_mm=130)
    ax = axes[0]
    sub_v = agg[agg["kind"] == "speed"]
    bin_y_true_v, bin_y_pred_v = [], []

    for it in speed_items:
        d = sub_v[sub_v["condition"] == it["cond"]].sort_values("slip")
        min_runs = min(2, int(d["n_total_runs"].iloc[0]))
        d = d[d["n_runs_in_bin"] >= min_runs]
        sl_b = d["slip"].to_numpy()
        ac_b = d["accel"].to_numpy()
        bin_y_true_v.append(ac_b)
        bin_y_pred_v.append(pred_spd(sl_b, np.full_like(sl_b, it["w"]), p_v))

        ax.plot(sl_b, ac_b, marker=it["marker"], linestyle="none",
                mfc="white", mec=it["color"], ms=4.8, mew=1.2, zorder=2)
        sg_d = np.linspace(float(sl_b.min()), float(sl_b.max()), 120)
        ax.plot(sg_d, pred_spd(sg_d, np.full_like(sg_d, it["w"]), p_v),
                color=it["color"], lw=2.0, ls="-", label=it["label"], zorder=3)

    r2_bin_v, rmse_bin_v = eval_fit(np.concatenate(bin_y_true_v), np.concatenate(bin_y_pred_v))
    n_bin_v = int(sum(len(x) for x in bin_y_true_v))

    ax.set_xlim(-0.015, 0.42)
    ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax.set_ylim(0, 4.5)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_xlabel("Slip ratio")
    ax.set_ylabel(r"Deceleration ($m\,s^{-2}$)")
    ax.legend(
        title="Slip Ratio, Deceleration, and Initial Speed",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=5, columnspacing=1.0, handlelength=1.8, frameon=False,
    )
    total_issues += save_and_audit(fig, "fig8_speed_law_vs_data")
    metrics_rows.append(dict(
        figure="Figure 8 (Speed)", n_raw=len(sp), n_runs=int(sp["trial_id"].nunique()),
        r2_raw=best_v["r2"], rmse_raw=best_v["rmse"],
        n_bins=n_bin_v, r2_bins=r2_bin_v, rmse_bins=rmse_bin_v,
        params=str(np.round(p_v, 5).tolist()),
    ))

    out_df = pd.DataFrame(metrics_rows)
    out_df.to_csv(DATA / "burckhardt_fig7_9_11_metrics.csv", index=False)
    print("\n=== SUMMARY (RAW OBSERVATIONS vs. PLOTTED BINS) ===")
    for r in metrics_rows:
        print(
            f"{r['figure']:20s} | RAW (n={r['n_raw']:4d}, {r['n_runs']:2d} runs): "
            f"R^2={r['r2_raw']:.4f}, RMSE={r['rmse_raw']:.4f} m/s^2 | "
            f"BINS (n={r['n_bins']:3d}): R^2={r['r2_bins']:.4f}, RMSE={r['rmse_bins']:.4f} m/s^2"
        )
        print(f"   params = {r['params']}")

    if total_issues:
        sys.exit(1)


if __name__ == "__main__":
    main()
