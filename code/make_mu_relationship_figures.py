"""
Build publication-style (pro-figures / pubstyle.py) graphs for the three empirical
relationships between kinetic friction (mu_k), braking deceleration (a), and slip
ratio (s) across ALL 6 surfaces (S1-S5 from raw CSVs + S6 T6-1 from digitized run):

  figures/fig4_mu_vs_decel.{png,pdf}             Eq 1: Peak braking deceleration vs kinetic mu_k
  figures/fig5_mu_vs_slip.{png,pdf}              Eq 2: Maximum slip ratio vs kinetic mu_k
  figures/fig6_combined_mu_slip_model.{png,pdf}  Eq 3: Combined 6-surface law a(s, mu_k)
  figures/fig7_combined_law_vs_data.{png,pdf}    Eq 3 overlaid with actual binned deceleration data

CVD-verified 6-colour Okabe-Ito palette (cvd.py 60/60 pair checks pass, min dE2000 = 10.9):
  Grass (S4, mu_k=0.77)             -> #0072B2 (o)
  Concrete sidewalk (S2, mu_k=0.77) -> #E69F00 (s)
  Gravel/Asphalt (S6, mu_k=0.67)    -> #000000 (P)
  Turf (S5, mu_k=0.64)              -> #009E73 (^)
  Classroom floor (S3, mu_k=0.58)   -> #CC79A7 (D)
  School hallway (S1, mu_k=0.45)    -> #D55E00 (v)
Error bars show +/- 1 SD per pro-figures Rule 4.
"""
import sys
from pathlib import Path

SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import least_squares
import pubstyle as ps

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
FIGS = HERE.parent / "figures"
FIGS.mkdir(exist_ok=True)

# Exact match with fig3_surface + Black (#000000, 'P') for Gravel/Asphalt (S6)
SURFACES = [
    dict(cond="Grass (S4)",             label=r"Grass (S4, $\mu_k$=0.77, n=5)",             color="#0072B2", marker="o"),
    dict(cond="Concrete sidewalk (S2)", label=r"Concrete sidewalk (S2, $\mu_k$=0.77, n=4)", color="#E69F00", marker="s"),
    dict(cond="Gravel/Asphalt (S6)",    label=r"Gravel/Asphalt (S6, $\mu_k$=0.67, n=1)",    color="#000000", marker="P"),
    dict(cond="Turf (S5)",              label=r"Turf (S5, $\mu_k$=0.64, n=5)",              color="#009E73", marker="^"),
    dict(cond="Classroom floor (S3)",   label=r"Classroom floor (S3, $\mu_k$=0.58, n=5)",   color="#CC79A7", marker="D"),
    dict(cond="School hallway (S1)",    label=r"School hallway (S1, $\mu_k$=0.45, n=5)",    color="#D55E00", marker="v"),
]


def save_and_audit(fig, stem):
    problems = ps.audit(fig)
    paths = ps.save(fig, FIGS / stem, formats=("png", "pdf"))
    print(f"wrote {', '.join(p.name for p in paths)} | audit issues: {len(problems)}")
    for p in problems:
        print("  AUDIT:", p)
    return len(problems)


def main():
    mu_df = pd.read_csv(DATA / "measured_surface_mu.csv")
    mu_df["cond"] = mu_df["surface"] + " (" + mu_df["dataset_id"] + ")"
    # Convert SE to SD (n=3 pull tests per surface)
    mu_df["mu_k_sd"] = mu_df["mu_k_se"] * np.sqrt(3.0)
    mu_lookup = mu_df.set_index("cond")[["mu_k_mean", "mu_k_sd"]].to_dict("index")

    win = pd.read_csv(DATA / "raw_braking_windows.csv")
    fits = pd.read_csv(DATA / "per_run_fits.csv")
    pts = pd.read_csv(DATA / "raw_braking_points.csv")
    agg = pd.read_csv(DATA / "raw_aggregated_means.csv")
    dig = pd.read_csv(DATA / "digitized_braking_points.csv")

    # S1-S5 from raw CSVs
    su = win[(win["kind"] == "surface") & (win["status"] == "ok")].merge(
        fits[["kind", "condition", "trial_id", "a_peak"]], on=["kind", "condition", "trial_id"]
    )[["condition", "trial_id", "a_peak", "s_max"]].copy()

    # S6 (n=1) from digitized T6-1 (only source with both wheels for S6)
    s6_pts = dig[dig["condition"] == "Surface 6"].copy()
    s6_row = pd.DataFrame([dict(
        condition="Gravel/Asphalt (S6)",
        trial_id="T6-1",
        a_peak=float(s6_pts["accel"].max()),
        s_max=float(s6_pts["slip"].max()),
    )])
    su = pd.concat([su, s6_row], ignore_index=True)
    su["mu_k"] = su["condition"].map(lambda c: mu_lookup[c]["mu_k_mean"])

    cm = su.groupby("condition").agg(
        mu_k=("mu_k", "first"),
        a_peak_mean=("a_peak", "mean"),
        a_peak_sd=("a_peak", lambda x: x.std(ddof=1) if len(x) > 1 else np.nan),
        s_max_mean=("s_max", "mean"),
        s_max_sd=("s_max", lambda x: x.std(ddof=1) if len(x) > 1 else np.nan),
    )
    cm["mu_k_sd"] = [mu_lookup[c]["mu_k_sd"] for c in cm.index]

    x_line = np.linspace(0.40, 0.82, 100)
    rng = np.random.default_rng(7)
    total_issues = 0

    # --------------------------------------------------------------
    # Fig 4: Eq 1 — Peak deceleration vs kinetic mu_k (all 6 surfaces)
    # --------------------------------------------------------------
    lr1 = stats.linregress(cm["mu_k"], cm["a_peak_mean"])
    ps.apply_style("poster")
    fig, axes = ps.subplots(1, 1, width_mm=180, height_mm=130)
    ax = axes[0]
    ax.plot(x_line, lr1.intercept + lr1.slope * x_line, color=ps.GREY55, ls="--", lw=1.6,
            label="Linear fit (condition means)", zorder=1)
    for it in SURFACES:
        c = it["cond"]
        sub = su[su["condition"] == c]
        jitter = rng.uniform(-0.008, 0.008, size=len(sub)) if len(sub) > 1 else np.array([0.0])
        if len(sub) > 1:
            ax.scatter(sub["mu_k"] + jitter, sub["a_peak"], s=34, marker=it["marker"],
                       facecolor="white", edgecolor=it["color"], linewidth=1.2, zorder=2)
        row = cm.loc[c]
        ax.errorbar(
            row["mu_k"], row["a_peak_mean"],
            xerr=row["mu_k_sd"] if np.isfinite(row["mu_k_sd"]) and row["mu_k_sd"] > 0 else None,
            yerr=row["a_peak_sd"] if np.isfinite(row["a_peak_sd"]) else None,
            fmt=it["marker"], color=it["color"], ms=7.0, elinewidth=1.6, capsize=0,
            label=it["label"], zorder=3,
        )
    ax.set_xlim(0.38, 0.84)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
    ax.set_ylim(2.0, 3.8)
    ax.set_yticks([2.0, 2.5, 3.0, 3.5])
    ax.set_xlabel(r"Kinetic friction coefficient, $\mu_k$")
    ax.set_ylabel(r"Peak braking deceleration (m s$^{-2}$)")
    ax.legend(title="Surface (mean ± SD):", loc="lower center", bbox_to_anchor=(0.5, 1.03),
              ncol=2, columnspacing=1.0, handlelength=1.6, frameon=False)
    total_issues += save_and_audit(fig, "fig4_mu_vs_decel")

    # --------------------------------------------------------------
    # Fig 5: Eq 2 — Maximum slip ratio vs kinetic mu_k (all 6 surfaces)
    # --------------------------------------------------------------
    lr2 = stats.linregress(cm["mu_k"], cm["s_max_mean"])
    ps.apply_style("poster")
    fig, axes = ps.subplots(1, 1, width_mm=180, height_mm=130)
    ax = axes[0]
    ax.plot(x_line, lr2.intercept + lr2.slope * x_line, color=ps.GREY55, ls="--", lw=1.6,
            label="Linear fit (condition means)", zorder=1)
    for it in SURFACES:
        c = it["cond"]
        sub = su[su["condition"] == c]
        jitter = rng.uniform(-0.008, 0.008, size=len(sub)) if len(sub) > 1 else np.array([0.0])
        if len(sub) > 1:
            ax.scatter(sub["mu_k"] + jitter, sub["s_max"], s=34, marker=it["marker"],
                       facecolor="white", edgecolor=it["color"], linewidth=1.2, zorder=2)
        row = cm.loc[c]
        ax.errorbar(
            row["mu_k"], row["s_max_mean"],
            xerr=row["mu_k_sd"] if np.isfinite(row["mu_k_sd"]) and row["mu_k_sd"] > 0 else None,
            yerr=row["s_max_sd"] if np.isfinite(row["s_max_sd"]) else None,
            fmt=it["marker"], color=it["color"], ms=7.0, elinewidth=1.6, capsize=0,
            label=it["label"], zorder=3,
        )
    ax.set_xlim(0.38, 0.84)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
    ax.set_ylim(0.0, 0.36)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3])
    ax.set_xlabel(r"Kinetic friction coefficient, $\mu_k$")
    ax.set_ylabel("Maximum slip ratio reached")
    ax.legend(title="Surface (mean ± SD):", loc="lower center", bbox_to_anchor=(0.5, 1.03),
              ncol=2, columnspacing=1.0, handlelength=1.6, frameon=False)
    total_issues += save_and_audit(fig, "fig5_mu_vs_slip")

    # --------------------------------------------------------------
    # Fit Eq 3 (Proper Burckhardt nonlinear least-squares regression, C=0 limit)
    # a(s, mu_k) = a_base + A * (1 - exp(-B * max(s - s0, 0)))
    # Rigid/firm (S1-S4, S6): B = B_rigid, s0 = s0_int + s0_mu * mu_k
    # Deformable Turf (S5):   B = B_turf,  s0 = s0_turf
    # --------------------------------------------------------------
    s_pts = pts[pts["kind"] == "surface"][["condition", "trial_id", "slip", "accel"]].copy()
    s6_fit = s6_pts[["slip", "accel"]].copy()
    s6_fit["condition"] = "Gravel/Asphalt (S6)"
    s6_fit["trial_id"] = "T6-1"
    all_pts = pd.concat([s_pts, s6_fit], ignore_index=True)
    all_pts["mu_k"] = all_pts["condition"].map(lambda c: mu_lookup[c]["mu_k_mean"])
    s_arr = all_pts["slip"].to_numpy()
    a_arr = all_pts["accel"].to_numpy()
    mk_arr = all_pts["mu_k"].to_numpy()
    is_turf = (all_pts["condition"] == "Turf (S5)").to_numpy()

    def _resid(p):
        ab_, A_, br_, bt_, c0_, c1_, s0t_ = p
        B_ = np.where(is_turf, bt_, br_)
        s0_ = np.where(is_turf, s0t_, c0_ + c1_ * mk_arr)
        u_ = np.clip(s_arr - s0_, 0.0, None)
        return ab_ + A_ * (1.0 - np.exp(-B_ * u_)) - a_arr

    res3 = least_squares(
        _resid, [1.02, 1.85, 36.4, 14.1, 0.0265, -0.0263, 0.0366],
        bounds=([0.0, 0.0, 1.0, 1.0, -0.1, -0.2, -0.1], [2.5, 10.0, 200.0, 200.0, 0.2, 0.2, 0.2]),
    )
    ab_s, A_s, B_rigid, B_turf, c0_s, c1_s, s0_turf = res3.x
    pred3 = _resid(res3.x) + a_arr
    ss_res3 = float(np.sum((a_arr - pred3) ** 2))
    ss_tot3 = float(np.sum((a_arr - a_arr.mean()) ** 2))
    r2_3 = 1.0 - ss_res3 / ss_tot3
    adj_r2_3 = 1.0 - (1.0 - r2_3) * (len(a_arr) - 1) / (len(a_arr) - len(res3.x) - 1)
    r_3 = float(np.corrcoef(a_arr, pred3)[0, 1])
    rmse_3 = float(np.sqrt(ss_res3 / len(a_arr)))

    def surface_law(s_val, mk_val, turf_flag):
        B_val = B_turf if turf_flag else B_rigid
        s0_val = s0_turf if turf_flag else (c0_s + c1_s * mk_val)
        u_val = np.clip(s_val - s0_val, 0.0, None)
        return ab_s + A_s * (1.0 - np.exp(-B_val * u_val))

    # --------------------------------------------------------------
    # Fig 6: Eq 3 — Pure combined 6-surface law a(s, mu_k) (single panel)
    # --------------------------------------------------------------
    ps.apply_style("poster")
    fig, axes = ps.subplots(1, 1, width_mm=180, height_mm=130)
    ax = axes[0]

    sg = np.linspace(0.0, 0.30, 300)
    mark_idx = np.linspace(25, 275, 6, dtype=int)
    for it in SURFACES:
        c = it["cond"]
        mk_val = mu_lookup[c]["mu_k_mean"]
        a_curve = surface_law(sg, mk_val, c == "Turf (S5)")
        ax.plot(
            sg, a_curve,
            color=it["color"], lw=2.0, ls="-",
            marker=it["marker"], ms=5.0, markevery=mark_idx,
            mfc="white", mec=it["color"], mew=1.3,
            label=it["label"],
        )

    ax.set_xlim(-0.005, 0.305)
    ax.set_xticks([0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
    ax.set_ylim(0, 3.6)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_xlabel("Slip ratio")
    ax.set_ylabel(r"Predicted deceleration (m s$^{-2}$)")
    ax.legend(
        title=r"Combined 6-surface Burckhardt law $a(s,\mu_k)$:",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=2, columnspacing=1.0, handlelength=1.8, frameon=False,
    )
    total_issues += save_and_audit(fig, "fig6_combined_mu_slip_model")

    # --------------------------------------------------------------
    # Fig 7: Combined 6-surface law overlaid with actual binned deceleration data
    # --------------------------------------------------------------
    ps.apply_style("poster")
    fig, axes = ps.subplots(1, 1, width_mm=180, height_mm=130)
    ax = axes[0]
    sub_agg = agg[agg["kind"] == "surface"]

    for it in SURFACES:
        c = it["cond"]
        mk_val = mu_lookup[c]["mu_k_mean"]
        if c != "Gravel/Asphalt (S6)":
            d = sub_agg[sub_agg["condition"] == c].sort_values("slip")
            d = d[d["n_runs_in_bin"] >= 2]
        else:
            bins = np.arange(-0.02, 0.12, 0.010)
            d = s6_pts.groupby(pd.cut(s6_pts["slip"], bins, include_lowest=True), observed=True)[["slip", "accel"]].mean().dropna()
        ax.plot(d["slip"], d["accel"], marker=it["marker"], linestyle="none",
                mfc="white", mec=it["color"], ms=4.8, mew=1.2, zorder=2)
        sg_d = np.linspace(float(d["slip"].min()), float(d["slip"].max()), 120)
        a_d = surface_law(sg_d, mk_val, c == "Turf (S5)")
        ax.plot(sg_d, a_d, color=it["color"], lw=2.0, ls="-", label=it["label"], zorder=3)

    ax.set_xlim(-0.02, 0.285)
    ax.set_xticks([0.00, 0.05, 0.10, 0.15, 0.20, 0.25])
    ax.set_ylim(0, 3.6)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_xlabel("Slip ratio")
    ax.set_ylabel(r"Deceleration (m s$^{-2}$)")
    ax.legend(
        title="Slip Ratio, Deceleration, and Surface Condition",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=2, columnspacing=1.0, handlelength=1.8, frameon=False,
    )
    total_issues += save_and_audit(fig, "fig7_combined_law_vs_data")

    print(f"Eq 1 (all 6): a_peak = {lr1.intercept:.3f} {lr1.slope:+.3f}*mu_k (r={lr1.rvalue:+.3f}, R^2={lr1.rvalue**2:.3f})")
    print(f"Eq 2 (all 6): s_max  = {lr2.intercept:.3f} {lr2.slope:+.3f}*mu_k (r={lr2.rvalue:+.3f}, R^2={lr2.rvalue**2:.3f})")
    print(
        f"Eq 3 (all 6, Burckhardt): a(s,mu_k) = {ab_s:.3f} + {A_s:.3f}*(1 - exp(-B*max(s - s0, 0))), "
        f"rigid: B={B_rigid:.2f}, s0={c0_s:.4f}{c1_s:+.4f}*mu_k; "
        f"turf: B={B_turf:.2f}, s0={s0_turf:.4f} | "
        f"R^2={r2_3:.4f}, AdjR^2={adj_r2_3:.4f}, r={r_3:.4f}, RMSE={rmse_3:.4f} (n={len(all_pts)})"
    )

    if total_issues:
        sys.exit(1)


if __name__ == "__main__":
    main()
