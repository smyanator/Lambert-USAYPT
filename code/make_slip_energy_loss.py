"""
Braking Slip Energy Loss integration & standardized HD 16:9 sweep-only figure
with 2D elliptical uncertainty bands:
  figures/friction_on_a_roll/fig4_slip_energy_loss.gif
  data/friction_on_a_roll/slip_energy_loss_summary.csv

0 PNGs left in repo.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))
sys.path.insert(0, str(HERE))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pubstyle as ps

from animate_all_2d import make_2d_sweep_gif
from uncertainty_bands import draw_2d_uncertainty_band, standard_legend_handles

DATA = HERE.parent / "data" / "friction_on_a_roll"
FIGS = HERE.parent / "figures" / "friction_on_a_roll"
FIGS.mkdir(parents=True, exist_ok=True)

MASS_KG = 84.69
R_WHEEL = 0.33

PRESSURE_NUM = {
    "5 PSI": 5.0,
    "10 PSI": 10.0,
    "15 PSI": 15.0,
    "20 PSI": 20.0,
    "25 PSI": 25.0,
}

SURFACE_META = {
    "School hallway (S1)":    dict(name="Hallway",   mu_key="School hallway",    color="#D55E00", marker="v", regime="Rigid"),
    "Classroom floor (S3)":   dict(name="Classroom", mu_key="Classroom floor",   color="#CC79A7", marker="D", regime="Rigid"),
    "Turf (S5)":              dict(name="Turf",      mu_key="Turf",              color="#009E73", marker="^", regime="Deformable"),
    "Concrete sidewalk (S2)": dict(name="Concrete",  mu_key="Concrete sidewalk", color="#E69F00", marker="s", regime="Rigid"),
    "Grass (S4)":             dict(name="Grass",     mu_key="Grass",             color="#0072B2", marker="o", regime="Deformable"),
}


def ols_line(x, y):
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    rmse = float(np.sqrt(ss_res / len(y)))
    return slope, intercept, r2, rmse


def style_journal_2d(ax):
    ax.grid(False)
    ax.tick_params(axis="both", which="both", direction="in", top=True, right=True,
                   length=5.0, width=1.05, labelsize=11.0, colors="#111111")
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#111111")
        ax.spines[sp].set_linewidth(1.1)


def compute_trials():
    df = pd.read_csv(DATA / "raw_braking_points.csv")
    rows = []
    for (kind, cond, tid), g in df.groupby(["kind", "condition", "trial_id"]):
        g = g.sort_values("t")
        t = g["t"].to_numpy(dtype=float)
        wf = g["w_front"].to_numpy(dtype=float)
        wb = g["w_back"].to_numpy(dtype=float)
        a = g["accel"].to_numpy(dtype=float)
        if len(t) < 5:
            continue
        dt = float(t[-1] - t[0])
        v_slip = np.maximum(0.0, (wb - wf) * R_WHEEL)
        d_slip = float(np.trapezoid(v_slip, t))
        a_mean = float(np.mean(a))
        E_exact = float(np.trapezoid(MASS_KG * a * v_slip, t))
        E_mean_a = MASS_KG * a_mean * d_slip
        v0 = float(wb[0] * R_WHEEL)
        v1 = float(wb[-1] * R_WHEEL)
        dKE = 0.5 * MASS_KG * (v0 ** 2 - v1 ** 2)
        a_r = float((wb[0] - wb[-1]) * R_WHEEL / dt) if dt > 0 else 0.0
        a_f = float((wf[0] - wf[-1]) * R_WHEEL / dt) if dt > 0 else 0.0
        E_arjun = 0.5 * MASS_KG * a_r * max(0.0, a_f - a_r) * (dt ** 2)
        pct_slip = 100.0 * E_exact / dKE if dKE > 0 else np.nan
        rows.append(dict(
            kind=kind, condition=cond, trial_id=tid, n_pts=len(t),
            w0_rad_s=float(wb[0]), v0_m_s=v0, dt_s=dt,
            d_slip_m=d_slip, a_mean_m_s2=a_mean,
            E_exact_J=E_exact, E_mean_a_J=E_mean_a, E_arjun_J=E_arjun,
            dKE_J=dKE, pct_slip=pct_slip,
        ))
    res = pd.DataFrame(rows)
    out_csv = DATA / "slip_energy_loss_summary.csv"
    res.to_csv(out_csv, index=False)
    print(f"Saved {len(res)} per-trial integrals to {out_csv.name}")
    return res


def main():
    res = compute_trials()
    mu_lookup = pd.read_csv(DATA / "measured_surface_mu.csv").set_index("surface")

    sp_df = res[res["kind"] == "speed"].groupby("condition").agg(
        n=("trial_id", "count"),
        w0=("w0_rad_s", "mean"),
        e_mean=("E_exact_J", "mean"),
        e_sd=("E_exact_J", "std"),
    ).reset_index().sort_values("w0")
    sp_df["e_sd"] = sp_df["e_sd"].fillna(0.0)
    xw, yw, errw = sp_df["w0"].to_numpy(), sp_df["e_mean"].to_numpy(), sp_df["e_sd"].to_numpy()
    sl_w, int_w, r2_w, rmse_w = ols_line(xw, yw)
    print(f"Speed OLS: E_slip = {sl_w:.3f} * w0 + ({int_w:.3f}) [J], R^2 = {r2_w:.4f}, RMSE = {rmse_w:.2f} J")

    sf_grp = res[res["kind"] == "surface"].groupby("condition").agg(
        n=("trial_id", "count"),
        e_mean=("E_exact_J", "mean"),
        e_sd=("E_exact_J", "std"),
    ).reset_index()
    sf_rows = []
    for _, r in sf_grp.iterrows():
        meta = SURFACE_META[r["condition"]]
        mu_k = float(mu_lookup.loc[meta["mu_key"], "mu_k_mean"])
        sf_rows.append(dict(
            name=meta["name"], color=meta["color"], marker=meta["marker"], regime=meta["regime"],
            mu_k=mu_k, e_mean=float(r["e_mean"]), e_sd=float(r["e_sd"]) if np.isfinite(r["e_sd"]) else 0.0,
        ))
    sf_rows.sort(key=lambda d: d["mu_k"])
    rigid_r = [r for r in sf_rows if r["regime"] == "Rigid"]
    deform_r = [r for r in sf_rows if r["regime"] == "Deformable"]
    x_rig = np.array([r["mu_k"] for r in rigid_r], dtype=float)
    y_rig = np.array([r["e_mean"] for r in rigid_r], dtype=float)
    x_def = np.array([r["mu_k"] for r in deform_r], dtype=float)
    y_def = np.array([r["e_mean"] for r in deform_r], dtype=float)
    sl_rig, int_rig, r2_rig, rmse_rig = ols_line(x_rig, y_rig)
    sl_def, int_def, r2_def, rmse_def = ols_line(x_def, y_def)
    print(f"Surface Rigid OLS:      R^2 = {r2_rig:.4f}, RMSE = {rmse_rig:.2f} J")
    print(f"Surface Deformable OLS: R^2 = {r2_def:.4f}, RMSE = {rmse_def:.2f} J")

    pr_df = res[res["kind"] == "pressure"].groupby("condition").agg(
        n=("trial_id", "count"),
        e_mean=("E_exact_J", "mean"),
        e_sd=("E_exact_J", "std"),
    ).reset_index()
    pr_df["psi"] = pr_df["condition"].map(PRESSURE_NUM)
    pr_df = pr_df.sort_values("psi")
    pr_df["e_sd"] = pr_df["e_sd"].fillna(0.0)
    xp, yp, errp = pr_df["psi"].to_numpy(dtype=float), pr_df["e_mean"].to_numpy(), pr_df["e_sd"].to_numpy()
    sl_p, int_p, r2_p, rmse_p = ols_line(xp, yp)
    print(f"Pressure OLS: E_slip = {sl_p:.3f} * p + ({int_p:.3f}) [J], R^2 = {r2_p:.4f}, RMSE = {rmse_p:.2f} J")

    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig, axes = ps.subplots(1, 3, width_mm=320, height_mm=180, sharey=False)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.068, right=0.985, bottom=0.135, top=0.73, wspace=0.17)
    fig.suptitle("Energy Loss Due to Slip vs. Each Variable", fontsize=22.0, fontweight="bold", y=0.965)
    fig.legend(
        handles=standard_legend_handles(patch_color="#555555", line_color="#222222", marker_color="#0072B2"),
        loc="upper center", bbox_to_anchor=(0.51, 0.905),
        ncol=3, columnspacing=2.2, handlelength=2.2, fontsize=11.2, frameon=False,
    )
    fig.text(0.012, 0.015, "Code and Graphs by Smyan Reddy", fontsize=10.5, color="#444444", ha="left", va="bottom")

    # Panel 1: Speed
    ax = axes[0]
    style_journal_2d(ax)
    xg_w = np.linspace(xw.min() - 0.25, xw.max() + 0.25, 100)
    yg_w = sl_w * xg_w + int_w
    draw_2d_uncertainty_band(ax, xg_w, yg_w, 0.15, rmse_w, "#0072B2", alpha=0.08, y_min=0.0)
    ax.plot(xg_w, yg_w, color="#000000", ls="-", lw=2.1, zorder=2)
    ax.errorbar(
        xw, yw, yerr=errw,
        fmt="o", color="#0072B2", ecolor="#0072B2",
        mfc="white", mec="#0072B2", ms=6.6, mew=1.6, elinewidth=1.4, capsize=3.2, zorder=3,
    )
    ax.set_xlim(3.6, 8.3)
    ax.set_xticks([4, 5, 6, 7, 8])
    ax.set_ylim(0, 24)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_xlabel(r"Initial speed ($rad\,s^{-1}$)", fontsize=12.8)
    ax.set_ylabel("Slip energy loss (J)", fontsize=12.8)
    ax.set_title("Speed", fontsize=13.5, fontweight="bold", pad=10)

    # Panel 2: Surface
    ax = axes[1]
    style_journal_2d(ax)
    xg_rig = np.linspace(x_rig.min() - 0.025, x_rig.max() + 0.025, 100)
    xg_def = np.linspace(x_def.min() - 0.025, x_def.max() + 0.025, 100)
    yg_rig = sl_rig * xg_rig + int_rig
    yg_def = sl_def * xg_def + int_def
    draw_2d_uncertainty_band(ax, xg_rig, yg_rig, 0.015, max(rmse_rig, 0.5), "#0072B2", alpha=0.075, y_min=0.0)
    draw_2d_uncertainty_band(ax, xg_def, yg_def, 0.015, max(rmse_def, 0.5), "#D55E00", alpha=0.075, y_min=0.0)
    ax.plot(xg_rig, yg_rig, color="#0072B2", ls="-", lw=2.1, zorder=2)
    ax.plot(xg_def, yg_def, color="#D55E00", ls="-", lw=2.1, zorder=2)
    for r in sf_rows:
        ax.errorbar(
            r["mu_k"], r["e_mean"], yerr=r["e_sd"],
            fmt=r["marker"], color=r["color"], ecolor=r["color"],
            mfc="white", mec=r["color"], ms=6.6, mew=1.6,
            elinewidth=1.4, capsize=3.4, label=r["name"], zorder=3,
        )
    ax.set_xlim(0.38, 0.82)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
    ax.set_ylim(0, 24)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_xlabel(r"Kinetic friction coefficient ($\mu_k$)", fontsize=12.8)
    leg = ax.legend(
        title="Surface",
        loc="lower center", bbox_to_anchor=(0.5, 1.02),
        ncol=3, columnspacing=0.8, handlelength=1.3,
        fontsize=10.2, title_fontsize=13.5, frameon=False,
    )
    leg.get_title().set_fontweight("bold")

    # Panel 3: Pressure
    ax = axes[2]
    style_journal_2d(ax)
    xg_p = np.linspace(xp.min() - 1.5, xp.max() + 1.5, 100)
    yg_p = sl_p * xg_p + int_p
    draw_2d_uncertainty_band(ax, xg_p, yg_p, 1.0, rmse_p, "#0072B2", alpha=0.08, y_min=0.0)
    ax.plot(xg_p, yg_p, color="#000000", ls="-", lw=2.1, zorder=2)
    ax.errorbar(
        xp, yp, yerr=errp,
        fmt="o", color="#0072B2", ecolor="#0072B2",
        mfc="white", mec="#0072B2", ms=6.6, mew=1.6, elinewidth=1.4, capsize=3.2, zorder=3,
    )
    ax.set_xlim(2.5, 27.5)
    ax.set_xticks([5, 10, 15, 20, 25])
    ax.set_ylim(0, 24)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_xlabel("Tire pressure (psi)", fontsize=12.8)
    ax.set_title("Pressure", fontsize=13.5, fontweight="bold", pad=10)

    problems = ps.audit(fig)
    png_path = FIGS / "fig4_slip_energy_loss.png"
    fig.savefig(png_path, dpi=200, facecolor="white")
    print(f"wrote {png_path.name} (temp) | audit issues: {len(problems)}")
    for prob in problems:
        print("  AUDIT:", prob)
    if problems:
        png_path.unlink(missing_ok=True)
        sys.exit(1)

    make_2d_sweep_gif(png_path)
    png_path.unlink()


if __name__ == "__main__":
    main()
