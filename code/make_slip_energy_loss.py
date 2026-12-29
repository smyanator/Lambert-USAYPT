"""
Braking Slip Energy Loss integration & standardized HD 16:9 sweep-only figure:
  figures/friction_on_a_roll/fig4_slip_energy_loss.gif
  data/friction_on_a_roll/slip_energy_loss_summary.csv

Computes per-trial trapezoidal integration over each synchronized braking window
in data/friction_on_a_roll/raw_braking_points.csv (m = 84.69 kg, r = 0.33 m):
  v_slip(t) = max(0, (w_back - w_front) * r)
  d_slip    = int v_slip(t) dt
  E_exact   = int m * a(t) * v_slip(t) dt
  E_mean_a  = m * mean(a) * d_slip
  E_arjun   = 0.5 * m * a_r * max(0, a_f - a_r) * dt^2

Matches fig1-fig3 standardization: 1280x720 exact 16:9, play-once progressive
sweep (100 frames, 10.72 s), bold 22 pt title, bottom-left author credit,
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
import matplotlib.lines as mlines
import numpy as np
import pandas as pd
import pubstyle as ps

from animate_all_2d import make_2d_sweep_gif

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

    # --- Speed ---
    sp_df = res[res["kind"] == "speed"].groupby("condition").agg(
        n=("trial_id", "count"),
        w0=("w0_rad_s", "mean"),
        d_slip=("d_slip_m", "mean"),
        e_mean=("E_exact_J", "mean"),
        e_sd=("E_exact_J", "std"),
        e_mean_a=("E_mean_a_J", "mean"),
        e_arjun=("E_arjun_J", "mean"),
    ).reset_index().sort_values("w0")
    sp_df["e_sd"] = sp_df["e_sd"].fillna(0.0)
    xw, yw, errw = sp_df["w0"].to_numpy(), sp_df["e_mean"].to_numpy(), sp_df["e_sd"].to_numpy()
    sl_w, int_w, r2_w, rmse_w = ols_line(xw, yw)
    print(f"\nSpeed OLS:    E_slip = {sl_w:.3f} * w0 + ({int_w:.3f}) [J], R^2 = {r2_w:.4f}, RMSE = {rmse_w:.2f} J")
    for _, r in sp_df.iterrows():
        print(f"  {r['condition']:14s} (w0={r['w0']:.2f} rad/s, n={int(r['n'])}): d={r['d_slip']:.3f} m | E={r['e_mean']:.2f} +/- {r['e_sd']:.2f} J | Arjun={r['e_arjun']:.2f} J")

    # --- Surface ---
    sf_grp = res[res["kind"] == "surface"].groupby("condition").agg(
        n=("trial_id", "count"),
        d_slip=("d_slip_m", "mean"),
        e_mean=("E_exact_J", "mean"),
        e_sd=("E_exact_J", "std"),
    ).reset_index()
    sf_rows = []
    for _, r in sf_grp.iterrows():
        meta = SURFACE_META[r["condition"]]
        mu_k = float(mu_lookup.loc[meta["mu_key"], "mu_k_mean"])
        sf_rows.append(dict(
            name=meta["name"], color=meta["color"], marker=meta["marker"], regime=meta["regime"],
            mu_k=mu_k, n=int(r["n"]), d_slip=float(r["d_slip"]),
            e_mean=float(r["e_mean"]), e_sd=float(r["e_sd"]) if np.isfinite(r["e_sd"]) else 0.0,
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
    print("\nSurface (alpha-integrated E_slip vs mu_k, two-regime):")
    for r in sf_rows:
        print(f"  {r['name']:10s} [{r['regime']:10s}] (mu_k={r['mu_k']:.3f}, n={r['n']}): d={r['d_slip']:.3f} m | E={r['e_mean']:.2f} +/- {r['e_sd']:.2f} J")
    print(f"  Within Rigid OLS:      E_slip = {sl_rig:.2f} * mu_k + ({int_rig:.2f}) [J], R^2 = {r2_rig:.4f}, RMSE = {rmse_rig:.2f} J")
    print(f"  Within Deformable OLS: E_slip = {sl_def:.2f} * mu_k + ({int_def:.2f}) [J], R^2 = {r2_def:.4f}, RMSE = {rmse_def:.2f} J")

    # --- Pressure ---
    pr_df = res[res["kind"] == "pressure"].groupby("condition").agg(
        n=("trial_id", "count"),
        d_slip=("d_slip_m", "mean"),
        e_mean=("E_exact_J", "mean"),
        e_sd=("E_exact_J", "std"),
        e_mean_a=("E_mean_a_J", "mean"),
    ).reset_index()
    pr_df["psi"] = pr_df["condition"].map(PRESSURE_NUM)
    pr_df = pr_df.sort_values("psi")
    pr_df["e_sd"] = pr_df["e_sd"].fillna(0.0)
    xp, yp, errp = pr_df["psi"].to_numpy(dtype=float), pr_df["e_mean"].to_numpy(), pr_df["e_sd"].to_numpy()
    sl_p, int_p, r2_p, rmse_p = ols_line(xp, yp)
    print(f"\nPressure OLS: E_slip = {sl_p:.3f} * p + ({int_p:.3f}) [J], R^2 = {r2_p:.4f}, RMSE = {rmse_p:.2f} J")
    for _, r in pr_df.iterrows():
        print(f"  {int(r['psi']):2d} psi (n={int(r['n'])}): d={r['d_slip']:.3f} m | E={r['e_mean']:.2f} +/- {r['e_sd']:.2f} J | m*a*d={r['e_mean_a']:.2f} J")

    # --- Standardized 1x3 HD 16:9 Figure (matches fig1) ---
    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig, axes = ps.subplots(1, 3, width_mm=320, height_mm=180, sharey=False)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.068, right=0.985, bottom=0.135, top=0.78, wspace=0.16)
    fig.suptitle("Energy Loss Due to Slip vs. Each Variable", fontsize=22.0, fontweight="bold", y=0.97)
    fig.text(0.012, 0.015, "Code and Graphs by Smyan Reddy", fontsize=10.5, color="#444444", ha="left", va="bottom")

    # Panel 1: Speed
    ax = axes[0]
    xg_w = np.linspace(xw.min() - 0.25, xw.max() + 0.25, 100)
    ax.plot(xg_w, sl_w * xg_w + int_w, color="#000000", ls="--", lw=2.1, label="Linear fit", zorder=2)
    ax.errorbar(
        xw, yw, yerr=errw,
        fmt="o", color="#0072B2", ecolor="#0072B2",
        mfc="white", mec="#0072B2", ms=6.8, mew=1.6, elinewidth=1.5, capsize=3.2,
        label=r"Mean $\pm$ SD", zorder=3,
    )
    ax.set_xlim(3.6, 8.3)
    ax.set_xticks([4, 5, 6, 7, 8])
    ax.set_ylim(0, 24)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.tick_params(axis="both", labelsize=11.5)
    ax.set_xlabel(r"Initial speed ($rad\,s^{-1}$)", fontsize=13.0)
    ax.set_ylabel("Slip energy loss (J)", fontsize=13.0)
    ax.legend(
        title="Speed",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=2, columnspacing=1.2, handlelength=1.6,
        fontsize=11.2, title_fontsize=13.5, frameon=False,
    )

    # Panel 2: Surface (Rigid vs. Deformable fits, matching fig1)
    ax = axes[1]
    xg_rig = np.linspace(x_rig.min() - 0.025, x_rig.max() + 0.025, 100)
    xg_def = np.linspace(x_def.min() - 0.025, x_def.max() + 0.025, 100)
    ax.plot(xg_rig, sl_rig * xg_rig + int_rig, color="#0072B2", ls="--", lw=2.1, zorder=2)
    ax.plot(xg_def, sl_def * xg_def + int_def, color="#D55E00", ls="--", lw=2.1, zorder=2)
    for r in sf_rows:
        ax.errorbar(
            r["mu_k"], r["e_mean"], yerr=r["e_sd"],
            fmt=r["marker"], color=r["color"], ecolor=r["color"],
            mfc="white", mec=r["color"], ms=6.8, mew=1.6,
            elinewidth=1.5, capsize=3.4,
            label=r["name"], zorder=3,
        )
    ax.set_xlim(0.38, 0.82)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
    ax.set_ylim(0, 24)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.tick_params(axis="both", labelsize=11.5)
    ax.set_xlabel(r"Kinetic friction coefficient ($\mu_k$)", fontsize=13.0)
    handles, _ = ax.get_legend_handles_labels()
    handles.extend([
        mlines.Line2D([], [], color="#0072B2", ls="--", lw=2.1, label="Rigid fit"),
        mlines.Line2D([], [], color="#D55E00", ls="--", lw=2.1, label="Deform. fit"),
    ])
    ax.legend(
        handles=handles,
        title="Surface",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=4, columnspacing=0.75, handlelength=1.25,
        fontsize=10.8, title_fontsize=13.5, frameon=False,
    )

    # Panel 3: Pressure
    ax = axes[2]
    xg_p = np.linspace(xp.min() - 1.5, xp.max() + 1.5, 100)
    ax.plot(xg_p, sl_p * xg_p + int_p, color="#000000", ls="--", lw=2.1, label="Linear fit", zorder=2)
    ax.errorbar(
        xp, yp, yerr=errp,
        fmt="o", color="#0072B2", ecolor="#0072B2",
        mfc="white", mec="#0072B2", ms=6.8, mew=1.6, elinewidth=1.5, capsize=3.2,
        label=r"Mean $\pm$ SD", zorder=3,
    )
    ax.set_xlim(2.5, 27.5)
    ax.set_xticks([5, 10, 15, 20, 25])
    ax.set_ylim(0, 24)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.tick_params(axis="both", labelsize=11.5)
    ax.set_xlabel("Tire pressure (psi)", fontsize=13.0)
    ax.legend(
        title="Pressure",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=2, columnspacing=1.2, handlelength=1.6,
        fontsize=11.2, title_fontsize=13.5, frameon=False,
    )

    problems = ps.audit(fig)
    png_path = FIGS / "fig4_slip_energy_loss.png"
    fig.savefig(png_path, dpi=200, facecolor="white")
    print(f"\nwrote {png_path.name} (temp) | audit issues: {len(problems)}")
    for prob in problems:
        print("  AUDIT:", prob)
    if problems:
        png_path.unlink(missing_ok=True)
        sys.exit(1)

    make_2d_sweep_gif(png_path)
    png_path.unlink()


if __name__ == "__main__":
    main()
