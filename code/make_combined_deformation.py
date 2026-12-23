"""
Combined 2D (1x2) and 3D Tire Deformation (Retest) figures:
  figures/friction_on_a_roll/fig14_combined_deformation.png
  figures/friction_on_a_roll/fig15_deformation_3d.png

Reads data/friction_on_a_roll/Tire Deflections.xlsx (sheet "Retest"), grouping raw
Angular Acceleration trials by Trial # in col I so Trial 5 uses its true mean
(0.4900 ± 0.0316 rad s^-2, n=4).
"""
import sys
from pathlib import Path

SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
from scipy.optimize import curve_fit
import pubstyle as ps

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "friction_on_a_roll"
FIGS = HERE.parent / "figures" / "friction_on_a_roll"
FIGS.mkdir(parents=True, exist_ok=True)

XLSX = DATA / "Tire Deflections.xlsx"


def exp_decay(p, a, b, c):
    return a + b * np.exp(-c * p)


def r2_rmse(y_true, y_pred):
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    rmse = float(np.sqrt(ss_res / len(y_true)))
    return r2, rmse


def ols_line(x, y):
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    r2, rmse = r2_rmse(y, y_hat)
    return slope, intercept, r2, rmse


def load_retest():
    wb = openpyxl.load_workbook(XLSX, data_only=True)
    ws = wb["Retest"]

    aa_groups = {}
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=9, max_col=10, values_only=True):
        trial, aa = row
        if isinstance(trial, (int, float)) and isinstance(aa, (int, float)) and np.isfinite(aa):
            aa_groups.setdefault(int(trial), []).append(float(aa))

    rows = []
    for idx in range(2, 10):
        trial_id = idx - 1
        p_raw = ws.cell(idx, 1).value
        vdef = float(ws.cell(idx, 5).value)
        p_num = float(p_raw) if isinstance(p_raw, (int, float)) and np.isfinite(p_raw) else np.nan
        vals = np.array(aa_groups[trial_id], dtype=float)
        rows.append(dict(
            trial=trial_id,
            pressure=p_num,
            vdef=vdef,
            aa_mean=float(vals.mean()),
            aa_sd=float(vals.std(ddof=1)),
            n=len(vals),
        ))
    return pd.DataFrame(rows)


def make_combined_2d(df, popt, slope, intercept):
    a, b, c = popt

    ps.apply_style("poster")
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig, axes = ps.subplots(1, 2, width_mm=240, height_mm=125)

    # Panel A: Deformation vs. Tire Pressure
    ax = axes[0]
    dp = df[np.isfinite(df["pressure"])].sort_values("pressure")
    xp, yp = dp["pressure"].to_numpy(), dp["vdef"].to_numpy()
    pg = np.linspace(0.0, 25.0, 200)
    ax.plot(pg, exp_decay(pg, a, b, c), color="#000000", ls="--", lw=1.8, label="Exponential fit", zorder=2)
    ax.plot(
        xp, yp, linestyle="none", marker="o",
        color="#0072B2", mfc="white", mec="#0072B2", ms=6.2, mew=1.5,
        label="Measured data", zorder=3,
    )
    ax.set_xlim(-1.2, 26.0)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_ylim(0.008, 0.044)
    ax.set_yticks([0.01, 0.02, 0.03, 0.04])
    ax.set_xlabel("Tire pressure (psi)")
    ax.set_ylabel(r"Deformation ($m$)")
    ax.legend(
        title="Deformation vs. Tire Pressure",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=2, columnspacing=1.2, handlelength=1.6,
        fontsize=10.2, title_fontsize=12.0, frameon=False,
    )

    # Panel B: Angular Acceleration vs. Deformation
    ax = axes[1]
    dd = df.sort_values("vdef")
    xd, yd, yerr_d = dd["vdef"].to_numpy(), dd["aa_mean"].to_numpy(), dd["aa_sd"].to_numpy()
    dg = np.linspace(xd.min() - 0.0015, xd.max() + 0.0015, 100)
    ax.plot(dg, slope * dg + intercept, color="#000000", ls="--", lw=1.8, label="Linear fit", zorder=2)
    ax.errorbar(
        xd, yd, yerr=yerr_d,
        fmt="o", color="#0072B2", ecolor="#0072B2",
        mfc="white", mec="#0072B2", ms=6.0, mew=1.5,
        elinewidth=1.4, capsize=3, label=r"Mean $\pm$ SD", zorder=3,
    )
    ax.set_xlim(0.011, 0.042)
    ax.set_xticks([0.015, 0.020, 0.025, 0.030, 0.035, 0.040])
    ax.set_ylim(0.25, 1.70)
    ax.set_yticks([0.4, 0.7, 1.0, 1.3, 1.6])
    ax.set_xlabel(r"Deformation ($m$)")
    ax.set_ylabel(r"Angular acceleration ($rad\,s^{-2}$)")
    ax.legend(
        title="Angular Acceleration vs. Deformation",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=2, columnspacing=1.2, handlelength=1.6,
        fontsize=10.2, title_fontsize=12.0, frameon=False,
    )

    for ax, tag in zip(axes, ["A", "B"]):
        ax.text(
            -0.02, 1.04, tag, transform=ax.transAxes,
            fontweight="bold", fontsize=14, va="bottom", ha="left",
        )

    problems = ps.audit(fig)
    paths = ps.save(fig, FIGS / "fig14_combined_deformation", formats=("png",))
    print(f"wrote {', '.join(p.name for p in paths)} | audit issues: {len(problems)}")
    for prob in problems:
        print("  AUDIT:", prob)
    return len(problems)


def make_3d(df, popt, slope, intercept):
    a, b, c = popt
    dp = df[np.isfinite(df["pressure"])].sort_values("pressure")
    xp = dp["pressure"].to_numpy()
    yd = dp["vdef"].to_numpy()
    za = dp["aa_mean"].to_numpy()
    zsd = dp["aa_sd"].to_numpy()

    ps.apply_style("poster")
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig = plt.figure(figsize=(190 / 25.4, 145 / 25.4))
    ax = fig.add_subplot(111, projection="3d")

    # Coupled 3D curve: (p, delta(p), alpha(delta(p)))
    pg = np.linspace(0.0, 24.5, 250)
    dg = exp_decay(pg, a, b, c)
    ag = slope * dg + intercept
    ax.plot(pg, dg, ag, color="#D55E00", lw=2.4, zorder=3)

    # Drop-lines to z=0 floor + ±1 SD vertical bars + measured points
    for p_i, d_i, z_i, sd_i in zip(xp, yd, za, zsd):
        ax.plot([p_i, p_i], [d_i, d_i], [0.0, max(0.0, z_i - sd_i)], color="#999999", ls=":", lw=1.0, zorder=1)
        ax.plot([p_i, p_i], [d_i, d_i], [z_i - sd_i, z_i + sd_i], color="#0072B2", lw=1.5, zorder=4)
        ax.plot([p_i], [d_i], [0.0], marker=".", color="#999999", ms=4.0, zorder=1)

    ax.plot(
        xp, yd, za,
        linestyle="none", marker="o",
        mfc="white", mec="#0072B2", ms=6.0, mew=1.6, zorder=5,
    )

    # Clean white panes & subtle grey gridlines
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = True
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 1.0))
        axis.pane.set_edgecolor("#CCCCCC")
        axis._axinfo["grid"]["color"] = (0.85, 0.85, 0.85, 1.0)
        axis._axinfo["grid"]["linewidth"] = 0.7

    ax.set_xlim(-0.5, 25.5)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_ylim(0.010, 0.042)
    ax.set_yticks([0.01, 0.02, 0.03, 0.04])
    ax.set_zlim(0.0, 1.55)
    ax.set_zticks([0.0, 0.5, 1.0, 1.5])

    ax.set_xlabel("Tire pressure (psi)", labelpad=8)
    ax.set_ylabel(r"Deformation ($m$)", labelpad=10)
    ax.set_zlabel(r"Angular acceleration ($rad\,s^{-2}$)", labelpad=8)

    handles = [
        mlines.Line2D([], [], color="#D55E00", lw=2.4, label="Coupled fit"),
        mlines.Line2D([], [], color="#0072B2", marker="o", mfc="white", mec="#0072B2",
                      ms=6.0, mew=1.5, ls="none", label=r"Measured (Mean $\pm$ SD)"),
    ]
    ax.legend(
        handles=handles,
        title="Angular Acceleration vs. Deformation and Tire Pressure",
        loc="lower center", bbox_to_anchor=(0.5, 0.98),
        ncol=2, columnspacing=1.4, handlelength=1.8,
        fontsize=10.2, title_fontsize=12.0, frameon=False,
    )

    ax.view_init(elev=26, azim=-55)
    out = FIGS / "fig15_deformation_3d.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.22, facecolor="white")
    print(f"wrote {out.name}")


def main():
    df = load_retest()

    # Exponential decay fit on 6 numeric pressures
    dp = df[np.isfinite(df["pressure"])].sort_values("pressure")
    popt, _ = curve_fit(exp_decay, dp["pressure"].to_numpy(), dp["vdef"].to_numpy(), p0=[0.014, 0.025, 0.4], maxfev=10000)
    r2_e, rmse_e = r2_rmse(dp["vdef"].to_numpy(), exp_decay(dp["pressure"].to_numpy(), *popt))
    print(f"Exp decay (n={len(dp)}): delta = {popt[0]:.5f} + {popt[1]:.5f} * exp(-{popt[2]:.4f} * p), R^2 = {r2_e:.4f}, RMSE = {rmse_e:.5f} m")

    # OLS linear fit on all 8 trials
    slope, intercept, r2_l, rmse_l = ols_line(df["vdef"].to_numpy(), df["aa_mean"].to_numpy())
    print(f"OLS linear (n={len(df)}): alpha = {slope:.4f} * delta + {intercept:.4f}, R^2 = {r2_l:.4f}, RMSE = {rmse_l:.4f} rad s^-2")

    issues = make_combined_2d(df, popt, slope, intercept)
    make_3d(df, popt, slope, intercept)

    if issues:
        sys.exit(1)


if __name__ == "__main__":
    main()
