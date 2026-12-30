"""
Separate 16:9 sweep GIFs for Rolling Friction (excluding Surface Condition)
with 2D elliptical uncertainty bands:
  1. figures/friction_on_a_roll/fig1a_rolling_friction_height.gif
  2. figures/friction_on_a_roll/fig1b_rolling_friction_pressure.gif

Deletes temporary PNGs immediately (0 PNGs left in repo).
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
import openpyxl
import pandas as pd
import pubstyle as ps

from animate_all_2d import make_2d_sweep_gif
from make_combined_rolling_friction import (
    FIGS,
    HEIGHT_MAP_M,
    PRESSURE_MAP_PSI,
    XLSX,
    ols_line,
    parse_trials,
    style_journal_2d,
)
from uncertainty_bands import draw_2d_uncertainty_band, standard_legend_handles


def make_single_rf_figure(out_stem, title, xlabel, x, y, yerr, xg, yg, sig_x, sig_y, xlim, xticks, ylim, yticks):
    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig, axes = ps.subplots(1, 1, width_mm=240, height_mm=135)
    ax = axes[0]
    style_journal_2d(ax)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.095, right=0.97, bottom=0.145, top=0.78)
    fig.suptitle(title, fontsize=19.5, fontweight="bold", y=0.955)
    fig.text(0.015, 0.018, "Code and Graphs by Smyan Reddy", fontsize=10.0, color="#444444", ha="left", va="bottom")

    draw_2d_uncertainty_band(ax, xg, yg, sig_x, sig_y, "#0072B2", alpha=0.22, y_min=None)
    ax.plot(xg, yg, color="#000000", ls="-", lw=2.1, zorder=2)
    ax.errorbar(
        x, y, yerr=yerr,
        fmt="o", color="#0072B2", ecolor="#0072B2",
        mfc="white", mec="#0072B2", ms=7.2, mew=1.6, elinewidth=1.5, capsize=3.4, zorder=3,
    )
    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_xlabel(xlabel, fontsize=13.0)
    ax.set_ylabel(r"Angular acceleration ($^\circ\,s^{-2}$)", fontsize=13.0)
    ax.legend(
        handles=standard_legend_handles(patch_color="#0072B2", line_color="#000000", marker_color="#0072B2"),
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=3, columnspacing=1.8, handlelength=2.0,
        fontsize=11.0, frameon=False,
    )

    problems = ps.audit(fig)
    png_path = FIGS / f"{out_stem}.png"
    fig.savefig(png_path, dpi=200, facecolor="white")
    print(f"wrote {png_path.name} (temp) | audit issues: {len(problems)}")
    for prob in problems:
        print("  AUDIT:", prob)
    if problems:
        png_path.unlink(missing_ok=True)
        sys.exit(1)

    make_2d_sweep_gif(png_path)
    png_path.unlink()


def main():
    wb = openpyxl.load_workbook(XLSX, data_only=True)

    h_groups = parse_trials(wb["Height Testing"], "H")
    h_df = pd.DataFrame([
        dict(height_m=h_m, mean=np.mean(h_groups[gid]), sd=np.std(h_groups[gid], ddof=1))
        for gid, h_m in HEIGHT_MAP_M.items()
    ]).sort_values("height_m")
    xh, yh, yerr_h = h_df["height_m"].to_numpy(), h_df["mean"].to_numpy(), h_df["sd"].to_numpy()
    sl_h, int_h, r2_h, rmse_h = ols_line(xh, yh)
    print(f"Height OLS:   alpha = {sl_h:.4f} * h + {int_h:.4f}, R^2 = {r2_h:.4f}, RMSE = {rmse_h:.4f}")
    xg_h = np.linspace(xh.min() - 0.01, xh.max() + 0.01, 100)
    make_single_rf_figure(
        out_stem="fig1a_rolling_friction_height",
        title="Rolling Friction: Angular Acceleration vs. Ramp Height",
        xlabel=r"Ramp height ($m$)",
        x=xh, y=yh, yerr=yerr_h,
        xg=xg_h, yg=sl_h * xg_h + int_h,
        sig_x=0.001, sig_y=rmse_h,
        xlim=(0.275, 0.525), xticks=[0.30, 0.35, 0.40, 0.45, 0.50],
        ylim=(19.5, 28.5), yticks=[20, 22, 24, 26, 28],
    )

    p_groups = parse_trials(wb["Pressure Testing"], "P")
    p_df = pd.DataFrame([
        dict(psi=float(psi), mean=np.mean(p_groups[gid]), sd=np.std(p_groups[gid], ddof=1))
        for gid, psi in PRESSURE_MAP_PSI.items()
    ]).sort_values("psi")
    xp, yp, yerr_p = p_df["psi"].to_numpy(), p_df["mean"].to_numpy(), p_df["sd"].to_numpy()
    inv_b, inv_a, r2_pi, rmse_pi = ols_line(1.0 / xp, yp)
    print(f"Pressure inv: alpha = {inv_a:.4f} + {inv_b:.4f} / p, R^2 = {r2_pi:.4f}, RMSE = {rmse_pi:.4f}")
    xg_p = np.linspace(xp.min() - 1.5, xp.max() + 1.5, 150)
    make_single_rf_figure(
        out_stem="fig1b_rolling_friction_pressure",
        title="Rolling Friction: Angular Acceleration vs. Tire Pressure",
        xlabel="Tire pressure (psi)",
        x=xp, y=yp, yerr=yerr_p,
        xg=xg_p, yg=inv_a + inv_b / xg_p,
        sig_x=1.0, sig_y=rmse_pi,
        xlim=(2.5, 32.5), xticks=[5, 10, 15, 20, 25, 30],
        ylim=(15.0, 24.0), yticks=[16, 18, 20, 22, 24],
    )


if __name__ == "__main__":
    main()
