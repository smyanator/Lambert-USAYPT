"""
Unified 3-panel rolling friction figure (with 2D elliptical uncertainty bands
and +/-1 SD error bars):
  figures/friction_on_a_roll/fig1_rolling_friction.gif

  - Panel A: Height (angular acceleration vs. ramp height)
  - Panel B: Surface (angular acceleration vs. kinetic friction coefficient mu_k, 2 regime trendlines)
  - Panel C: Pressure (angular acceleration vs. tire pressure, inverse a + b/p fit)

Outputs GIF only (0 PNGs in repo).
"""
import re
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

from uncertainty_bands import draw_2d_uncertainty_band, standard_legend_handles

DATA = HERE.parent / "data" / "friction_on_a_roll"
FIGS = HERE.parent / "figures" / "friction_on_a_roll"
PREVIEW_DIR = Path("/Users/smyan/.gemini/antigravity/brain/9ca8046d-a043-4e4c-987a-606b19be2e7a/scratch")
FIGS.mkdir(parents=True, exist_ok=True)

XLSX = DATA / "Linear Regression.xlsx"
MU_CSV = DATA / "measured_surface_mu.csv"

INCLUDE_SURFACE = True

HEIGHT_MAP_M = {
    1: 0.399,
    2: 0.450,
    3: 0.502,
    4: 0.477,
    5: 0.426,
    6: 0.3765,
    7: 0.350,
    9: 0.296,
}

PRESSURE_MAP_PSI = {
    1: 10,
    2: 5,
    3: 15,
    4: 20,
    5: 25,
    6: 30,
}

SURFACE_MAP = {
    1: dict(name="Classroom", mu_key="Classroom floor",   color="#CC79A7", marker="D", regime="Rigid"),
    2: dict(name="Concrete",  mu_key="Concrete sidewalk", color="#E69F00", marker="s", regime="Rigid"),
    3: dict(name="Hallway",   mu_key="School hallway",    color="#D55E00", marker="v", regime="Rigid"),
    4: dict(name="Grass",     mu_key="Grass",             color="#0072B2", marker="o", regime="Deformable"),
    5: dict(name="Turf",      mu_key="Turf",              color="#009E73", marker="^", regime="Deformable"),
    6: dict(name="Gravel",    mu_key="Gravel/Asphalt",    color="#000000", marker="P", regime="Deformable"),
}


def parse_trials(ws, prefix):
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)T(\d+)$")
    groups = {}
    for row in ws.iter_rows(min_row=2, max_col=2, values_only=True):
        label, val = row
        if not isinstance(label, str):
            continue
        m = pattern.match(label.strip())
        if not m:
            continue
        gid = int(m.group(1))
        if isinstance(val, (int, float)) and np.isfinite(val):
            groups.setdefault(gid, []).append(float(val))
    return groups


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


def main():
    wb = openpyxl.load_workbook(XLSX, data_only=True)
    mu_lookup = pd.read_csv(MU_CSV).set_index("surface")

    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    n_cols = 3 if INCLUDE_SURFACE else 2
    width_mm = 320 if INCLUDE_SURFACE else 240
    height_mm = 180 if INCLUDE_SURFACE else 135
    fig, axes = ps.subplots(1, n_cols, width_mm=width_mm, height_mm=height_mm, sharey=False)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.068, right=0.985, bottom=0.135, top=0.73, wspace=0.17)
    fig.suptitle("Rolling Friction: Angular Acceleration vs. Each Variable", fontsize=21.5, fontweight="bold", y=0.965)
    fig.legend(
        handles=standard_legend_handles(patch_color="#555555", line_color="#222222", marker_color="#0072B2"),
        loc="upper center", bbox_to_anchor=(0.51, 0.905),
        ncol=3, columnspacing=2.2, handlelength=2.2, fontsize=11.2, frameon=False,
    )
    fig.text(0.012, 0.015, "Code and Graphs by Smyan Reddy", fontsize=10.5, color="#444444", ha="left", va="bottom")

    # --- Panel A: Height ---
    ax = axes[0]
    style_journal_2d(ax)
    h_groups = parse_trials(wb["Height Testing"], "H")
    h_df = pd.DataFrame([
        dict(height_m=h_m, mean=np.mean(h_groups[gid]), sd=np.std(h_groups[gid], ddof=1))
        for gid, h_m in HEIGHT_MAP_M.items()
    ]).sort_values("height_m")
    xh, yh, yerr_h = h_df["height_m"].to_numpy(), h_df["mean"].to_numpy(), h_df["sd"].to_numpy()
    sl_h, int_h, r2_h, rmse_h = ols_line(xh, yh)
    print(f"Height OLS:   alpha = {sl_h:.4f} * h + {int_h:.4f}, R^2 = {r2_h:.4f}, RMSE = {rmse_h:.4f}")

    xg_h = np.linspace(xh.min() - 0.01, xh.max() + 0.01, 100)
    yg_h = sl_h * xg_h + int_h
    draw_2d_uncertainty_band(ax, xg_h, yg_h, 0.001, rmse_h, "#0072B2", alpha=0.08, y_min=None)
    ax.plot(xg_h, yg_h, color="#000000", ls="-", lw=2.1, zorder=2)
    ax.errorbar(
        xh, yh, yerr=yerr_h,
        fmt="o", color="#0072B2", ecolor="#0072B2",
        mfc="white", mec="#0072B2", ms=6.6, mew=1.6, elinewidth=1.4, capsize=3.2, zorder=3,
    )
    ax.set_xlim(0.275, 0.525)
    ax.set_xticks([0.30, 0.35, 0.40, 0.45, 0.50])
    ax.set_ylim(19.5, 28.5)
    ax.set_yticks([20, 22, 24, 26, 28])
    ax.set_xlabel(r"Ramp height ($m$)", fontsize=12.8)
    ax.set_ylabel(r"Angular acceleration ($^\circ\,s^{-2}$)", fontsize=12.8)
    ax.set_title("Height", fontsize=13.5, fontweight="bold", pad=10)

    if INCLUDE_SURFACE:
        # --- Panel B: Surface (Rigid vs. Deformable regimes) ---
        ax = axes[1]
        style_journal_2d(ax)
        s_groups = parse_trials(wb["Surface Testing"], "SC")
        s_rows = []
        for gid, meta in SURFACE_MAP.items():
            vals = np.array(s_groups[gid], dtype=float)
            mu_k = float(mu_lookup.loc[meta["mu_key"], "mu_k_mean"])
            s_rows.append(dict(
                name=meta["name"], color=meta["color"], marker=meta["marker"],
                regime=meta["regime"], mu_k=mu_k, mean=float(vals.mean()), sd=float(vals.std(ddof=1)),
            ))
        s_rows.sort(key=lambda r: r["mu_k"])
        rigid_r = [r for r in s_rows if r["regime"] == "Rigid"]
        deform_r = [r for r in s_rows if r["regime"] == "Deformable"]
        sl_rig, int_rig, r2_rig, rmse_rig = ols_line(
            np.array([r["mu_k"] for r in rigid_r]), np.array([r["mean"] for r in rigid_r])
        )
        sl_def, int_def, r2_def, rmse_def = ols_line(
            np.array([r["mu_k"] for r in deform_r]), np.array([r["mean"] for r in deform_r])
        )
        print(f"Surface Rigid OLS:      alpha = {sl_rig:.4f} * mu_k + {int_rig:.4f}, R^2 = {r2_rig:.4f}, RMSE = {rmse_rig:.4f}")
        print(f"Surface Deformable OLS: alpha = {sl_def:.4f} * mu_k + {int_def:.4f}, R^2 = {r2_def:.4f}, RMSE = {rmse_def:.4f}")

        x_rig = np.array([r["mu_k"] for r in rigid_r], dtype=float)
        x_def = np.array([r["mu_k"] for r in deform_r], dtype=float)
        xg_rig = np.linspace(x_rig.min() - 0.025, x_rig.max() + 0.025, 100)
        xg_def = np.linspace(x_def.min() - 0.025, x_def.max() + 0.025, 100)
        yg_rig = sl_rig * xg_rig + int_rig
        yg_def = sl_def * xg_def + int_def

        draw_2d_uncertainty_band(ax, xg_rig, yg_rig, 0.015, rmse_rig, "#0072B2", alpha=0.075, y_min=0.0)
        draw_2d_uncertainty_band(ax, xg_def, yg_def, 0.015, rmse_def, "#D55E00", alpha=0.075, y_min=0.0)
        ax.plot(xg_rig, yg_rig, color="#0072B2", ls="-", lw=2.1, zorder=2)
        ax.plot(xg_def, yg_def, color="#D55E00", ls="-", lw=2.1, zorder=2)

        for r in s_rows:
            ax.errorbar(
                r["mu_k"], r["mean"], yerr=r["sd"],
                fmt=r["marker"], color=r["color"], ecolor=r["color"],
                mfc="white", mec=r["color"], ms=6.6, mew=1.6,
                elinewidth=1.4, capsize=3.4, label=r["name"], zorder=3,
            )
        ax.set_xlim(0.38, 0.82)
        ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_xlabel(r"Kinetic friction coefficient ($\mu_k$)", fontsize=12.8)
        leg = ax.legend(
            title="Surface",
            loc="lower center", bbox_to_anchor=(0.5, 1.02),
            ncol=3, columnspacing=0.8, handlelength=1.3,
            fontsize=10.2, title_fontsize=13.5, frameon=False,
        )
        leg.get_title().set_fontweight("bold")

    # --- Panel C: Pressure ---
    ax = axes[2] if INCLUDE_SURFACE else axes[1]
    style_journal_2d(ax)
    p_groups = parse_trials(wb["Pressure Testing"], "P")
    p_df = pd.DataFrame([
        dict(psi=float(psi), mean=np.mean(p_groups[gid]), sd=np.std(p_groups[gid], ddof=1))
        for gid, psi in PRESSURE_MAP_PSI.items()
    ]).sort_values("psi")
    xp, yp, yerr_p = p_df["psi"].to_numpy(dtype=float), p_df["mean"].to_numpy(), p_df["sd"].to_numpy()
    inv_b, inv_a, r2_pi, rmse_pi = ols_line(1.0 / xp, yp)
    print(f"Pressure inv: alpha = {inv_a:.4f} + {inv_b:.4f} / p, R^2 = {r2_pi:.4f}, RMSE = {rmse_pi:.4f}")

    xg_p = np.linspace(xp.min() - 1.5, xp.max() + 1.5, 150)
    yg_p = inv_a + inv_b / xg_p
    draw_2d_uncertainty_band(ax, xg_p, yg_p, 1.0, rmse_pi, "#0072B2", alpha=0.08, y_min=None)
    ax.plot(xg_p, yg_p, color="#000000", ls="-", lw=2.1, zorder=2)
    ax.errorbar(
        xp, yp, yerr=yerr_p,
        fmt="o", color="#0072B2", ecolor="#0072B2",
        mfc="white", mec="#0072B2", ms=6.6, mew=1.6, elinewidth=1.4, capsize=3.2, zorder=3,
    )
    ax.set_xlim(2.5, 32.5)
    ax.set_xticks([5, 10, 15, 20, 25, 30])
    ax.set_ylim(15.0, 24.0)
    ax.set_yticks([16, 18, 20, 22, 24])
    ax.set_xlabel("Tire pressure (psi)", fontsize=12.8)
    ax.set_title("Pressure", fontsize=13.5, fontweight="bold", pad=10)

    problems = ps.audit(fig)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIGS / "fig1_rolling_friction.png"
    fig.savefig(png_path, dpi=200, facecolor="white")
    fig.savefig(PREVIEW_DIR / "preview_fig1.png", dpi=150, facecolor="white")
    print(f"wrote {png_path.name} (temp) | audit issues: {len(problems)}")
    for prob in problems:
        print("  AUDIT:", prob)
    if problems:
        png_path.unlink(missing_ok=True)
        sys.exit(1)

    from animate_all_2d import make_2d_sweep_gif
    make_2d_sweep_gif(png_path)
    png_path.unlink()


if __name__ == "__main__":
    main()
