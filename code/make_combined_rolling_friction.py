"""
Unified 3-panel rolling friction figure (with ±1 SD error bars):
  figures/friction_on_a_roll/fig12_combined_rolling_friction.gif

Matches the layout and style of fig11:
  - Panel A: Height (angular acceleration vs. ramp height)
  - Panel B: Surface (rolling resistance coefficient C_rr, r = 0.33 m, vs. kinetic friction coefficient mu_k)
  - Panel C: Pressure (angular acceleration vs. tire pressure, inverse a + b/p fit)

Reuses data loading and fits from data/friction_on_a_roll/Linear Regression.xlsx
and data/friction_on_a_roll/measured_surface_mu.csv. Outputs GIF only (0 PNGs).
"""
import re
import sys
from pathlib import Path

SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import numpy as np
import openpyxl
import pandas as pd
import pubstyle as ps

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "friction_on_a_roll"
FIGS = HERE.parent / "figures" / "friction_on_a_roll"
FIGS.mkdir(parents=True, exist_ok=True)

XLSX = DATA / "Linear Regression.xlsx"
MU_CSV = DATA / "measured_surface_mu.csv"

WHEEL_RADIUS_M = 0.33
G_ACCEL = 9.81
DEG_TO_CRR = (np.pi / 180.0) * WHEEL_RADIUS_M / G_ACCEL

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


def main():
    wb = openpyxl.load_workbook(XLSX, data_only=True)
    mu_lookup = pd.read_csv(MU_CSV).set_index("surface")

    ps.apply_style("poster")
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig, axes = ps.subplots(1, 3, width_mm=340, height_mm=135, sharey=False)

    # --- Panel A: Height ---
    ax = axes[0]
    h_groups = parse_trials(wb["Height Testing"], "H")
    h_rows = []
    for gid, h_m in HEIGHT_MAP_M.items():
        vals = np.array(h_groups[gid], dtype=float)
        h_rows.append(dict(height_m=h_m, mean=vals.mean(), sd=vals.std(ddof=1)))
    h_df = pd.DataFrame(h_rows).sort_values("height_m")
    xh, yh, yerr_h = h_df["height_m"].to_numpy(), h_df["mean"].to_numpy(), h_df["sd"].to_numpy()
    sl_h, int_h, r2_h, rmse_h = ols_line(xh, yh)
    print(f"Height OLS:   alpha = {sl_h:.4f} * h + {int_h:.4f}, R^2 = {r2_h:.4f}, RMSE = {rmse_h:.4f}")

    xg_h = np.linspace(xh.min() - 0.01, xh.max() + 0.01, 100)
    ax.plot(xg_h, sl_h * xg_h + int_h, color="#000000", ls="--", lw=1.8, label="Linear fit", zorder=2)
    ax.errorbar(
        xh, yh, yerr=yerr_h,
        fmt="o", color="#0072B2", ecolor="#0072B2",
        mfc="white", mec="#0072B2", ms=6.0, mew=1.5, elinewidth=1.4, capsize=3,
        label=r"Mean $\pm$ SD", zorder=3,
    )
    ax.set_xlim(0.275, 0.525)
    ax.set_xticks([0.30, 0.35, 0.40, 0.45, 0.50])
    ax.set_ylim(19.5, 28.5)
    ax.set_yticks([20, 22, 24, 26, 28])
    ax.set_xlabel(r"Ramp height ($m$)")
    ax.set_ylabel(r"Angular acceleration ($^\circ\,s^{-2}$)")
    ax.legend(
        title="Height",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=2, columnspacing=1.2, handlelength=1.6,
        fontsize=10.2, title_fontsize=12.0, frameon=False,
    )

    # --- Panel B: Surface (C_rr vs. mu_k, Rigid vs. Deformable regimes) ---
    ax = axes[1]
    s_groups = parse_trials(wb["Surface Testing"], "SC")
    s_rows = []
    for gid, meta in SURFACE_MAP.items():
        vals = np.array(s_groups[gid], dtype=float)
        crr_vals = vals * DEG_TO_CRR
        mu_k = float(mu_lookup.loc[meta["mu_key"], "mu_k_mean"])
        s_rows.append(dict(
            name=meta["name"], color=meta["color"], marker=meta["marker"],
            regime=meta["regime"], mu_k=mu_k, mean=crr_vals.mean(), sd=crr_vals.std(ddof=1),
        ))
    s_rows.sort(key=lambda r: r["mu_k"])
    xs = np.array([r["mu_k"] for r in s_rows], dtype=float)
    ys = np.array([r["mean"] for r in s_rows], dtype=float)
    sl_all, int_all, r2_all, rmse_all = ols_line(xs, ys)

    rigid_r = [r for r in s_rows if r["regime"] == "Rigid"]
    deform_r = [r for r in s_rows if r["regime"] == "Deformable"]
    rigid_mean = float(np.mean([r["mean"] for r in rigid_r]))
    rigid_sd = float(np.std([r["mean"] for r in rigid_r], ddof=1))
    deform_mean = float(np.mean([r["mean"] for r in deform_r]))
    deform_sd = float(np.std([r["mean"] for r in deform_r], ddof=1))

    y_pred_reg = np.array([rigid_mean if r["regime"] == "Rigid" else deform_mean for r in s_rows])
    ss_res_reg = float(np.sum((ys - y_pred_reg) ** 2))
    ss_tot_reg = float(np.sum((ys - ys.mean()) ** 2))
    r2_reg = 1.0 - ss_res_reg / ss_tot_reg
    rmse_reg = float(np.sqrt(ss_res_reg / len(ys)))

    sl_rig, int_rig, r2_rig, rmse_rig = ols_line(
        np.array([r["mu_k"] for r in rigid_r]), np.array([r["mean"] for r in rigid_r])
    )
    sl_def, int_def, r2_def, rmse_def = ols_line(
        np.array([r["mu_k"] for r in deform_r]), np.array([r["mean"] for r in deform_r])
    )

    print(f"Surface C_rr (r={WHEEL_RADIUS_M} m, g={G_ACCEL} m/s^2):")
    for r in s_rows:
        print(f"  {r['name']:10s} [{r['regime']:10s}] mu_k={r['mu_k']:.3f} | C_rr = {r['mean']:.5f} ± {r['sd']:.5f}")
    print(f"Surface (single OLS):     C_rr = {sl_all:.5f} * mu_k + {int_all:.5f}, R^2 = {r2_all:.4f}, RMSE = {rmse_all:.5f}")
    print(f"Surface (two-regime):     Rigid = {rigid_mean:.5f} ± {rigid_sd:.5f} | Deformable = {deform_mean:.5f} ± {deform_sd:.5f}")
    print(f"Surface (two-regime fit): R^2 = {r2_reg:.4f}, RMSE = {rmse_reg:.5f}")
    print(f"  Within Rigid OLS:       C_rr = {sl_rig:.5f} * mu_k + {int_rig:.5f}, R^2 = {r2_rig:.4f}, RMSE = {rmse_rig:.5f}")
    print(f"  Within Deformable OLS:  C_rr = {sl_def:.5f} * mu_k + {int_def:.5f}, R^2 = {r2_def:.4f}, RMSE = {rmse_def:.5f}")

    x_rig = np.array([r["mu_k"] for r in rigid_r], dtype=float)
    x_def = np.array([r["mu_k"] for r in deform_r], dtype=float)
    xg_rig = np.linspace(x_rig.min() - 0.025, x_rig.max() + 0.025, 100)
    xg_def = np.linspace(x_def.min() - 0.025, x_def.max() + 0.025, 100)
    ax.plot(xg_rig, sl_rig * xg_rig + int_rig, color="#0072B2", ls="--", lw=1.9, zorder=2)
    ax.plot(xg_def, sl_def * xg_def + int_def, color="#D55E00", ls="--", lw=1.9, zorder=2)

    for r in s_rows:
        ax.errorbar(
            r["mu_k"], r["mean"], yerr=r["sd"],
            fmt=r["marker"], color=r["color"], ecolor=r["color"],
            mfc="white", mec=r["color"], ms=6.2, mew=1.5,
            elinewidth=1.4, capsize=3.2,
            label=r["name"], zorder=3,
        )
    ax.set_xlim(0.38, 0.82)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
    ax.set_ylim(0.0, 0.060)
    ax.set_yticks([0.00, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    ax.set_xlabel(r"Kinetic friction coefficient ($\mu_k$)")
    ax.set_ylabel(r"Rolling resistance ($C_{rr}$)")
    handles, _ = ax.get_legend_handles_labels()
    handles.extend([
        mlines.Line2D([], [], color="#0072B2", ls="--", lw=1.9, label="Rigid fit"),
        mlines.Line2D([], [], color="#D55E00", ls="--", lw=1.9, label="Deform. fit"),
    ])
    ax.legend(
        handles=handles,
        title="Surface",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=4, columnspacing=0.8, handlelength=1.3,
        fontsize=10.0, title_fontsize=12.0, frameon=False,
    )

    # --- Panel C: Pressure ---
    ax = axes[2]
    p_groups = parse_trials(wb["Pressure Testing"], "P")
    p_rows = []
    for gid, psi in PRESSURE_MAP_PSI.items():
        vals = np.array(p_groups[gid], dtype=float)
        p_rows.append(dict(psi=psi, mean=vals.mean(), sd=vals.std(ddof=1)))
    p_df = pd.DataFrame(p_rows).sort_values("psi")
    xp, yp, yerr_p = p_df["psi"].to_numpy(dtype=float), p_df["mean"].to_numpy(), p_df["sd"].to_numpy()
    sl_p, int_p, r2_pl, rmse_pl = ols_line(xp, yp)
    inv_b, inv_a, r2_pi, rmse_pi = ols_line(1.0 / xp, yp)
    print(f"Pressure lin: alpha = {sl_p:.4f} * p + {int_p:.4f}, R^2 = {r2_pl:.4f}, RMSE = {rmse_pl:.4f}")
    print(f"Pressure inv: alpha = {inv_a:.4f} + {inv_b:.4f} / p, R^2 = {r2_pi:.4f}, RMSE = {rmse_pi:.4f}")

    xg_p = np.linspace(xp.min() - 1.5, xp.max() + 1.5, 150)
    ax.plot(xg_p, inv_a + inv_b / xg_p, color="#000000", ls="--", lw=1.8, label=r"Inverse fit ($a+b/p$)", zorder=2)
    ax.errorbar(
        xp, yp, yerr=yerr_p,
        fmt="o", color="#0072B2", ecolor="#0072B2",
        mfc="white", mec="#0072B2", ms=6.0, mew=1.5, elinewidth=1.4, capsize=3,
        label=r"Mean $\pm$ SD", zorder=3,
    )
    ax.set_xlim(2.5, 32.5)
    ax.set_xticks([5, 10, 15, 20, 25, 30])
    ax.set_ylim(15.0, 24.0)
    ax.set_yticks([16, 18, 20, 22, 24])
    ax.set_xlabel("Tire pressure (psi)")
    ax.legend(
        title="Pressure",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=2, columnspacing=1.0, handlelength=1.6,
        fontsize=10.2, title_fontsize=12.0, frameon=False,
    )

    for ax, tag in zip(axes, ["A", "B", "C"]):
        ax.text(
            -0.02, 1.04, tag, transform=ax.transAxes,
            fontweight="bold", fontsize=14, va="bottom", ha="left",
        )

    problems = ps.audit(fig)
    paths = ps.save(fig, FIGS / "fig12_combined_rolling_friction", formats=("png",))
    png_path = paths[0]
    print(f"wrote {png_path.name} (temp) | audit issues: {len(problems)}")
    for prob in problems:
        print("  AUDIT:", prob)
    if problems:
        png_path.unlink(missing_ok=True)
        sys.exit(1)

    sys.path.insert(0, str(HERE))
    from animate_all_2d import make_2d_sweep_gif
    make_2d_sweep_gif(png_path)
    png_path.unlink()


if __name__ == "__main__":
    main()
