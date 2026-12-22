"""
Rolling Friction figures from data/friction_on_a_roll/Linear Regression.xlsx:
  figures/friction_on_a_roll/fig4_rolling_height.png
  figures/friction_on_a_roll/fig5_rolling_pressure.png
  figures/friction_on_a_roll/fig6_rolling_surface.png

Follows /pro-figures (pubstyle "poster", 180 x 130 mm, 300 dpi PNG only,
italic Computer Modern math font).
"""
import re
import sys
from pathlib import Path

SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))

import matplotlib
matplotlib.use("Agg")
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
    1: dict(name="Classroom floor",   mu_key="Classroom floor",   color="#CC79A7", marker="D"),
    2: dict(name="Concrete sidewalk", mu_key="Concrete sidewalk", color="#E69F00", marker="s"),
    3: dict(name="School hallway",    mu_key="School hallway",    color="#D55E00", marker="v"),
    4: dict(name="Grass",             mu_key="Grass",             color="#0072B2", marker="o"),
    5: dict(name="Turf",              mu_key="Turf",              color="#009E73", marker="^"),
    6: dict(name="Gravel",            mu_key="Gravel/Asphalt",    color="#000000", marker="P"),
}


def setup_style():
    ps.apply_style("poster")
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"


def save_and_audit(fig, stem):
    problems = ps.audit(fig)
    paths = ps.save(fig, FIGS / stem, formats=("png",))
    print(f"wrote {', '.join(p.name for p in paths)} | audit issues: {len(problems)}")
    for p in problems:
        print("  AUDIT:", p)
    return len(problems)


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


def make_height_fig(ws):
    groups = parse_trials(ws, "H")
    rows = []
    for gid, h_m in HEIGHT_MAP_M.items():
        vals = np.array(groups[gid], dtype=float)
        rows.append(dict(height_id=gid, height_m=h_m, mean=vals.mean(), sd=vals.std(ddof=1), n=len(vals)))
    df = pd.DataFrame(rows).sort_values("height_m").reset_index(drop=True)

    # Verify against sheet summary column E (rows 2..10, excluding H8 at row 9)
    print("\n=== Height Testing (Mean ± SD) ===")
    for _, r in df.iterrows():
        sheet_row = int(r["height_id"]) + 1
        sheet_mean = ws.cell(sheet_row, 5).value
        sheet_sd = ws.cell(sheet_row, 8).value
        dm = abs(r["mean"] - float(sheet_mean))
        ds = abs(r["sd"] - float(sheet_sd))
        flag = " [MISMATCH!]" if (dm > 0.01 or ds > 0.01) else ""
        print(
            f"  H{int(r['height_id'])} ({r['height_m']:.4f} m): "
            f"mean={r['mean']:.4f} (sheet {sheet_mean}), sd={r['sd']:.4f} (sheet {sheet_sd}), n={int(r['n'])}{flag}"
        )

    x = df["height_m"].to_numpy()
    y = df["mean"].to_numpy()
    yerr = df["sd"].to_numpy()
    slope, intercept, r2, rmse = ols_line(x, y)
    print(f"Height OLS (on means, n={len(x)}): alpha = {slope:.4f} * h + {intercept:.4f}, R^2 = {r2:.4f}, RMSE = {rmse:.4f}")

    setup_style()
    fig, axes = ps.subplots(1, 1, width_mm=180, height_mm=130)
    ax = axes[0]

    xg = np.linspace(x.min() - 0.01, x.max() + 0.01, 100)
    ax.plot(xg, slope * xg + intercept, color="#000000", ls="--", lw=1.8, label="Linear fit", zorder=2)
    ax.errorbar(
        x, y, yerr=yerr,
        fmt="o", color="#0072B2", ecolor="#0072B2",
        mfc="white", mec="#0072B2", ms=6.2, mew=1.5, elinewidth=1.4, capsize=3,
        label=r"Mean $\pm$ SD", zorder=3,
    )

    ax.set_xlim(0.275, 0.525)
    ax.set_xticks([0.30, 0.35, 0.40, 0.45, 0.50])
    ax.set_ylim(19.5, 28.5)
    ax.set_yticks([20, 22, 24, 26, 28])
    ax.set_xlabel(r"Ramp height ($m$)")
    ax.set_ylabel(r"Angular acceleration ($^\circ\,s^{-2}$)")
    ax.legend(
        title="Rolling Friction: Angular Acceleration and Height",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=2, columnspacing=1.6, handlelength=1.8, frameon=False,
    )
    return save_and_audit(fig, "fig4_rolling_height")


def make_pressure_fig(ws):
    groups = parse_trials(ws, "P")
    rows = []
    for gid, psi in PRESSURE_MAP_PSI.items():
        vals = np.array(groups[gid], dtype=float)
        rows.append(dict(pressure_id=gid, psi=psi, mean=vals.mean(), sd=vals.std(ddof=1), n=len(vals)))
    df = pd.DataFrame(rows).sort_values("psi").reset_index(drop=True)

    # Verify against sheet summary table V4:X9
    sheet_map = {}
    for r in range(4, 10):
        psi_val = ws.cell(r, 22).value  # col V
        mean_val = ws.cell(r, 23).value  # col W
        sd_val = ws.cell(r, 24).value    # col X
        sheet_map[int(psi_val)] = (float(mean_val), float(sd_val))

    print("\n=== Pressure Testing (Mean ± SD) ===")
    for _, r in df.iterrows():
        sm, ss = sheet_map[int(r["psi"])]
        dm = abs(r["mean"] - sm)
        ds = abs(r["sd"] - ss)
        flag = " [MISMATCH!]" if (dm > 0.01 or ds > 0.01) else ""
        print(
            f"  P{int(r['pressure_id'])} ({int(r['psi']):2d} psi): "
            f"mean={r['mean']:.4f} (sheet {sm}), sd={r['sd']:.4f} (sheet {ss}), n={int(r['n'])}{flag}"
        )

    x = df["psi"].to_numpy(dtype=float)
    y = df["mean"].to_numpy()
    yerr = df["sd"].to_numpy()
    slope, intercept, r2_lin, rmse_lin = ols_line(x, y)
    print(f"Pressure OLS linear  (on means, n={len(x)}): alpha = {slope:.4f} * p + {intercept:.4f}, R^2 = {r2_lin:.4f}, RMSE = {rmse_lin:.4f}")

    # Physically motivated inverse tire-pressure model: alpha(p) = a + b / p
    inv_b, inv_a, r2_inv, rmse_inv = ols_line(1.0 / x, y)
    print(f"Pressure OLS inverse (on means, n={len(x)}): alpha = {inv_a:.4f} + {inv_b:.4f} / p, R^2 = {r2_inv:.4f}, RMSE = {rmse_inv:.4f}")

    setup_style()
    fig, axes = ps.subplots(1, 1, width_mm=180, height_mm=130)
    ax = axes[0]

    xg = np.linspace(x.min() - 1.5, x.max() + 1.5, 150)
    ax.plot(xg, slope * xg + intercept, color="#000000", ls="--", lw=1.7, label="Linear fit", zorder=2)
    ax.plot(xg, inv_a + inv_b / xg, color="#D55E00", ls="-", lw=1.9, label=r"Inverse fit ($a + b/p$)", zorder=2)
    ax.errorbar(
        x, y, yerr=yerr,
        fmt="o", color="#0072B2", ecolor="#0072B2",
        mfc="white", mec="#0072B2", ms=6.2, mew=1.5, elinewidth=1.4, capsize=3,
        label=r"Mean $\pm$ SD", zorder=3,
    )

    ax.set_xlim(2.5, 32.5)
    ax.set_xticks([5, 10, 15, 20, 25, 30])
    ax.set_ylim(15.0, 24.0)
    ax.set_yticks([16, 18, 20, 22, 24])
    ax.set_xlabel("Tire pressure (psi)")
    ax.set_ylabel(r"Angular acceleration ($^\circ\,s^{-2}$)")
    ax.legend(
        title="Rolling Friction: Angular Acceleration and Tire Pressure",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=3, columnspacing=1.2, handlelength=1.7, frameon=False,
    )
    return save_and_audit(fig, "fig5_rolling_pressure")


def make_surface_fig(ws, mu_df):
    groups = parse_trials(ws, "SC")
    mu_lookup = mu_df.set_index("surface")

    rows = []
    for gid, meta in SURFACE_MAP.items():
        vals = np.array(groups[gid], dtype=float)
        name = meta["name"]
        mu_s = float(mu_lookup.loc[meta["mu_key"], "mu_s_mean"])
        mu_k = float(mu_lookup.loc[meta["mu_key"], "mu_k_mean"])
        rows.append(dict(
            sc_id=gid, name=name, color=meta["color"], marker=meta["marker"],
            mu_s=mu_s, mu_k=mu_k,
            mean=vals.mean(), sd=vals.std(ddof=1), n=len(vals),
            vals=vals,
        ))
    rows.sort(key=lambda r: r["mu_k"])

    print("\n=== Surface Testing (Mean ± SD, deg/s^2) ===")
    for r in rows:
        print(
            f"  SC{r['sc_id']} {r['name']:18s} (mu_s={r['mu_s']:.3f}, mu_k={r['mu_k']:.3f}): "
            f"mean={r['mean']:.4f}, sd={r['sd']:.4f}, n={r['n']}"
        )

    mu_k_arr = np.array([r["mu_k"] for r in rows], dtype=float)
    means = np.array([r["mean"] for r in rows], dtype=float)

    sl_k, int_k, r2_k, rmse_k = ols_line(mu_k_arr, means)
    print(f"Surface OLS (mu_k, n={len(rows)}): alpha = {sl_k:.4f} * mu_k + {int_k:.4f}, R^2 = {r2_k:.4f}, RMSE = {rmse_k:.4f}")

    setup_style()
    fig, axes = ps.subplots(1, 1, width_mm=180, height_mm=130)
    ax = axes[0]

    xg = np.linspace(mu_k_arr.min() - 0.03, mu_k_arr.max() + 0.03, 100)
    ax.plot(xg, sl_k * xg + int_k, color="#000000", ls="--", lw=1.8, label="Linear fit", zorder=2)
    for r in rows:
        ax.errorbar(
            r["mu_k"], r["mean"], yerr=r["sd"],
            fmt=r["marker"], color=r["color"], ecolor=r["color"],
            mfc="white", mec=r["color"], ms=6.6, mew=1.5,
            elinewidth=1.5, capsize=3.5,
            label=rf"$\mu_k = {r['mu_k']:.3f}$ {r['name']}", zorder=3,
        )

    ax.set_xlim(0.38, 0.82)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel(r"Kinetic friction coefficient ($\mu_k$)")
    ax.set_ylabel(r"Angular acceleration ($^\circ\,s^{-2}$)")
    ax.legend(
        title="Rolling Friction: Angular Acceleration and Surface Condition",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=2, columnspacing=1.2, handlelength=1.8, frameon=False,
    )
    return save_and_audit(fig, "fig6_rolling_surface")


def main():
    wb = openpyxl.load_workbook(XLSX, data_only=True)
    mu_df = pd.read_csv(MU_CSV)

    issues = 0
    issues += make_height_fig(wb["Height Testing"])
    issues += make_pressure_fig(wb["Pressure Testing"])
    issues += make_surface_fig(wb["Surface Testing"], mu_df)

    if issues:
        sys.exit(1)


if __name__ == "__main__":
    main()
