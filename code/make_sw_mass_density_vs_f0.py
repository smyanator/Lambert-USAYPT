"""
Standing Waves: Mass Density-2 (mu^-1/2, x) vs. Base Frequency f_0 (Hz, y).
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
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import openpyxl
from scipy import stats
import pubstyle as ps

from animate_all_2d import make_2d_sweep_gif
from uncertainty_bands import draw_2d_uncertainty_band

ROOT = HERE.parent
XLSX = ROOT / "data" / "standing_waves" / "USAYPT Standing Waves - Mass Density vs Frequency Scaling Law .xlsx"
DATA = ROOT / "data" / "standing_waves"
FIGS = ROOT / "figures" / "standing_waves"
DATA.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

PAL6 = ["#0072B2", "#E69F00", "#000000", "#009E73", "#CC79A7", "#D55E00"]
MARK6 = ["o", "s", "P", "^", "D", "v"]


def load():
    ws = openpyxl.load_workbook(XLSX, data_only=True)["Sheet1"]
    rows = []
    for r in range(18, ws.max_row + 1):
        mu = ws.cell(r, 1).value
        x_val = ws.cell(r, 4).value
        y_val = ws.cell(r, 5).value
        if x_val is not None and y_val is not None:
            rows.append(dict(
                sheet_row=r,
                mass_density_kg_m=float(mu) if mu is not None else float(x_val) ** (-2.0),
                mass_density_inv_sqrt=float(x_val),
                base_freq_Hz=float(y_val),
            ))
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "mass_density2_vs_base_freq.csv", index=False)
    return df


def main():
    df = load()
    x = df["mass_density_inv_sqrt"].to_numpy()
    y = df["base_freq_Hz"].to_numpy()

    lr = stats.linregress(x, y)
    pred = lr.intercept + lr.slope * x
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))

    mu_vals = sorted(df["mass_density_kg_m"].unique(), reverse=True)

    ps.apply_style("poster")
    fig, axes = ps.subplots(1, 1, width_mm=200, height_mm=150)
    ax = axes[0]

    xg = np.linspace(25, 200, 200)
    draw_2d_uncertainty_band(
        ax, xg, lr.intercept + lr.slope * xg,
        0.015 * xg, rmse, color=ps.GREY55, alpha=0.08, y_min=0.0, zorder=1.2,
    )
    ax.plot(
        xg, lr.intercept + lr.slope * xg,
        color=ps.GREY55, ls="--", lw=1.8, zorder=1.8,
    )

    handles = [
        mpatches.Patch(facecolor=ps.GREY55, edgecolor=ps.GREY55, alpha=0.12, label="Uncertainty"),
        mlines.Line2D([], [], color=ps.GREY55, ls="--", lw=1.8, label="Main fit"),
    ]
    rng = np.random.default_rng(7)
    for idx, mu in enumerate(mu_vals):
        sub = df[df["mass_density_kg_m"] == mu]
        xv = float(sub["mass_density_inv_sqrt"].iloc[0])
        jitter = rng.uniform(-2.0, 2.0, size=len(sub))
        ax.scatter(
            xv + jitter, sub["base_freq_Hz"],
            s=30, marker=MARK6[idx], facecolor="white", edgecolor=PAL6[idx],
            linewidth=1.1, zorder=2,
        )
        mu_gm = mu * 1000.0
        ax.errorbar(
            xv, float(sub["base_freq_Hz"].mean()),
            yerr=float(sub["base_freq_Hz"].std(ddof=1)),
            fmt=MARK6[idx], color=PAL6[idx], ms=7.0, elinewidth=1.6, capsize=0, zorder=3,
        )
        handles.append(mlines.Line2D(
            [], [], color=PAL6[idx], marker=MARK6[idx], mfc=PAL6[idx], mec=PAL6[idx],
            ms=5.8, ls="none", label=f"μ = {mu_gm:.3f} g/m (N={len(sub)})",
        ))

    ax.set_xlim(20, 205)
    ax.set_xticks([40, 80, 120, 160, 200])
    ax.set_ylim(0, 28)
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.set_xlabel(r"Inverse square root of mass density, $\mu^{-1/2}$ (m$^{1/2}$ kg$^{-1/2}$)")
    ax.set_ylabel(r"Base frequency, $f_0$ (Hz)")
    ax.legend(
        handles=handles,
        title="Mass Density-2 vs. Base Frequency (mean ± SD)",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=2, columnspacing=1.0, handlelength=1.6, fontsize=10.0, frameon=False,
    )

    problems = ps.audit(fig)
    png_path = FIGS / "sw2_mass_density2_vs_base_freq.png"
    fig.savefig(png_path, dpi=200, facecolor="white")
    print(f"wrote {png_path.name} (temp) | audit issues: {len(problems)}")
    for p in problems:
        print("  AUDIT:", p)
    print(
        f"Linear fit (N={len(df)}): f0 = {lr.slope:.5f} * mu^(-1/2) {lr.intercept:+.4f} "
        f"(slope SE={lr.stderr:.5f}, intercept SE={lr.intercept_stderr:.4f}) | "
        f"R^2={lr.rvalue**2:.4f}, RMSE={rmse:.4f} Hz, p={lr.pvalue:.2e}"
    )
    if problems:
        png_path.unlink(missing_ok=True)
        sys.exit(1)

    make_2d_sweep_gif(png_path, target_size=(960, 720))
    png_path.unlink()


if __name__ == "__main__":
    main()
