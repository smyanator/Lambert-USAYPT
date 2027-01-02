"""
Standing Waves: square root of tension sqrt(T) (N^(1/2)) (x) vs. base frequency f_0 (y),
where T = (m / 1000) * 10 (N).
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
from scipy.stats import linregress
import pubstyle as ps

from animate_all_2d import make_2d_sweep_gif
from uncertainty_bands import draw_2d_uncertainty_band

ROOT = HERE.parent
XLSX = ROOT / "data" / "standing_waves" / "USAYPT Standing Waves - Tension vs Frequency Scaling Law .xlsx"
DATA = ROOT / "data" / "standing_waves"
FIGS = ROOT / "figures" / "standing_waves"
DATA.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

PAL3 = ["#0072B2", "#E69F00", "#009E73"]
MARK3 = ["o", "s", "^"]
BLOCKS = [(2, 13, "Set 1"), (16, 32, "Set 2"), (35, 39, "Set 3")]


def load():
    ws = openpyxl.load_workbook(XLSX, data_only=True)["Sheet1"]
    rows = []
    for r0, r1, name in BLOCKS:
        for r in range(r0, r1 + 1):
            m, f0 = ws.cell(r, 1).value, ws.cell(r, 2).value
            if m is not None and f0 is not None:
                rows.append(dict(set=name, sheet_row=r, mass_g=float(m), base_freq_Hz=float(f0)))
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "mass_vs_base_freq.csv", index=False)
    return df


def main():
    df = load()
    df["tension_N"] = (df["mass_g"] / 1000.0) * 10.0
    df["sqrt_tension"] = np.sqrt(df["tension_N"])
    sqrt_T = df["sqrt_tension"].to_numpy()
    f0 = df["base_freq_Hz"].to_numpy()

    res = linregress(sqrt_T, f0)
    slope, intercept = res.slope, res.intercept
    pred = slope * sqrt_T + intercept
    ss_res = float(np.sum((f0 - pred) ** 2))
    r2 = res.rvalue ** 2
    rmse = float(np.sqrt(ss_res / len(f0)))
    slope_se, intercept_se = res.stderr, res.intercept_stderr

    ps.apply_style("poster")
    fig, axes = ps.subplots(1, 1, width_mm=200, height_mm=150)
    ax = axes[0]
    sg = np.linspace(0.42, 1.03, 200)
    draw_2d_uncertainty_band(
        ax, sg, slope * sg + intercept,
        0.005 * sg, rmse, color=ps.GREY55, alpha=0.08, y_min=None, zorder=1.2,
    )
    ax.plot(sg, slope * sg + intercept, color=ps.GREY55, ls="--", lw=1.8, zorder=1.8)
    handles = [
        mpatches.Patch(facecolor=ps.GREY55, edgecolor=ps.GREY55, alpha=0.12, label="Uncertainty"),
        mlines.Line2D([], [], color=ps.GREY55, ls="--", lw=1.8, label="Main fit"),
    ]
    for i, (_, _, name) in enumerate(BLOCKS):
        sub = df[df["set"] == name]
        ax.plot(sub["sqrt_tension"], sub["base_freq_Hz"], marker=MARK3[i], linestyle="none",
                mfc="white", mec=PAL3[i], ms=7.0, mew=1.5, zorder=3)
        handles.append(mlines.Line2D(
            [], [], color=PAL3[i], marker=MARK3[i], mfc="white", mec=PAL3[i],
            ms=6.2, mew=1.5, ls="none", label=f"{name} (N={len(sub)})",
        ))
    ax.set_xlim(0.36, 1.05)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylim(6, 18)
    ax.set_yticks([6, 8, 10, 12, 14, 16, 18])
    ax.set_xlabel(r"Square root of tension, $\sqrt{T}$ ($\mathrm{N}^{1/2}$)")
    ax.set_ylabel(r"Base frequency, $f_0$ (Hz)")
    ax.legend(handles=handles, title="Square Root of Tension vs. Base Frequency",
              loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=3,
              columnspacing=1.1, handlelength=1.7, fontsize=10.5, frameon=False)

    problems = ps.audit(fig)
    png_path = FIGS / "sw1_mass_vs_base_freq.png"
    fig.savefig(png_path, dpi=200, facecolor="white")
    print(f"wrote {png_path.name} (temp) | audit issues: {len(problems)}")
    for p in problems:
        print("  AUDIT:", p)
    print(f"f0 = ({slope:.4f}+/-{slope_se:.4f})*sqrt(T) + ({intercept:.4f}+/-{intercept_se:.4f}) | "
          f"R^2={r2:.4f}, RMSE={rmse:.4f} Hz, N={len(df)}")
    if problems:
        png_path.unlink(missing_ok=True)
        sys.exit(1)

    make_2d_sweep_gif(png_path, target_size=(960, 720))
    png_path.unlink()


if __name__ == "__main__":
    main()
