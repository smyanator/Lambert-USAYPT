"""
Standing Waves: Length (m, x) vs. Range in Base Frequency (Hz, y)
across harmonics n = 2, 3, 4.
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
import openpyxl
from scipy import stats
import pubstyle as ps

from animate_all_2d import make_2d_sweep_gif
from uncertainty_bands import draw_2d_uncertainty_band, standard_legend_handles

ROOT = HERE.parent
XLSX = ROOT / "data" / "standing_waves" / "USAYPT Data Standing Waves.xlsx"
DATA = ROOT / "data" / "standing_waves"
FIGS = ROOT / "figures" / "standing_waves"
DATA.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)


def load():
    ws = openpyxl.load_workbook(XLSX, data_only=True)["Length vs Frequency"]
    rows = []
    for r in range(2, 15):
        L = ws.cell(r, 19).value
        rng_f0 = ws.cell(r, 20).value
        if L is not None and rng_f0 is not None:
            rows.append(dict(sheet_row=r, length_m=float(L), range_f0_Hz=float(rng_f0)))
    df = pd.DataFrame(rows).sort_values("length_m").reset_index(drop=True)
    df.to_csv(DATA / "length_vs_range_base_freq.csv", index=False)
    return df


def main():
    df = load()
    x = df["length_m"].to_numpy()
    y = df["range_f0_Hz"].to_numpy()
    mean_y = float(y.mean())
    sd_y = float(y.std(ddof=1))
    lr = stats.linregress(x, y)
    print(
        f"Range in f0 (N={len(df)}): mean={mean_y:.3f} Hz, SD={sd_y:.3f} Hz, "
        f"min={y.min():.3f}, max={y.max():.3f}"
    )
    print(
        f"Linear trend vs L: slope={lr.slope:+.4f} Hz/m (SE={lr.stderr:.4f}), "
        f"R^2={lr.rvalue**2:.4f}, p={lr.pvalue:.3f}"
    )

    ps.apply_style("poster")
    fig, axes = ps.subplots(1, 1, width_mm=200, height_mm=150)
    ax = axes[0]

    xg = np.linspace(1.20, 1.80, 120)
    draw_2d_uncertainty_band(
        ax, xg, np.full_like(xg, mean_y),
        0.005, sd_y, color=ps.GREY55, alpha=0.08, y_min=0.0, zorder=1.2,
    )
    ax.axhline(mean_y, color=ps.GREY55, ls="--", lw=1.5, zorder=1.8)
    ax.plot(
        x, y,
        color="#0072B2", lw=2.0, ls="-",
        marker="o", ms=6.5, mfc="white", mec="#0072B2", mew=1.5, zorder=3,
    )

    ax.set_xlim(1.17, 1.83)
    ax.set_xticks([1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8])
    ax.set_ylim(-0.04, 0.58)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlabel("String length, $L$ (m)")
    ax.set_ylabel(r"Range in base frequency, $\Delta f_0$ (Hz)")
    handles = standard_legend_handles(
        patch_color=ps.GREY55, line_color=ps.GREY55, marker_color="#0072B2", ls="--",
    )
    ax.legend(
        handles=handles,
        title="Range in Base Frequency vs. String Length",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=3, columnspacing=1.2, handlelength=1.8, fontsize=10.5, frameon=False,
    )

    problems = ps.audit(fig)
    png_path = FIGS / "sw6_length_vs_range_base_freq.png"
    fig.savefig(png_path, dpi=200, facecolor="white")
    print(f"wrote {png_path.name} (temp) | audit issues: {len(problems)}")
    for p in problems:
        print("  AUDIT:", p)
    if problems:
        png_path.unlink(missing_ok=True)
        sys.exit(1)

    make_2d_sweep_gif(png_path, target_size=(960, 720))
    png_path.unlink()


if __name__ == "__main__":
    main()
