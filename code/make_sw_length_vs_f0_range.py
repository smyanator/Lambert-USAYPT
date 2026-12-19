"""
Standing Waves — Length (m, x) vs. Range in Base Frequency (Hz, y)
across harmonics n = 2, 3, 4.

Data source: ONLY "USAYPT Data Standing Waves.xlsx" -> tab "Length vs Frequency",
columns S ("Length") and T ("Range in Base Freq"), rows 2-14 (N = 13 lengths,
1.20 to 1.80 m).

Style: pro-figures (pubstyle.py, "poster" mode, 180 x 130 mm, 300 dpi PNG + PDF).
"""
import sys
from pathlib import Path

SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import openpyxl
from scipy import stats
import pubstyle as ps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
XLSX = ROOT / "raw_data" / "standing_waves" / "USAYPT Data Standing Waves.xlsx"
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
    fig, axes = ps.subplots(1, 1, width_mm=180, height_mm=130)
    ax = axes[0]

    ax.axhline(mean_y, color=ps.GREY55, ls="--", lw=1.5,
               label=f"Mean range ({mean_y:.2f} Hz)", zorder=1)
    ax.plot(
        x, y,
        color="#0072B2", lw=2.0, ls="-",
        marker="o", ms=6.5, mfc="white", mec="#0072B2", mew=1.5,
        label=f"Range across n = 2–4 (N={len(df)})", zorder=3,
    )

    ax.set_xlim(1.17, 1.83)
    ax.set_xticks([1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8])
    ax.set_ylim(-0.04, 0.58)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlabel("String length, $L$ (m)")
    ax.set_ylabel(r"Range in base frequency, $\Delta f_0$ (Hz)")
    ax.legend(
        title="Range in Base Frequency vs. String Length",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=2, columnspacing=1.2, handlelength=1.8, frameon=False,
    )

    problems = ps.audit(fig)
    paths = ps.save(fig, FIGS / "sw6_length_vs_range_base_freq", formats=("png", "pdf"))
    print(f"wrote {', '.join(p.name for p in paths)} | audit issues: {len(problems)}")
    for p in problems:
        print("  AUDIT:", p)
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
