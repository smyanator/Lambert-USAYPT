"""
Standing Waves: Fret Number (x) vs. % Dev. f. Base (y), pooled across all 6
guitar strings.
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
    ws = openpyxl.load_workbook(XLSX, data_only=True)["Guitar Data"]
    rows = []
    for r in range(151, ws.max_row + 1):
        fret = ws.cell(r, 1).value
        dev = ws.cell(r, 2).value
        if fret is not None and dev is not None:
            rows.append(dict(
                sheet_row=r,
                fret=int(round(float(fret))),
                pct_dev_base=float(dev) * 100.0,
            ))
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "fret_vs_pct_dev_base.csv", index=False)
    return df


def main():
    df = load()
    summary = df.groupby("fret")["pct_dev_base"].agg(["count", "mean", "std"]).reset_index()

    lr = stats.linregress(df["fret"], df["pct_dev_base"])
    t_all, p_all = stats.ttest_1samp(df["pct_dev_base"], 0.0)
    print(
        f"Pooled (N={len(df)}): mean={df['pct_dev_base'].mean():+.3f}%, "
        f"SD={df['pct_dev_base'].std(ddof=1):.3f}%, t={t_all:+.3f}, p={p_all:.3f}"
    )
    print(
        f"Linear trend vs fret: slope={lr.slope:+.4f}%/fret (SE={lr.stderr:.4f}), "
        f"R^2={lr.rvalue**2:.4f}, p={lr.pvalue:.3f}"
    )

    ps.apply_style("poster")
    fig, axes = ps.subplots(1, 1, width_mm=200, height_mm=150)
    ax = axes[0]

    xg = np.linspace(0.5, 12.5, 120)
    sig_y = float(df["pct_dev_base"].std(ddof=1))
    draw_2d_uncertainty_band(
        ax, xg, np.zeros_like(xg),
        0.05, sig_y, color=ps.GREY55, alpha=0.08, y_min=None, zorder=1.1,
    )
    ax.axhline(0.0, color=ps.GREY55, ls="--", lw=1.4, zorder=1.5)

    rng = np.random.default_rng(7)
    jitter = rng.uniform(-0.14, 0.14, size=len(df))
    ax.scatter(
        df["fret"] + jitter, df["pct_dev_base"],
        s=38, marker="o", facecolor="white", edgecolor="#0072B2",
        linewidth=1.3, zorder=2,
    )
    ax.errorbar(
        summary["fret"], summary["mean"],
        yerr=summary["std"],
        fmt="D", color=ps.GREY30, ms=6.0, elinewidth=1.6, capsize=0, zorder=3,
    )

    handles = standard_legend_handles(
        patch_color=ps.GREY55, line_color=ps.GREY55, marker_color=ps.GREY30, ls="--",
    )
    handles.append(mlines.Line2D(
        [], [], color="#0072B2", marker="o", mfc="white", mec="#0072B2",
        ms=5.8, mew=1.3, ls="none", label=f"Individual strings (N={len(df)})",
    ))

    ax.set_xlim(0.4, 12.6)
    ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    ax.set_ylim(-1.6, 1.8)
    ax.set_yticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    ax.set_xlabel("Fret number")
    ax.set_ylabel("% Dev. f. Base (%)")
    ax.legend(
        handles=handles,
        title="Fret Number vs. % Dev. f. Base (All 6 Strings)",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=2, columnspacing=1.2, handlelength=1.7, fontsize=10.5, frameon=False,
    )

    problems = ps.audit(fig)
    png_path = FIGS / "sw5_fret_vs_pct_dev_base.png"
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
