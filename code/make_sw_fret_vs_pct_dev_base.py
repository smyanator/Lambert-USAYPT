"""
Standing Waves — Fret Number (x) vs. % Dev. f. Base (y), pooled across all 6
guitar strings (A151:B222 of "Guitar Data" in USAYPT Data Standing Waves.xlsx;
N = 72 points, 6 strings per fret).

Shows individual string-fret points (open markers) plus per-fret mean +/- 1 SD
(filled grey30 markers) and a dashed 0% reference line.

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
    fig, axes = ps.subplots(1, 1, width_mm=180, height_mm=130)
    ax = axes[0]

    ax.axhline(0.0, color=ps.GREY55, ls="--", lw=1.4, label="0% deviation", zorder=1)

    rng = np.random.default_rng(7)
    jitter = rng.uniform(-0.14, 0.14, size=len(df))
    ax.scatter(
        df["fret"] + jitter, df["pct_dev_base"],
        s=38, marker="o", facecolor="white", edgecolor="#0072B2",
        linewidth=1.3, label=f"Individual strings (N={len(df)})", zorder=2,
    )
    ax.errorbar(
        summary["fret"], summary["mean"],
        yerr=summary["std"],
        fmt="D", color=ps.GREY30, ms=6.0, elinewidth=1.6, capsize=0,
        label="Fret mean ± SD (n=6)", zorder=3,
    )

    ax.set_xlim(0.4, 12.6)
    ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    ax.set_ylim(-4.2, 4.4)
    ax.set_yticks([-4, -2, 0, 2, 4])
    ax.set_xlabel("Fret number")
    ax.set_ylabel("% Dev. f. Base (%)")
    ax.legend(
        title="Fret Number vs. % Dev. f. Base (All 6 Strings)",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=3, columnspacing=1.0, handlelength=1.6, frameon=False,
    )

    problems = ps.audit(fig)
    paths = ps.save(fig, FIGS / "sw5_fret_vs_pct_dev_base", formats=("png", "pdf"))
    print(f"wrote {', '.join(p.name for p in paths)} | audit issues: {len(problems)}")
    for p in problems:
        print("  AUDIT:", p)
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
