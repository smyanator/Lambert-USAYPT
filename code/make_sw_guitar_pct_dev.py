"""
Standing Waves: Guitar % Deviation across Frets 1-12 for all 6 strings.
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

ROOT = HERE.parent
XLSX = ROOT / "data" / "standing_waves" / "USAYPT Data Standing Waves.xlsx"
DATA = ROOT / "data" / "standing_waves"
FIGS = ROOT / "figures" / "standing_waves"
DATA.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

PAL6 = ["#0072B2", "#E69F00", "#000000", "#009E73", "#CC79A7", "#D55E00"]
MARK6 = ["o", "s", "P", "^", "D", "v"]

STRINGS = [
    (126, "1st String", "1st (E4)"),
    (101, "2nd String", "2nd (B3)"),
    (76,  "3rd String", "3rd (G3)"),
    (51,  "4th String", "4th (D3)"),
    (26,  "5th String", "5th (A2)"),
    (1,   "6th String", "6th (E2)"),
]


def load():
    ws = openpyxl.load_workbook(XLSX, data_only=True)["Guitar Data"]
    rows = []
    for r0, s_name, s_lbl in STRINGS:
        for fret in range(1, 13):
            r = r0 + 1 + fret
            val = ws.cell(r, 21).value
            if val is not None:
                rows.append(dict(
                    string=s_name,
                    string_label=s_lbl,
                    fret=fret,
                    pct_dev=float(val) * 100.0,
                ))
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "guitar_pct_dev.csv", index=False)
    return df


def main():
    df = load()
    ps.apply_style("poster")
    fig, axes = ps.subplots(1, 1, width_mm=200, height_mm=150)
    ax = axes[0]

    ax.axhline(0.0, color="#222222", lw=1.0, zorder=2)
    ax.grid(axis="y", color="#E5E5E5", lw=0.7, zorder=0)
    bar_w = 0.13
    for idx, (_, s_name, s_lbl) in enumerate(STRINGS):
        sub = df[df["string"] == s_name].sort_values("fret")
        offset = (idx - 2.5) * bar_w
        ax.bar(
            sub["fret"] + offset, sub["pct_dev"],
            width=bar_w, color=PAL6[idx], alpha=0.88,
            edgecolor="#222222", linewidth=0.6,
            label=s_lbl, zorder=3,
        )
        t_stat, p_val = stats.ttest_1samp(sub["pct_dev"], 0.0)
        print(
            f"{s_lbl:9s}: mean={sub['pct_dev'].mean():+.3f}%, SD={sub['pct_dev'].std(ddof=1):.3f}%, "
            f"t={t_stat:+.3f}, p={p_val:.3f}"
        )

    t_all, p_all = stats.ttest_1samp(df["pct_dev"], 0.0)
    print(
        f"ALL (N={len(df)}): mean={df['pct_dev'].mean():+.3f}%, SD={df['pct_dev'].std(ddof=1):.3f}%, "
        f"t={t_all:+.3f}, p={p_all:.3f}"
    )

    ax.set_xlim(0.4, 12.6)
    ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    ax.set_ylim(-1.6, 1.8)
    ax.set_yticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    ax.set_xlabel("Fret number")
    ax.set_ylabel("Percent deviation, % Dev. (%)")
    ax.legend(
        title="Guitar Fretting Percent Deviation Across All 6 Strings",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=3, columnspacing=1.1, handlelength=1.6, frameon=False,
    )

    problems = ps.audit(fig)
    png_path = FIGS / "sw4_guitar_pct_dev.png"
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
