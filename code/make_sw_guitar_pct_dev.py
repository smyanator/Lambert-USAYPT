"""
Standing Waves — Guitar % Deviation across Frets 1-12 for all 6 strings
on a single panel.

Data source: ONLY "USAYPT Data Standing Waves.xlsx" -> tab "Guitar Data",
column U ("% Dev.") for all 6 strings (1st-6th, Frets 1-12; N = 72 points).

Style: pro-figures (pubstyle.py, "poster" mode, 180 x 130 mm, 300 dpi PNG + PDF,
CVD-verified Okabe-Ito 6-colour palette + secondary marker channel).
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
    fig, axes = ps.subplots(1, 1, width_mm=180, height_mm=130)
    ax = axes[0]

    ax.axhline(0.0, color=ps.GREY55, ls="--", lw=1.4, zorder=1)
    for idx, (_, s_name, s_lbl) in enumerate(STRINGS):
        sub = df[df["string"] == s_name].sort_values("fret")
        ax.plot(
            sub["fret"], sub["pct_dev"],
            color=PAL6[idx], lw=1.8, ls="-",
            marker=MARK6[idx], ms=5.2,
            mfc="white", mec=PAL6[idx], mew=1.3,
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

    ax.set_xlim(0.5, 12.5)
    ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    ax.set_ylim(-4.2, 4.4)
    ax.set_yticks([-4, -2, 0, 2, 4])
    ax.set_xlabel("Fret number")
    ax.set_ylabel("Percent deviation, % Dev. (%)")
    ax.legend(
        title="Guitar Fretting Percent Deviation Across All 6 Strings",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=3, columnspacing=1.1, handlelength=1.8, frameon=False,
    )

    problems = ps.audit(fig)
    paths = ps.save(fig, FIGS / "sw4_guitar_pct_dev", formats=("png", "pdf"))
    print(f"wrote {', '.join(p.name for p in paths)} | audit issues: {len(problems)}")
    for p in problems:
        print("  AUDIT:", p)
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
