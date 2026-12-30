"""
Standing Waves: Percent Deviation From Intended Equal-Temperament Note
across Frets 0-12 for all 6 guitar strings (with +/-1 SE error bars).

Outputs (standardized 4:3, 960x720, 60 frames, 6.04 s play-once GIFs, 0 PNGs in repo):
  - figures/standing_waves/sw7_intended_string1_E4.gif
  - figures/standing_waves/sw7_intended_string2_B3.gif
  - figures/standing_waves/sw7_intended_string3_G3.gif
  - figures/standing_waves/sw7_intended_string4_D3.gif
  - figures/standing_waves/sw7_intended_string5_A2.gif
  - figures/standing_waves/sw7_intended_string6_E2.gif
  - figures/standing_waves/sw7_intended_all_strings.gif
  - figures/standing_waves/sw8_base_freq_deviation.gif
  - data/standing_waves/guitar_intended_note_pct_dev.csv

Leaves all existing sw4_* L^2*f^2 deviation graphs untouched.
"""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))
sys.path.insert(0, str(HERE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
import pubstyle as ps

from animate_all_2d import make_2d_sweep_gif

ROOT = HERE.parent
XLSX = ROOT / "data" / "standing_waves" / "USAYPT Data Standing Waves.xlsx"
DATA = ROOT / "data" / "standing_waves"
FIGS = ROOT / "figures" / "standing_waves"
PREVIEW_DIR = Path("/Users/smyan/.gemini/antigravity/brain/9ca8046d-a043-4e4c-987a-606b19be2e7a/scratch")
DATA.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

PAL6 = ["#0072B2", "#E69F00", "#000000", "#009E73", "#CC79A7", "#D55E00"]

STRINGS = [
    (126, "1st String", "E4", -5),
    (101, "2nd String", "B3", -10),
    (76,  "3rd String", "G3", -14),
    (51,  "4th String", "D3", -19),
    (26,  "5th String", "A2", -24),
    (1,   "6th String", "E2", -29),
]


def load():
    ws = openpyxl.load_workbook(XLSX, data_only=True)["Guitar Data"]
    rows = []
    for r0, s_name, note, semi in STRINGS:
        f0_et = 440.0 * (2.0 ** (semi / 12.0))
        for fret in range(0, 13):
            r = r0 + 1 + fret
            f_meas = float(ws.cell(r, 16).value)
            f_se = float(ws.cell(r, 18).value)
            f_et = f0_et * (2.0 ** (fret / 12.0))
            pct_dev = 100.0 * (f_meas - f_et) / f_et
            pct_se = 100.0 * f_se / f_et
            rows.append(dict(
                string=s_name,
                note=note,
                fret=fret,
                f_meas_Hz=f_meas,
                f_et_Hz=f_et,
                f_se_Hz=f_se,
                pct_dev=pct_dev,
                pct_se=pct_se,
            ))
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "guitar_intended_note_pct_dev.csv", index=False)
    return df


def style_journal_4x3(ax):
    ax.grid(False)
    ax.tick_params(
        axis="both", which="both", direction="in", top=True, right=True,
        length=4.5, width=1.0, labelsize=11.0, colors="#111111",
    )
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#111111")
        ax.spines[sp].set_linewidth(1.1)


def nice_ylim(lo, hi):
    lo_d = min(0.0, lo)
    hi_d = max(0.0, hi)
    span = max(hi_d - lo_d, 0.2)
    pad = 0.14 * span
    step = 0.2 if span > 0.6 else 0.1
    y0 = math.floor((lo_d - (pad if lo_d < 0 else 0.04 * span)) / step) * step
    y1 = math.ceil((hi_d + (pad if hi_d > 0 else 0.04 * span)) / step) * step
    ticks = np.round(np.arange(y0, y1 + step * 0.5, step), 2)
    return (y0, y1), ticks


def save_gif_and_cleanup(fig, stem, preview_name=None):
    problems = ps.audit(fig)
    png_path = FIGS / f"{stem}.png"
    fig.savefig(png_path, dpi=200, facecolor="white")
    if preview_name is not None:
        fig.savefig(PREVIEW_DIR / preview_name, dpi=150, facecolor="white")
    plt.close(fig)

    print(f"wrote {png_path.name} (temp) | audit issues: {len(problems)}")
    for prob in problems:
        print("  AUDIT:", prob)
    if problems:
        png_path.unlink(missing_ok=True)
        sys.exit(1)

    make_2d_sweep_gif(png_path, target_size=(960, 720))
    png_path.unlink()


def make_per_string(df):
    for idx, (_, s_name, note, _) in enumerate(STRINGS):
        sub = df[df["string"] == s_name].sort_values("fret")
        stem = f"sw7_intended_string{idx + 1}_{note}"

        fig, axes = ps.subplots(1, 1, width_mm=200, height_mm=150)
        ax = axes[0]
        style_journal_4x3(ax)
        fig.patch.set_facecolor("white")
        fig.subplots_adjust(left=0.125, right=0.965, bottom=0.14, top=0.84)
        fig.suptitle(
            f"Percent Deviation From Intended Note ({s_name}, {note})",
            fontsize=15.0, fontweight="bold", y=0.95,
        )
        fig.text(0.018, 0.018, "Code and Graphs by Smyan Reddy", fontsize=10.0, color="#444444", ha="left", va="bottom")

        ax.axhline(0.0, color="#222222", lw=1.0, zorder=2)
        ax.bar(
            sub["fret"], sub["pct_dev"],
            width=0.66, color=PAL6[idx], alpha=0.88,
            edgecolor="#222222", linewidth=0.8, zorder=3,
        )
        ax.errorbar(
            sub["fret"], sub["pct_dev"], yerr=sub["pct_se"],
            fmt="none", ecolor="#111111", elinewidth=1.2, capsize=2.5, zorder=4,
        )

        lo = float((sub["pct_dev"] - sub["pct_se"]).min())
        hi = float((sub["pct_dev"] + sub["pct_se"]).max())
        ylim, yticks = nice_ylim(lo, hi)
        ax.set_xlim(-0.6, 12.6)
        ax.set_xticks(list(range(0, 13)))
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_xlabel("Fret number", fontsize=12.5)
        ax.set_ylabel("Percent deviation from intended note (%)", fontsize=12.0)

        print(f"  {s_name:10s} ({note}): mean={sub['pct_dev'].mean():+.3f}%, SD={sub['pct_dev'].std(ddof=1):.3f}%, ylim={ylim}")
        preview = "preview_sw7_string6.png" if idx == 5 else None
        save_gif_and_cleanup(fig, stem, preview_name=preview)


def make_grouped(df):
    stem = "sw7_intended_all_strings"
    fig, axes = ps.subplots(1, 1, width_mm=200, height_mm=150)
    ax = axes[0]
    style_journal_4x3(ax)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.125, right=0.965, bottom=0.14, top=0.76)
    fig.suptitle(
        "Percent Deviation From Intended Note (All Strings)",
        fontsize=15.5, fontweight="bold", y=0.955,
    )
    fig.text(0.018, 0.018, "Code and Graphs by Smyan Reddy", fontsize=10.0, color="#444444", ha="left", va="bottom")

    ax.axhline(0.0, color="#222222", lw=1.0, zorder=2)
    bar_w = 0.13
    for idx, (_, s_name, note, _) in enumerate(STRINGS):
        sub = df[df["string"] == s_name].sort_values("fret")
        offset = (idx - 2.5) * bar_w
        ax.bar(
            sub["fret"] + offset, sub["pct_dev"],
            width=bar_w, color=PAL6[idx], alpha=0.88,
            edgecolor="#222222", linewidth=0.5,
            label=f"{s_name} ({note})", zorder=3,
        )
        ax.errorbar(
            sub["fret"] + offset, sub["pct_dev"], yerr=sub["pct_se"],
            fmt="none", ecolor="#111111", elinewidth=0.7, capsize=1.2, zorder=4,
        )

    ax.set_xlim(-0.6, 12.6)
    ax.set_xticks(list(range(0, 13)))
    ax.set_ylim(-0.55, 1.45)
    ax.set_yticks([-0.4, 0.0, 0.4, 0.8, 1.2])
    ax.set_xlabel("Fret number", fontsize=12.5)
    ax.set_ylabel("Percent deviation from intended note (%)", fontsize=12.0)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=3, columnspacing=1.2, handlelength=1.4,
        fontsize=10.2, frameon=False,
    )

    save_gif_and_cleanup(fig, stem, preview_name="preview_sw7_all_strings.png")


def make_base_freq_dev(df):
    stem = "sw8_base_freq_deviation"
    order = [s_name for _, s_name, _, _ in STRINGS]
    sub = df[df["fret"] == 0].copy()
    sub["ord"] = sub["string"].map({name: i for i, name in enumerate(order)})
    sub = sub.sort_values("ord").reset_index(drop=True)

    fig, axes = ps.subplots(1, 1, width_mm=200, height_mm=150)
    ax = axes[0]
    style_journal_4x3(ax)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.125, right=0.965, bottom=0.145, top=0.84)
    fig.suptitle(
        "Base Frequency Deviation by String",
        fontsize=16.0, fontweight="bold", y=0.95,
    )
    fig.text(0.018, 0.018, "Code and Graphs by Smyan Reddy", fontsize=10.0, color="#444444", ha="left", va="bottom")

    x = np.arange(1, 7)
    ax.axhline(0.0, color="#222222", lw=1.0, zorder=2)
    ax.bar(
        x, sub["pct_dev"],
        width=0.60, color=PAL6, alpha=0.88,
        edgecolor="#222222", linewidth=0.8, zorder=3,
    )
    ax.errorbar(
        x, sub["pct_dev"], yerr=sub["pct_se"],
        fmt="none", ecolor="#111111", elinewidth=1.3, capsize=3.0, zorder=4,
    )

    ax.set_xlim(0.4, 6.6)
    ax.set_xticks([1, 2, 3, 4, 5, 6])
    ax.set_xticklabels(["1st (E4)", "2nd (B3)", "3rd (G3)", "4th (D3)", "5th (A2)", "6th (E2)"], fontsize=10.5)
    ax.set_ylim(-0.28, 0.88)
    ax.set_yticks([-0.25, 0.00, 0.25, 0.50, 0.75])
    ax.set_xlabel("Guitar string", fontsize=12.5)
    ax.set_ylabel("Base frequency deviation (%)", fontsize=12.0)

    for _, row in sub.iterrows():
        print(f"  {row['string']:10s} ({row['note']}): f0_meas={row['f_meas_Hz']:.3f} Hz, f0_ET={row['f_et_Hz']:.3f} Hz, dev={row['pct_dev']:+.3f}% +/- {row['pct_se']:.3f}%")

    save_gif_and_cleanup(fig, stem, preview_name="preview_sw8_base_freq_deviation.png")


def main():
    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    df = load()
    print(f"Loaded {len(df)} rows across 6 strings (Frets 0-12).")
    make_per_string(df)
    make_grouped(df)
    make_base_freq_dev(df)


if __name__ == "__main__":
    main()
