"""
Standing Waves: 6 separate HD 16:9 sweep-only animated GIFs (1 per guitar string)
for Guitar Fretting Percent Deviation across Frets 1-12:
  figures/standing_waves/sw4_string1_E4.gif
  figures/standing_waves/sw4_string2_B3.gif
  figures/standing_waves/sw4_string3_G3.gif
  figures/standing_waves/sw4_string4_D3.gif
  figures/standing_waves/sw4_string5_A2.gif
  figures/standing_waves/sw4_string6_E2.gif
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))
sys.path.insert(0, str(HERE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pubstyle as ps

from animate_all_2d import make_2d_sweep_gif
from make_sw_guitar_pct_dev import FIGS, MARK6, PAL6, STRINGS, load

NOTES = ["E4", "B3", "G3", "D3", "A2", "E2"]


def main():
    df = load()
    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False

    for idx, (_, s_name, s_lbl) in enumerate(STRINGS):
        sub = df[df["string"] == s_name].sort_values("fret")
        note = NOTES[idx]
        stem = f"sw4_string{idx + 1}_{note}"

        fig, axes = ps.subplots(1, 1, width_mm=200, height_mm=150)
        ax = axes[0]
        fig.patch.set_facecolor("white")
        fig.subplots_adjust(left=0.095, right=0.97, bottom=0.14, top=0.84)
        fig.suptitle(f"Guitar Fretting % Deviation {s_name}", fontsize=17.0, fontweight="bold", y=0.95)

        ax.axhline(0.0, color="#222222", lw=1.0, zorder=2)
        ax.grid(axis="y", color="#E5E5E5", lw=0.7, zorder=0)
        ax.bar(
            sub["fret"], sub["pct_dev"],
            width=0.66, color=PAL6[idx], alpha=0.88,
            edgecolor="#222222", linewidth=0.9,
            zorder=3,
        )
        ax.set_xlim(0.5, 12.5)
        ax.set_xticks(list(range(1, 13)))
        ax.set_ylim(-1.6, 1.8)
        ax.set_yticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
        ax.set_xlabel("Fret number")
        ax.set_ylabel("Percent deviation, % Dev. (%)")

        problems = ps.audit(fig)
        png_path = FIGS / f"{stem}.png"
        fig.savefig(png_path, dpi=200, facecolor="white")
        plt.close(fig)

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
