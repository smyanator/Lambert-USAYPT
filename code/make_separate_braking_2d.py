"""
Separate standalone 2D 16:9 Braking Friction sweep GIFs with 2D elliptical
uncertainty bands:
  1. figures/friction_on_a_roll/fig2a_braking_friction_speed.gif
  2. figures/friction_on_a_roll/fig2b_braking_friction_pressure.gif
  3. figures/friction_on_a_roll/fig2c_braking_friction_surface.gif

Deletes temporary PNGs immediately (0 PNGs left in repo).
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
import pubstyle as ps

from animate_all_2d import make_2d_sweep_gif
from make_combined_braking_3d import FIGS, prepare_panels
from uncertainty_bands import draw_2d_uncertainty_band, standard_legend_handles

META = {
    "speed": dict(
        stem="fig2a_braking_friction_speed",
        title="Braking Friction: Linear Acceleration vs. Slip Ratio (Speed)",
        title_size=18.2,
        ncol=5,
        top=0.73,
    ),
    "pressure": dict(
        stem="fig2b_braking_friction_pressure",
        title="Braking Friction: Linear Acceleration vs. Slip Ratio (Tire Pressure)",
        title_size=18.0,
        ncol=5,
        top=0.73,
    ),
    "surface": dict(
        stem="fig2c_braking_friction_surface",
        title="Braking Friction: Linear Acceleration vs. Slip Ratio (Surface Condition)",
        title_size=17.5,
        ncol=3,
        top=0.70,
    ),
}


def style_journal_2d(ax):
    ax.grid(False)
    ax.tick_params(axis="both", which="both", direction="in", top=True, right=True,
                   length=5.0, width=1.05, labelsize=11.2, colors="#111111")
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#111111")
        ax.spines[sp].set_linewidth(1.1)


def make_one(sp):
    cfg = META[sp["kind"]]
    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig, axes = ps.subplots(1, 1, width_mm=240, height_mm=135)
    ax = axes[0]
    style_journal_2d(ax)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.095, right=0.97, bottom=0.145, top=cfg["top"])
    fig.suptitle(cfg["title"], fontsize=cfg["title_size"], fontweight="bold", y=0.96)
    fig.legend(
        handles=standard_legend_handles(),
        loc="upper center", bbox_to_anchor=(0.53, 0.895),
        ncol=3, columnspacing=2.0, handlelength=2.0, fontsize=10.6, frameon=False,
    )
    fig.text(0.015, 0.018, "Code and Graphs by Smyan Reddy", fontsize=10.0, color="#444444", ha="left", va="bottom")

    handles = []
    for it, sr in zip(sp["items"], sp["series"]):
        col, mk = sr["color"], sr["marker"]
        draw_2d_uncertainty_band(ax, sr["sg"], sr["zg"], sr["sig_s"], sr["sig_a"], col, alpha=0.045, y_min=0.0)
        ax.plot(sr["sg"], sr["zg"], color=col, lw=2.2, zorder=2)
        ax.plot(
            sr["s_b"], sr["a_b"], linestyle="none", marker=mk,
            mfc="white", mec=col, ms=5.8, mew=1.4, zorder=3,
        )
        if sp["kind"] == "surface":
            lbl = it["tick"]
        elif sp["kind"] == "speed":
            lbl = f"{it['tick']} rad/s"
        else:
            lbl = f"{it['tick']} psi"
        handles.append(
            mlines.Line2D([], [], color=col, lw=2.2, marker=mk, mfc="white", mec=col, ms=5.8, mew=1.4, label=lbl)
        )

    ax.set_xlim(*sp["xlim"])
    ax.set_xticks(sp["xticks"])
    ax.set_ylim(0, 4.2)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_xlabel("Slip ratio", fontsize=13.0)
    ax.set_ylabel(r"Linear acceleration ($m\,s^{-2}$)", fontsize=13.0)
    ax.legend(
        handles=handles,
        loc="lower center", bbox_to_anchor=(0.5, 1.02),
        ncol=cfg["ncol"], columnspacing=1.0, handlelength=1.5,
        fontsize=10.2, frameon=False,
    )

    problems = ps.audit(fig)
    png_path = FIGS / f"{cfg['stem']}.png"
    fig.savefig(png_path, dpi=200, facecolor="white")
    print(f"wrote {png_path.name} (temp) | audit issues: {len(problems)}")
    for prob in problems:
        print("  AUDIT:", prob)
    if problems:
        png_path.unlink(missing_ok=True)
        sys.exit(1)

    make_2d_sweep_gif(png_path)
    png_path.unlink()


def main():
    for sp in prepare_panels():
        make_one(sp)


if __name__ == "__main__":
    main()
