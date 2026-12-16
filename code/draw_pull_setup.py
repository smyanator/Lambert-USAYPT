"""
Draw a clean schematic diagram of the Vernier Go Direct Force & Acceleration (GDX-FOR)
horizontal pull test for measuring surface friction coefficients (mu_s, mu_k).

Outputs:
  figures/pull_test_setup.png  (300 dpi)
  figures/pull_test_setup.pdf  (vector)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

HERE = Path(__file__).resolve().parent
FIGS = HERE.parent / "figures"
FIGS.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10.5,
    "pdf.fonttype": 42,
})


def main():
    fig, (ax, ax_g) = plt.subplots(
        1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )
    fig.subplots_adjust(wspace=0.25)

    # ==========================================================
    # PANEL A: Simple Pull-Test Setup Schematic
    # ==========================================================
    ax.set_xlim(-0.5, 10.2)
    ax.set_ylim(-1.85, 4.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("1-Person Setup: Both Wheels Down, Front Brake Locked", fontsize=11.5, fontweight="bold", pad=8)

    # Ground surface
    ax.plot([-0.3, 9.9], [0, 0], color="#222222", lw=2.2)
    for xh in np.arange(-0.2, 9.9, 0.35):
        ax.plot([xh, xh - 0.22], [0, -0.25], color="#888888", lw=0.9)
    ax.text(4.8, -1.45, "Test Surface (Hallway / Concrete / Classroom / Grass / Turf / Asphalt)",
            ha="center", va="top", fontsize=9.2, color="#444444")

    # Both wheels resting on ground (y = R = 0.90)
    rw_x, rw_y, R = 1.4, 0.90, 0.90
    fw_x, fw_y = 4.5, 0.90

    # Wheels
    rear_wheel = patches.Circle((rw_x, rw_y), R, fill=False, ec="#666666", lw=3.0)
    front_wheel = patches.Circle((fw_x, fw_y), R, fill=False, ec="#1B9E77", lw=4.0)
    ax.add_patch(rear_wheel)
    ax.add_patch(front_wheel)
    ax.plot(rw_x, rw_y, "o", color="#444444", ms=5)
    ax.plot(fw_x, fw_y, "o", color="#1B9E77", ms=6, zorder=5)

    # Simple bicycle frame
    bb_x, bb_y = 2.8, 0.95         # bottom bracket
    st_x, st_y = 2.35, 2.35        # seat tube top
    ht_x, ht_y = 4.10, 2.35        # head tube top
    ax.plot([rw_x, bb_x, st_x, rw_x], [rw_y, bb_y, st_y, rw_y], color="#333333", lw=2.2)
    ax.plot([bb_x, ht_x, st_x], [bb_y, ht_y, st_y], color="#333333", lw=2.2)
    ax.plot([ht_x, fw_x], [ht_y, fw_y], color="#333333", lw=2.5)  # front fork
    # Seat & handlebars
    ax.plot([st_x - 0.3, st_x + 0.3], [st_y + 0.15, st_y + 0.15], color="#222222", lw=4.0, solid_capstyle="round")
    ax.plot([ht_x, ht_x + 0.15], [ht_y, ht_y + 0.35], color="#333333", lw=2.5)
    ax.plot([ht_x - 0.1, ht_x + 0.45], [ht_y + 0.35, ht_y + 0.35], color="#222222", lw=3.5, solid_capstyle="round")

    # Red callout on locked front brake lever
    ax.plot(ht_x + 0.38, ht_y + 0.25, "s", color="#D95F02", ms=7, zorder=6)
    ax.annotate("Zip-tie front\nbrake LOCKED", xy=(ht_x + 0.42, ht_y + 0.27),
                xytext=(5.45, 3.15), fontsize=9.5, fontweight="bold", color="#D95F02",
                arrowprops=dict(arrowstyle="->", color="#D95F02", lw=1.4))

    # One-hand light balance + free-rolling rear wheel
    ax.annotate("Left hand: light balance\nonly (no push/press)",
                xy=(ht_x + 0.05, ht_y + 0.38), xytext=(1.55, 3.25),
                fontsize=9.0, color="#333333",
                arrowprops=dict(arrowstyle="->", color="#555555", lw=1.2))
    ax.text(rw_x, -0.45, "Rear brake\nUNLOCKED\n(rolls freely)", ha="center", va="top",
            fontsize=8.0, color="#555555")

    # Hook Vernier GDX-FOR directly onto front rim/spoke at axle height (no string)
    hook_x = fw_x + R
    s_end = hook_x + 0.25
    ax.plot([hook_x, s_end], [fw_y, fw_y], color="#115E46", lw=2.4, zorder=4)
    ax.plot(hook_x, fw_y, "o", color="#115E46", ms=5, zorder=6)
    ax.annotate("Hook directly to\nrim / low spoke", xy=(hook_x + 0.05, fw_y + 0.06), xytext=(5.95, 1.95),
                ha="center", va="bottom", fontsize=8.6, color="#222222",
                arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0))

    # Vernier GDX-FOR sensor body
    sensor = patches.FancyBboxPatch(
        (s_end, fw_y - 0.34), 1.50, 0.68,
        boxstyle="round,pad=0.06", facecolor="#E8F3EE", edgecolor="#1B9E77", lw=2.0, zorder=5
    )
    ax.add_patch(sensor)
    ax.text(s_end + 0.75, fw_y, "Vernier\nGDX-FOR", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color="#115E46", zorder=6)
    ax.text(s_end + 0.75, -0.45, "(±50 N max, zero flat first)",
            ha="center", va="top", fontsize=8.2, color="#444444")

    # Horizontal Pull Arrow (Right hand)
    ax.annotate("", xy=(s_end + 2.95, fw_y), xytext=(s_end + 1.58, fw_y),
                arrowprops=dict(arrowstyle="-|>", color="#7570B3", lw=2.8, mutation_scale=16))
    ax.text(s_end + 2.25, fw_y + 0.42, "Right hand:\npull FLAT (0°)",
            ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#7570B3")

    # Force vectors at front tire contact patch
    # Normal load N (down)
    ax.annotate("", xy=(fw_x, 0.00), xytext=(fw_x, -0.62),
                arrowprops=dict(arrowstyle="<-", color="#1B9E77", lw=2.0))
    ax.text(fw_x - 0.15, -0.58, "N = m·g\n(~40–55 N)", fontsize=8.5, color="#1B9E77", fontweight="bold", va="center", ha="right")
    # Friction force f (left along ground)
    ax.annotate("", xy=(fw_x - 1.25, 0.07), xytext=(fw_x - 0.05, 0.07),
                arrowprops=dict(arrowstyle="-|>", color="#E7298A", lw=2.2))
    ax.text(fw_x - 0.72, 0.26, "f = μ·N", ha="center", fontsize=8.8, color="#E7298A", fontweight="bold")

    # ==========================================================
    # PANEL B: Example Vernier Graphical Analysis Trace
    # ==========================================================
    t = np.linspace(0, 5.0, 250)
    f_curve = np.zeros_like(t)
    # 0..0.5s slack, 0.5..2.3s smooth ramp to F_max=34N, drop to F_slide=26N (2.5..4.5s), then stop
    m1 = (t >= 0.5) & (t < 2.3)
    f_curve[m1] = 34.0 * ((t[m1] - 0.5) / 1.8) ** 1.15
    m2 = (t >= 2.3) & (t < 2.55)
    f_curve[m2] = 34.0 - 8.0 * (t[m2] - 2.3) / 0.25
    m3 = (t >= 2.55) & (t < 4.5)
    rng = np.random.default_rng(7)
    f_curve[m3] = 26.0 + rng.normal(0, 0.65, size=m3.sum())
    m4 = t >= 4.5
    f_curve[m4] = 26.0 * np.exp(-8.0 * (t[m4] - 4.5))

    ax_g.plot(t, f_curve, color="#1B9E77", lw=2.2)
    ax_g.axhline(50, color="#D95F02", ls="--", lw=1.3)
    ax_g.text(0.15, 51.2, "50 N sensor limit (don't exceed)", fontsize=8.5, color="#D95F02", fontweight="bold")

    # Highlight peak F_max
    ax_g.plot(2.3, 34.0, "o", color="#E7298A", ms=7, zorder=5)
    ax_g.annotate("Peak = F_max\n(μ_s = F_max / N)", xy=(2.3, 34.0), xytext=(0.45, 40.5),
                  fontsize=9.0, fontweight="bold", color="#E7298A",
                  arrowprops=dict(arrowstyle="->", color="#E7298A", lw=1.3))

    # Highlight sliding plateau F_slide
    ax_g.axvspan(2.65, 4.4, color="#7570B3", alpha=0.14)
    ax_g.annotate("Plateau mean = F_slide\n(μ_k = F_slide / N)", xy=(3.50, 25.5), xytext=(1.65, 10.5),
                  fontsize=8.8, fontweight="bold", color="#7570B3",
                  arrowprops=dict(arrowstyle="->", color="#7570B3", lw=1.3))

    ax_g.set_xlim(0, 5.0)
    ax_g.set_ylim(0, 56)
    ax_g.set_xlabel("Time (s)", fontsize=11)
    ax_g.set_ylabel("Force (N)", fontsize=11)
    ax_g.set_title("What You Read in Graphical Analysis", fontsize=11.5, fontweight="bold", pad=8)
    ax_g.tick_params(direction="in", top=True, right=True)

    fig.savefig(FIGS / "pull_test_setup.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGS / "pull_test_setup.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote pull_test_setup.png and pull_test_setup.pdf")


if __name__ == "__main__":
    main()
