"""
Single-panel superimposed braking friction trendline figure (trendlines only,
no individual points or SD bars):
  figures/friction_on_a_roll/fig11_combined_braking_trends.png

All 16 fitted Burckhardt curves (6 Surfaces, 5 Pressures, 5 Speeds) superimposed
on one Slip Ratio vs. Acceleration panel, distinguished by color family + linestyle:
  - Blue solid:       Varying Surfaces (light -> dark = low -> high mu_k)
  - Orange dashed:    Varying Tire Pressure (light -> dark = 5 -> 25 psi)
  - Green dash-dot:   Varying Initial Speed (light -> dark = <5 -> 7.5-8.5 rad s^-1)
"""
import sys
from pathlib import Path

SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import numpy as np
import pandas as pd
import pubstyle as ps

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "friction_on_a_roll"
FIGS = HERE.parent / "figures" / "friction_on_a_roll"
FIGS.mkdir(parents=True, exist_ok=True)

# Ordered low -> high parameter value so shade runs light -> dark within each family
SURFACES = [
    "School hallway (S1)",    # mu_k = 0.446
    "Classroom floor (S3)",   # mu_k = 0.584
    "Turf (S5)",              # mu_k = 0.636
    "Gravel/Asphalt (S6)",    # mu_k = 0.665
    "Concrete sidewalk (S2)", # mu_k = 0.766
    "Grass (S4)",             # mu_k = 0.770
]
BLUE_SHADES = ["#9ECAE1", "#6BAED6", "#4292C6", "#2171B5", "#08519C", "#08306B"]

PRESSURES = ["5 PSI", "10 PSI", "15 PSI", "20 PSI", "25 PSI"]
ORANGE_SHADES = ["#FDAE6B", "#FD8D3C", "#F16913", "#D94801", "#8C2D04"]

SPEEDS = ["<5 rad/s", "5-6 rad/s", "6-7 rad/s", "7-7.5 rad/s", "7.5-8.5 rad/s"]
GREEN_SHADES = ["#A1D99B", "#74C476", "#41AB5D", "#238B45", "#005A32"]


def burckhardt(s, A, B, C, s0):
    u = s - s0
    return A * (1.0 - np.exp(-B * u)) - C * u


def main():
    fits = pd.read_csv(DATA / "burckhardt_fits_fig1_2_3.csv")
    agg = pd.read_csv(DATA / "raw_aggregated_means.csv")
    dig = pd.read_csv(DATA / "digitized_braking_points.csv")
    s6_pts = dig[dig["condition"] == "Surface 6"].copy()

    def get_slip_range(kind, cond):
        if kind == "surface" and cond == "Gravel/Asphalt (S6)":
            bins = np.arange(-0.02, 0.12, 0.010)
            d = s6_pts.groupby(pd.cut(s6_pts["slip"], bins, include_lowest=True), observed=True)[["slip", "accel"]].mean().dropna()
            return float(d["slip"].min()), float(d["slip"].max())
        sub = agg[(agg["kind"] == kind) & (agg["condition"] == cond)].sort_values("slip")
        min_runs = min(2, int(sub["n_total_runs"].iloc[0])) if kind == "speed" else 2
        sub = sub[sub["n_runs_in_bin"] >= min_runs]
        return float(sub["slip"].min()), float(sub["slip"].max())

    ps.apply_style("poster")
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig, axes = ps.subplots(1, 1, width_mm=210, height_mm=140)
    ax = axes[0]

    families = [
        ("surface",  "Figure 1 (Surface)",  SURFACES,  BLUE_SHADES,   "-",  2.0),
        ("pressure", "Figure 2 (Pressure)", PRESSURES, ORANGE_SHADES, "--", 1.9),
        ("speed",    "Figure 3 (Speed)",    SPEEDS,    GREEN_SHADES,  "-.", 1.9),
    ]

    for kind, fig_key, conds, shades, ls, lw in families:
        sub_fits = fits[fits["figure"] == fig_key].set_index("condition")
        for cond, col in zip(conds, shades):
            row = sub_fits.loc[cond]
            s_min, s_max = get_slip_range(kind, cond)
            sg = np.linspace(s_min, s_max, 200)
            y = burckhardt(sg, float(row["A"]), float(row["B"]), float(row["C"]), float(row["s0"]))
            ax.plot(sg, y, color=col, ls=ls, lw=lw, alpha=0.92)

    handles = [
        mlines.Line2D([], [], color="#08519C", ls="-",  lw=2.2, label=r"Surfaces ($\mu_k$: 0.446–0.770)"),
        mlines.Line2D([], [], color="#D94801", ls="--", lw=2.2, label="Pressure (5–25 psi)"),
        mlines.Line2D([], [], color="#238B45", ls="-.", lw=2.2, label=r"Speed (<5–8.5 $rad\,s^{-1}$)"),
    ]

    ax.set_xlim(-0.035, 0.415)
    ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax.set_ylim(0, 4.15)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_xlabel("Slip ratio")
    ax.set_ylabel(r"Acceleration ($m\,s^{-2}$)")
    ax.legend(
        handles=handles,
        title="Linear Acceleration vs. Slip Ratio | Surface, Pressure, and Speed",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=3, columnspacing=1.0, handlelength=2.0,
        fontsize=10.2, title_fontsize=12.0, frameon=False,
    )

    problems = ps.audit(fig)
    paths = ps.save(fig, FIGS / "fig11_combined_braking_trends", formats=("png",))
    print(f"wrote {', '.join(p.name for p in paths)} | audit issues: {len(problems)}")
    for prob in problems:
        print("  AUDIT:", prob)
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
