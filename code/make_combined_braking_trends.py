"""
Unified 3-panel braking friction figure (binned points + trendlines, no SD bars):
  figures/friction_on_a_roll/fig11_combined_braking_trends.png

Panels share the same Acceleration (m s^-2) y-axis so Surface, Pressure, and Speed
Burckhardt curves can be compared directly side by side.
Reads exact fitted parameters from data/friction_on_a_roll/burckhardt_fits_fig1_2_3.csv.
"""
import sys
from pathlib import Path

SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pubstyle as ps

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "friction_on_a_roll"
FIGS = HERE.parent / "figures" / "friction_on_a_roll"
FIGS.mkdir(parents=True, exist_ok=True)

PAL5 = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
MARK5 = ["o", "s", "^", "D", "v"]

SURFACES = [
    dict(cond="Grass (S4)",             label=r"$\mu_k=0.770$ Grass",     color="#0072B2", marker="o"),
    dict(cond="Concrete sidewalk (S2)", label=r"$\mu_k=0.766$ Concrete",  color="#E69F00", marker="s"),
    dict(cond="Gravel/Asphalt (S6)",    label=r"$\mu_k=0.665$ Gravel",    color="#000000", marker="P"),
    dict(cond="Turf (S5)",              label=r"$\mu_k=0.636$ Turf",      color="#009E73", marker="^"),
    dict(cond="Classroom floor (S3)",   label=r"$\mu_k=0.584$ Classroom", color="#CC79A7", marker="D"),
    dict(cond="School hallway (S1)",    label=r"$\mu_k=0.446$ Hallway",   color="#D55E00", marker="v"),
]

PRESSURES = [
    dict(cond="5 PSI",  label=r"$p_1$ 5 psi",  color=PAL5[0], marker=MARK5[0]),
    dict(cond="10 PSI", label=r"$p_2$ 10 psi", color=PAL5[1], marker=MARK5[1]),
    dict(cond="15 PSI", label=r"$p_3$ 15 psi", color=PAL5[2], marker=MARK5[2]),
    dict(cond="20 PSI", label=r"$p_4$ 20 psi", color=PAL5[3], marker=MARK5[3]),
    dict(cond="25 PSI", label=r"$p_5$ 25 psi", color=PAL5[4], marker=MARK5[4]),
]

SPEEDS = [
    dict(cond="<5 rad/s",      label=r"$v_1$ <5 $rad\,s^{-1}$",      color=PAL5[0], marker=MARK5[0]),
    dict(cond="5-6 rad/s",     label=r"$v_2$ 5–6 $rad\,s^{-1}$",     color=PAL5[1], marker=MARK5[1]),
    dict(cond="6-7 rad/s",     label=r"$v_3$ 6–7 $rad\,s^{-1}$",     color=PAL5[2], marker=MARK5[2]),
    dict(cond="7-7.5 rad/s",   label=r"$v_4$ 7–7.5 $rad\,s^{-1}$",   color=PAL5[3], marker=MARK5[3]),
    dict(cond="7.5-8.5 rad/s", label=r"$v_5$ 7.5–8.5 $rad\,s^{-1}$", color=PAL5[4], marker=MARK5[4]),
]


def burckhardt(s, A, B, C, s0):
    u = s - s0
    return A * (1.0 - np.exp(-B * u)) - C * u


def main():
    fits = pd.read_csv(DATA / "burckhardt_fits_fig1_2_3.csv")
    agg = pd.read_csv(DATA / "raw_aggregated_means.csv")
    dig = pd.read_csv(DATA / "digitized_braking_points.csv")
    s6_pts = dig[dig["condition"] == "Surface 6"].copy()

    def get_bins(kind, cond):
        if kind == "surface" and cond == "Gravel/Asphalt (S6)":
            bins = np.arange(-0.02, 0.12, 0.010)
            d = s6_pts.groupby(pd.cut(s6_pts["slip"], bins, include_lowest=True), observed=True)[["slip", "accel"]].mean().dropna()
            return d["slip"].to_numpy(), d["accel"].to_numpy()
        sub = agg[(agg["kind"] == kind) & (agg["condition"] == cond)].sort_values("slip")
        min_runs = min(2, int(sub["n_total_runs"].iloc[0])) if kind == "speed" else 2
        sub = sub[sub["n_runs_in_bin"] >= min_runs]
        return sub["slip"].to_numpy(), sub["accel"].to_numpy()

    ps.apply_style("poster")
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig, axes = ps.subplots(1, 3, width_mm=340, height_mm=135, sharey=True)

    panels = [
        dict(
            ax=axes[0], tag="A", kind="surface", fig_key="Figure 1 (Surface)",
            items=SURFACES, title="Varying Surfaces",
            xlim=(-0.02, 0.285), xticks=[0.00, 0.05, 0.10, 0.15, 0.20, 0.25], ncol=2,
        ),
        dict(
            ax=axes[1], tag="B", kind="pressure", fig_key="Figure 2 (Pressure)",
            items=PRESSURES, title="Varying Tire Pressure",
            xlim=(-0.035, 0.22), xticks=[0.00, 0.05, 0.10, 0.15, 0.20], ncol=2,
        ),
        dict(
            ax=axes[2], tag="C", kind="speed", fig_key="Figure 3 (Speed)",
            items=SPEEDS, title="Varying Initial Speed",
            xlim=(-0.015, 0.42), xticks=[0.0, 0.1, 0.2, 0.3, 0.4], ncol=2,
        ),
    ]

    for p in panels:
        ax = p["ax"]
        sub_fits = fits[fits["figure"] == p["fig_key"]].set_index("condition")
        for it in p["items"]:
            row = sub_fits.loc[it["cond"]]
            s_b, a_b = get_bins(p["kind"], it["cond"])
            ax.plot(
                s_b, a_b,
                marker=it["marker"], linestyle="none",
                mfc="white", mec=it["color"], ms=4.2, mew=1.1, zorder=2,
            )
            sg = np.linspace(float(s_b.min()), float(s_b.max()), 180)
            y = burckhardt(sg, float(row["A"]), float(row["B"]), float(row["C"]), float(row["s0"]))
            ax.plot(sg, y, color=it["color"], lw=2.2, ls="-", label=it["label"], zorder=3)

        ax.set_xlim(*p["xlim"])
        ax.set_xticks(p["xticks"])
        ax.set_ylim(0, 4.2)
        ax.set_yticks([0, 1, 2, 3, 4])
        ax.set_xlabel("Slip ratio")
        ax.legend(
            title=p["title"],
            loc="lower center", bbox_to_anchor=(0.5, 1.03),
            ncol=p["ncol"], columnspacing=0.8, handlelength=1.4,
            fontsize=10.5, title_fontsize=12.0, frameon=False,
        )

    axes[0].set_ylabel(r"Acceleration ($m\,s^{-2}$)")
    for ax, tag in zip(axes, ["A", "B", "C"]):
        ax.text(
            -0.02, 1.04, tag, transform=ax.transAxes,
            fontweight="bold", fontsize=14, va="bottom", ha="left",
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
