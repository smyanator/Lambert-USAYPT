"""
Unified 3D ribbon/waterfall figures for all three Braking Friction experiments:
  figures/friction_on_a_roll/fig13_pressure_3d.png
  figures/friction_on_a_roll/fig16_surface_3d.png
  figures/friction_on_a_roll/fig17_speed_3d.png

Reads exact fitted Burckhardt parameters from
  data/friction_on_a_roll/burckhardt_fits_fig1_2_3.csv
and binned points from
  data/friction_on_a_roll/raw_aggregated_means.csv
  (+ data/friction_on_a_roll/digitized_braking_points.csv for S6 Gravel/Asphalt).
"""
import sys
from pathlib import Path

SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd
import pubstyle as ps

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "friction_on_a_roll"
FIGS = HERE.parent / "figures" / "friction_on_a_roll"
FIGS.mkdir(parents=True, exist_ok=True)

PAL5 = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
MARK5 = ["o", "s", "^", "D", "v"]

PRESSURES = [
    dict(cond="5 PSI",  y=5.0,  tick="5",  color=PAL5[0], marker=MARK5[0]),
    dict(cond="10 PSI", y=10.0, tick="10", color=PAL5[1], marker=MARK5[1]),
    dict(cond="15 PSI", y=15.0, tick="15", color=PAL5[2], marker=MARK5[2]),
    dict(cond="20 PSI", y=20.0, tick="20", color=PAL5[3], marker=MARK5[3]),
    dict(cond="25 PSI", y=25.0, tick="25", color=PAL5[4], marker=MARK5[4]),
]

# Ordered by increasing mu_k so Concrete (0.766) and Grass (0.770) are spaced cleanly
SURFACES = [
    dict(cond="School hallway (S1)",    y=0.0, tick="Hallway (0.446)",   color="#D55E00", marker="v"),
    dict(cond="Classroom floor (S3)",   y=1.0, tick="Classroom (0.584)", color="#CC79A7", marker="D"),
    dict(cond="Turf (S5)",              y=2.0, tick="Turf (0.636)",      color="#009E73", marker="^"),
    dict(cond="Gravel/Asphalt (S6)",    y=3.0, tick="Gravel (0.665)",    color="#000000", marker="P"),
    dict(cond="Concrete sidewalk (S2)", y=4.0, tick="Concrete (0.766)",  color="#E69F00", marker="s"),
    dict(cond="Grass (S4)",             y=5.0, tick="Grass (0.770)",     color="#0072B2", marker="o"),
]

SPEEDS = [
    dict(cond="<5 rad/s",      y=0.0, tick="<5",      color=PAL5[0], marker=MARK5[0]),
    dict(cond="5-6 rad/s",     y=1.0, tick="5–6",     color=PAL5[1], marker=MARK5[1]),
    dict(cond="6-7 rad/s",     y=2.0, tick="6–7",     color=PAL5[2], marker=MARK5[2]),
    dict(cond="7-7.5 rad/s",   y=3.0, tick="7–7.5",   color=PAL5[3], marker=MARK5[3]),
    dict(cond="7.5-8.5 rad/s", y=4.0, tick="7.5–8.5", color=PAL5[4], marker=MARK5[4]),
]


def burckhardt(s, A, B, C, s0):
    u = s - s0
    return A * (1.0 - np.exp(-B * u)) - C * u


def get_bins(kind, cond, agg, s6_pts):
    if kind == "surface" and cond == "Gravel/Asphalt (S6)":
        bins = np.arange(-0.02, 0.12, 0.010)
        d = s6_pts.groupby(pd.cut(s6_pts["slip"], bins, include_lowest=True), observed=True)[["slip", "accel"]].mean().dropna()
        return d["slip"].to_numpy(), d["accel"].to_numpy()
    sub = agg[(agg["kind"] == kind) & (agg["condition"] == cond)].sort_values("slip")
    min_runs = min(2, int(sub["n_total_runs"].iloc[0])) if kind == "speed" else 2
    sub = sub[sub["n_runs_in_bin"] >= min_runs]
    return sub["slip"].to_numpy(), sub["accel"].to_numpy()


def build_3d_waterfall(
    stem, title, items, kind, fig_key, fits, agg, s6_pts,
    xlim, xticks, ylim, ylabel, zlim, zticks,
    ylabelpad=8, ytick_ha="left", ytick_size=10.5, elev=22, azim=-52,
):
    sub_fits = fits[fits["figure"] == fig_key].set_index("condition")

    ps.apply_style("poster")
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig = plt.figure(figsize=(195 / 25.4, 150 / 25.4))
    ax = fig.add_subplot(111, projection="3d")

    for it in items:
        c = it["cond"]
        yv = float(it["y"])
        col = it["color"]

        s_b, a_b = get_bins(kind, c, agg, s6_pts)
        row = sub_fits.loc[c]
        sg = np.linspace(float(s_b.min()), float(s_b.max()), 150)
        yg = np.full_like(sg, yv)
        zg = burckhardt(sg, float(row["A"]), float(row["B"]), float(row["C"]), float(row["s0"]))

        verts = (
            [(sg[0], yv, 0.0)]
            + list(zip(sg, yg, zg))
            + [(sg[-1], yv, 0.0)]
        )
        poly = Poly3DCollection([verts], facecolors=col, edgecolors="none", alpha=0.14)
        ax.add_collection3d(poly)

        ax.plot(sg, yg, zg, color=col, lw=2.4, zorder=4)
        ax.plot(
            s_b, np.full_like(s_b, yv), a_b,
            linestyle="none", marker=it["marker"],
            mfc="white", mec=col, ms=4.5, mew=1.2, zorder=5,
        )

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = True
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 1.0))
        axis.pane.set_edgecolor("#CCCCCC")
        axis._axinfo["grid"]["color"] = (0.85, 0.85, 0.85, 1.0)
        axis._axinfo["grid"]["linewidth"] = 0.7

    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_ylim(*ylim)
    ax.set_yticks([it["y"] for it in items])
    ax.set_yticklabels([it["tick"] for it in items], fontsize=ytick_size, ha=ytick_ha, va="center")
    ax.set_zlim(*zlim)
    ax.set_zticks(zticks)

    ax.set_xlabel("Slip ratio", labelpad=8)
    ax.set_ylabel(ylabel, labelpad=ylabelpad)
    ax.set_zlabel(r"Acceleration ($m\,s^{-2}$)", labelpad=8)
    ax.set_title(title, pad=10)

    ax.view_init(elev=elev, azim=azim)
    out = FIGS / f"{stem}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.22, facecolor="white")
    plt.close(fig)
    print(f"wrote {out.name}")


def main():
    fits = pd.read_csv(DATA / "burckhardt_fits_fig1_2_3.csv")
    agg = pd.read_csv(DATA / "raw_aggregated_means.csv")
    dig = pd.read_csv(DATA / "digitized_braking_points.csv")
    s6_pts = dig[dig["condition"] == "Surface 6"].copy()

    build_3d_waterfall(
        stem="fig13_pressure_3d",
        title="Linear Acceleration vs. Slip Ratio and Tire Pressure",
        items=PRESSURES, kind="pressure", fig_key="Figure 2 (Pressure)",
        fits=fits, agg=agg, s6_pts=s6_pts,
        xlim=(-0.035, 0.22), xticks=[0.00, 0.05, 0.10, 0.15, 0.20],
        ylim=(3.0, 27.0), ylabel="Tire pressure (psi)",
        zlim=(0, 3.5), zticks=[0, 1, 2, 3],
        ylabelpad=8, ytick_ha="center", ytick_size=10.5,
    )

    build_3d_waterfall(
        stem="fig16_surface_3d",
        title="Linear Acceleration vs. Slip Ratio and Surface Condition",
        items=SURFACES, kind="surface", fig_key="Figure 1 (Surface)",
        fits=fits, agg=agg, s6_pts=s6_pts,
        xlim=(-0.02, 0.285), xticks=[0.00, 0.05, 0.10, 0.15, 0.20, 0.25],
        ylim=(-0.4, 5.4), ylabel=r"Surface condition ($\mu_k$)",
        zlim=(0, 3.6), zticks=[0, 1, 2, 3],
        ylabelpad=22, ytick_ha="left", ytick_size=9.0,
    )

    build_3d_waterfall(
        stem="fig17_speed_3d",
        title="Linear Acceleration vs. Slip Ratio and Initial Speed",
        items=SPEEDS, kind="speed", fig_key="Figure 3 (Speed)",
        fits=fits, agg=agg, s6_pts=s6_pts,
        xlim=(-0.015, 0.42), xticks=[0.0, 0.1, 0.2, 0.3, 0.4],
        ylim=(-0.4, 4.4), ylabel=r"Initial speed ($rad\,s^{-1}$)",
        zlim=(0, 4.4), zticks=[0, 1, 2, 3, 4],
        ylabelpad=12, ytick_ha="left", ytick_size=10.0,
    )


if __name__ == "__main__":
    main()
