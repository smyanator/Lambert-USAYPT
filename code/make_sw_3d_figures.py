"""
Static 3D PNGs (300 dpi) for the 3-variable Standing Waves datasets:
  figures/standing_waves/sw1_mass_3d.png
  figures/standing_waves/sw3_inv_length_3d.png
  figures/standing_waves/sw4_guitar_pct_dev_3d.png

Animations are generated centrally by code/animate_all_3d.py.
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
DATA = HERE.parent / "data" / "standing_waves"
FIGS = HERE.parent / "figures" / "standing_waves"
FIGS.mkdir(parents=True, exist_ok=True)

PAL6 = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#000000"]
MARK6 = ["o", "s", "^", "D", "v", "P"]


def style_3d_axes(ax):
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = True
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 1.0))
        axis.pane.set_edgecolor("#CCCCCC")
        axis._axinfo["grid"]["color"] = (0.85, 0.85, 0.85, 1.0)
        axis._axinfo["grid"]["linewidth"] = 0.7


def build_static(
    stem, title, series,
    xlim, xticks, xlabel,
    ylim, yticks, yticklabels, ylabel,
    zlim, zticks, zlabel,
    ylabelpad=12, ytick_size=10.0, ytick_ha="left", elev=22.0, azim=-52.0,
):
    ps.apply_style("poster")
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig = plt.figure(figsize=(195 / 25.4, 150 / 25.4))
    ax = fig.add_subplot(111, projection="3d")
    style_3d_axes(ax)

    for sr in series:
        xg, zg, yv, col = sr["xg"], sr["zg"], sr["y"], sr["color"]
        yg = np.full_like(xg, yv)
        verts = [(xg[0], yv, 0.0)] + list(zip(xg, yg, zg)) + [(xg[-1], yv, 0.0)]
        ax.add_collection3d(Poly3DCollection([verts], facecolors=col, edgecolors="none", alpha=0.14))
        ax.plot(xg, yg, zg, color=col, lw=2.3, zorder=4)
        ax.plot(
            sr["x_p"], np.full_like(sr["x_p"], yv), sr["z_p"],
            linestyle="none", marker=sr["marker"],
            mfc="white", mec=col, ms=4.5, mew=1.2, zorder=5,
        )

    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels, fontsize=ytick_size, ha=ytick_ha, va="center")
    ax.set_zlim(*zlim)
    ax.set_zticks(zticks)

    ax.set_xlabel(xlabel, labelpad=8)
    ax.set_ylabel(ylabel, labelpad=ylabelpad)
    ax.set_zlabel(zlabel, labelpad=8)
    ax.set_title(title, pad=10)
    ax.view_init(elev=elev, azim=azim)

    png_out = FIGS / f"{stem}.png"
    fig.savefig(png_out, dpi=300, bbox_inches="tight", pad_inches=0.22, facecolor="white")
    plt.close(fig)
    print(f"wrote {png_out.name}")


def main():
    # SW1: Mass vs. Base Frequency & Trial Set
    df1 = pd.read_csv(DATA / "mass_vs_base_freq.csv")
    sets = ["Set 1", "Set 2", "Set 3"]
    s1 = []
    for i, sname in enumerate(sets):
        d = df1[df1["set"] == sname].sort_values("mass_g")
        m, f = d["mass_g"].to_numpy(dtype=float), d["base_freq_Hz"].to_numpy(dtype=float)
        k = float(np.sum(np.sqrt(m) * f) / np.sum(m))
        xg = np.linspace(float(m.min()), float(m.max()), 150)
        s1.append(dict(y=float(i), color=PAL6[i], marker=MARK6[i], x_p=m, z_p=f, xg=xg, zg=k * np.sqrt(xg)))
    build_static(
        "sw1_mass_3d", "Standing Waves: Base Frequency vs. Mass and Trial Set", s1,
        (16, 105), [20, 40, 60, 80, 100], r"Mass ($g$)",
        (-0.4, 2.4), [0, 1, 2], sets, "Trial set",
        (0, 18.5), [0, 5, 10, 15], "Base frequency (Hz)",
    )

    # SW3: Inverse Length vs. Frequency & Harmonic
    df3 = pd.read_csv(DATA / "inv_length_vs_freq.csv")
    harms = [2, 3, 4]
    s3 = []
    for i, h in enumerate(harms):
        d = df3[df3["harmonic"] == h].sort_values("inv_length_m")
        x, f = d["inv_length_m"].to_numpy(dtype=float), d["freq_Hz"].to_numpy(dtype=float)
        a, b = np.polyfit(x, f, 1)
        xg = np.linspace(float(x.min()), float(x.max()), 150)
        s3.append(dict(y=float(i), color=PAL6[i], marker=MARK6[i], x_p=x, z_p=f, xg=xg, zg=a * xg + b))
    build_static(
        "sw3_inv_length_3d", "Standing Waves: Frequency vs. Inverse Length and Harmonic", s3,
        (0.54, 0.85), [0.55, 0.65, 0.75, 0.85], r"Inverse length ($m^{-1}$)",
        (-0.4, 2.4), [0, 1, 2], [r"$n=2$", r"$n=3$", r"$n=4$"], "Harmonic",
        (0, 80), [0, 20, 40, 60, 80], "Frequency (Hz)",
        ytick_size=10.5,
    )

    # SW4: Guitar % Deviation vs. Fret & String
    df4 = pd.read_csv(DATA / "guitar_pct_dev.csv")
    labels = ["1st (E4)", "2nd (B3)", "3rd (G3)", "4th (D3)", "5th (A2)", "6th (E2)"]
    s4 = []
    for i, lab in enumerate(labels):
        d = df4[df4["string_label"] == lab].sort_values("fret")
        x, z = d["fret"].to_numpy(dtype=float), d["pct_dev"].to_numpy(dtype=float)
        xg = np.linspace(float(x.min()), float(x.max()), 150)
        s4.append(dict(y=float(i), color=PAL6[i], marker=MARK6[i], x_p=x, z_p=z, xg=xg, zg=np.interp(xg, x, z)))
    build_static(
        "sw4_guitar_pct_dev_3d", "Standing Waves: Pitch Deviation vs. Fret Number and String", s4,
        (0.6, 12.4), [1, 3, 5, 7, 9, 12], "Fret number",
        (-0.4, 5.4), list(range(6)), labels, "Guitar string",
        (-4.2, 4.2), [-4, -2, 0, 2, 4], r"Deviation ($\%$)",
        ylabelpad=18, ytick_size=9.2, elev=24.0,
    )


if __name__ == "__main__":
    main()
