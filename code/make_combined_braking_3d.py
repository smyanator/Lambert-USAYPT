"""
Combined 1x3 3D Braking Friction figure (Speed | Surface | Pressure):
  figures/friction_on_a_roll/fig11_combined_braking_3d.gif  (1 sweep+spin intro + 4 slow turntable-and-stop turns, ~115 s loop)
"""
import sys
from pathlib import Path

SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd
from PIL import Image
import pubstyle as ps

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "friction_on_a_roll"
FIGS = HERE.parent / "figures" / "friction_on_a_roll"
FIGS.mkdir(parents=True, exist_ok=True)

PAL5 = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
MARK5 = ["o", "s", "^", "D", "v"]

SURFACES = [
    dict(cond="School hallway (S1)",    y=0.446, tick="Hallway",   mu="0.446", color="#D55E00", marker="v"),
    dict(cond="Classroom floor (S3)",   y=0.584, tick="Classroom", mu="0.584", color="#CC79A7", marker="D"),
    dict(cond="Turf (S5)",              y=0.636, tick="Turf",      mu="0.636", color="#009E73", marker="^"),
    dict(cond="Gravel/Asphalt (S6)",    y=0.665, tick="Gravel",    mu="0.665", color="#000000", marker="P"),
    dict(cond="Concrete sidewalk (S2)", y=0.766, tick="Concrete",  mu="0.766", color="#E69F00", marker="s"),
    dict(cond="Grass (S4)",             y=0.770, tick="Grass",     mu="0.770", color="#0072B2", marker="o"),
]

PRESSURES = [
    dict(cond="5 PSI",  y=5.0,  tick="5",  color=PAL5[0], marker=MARK5[0]),
    dict(cond="10 PSI", y=10.0, tick="10", color=PAL5[1], marker=MARK5[1]),
    dict(cond="15 PSI", y=15.0, tick="15", color=PAL5[2], marker=MARK5[2]),
    dict(cond="20 PSI", y=20.0, tick="20", color=PAL5[3], marker=MARK5[3]),
    dict(cond="25 PSI", y=25.0, tick="25", color=PAL5[4], marker=MARK5[4]),
]

SPEEDS = [
    dict(cond="<5 rad/s",      y=4.084, tick="4.08", color=PAL5[0], marker=MARK5[0]),
    dict(cond="5-6 rad/s",     y=5.034, tick="5.03", color=PAL5[1], marker=MARK5[1]),
    dict(cond="6-7 rad/s",     y=5.964, tick="5.96", color=PAL5[2], marker=MARK5[2]),
    dict(cond="7-7.5 rad/s",   y=7.192, tick="7.19", color=PAL5[3], marker=MARK5[3]),
    dict(cond="7.5-8.5 rad/s", y=7.765, tick="7.77", color=PAL5[4], marker=MARK5[4]),
]

INCLUDE_SURFACE = True

DURATION_MS = 130
N_FRAMES_TURN = 160
FINAL_HOLD_MS = 2500
N_EXTRA_TURNS = 4
GIF_DPI = 80
GIF_COLORS = 128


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


def style_3d_axes(ax):
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = True
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 1.0))
        axis.pane.set_edgecolor("#CCCCCC")
        axis._axinfo["grid"]["color"] = (0.85, 0.85, 0.85, 1.0)
        axis._axinfo["grid"]["linewidth"] = 0.6


def prepare_panels():
    fits = pd.read_csv(DATA / "burckhardt_fits_fig1_2_3.csv")
    agg = pd.read_csv(DATA / "raw_aggregated_means.csv")
    dig = pd.read_csv(DATA / "digitized_braking_points.csv")
    s6_pts = dig[dig["condition"] == "Surface 6"].copy()

    specs = [
        dict(
            tag="A", title="Speed", kind="speed", fig_key="Figure 3 (Speed)", items=SPEEDS,
            xlim=(-0.015, 0.42), xticks=[0.0, 0.2, 0.4], ylim=(3.6, 8.3),
            yticks=[4, 5, 6, 7, 8],
            yticklabels=["4", "5", "6", "7", "8"],
            ylabel=r"Speed ($rad\,s^{-1}$)", zlim=(0, 4.2), zticks=[0, 1, 2, 3, 4],
            s_start=0.000, s_end=0.405, ylabelpad=8, ytick_size=8.5,
        ),
    ]
    if INCLUDE_SURFACE:
        specs.append(dict(
            tag="B", title="Surface", kind="surface", fig_key="Figure 1 (Surface)", items=SURFACES,
            xlim=(-0.02, 0.285), xticks=[0.00, 0.10, 0.20], ylim=(0.40, 0.82),
            yticks=[0.4, 0.5, 0.6, 0.7, 0.8],
            yticklabels=["0.4", "0.5", "0.6", "0.7", "0.8"],
            ylabel=r"Friction coefficient ($\mu_k$)", zlim=(0, 4.2), zticks=[0, 1, 2, 3, 4],
            s_start=-0.015, s_end=0.270, ylabelpad=8, ytick_size=8.5,
        ))
    specs.append(dict(
        tag="C" if INCLUDE_SURFACE else "B", title="Pressure", kind="pressure", fig_key="Figure 2 (Pressure)", items=PRESSURES,
        xlim=(-0.035, 0.22), xticks=[0.00, 0.10, 0.20], ylim=(3.0, 27.0),
        ylabel="Pressure (psi)", zlim=(0, 4.2), zticks=[0, 1, 2, 3, 4],
        s_start=-0.025, s_end=0.210, ylabelpad=6, ytick_size=9.0,
    ))

    for sp in specs:
        sub_fits = fits[fits["figure"] == sp["fig_key"]].set_index("condition")
        series = []
        for it in sp["items"]:
            s_b, a_b = get_bins(sp["kind"], it["cond"], agg, s6_pts)
            row = sub_fits.loc[it["cond"]]
            sg = np.linspace(float(s_b.min()), float(s_b.max()), 150)
            zg = burckhardt(sg, float(row["A"]), float(row["B"]), float(row["C"]), float(row["s0"]))
            series.append(dict(
                y=float(it["y"]), color=it["color"], marker=it["marker"],
                s_b=s_b, a_b=a_b, sg=sg, zg=zg,
            ))
        sp["series"] = series
    return specs


def build_figure(specs, dpi):
    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    n_panels = len(specs)
    if n_panels == 2:
        fig = plt.figure(figsize=(245 / 25.4, 150 / 25.4), dpi=dpi, facecolor="white")
        fig.subplots_adjust(left=0.02, right=0.92, bottom=0.04, top=0.82, wspace=0.08)
    else:
        fig = plt.figure(figsize=(340 / 25.4, 160 / 25.4), dpi=dpi, facecolor="white")
        fig.subplots_adjust(left=0.015, right=0.945, bottom=0.06, top=0.74, wspace=0.06)
        fig.suptitle("B.F: Linear Acceleration vs. Slip Ratio", fontsize=15.0, fontweight="bold", y=0.975)
        fig.text(0.012, 0.012, "Code and Graphs by Smyan Reddy", fontsize=10.0, color="#444444", ha="left", va="bottom")

    axes = []
    for idx, sp in enumerate(specs):
        ax = fig.add_subplot(1, n_panels, idx + 1, projection="3d")
        style_3d_axes(ax)
        ax.set_xlim(*sp["xlim"])
        ax.set_xticks(sp["xticks"])
        ax.tick_params(axis="x", labelsize=9.0, pad=1)
        ax.set_ylim(*sp["ylim"])
        ax.set_yticks(sp.get("yticks", [it["y"] for it in sp["items"]]))
        ax.set_yticklabels(sp.get("yticklabels", [it["tick"] for it in sp["items"]]), fontsize=sp["ytick_size"], va="center")
        ax.tick_params(axis="y", pad=1)
        ax.set_zlim(*sp["zlim"])
        ax.set_zticks(sp["zticks"])
        ax.tick_params(axis="z", labelsize=9.0, pad=2)

        ax.set_xlabel("Slip ratio", labelpad=4, fontsize=10.5)
        ax.set_ylabel(sp["ylabel"], labelpad=sp["ylabelpad"], fontsize=10.5)
        if idx == n_panels - 1:
            ax.set_zlabel(r"Acceleration ($m\,s^{-2}$)", labelpad=4, fontsize=10.5)

        handles = []
        for it in sp["items"]:
            if sp["kind"] == "pressure":
                lbl = f"{it['tick']} psi"
            elif sp["kind"] == "surface":
                lbl = f"{it['tick']} ({it['mu']})"
            elif sp["kind"] == "speed":
                lbl = f"{it['tick']} rad/s"
            else:
                lbl = it["tick"]
            handles.append(mlines.Line2D(
                [], [], color=it["color"], lw=2.0,
                marker=it["marker"], mfc="white", mec=it["color"],
                ms=4.5, mew=1.1, label=lbl,
            ))
        ax.set_title(sp["title"], fontsize=12.5, fontweight="bold", y=1.20 if n_panels == 2 else 1.24, pad=2)
        if sp["kind"] == "surface":
            ax.legend(
                handles=handles,
                loc="lower center", bbox_to_anchor=(0.5, 0.96),
                ncol=2, columnspacing=0.8, handlelength=1.4,
                fontsize=8.3, frameon=False,
            )
        elif sp["kind"] == "speed":
            ax.legend(
                handles=handles,
                loc="lower center", bbox_to_anchor=(0.5, 0.99),
                ncol=3, columnspacing=0.7, handlelength=1.3,
                fontsize=8.2, frameon=False,
            )
        else:
            ax.legend(
                handles=handles,
                loc="lower center", bbox_to_anchor=(0.5, 0.99),
                ncol=3, columnspacing=0.9, handlelength=1.4,
                fontsize=8.8, frameon=False,
            )
        axes.append(ax)

    return fig, axes


def draw_panel(ax, series, s_cutoff=None):
    artists = []
    for sr in series:
        sg, zg, yv, col = sr["sg"], sr["zg"], sr["y"], sr["color"]
        if s_cutoff is not None:
            m_c = sg <= s_cutoff
            if np.count_nonzero(m_c) < 2:
                continue
            sg_d, zg_d = sg[m_c], zg[m_c]
            m_b = sr["s_b"] <= s_cutoff
            sb_d, ab_d = sr["s_b"][m_b], sr["a_b"][m_b]
        else:
            sg_d, zg_d = sg, zg
            sb_d, ab_d = sr["s_b"], sr["a_b"]

        yg_d = np.full_like(sg_d, yv)
        verts = [(sg_d[0], yv, 0.0)] + list(zip(sg_d, yg_d, zg_d)) + [(sg_d[-1], yv, 0.0)]
        poly = Poly3DCollection([verts], facecolors=col, edgecolors="none", alpha=0.14)
        ax.add_collection3d(poly)
        artists.append(poly)

        ln, = ax.plot(sg_d, yg_d, zg_d, color=col, lw=2.0, zorder=4)
        artists.append(ln)

        if len(sb_d) > 0:
            pt, = ax.plot(
                sb_d, np.full_like(sb_d, yv), ab_d,
                linestyle="none", marker=sr["marker"],
                mfc="white", mec=col, ms=3.8, mew=1.0, zorder=5,
            )
            artists.append(pt)
    return artists


def capture_frame(fig):
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = fig.canvas.buffer_rgba()
    img = Image.frombuffer("RGBA", (w, h), buf, "raw", "RGBA", 0, 1).convert("RGB")
    return img.quantize(colors=GIF_COLORS, method=Image.Quantize.MEDIANCUT)


def main():
    specs = prepare_panels()

    # 1 sweep+spin intro turn + N_EXTRA_TURNS pure turntable-and-stop turns (no PNG output)
    fig, axes = build_figure(specs, dpi=GIF_DPI)

    frames = []
    durations = []

    # Turn 0: simultaneous progressive slip-ratio sweep + 360-deg eased spin + hold
    for i in range(N_FRAMES_TURN):
        t = i / (N_FRAMES_TURN - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        azim = -52.0 + 360.0 * ease
        temps = []
        for ax, sp in zip(axes, specs):
            ax.view_init(elev=22.0, azim=azim)
            s_curr = None if i == N_FRAMES_TURN - 1 else sp["s_start"] + (sp["s_end"] - sp["s_start"]) * t
            temps.extend(draw_panel(ax, sp["series"], s_cutoff=s_curr))
        frames.append(capture_frame(fig))
        durations.append(DURATION_MS if i < N_FRAMES_TURN - 1 else FINAL_HOLD_MS)
        for art in temps:
            art.remove()

    # Pure turntable turn (rendered once, appended N_EXTRA_TURNS times)
    for ax, sp in zip(axes, specs):
        draw_panel(ax, sp["series"], s_cutoff=None)

    spin_frames = []
    spin_durations = []
    for i in range(1, N_FRAMES_TURN):
        t = i / (N_FRAMES_TURN - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        azim = -52.0 + 360.0 * ease
        for ax in axes:
            ax.view_init(elev=22.0, azim=azim)
        spin_frames.append(capture_frame(fig))
        spin_durations.append(DURATION_MS if i < N_FRAMES_TURN - 1 else FINAL_HOLD_MS)
    plt.close(fig)

    for _ in range(N_EXTRA_TURNS):
        frames.extend(spin_frames)
        durations.extend(spin_durations)

    gif_out = FIGS / "fig11_combined_braking_3d.gif"
    frames[0].save(
        gif_out, save_all=True, append_images=frames[1:],
        duration=durations, loop=0, optimize=True,
    )
    sz = gif_out.stat().st_size / (1024 * 1024)
    print(f"wrote {gif_out.name} | frames={len(frames)}, dur={sum(durations)/1000:.2f} s, size={sz:.2f} MB")

    sys.path.insert(0, str(HERE))
    from trim_gif_whitespace import trim_gif
    trim_gif(gif_out)


if __name__ == "__main__":
    main()
