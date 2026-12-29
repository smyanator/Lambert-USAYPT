"""
Standardized 1x3 3D Braking Friction Error Analysis GIF:
  figures/friction_on_a_roll/fig7_braking_error_analysis_3d.gif
  (Trial-by-Trial Variation: Trial # x Condition x Average Braking Acceleration)

Exact mirror of fig6_error_analysis_3d.gif (and matching fig2_braking_friction_3d.gif):
  1024x576 exact 16:9, SWEEP_FRAMES=25 (5.0 s intro sweep), N_FRAMES_TURN=280,
  DURATION_MS=200, FINAL_HOLD_MS=3500, N_EXTRA_TURNS=1 -> 559 frames, 118.40 s,
  loop=0, 128 colors, < 48.0 MB, 0 PNGs in repo.
  Vertical ribbons (alpha=0.14), crisp lw=2.0 lines, hollow markers (ms=3.8, mew=1.0),
  no dashed/dotted mean lines.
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
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd
from PIL import Image
import pubstyle as ps

from make_slip_model import DATA, FIGS, PRESSURES, SPEEDS, SURFACES

SWEEP_FRAMES = 25
N_FRAMES_TURN = 280
DURATION_MS = 200
FINAL_HOLD_MS = 3500
N_EXTRA_TURNS = 1
GIF_DPI = 80
GIF_COLORS = 128
MAX_MB = 48.0


def style_3d_axes(ax):
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = True
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 1.0))
        axis.pane.set_edgecolor("#CCCCCC")
        axis._axinfo["grid"]["color"] = (0.85, 0.85, 0.85, 1.0)
        axis._axinfo["grid"]["linewidth"] = 0.6


def capture_frame(fig):
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = fig.canvas.buffer_rgba()
    img = Image.frombuffer("RGBA", (w, h), buf, "raw", "RGBA", 0, 1).convert("RGB")
    return img.quantize(colors=GIF_COLORS, method=Image.Quantize.MEDIANCUT)


def save_gif(frames, durations, out_path):
    frames[0].save(
        out_path, save_all=True, append_images=frames[1:],
        duration=durations, loop=0, optimize=True,
    )
    sz = out_path.stat().st_size / (1024 * 1024)
    if sz > MAX_MB:
        for fallback in (96, 64):
            qf = [f.convert("RGB").quantize(colors=fallback, method=Image.Quantize.MEDIANCUT) for f in frames]
            qf[0].save(out_path, save_all=True, append_images=qf[1:], duration=durations, loop=0, optimize=True)
            sz = out_path.stat().st_size / (1024 * 1024)
            if sz <= MAX_MB:
                return f"wrote {out_path.name} | frames={len(frames)}, dur={sum(durations)/1000:.2f} s, size={sz:.2f} MB (c={fallback})"
    return f"wrote {out_path.name} | frames={len(frames)}, dur={sum(durations)/1000:.2f} s, size={sz:.2f} MB"


def build_series(trials, kind, items, y_fn):
    sub_all = trials[trials["kind"] == kind]
    out = []
    for it in items:
        sub = sub_all[sub_all["condition"] == it["cond"]].sort_values("trial_id")
        if len(sub) == 0:
            continue
        xs = np.arange(1, len(sub) + 1, dtype=float)
        zs = sub["a_mean"].to_numpy(dtype=float)
        out.append(dict(y=float(y_fn(it)), color=it["color"], marker=it["marker"], xs=xs, zs=zs))
    return out


def main():
    raw = pd.read_csv(DATA / "raw_braking_points.csv")
    mu_lookup = pd.read_csv(DATA / "measured_surface_mu.csv").set_index("surface")["mu_k_mean"].to_dict()
    trials = raw.groupby(["kind", "condition", "trial_id"], as_index=False).agg(a_mean=("accel", "mean"))

    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig = plt.figure(figsize=(12.8, 7.2), dpi=GIF_DPI, facecolor="white")
    fig.subplots_adjust(left=0.015, right=0.945, bottom=0.06, top=0.77, wspace=0.10)
    fig.suptitle("B.F Error Analysis: Trial-by-Trial Variation", fontsize=25.0, fontweight="bold", y=0.92)
    fig.text(0.012, 0.015, "Code and Graphs by Smyan Reddy", fontsize=10.5, color="#444444", ha="left", va="bottom")

    specs = [
        dict(
            title="Speed", kind="speed",
            series=build_series(trials, "speed", SPEEDS, lambda it: it["y"]),
            xlim=(0.7, 3.3), xticks=[1, 2, 3],
            ylim=(3.6, 8.3), yticks=[4, 5, 6, 7, 8],
            ylabel="Speed (rad/s)",
        ),
        dict(
            title="Surface", kind="surface",
            series=build_series(trials, "surface", SURFACES, lambda it: mu_lookup[it["mu_key"]]),
            xlim=(0.7, 5.3), xticks=[1, 2, 3, 4, 5],
            ylim=(0.40, 0.82), yticks=[0.4, 0.5, 0.6, 0.7, 0.8],
            ylabel="Friction Coefficient",
        ),
        dict(
            title="Pressure", kind="pressure",
            series=build_series(trials, "pressure", PRESSURES, lambda it: it["y"]),
            xlim=(0.7, 6.3), xticks=[1, 2, 3, 4, 5, 6],
            ylim=(3.0, 27.0), yticks=[5, 10, 15, 20, 25],
            ylabel="Tire Pressure (psi)",
        ),
    ]

    zlim = (1.0, 2.6)
    zticks = [1.0, 1.5, 2.0, 2.5]

    axes = []
    for idx, sp in enumerate(specs):
        ax = fig.add_subplot(1, 3, idx + 1, projection="3d")
        style_3d_axes(ax)
        ax.set_box_aspect((1.0, 1.0, 1.0), zoom=0.98)
        ax.set_xlim(*sp["xlim"])
        ax.set_xticks(sp["xticks"])
        ax.tick_params(axis="x", labelsize=9.5, pad=1)
        ax.set_ylim(*sp["ylim"])
        ax.set_yticks(sp["yticks"])
        ax.tick_params(axis="y", labelsize=9.5, pad=1)
        ax.set_zlim(*zlim)
        ax.set_zticks(zticks)
        ax.tick_params(axis="z", labelsize=9.5, pad=2)
        ax.set_xlabel("Trial #", labelpad=5, fontsize=11.5)
        ax.set_ylabel(sp["ylabel"], labelpad=7, fontsize=11.5)
        if idx == 2:
            ax.set_zlabel("Average Acceleration (m/s²)", labelpad=6, fontsize=11.5)

        if sp["kind"] == "surface":
            handles = [
                mlines.Line2D([], [], color=it["color"], lw=2.0, marker=it["marker"],
                              mfc="white", mec=it["color"], ms=5.0, mew=1.2, label=it["name"])
                for it in SURFACES
            ]
            leg = ax.legend(
                handles=handles, title="Surface", title_fontsize=14.5,
                loc="lower center", bbox_to_anchor=(0.5, 0.99),
                ncol=3, columnspacing=0.9, handlelength=1.4, fontsize=9.8, frameon=False,
            )
            leg.get_title().set_fontweight("bold")
        else:
            ax.set_title(sp["title"], fontsize=14.5, fontweight="bold", y=1.06, pad=2)
        axes.append(ax)

    def draw_ribbons(ax, sp, x_cutoff=None):
        arts = []
        z_floor = zlim[0]
        for sr in sp["series"]:
            yv, col, mk = sr["y"], sr["color"], sr["marker"]
            xs, zs = sr["xs"], sr["zs"]
            if x_cutoff is not None:
                m = xs <= x_cutoff + 1e-9
                xd, zd = xs[m], zs[m]
            else:
                xd, zd = xs, zs
            if len(xd) >= 2:
                yd = np.full_like(xd, yv)
                verts = [(xd[0], yv, z_floor)] + list(zip(xd, yd, zd)) + [(xd[-1], yv, z_floor)]
                poly = Poly3DCollection([verts], facecolors=col, edgecolors="none", alpha=0.14)
                ax.add_collection3d(poly)
                ln, = ax.plot(xd, yd, zd, color=col, lw=2.0, zorder=4)
                arts.extend([poly, ln])
            if len(xd) > 0:
                pt, = ax.plot(xd, np.full_like(xd, yv), zd, linestyle="none", marker=mk,
                              mfc="white", mec=col, ms=3.8, mew=1.0, zorder=5)
                arts.append(pt)
        return arts

    frames, durations = [], []
    for i in range(N_FRAMES_TURN):
        t = i / float(N_FRAMES_TURN - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        az = -52.0 + 360.0 * ease
        frac = None if i >= SWEEP_FRAMES - 1 else i / float(SWEEP_FRAMES - 1)
        temps = []
        for ax, sp in zip(axes, specs):
            ax.view_init(elev=22.0, azim=az)
            max_x = float(sp["xticks"][-1])
            xc = None if frac is None else 1.0 + (max_x - 1.0) * frac
            temps.extend(draw_ribbons(ax, sp, x_cutoff=xc))
        frames.append(capture_frame(fig))
        durations.append(DURATION_MS if i < N_FRAMES_TURN - 1 else FINAL_HOLD_MS)
        for a in temps:
            a.remove()

    for ax, sp in zip(axes, specs):
        draw_ribbons(ax, sp, x_cutoff=None)
    spin_frames, spin_durations = [], []
    for i in range(1, N_FRAMES_TURN):
        t = i / float(N_FRAMES_TURN - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        az = -52.0 + 360.0 * ease
        for ax in axes:
            ax.view_init(elev=22.0, azim=az)
        spin_frames.append(capture_frame(fig))
        spin_durations.append(DURATION_MS if i < N_FRAMES_TURN - 1 else FINAL_HOLD_MS)
    plt.close(fig)

    for _ in range(N_EXTRA_TURNS):
        frames.extend(spin_frames)
        durations.extend(spin_durations)

    print(save_gif(frames, durations, FIGS / "fig7_braking_error_analysis_3d.gif"))


if __name__ == "__main__":
    main()
