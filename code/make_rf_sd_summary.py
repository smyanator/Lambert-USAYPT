"""
Standardized 1x3 3D Line Graph of Standard Deviation & % CV for Rolling Friction:
  figures/friction_on_a_roll/fig6b_rf_sd_summary_3d.gif
  (Condition x SD x % CV: Height | Surface | Pressure)

Reads data/friction_on_a_roll/Linear Regression.xlsx and measured_surface_mu.csv.
Matches fig2/fig6/fig7/fig8 identically:
  1024x576 exact 16:9, SWEEP_FRAMES=25 (5.0 s intro sweep), N_FRAMES_TURN=280,
  DURATION_MS=200, FINAL_HOLD_MS=3500, N_EXTRA_TURNS=1 -> 559 frames, 118.40 s,
  loop=0, 128 colors, < 48.0 MB, 0 PNGs left in repo.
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
import openpyxl
import pandas as pd
from PIL import Image
import pubstyle as ps

from make_combined_rolling_friction import (
    FIGS,
    HEIGHT_MAP_M,
    MU_CSV,
    PRESSURE_MAP_PSI,
    SURFACE_MAP,
    XLSX,
    parse_trials,
)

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


def main():
    wb = openpyxl.load_workbook(XLSX, data_only=True)
    mu_lookup = pd.read_csv(MU_CSV).set_index("surface")["mu_k_mean"].to_dict()

    h_g = parse_trials(wb["Height Testing"], "H")
    s_g = parse_trials(wb["Surface Testing"], "SC")
    p_g = parse_trials(wb["Pressure Testing"], "P")

    heights = sorted([
        dict(x=float(h_m), y=float(np.std(h_g[gid], ddof=1)),
             z=100.0 * float(np.std(h_g[gid], ddof=1) / np.mean(h_g[gid])),
             color="#0072B2", marker="o")
        for gid, h_m in HEIGHT_MAP_M.items()
    ], key=lambda d: d["x"])

    surfaces = sorted([
        dict(name=meta["name"], x=float(mu_lookup[meta["mu_key"]]),
             y=float(np.std(s_g[gid], ddof=1)),
             z=100.0 * float(np.std(s_g[gid], ddof=1) / np.mean(s_g[gid])),
             color=meta["color"], marker=meta["marker"])
        for gid, meta in SURFACE_MAP.items()
    ], key=lambda d: d["x"])

    pressures = sorted([
        dict(x=float(psi), y=float(np.std(p_g[gid], ddof=1)),
             z=100.0 * float(np.std(p_g[gid], ddof=1) / np.mean(p_g[gid])),
             color="#0072B2", marker="o")
        for gid, psi in PRESSURE_MAP_PSI.items()
    ], key=lambda d: d["x"])

    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False

    fig = plt.figure(figsize=(12.8, 7.2), dpi=GIF_DPI, facecolor="white")
    fig.subplots_adjust(left=0.055, right=0.945, bottom=0.06, top=0.77, wspace=0.14)
    fig.suptitle("R.F Error Analysis: Standard Deviation & % CV", fontsize=24.0, fontweight="bold", y=0.92)
    fig.text(0.012, 0.015, "Code and Graphs by Smyan Reddy", fontsize=10.5, color="#444444", ha="left", va="bottom")

    specs = [
        dict(
            title="Height", kind="height", items=heights,
            xlim=(0.28, 0.52), xticks=[0.30, 0.35, 0.40, 0.45, 0.50], xlabel="Ramp Height (m)",
            ylim=(0.0, 1.5), yticks=[0.0, 0.5, 1.0, 1.5], ylabel="SD (°/s²)",
            zlim=(0.0, 7.0), zticks=[0, 2, 4, 6], zlabel="% CV (%)",
        ),
        dict(
            title="Surface", kind="surface", items=surfaces,
            xlim=(0.40, 0.82), xticks=[0.4, 0.5, 0.6, 0.7, 0.8], xlabel="Friction Coefficient",
            ylim=(0.0, 14.0), yticks=[0, 4, 8, 12], ylabel="SD (°/s²)",
            zlim=(0.0, 32.0), zticks=[0, 10, 20, 30], zlabel="% CV (%)",
        ),
        dict(
            title="Pressure", kind="pressure", items=pressures,
            xlim=(3.0, 32.0), xticks=[5, 10, 15, 20, 25, 30], xlabel="Tire Pressure (psi)",
            ylim=(0.0, 3.5), yticks=[0, 1, 2, 3], ylabel="SD (°/s²)",
            zlim=(0.0, 18.0), zticks=[0, 5, 10, 15], zlabel="% CV (%)",
        ),
    ]

    axes = []
    for idx, sp in enumerate(specs):
        ax = fig.add_subplot(1, 3, idx + 1, projection="3d")
        style_3d_axes(ax)
        ax.set_box_aspect((1.0, 1.0, 1.0), zoom=0.96)
        ax.set_xlim(*sp["xlim"])
        ax.set_xticks(sp["xticks"])
        ax.tick_params(axis="x", labelsize=9.2, pad=1)
        ax.set_ylim(*sp["ylim"])
        ax.set_yticks(sp["yticks"])
        ax.tick_params(axis="y", labelsize=9.2, pad=1)
        ax.set_zlim(*sp["zlim"])
        ax.set_zticks(sp["zticks"])
        ax.tick_params(axis="z", labelsize=9.2, pad=2)
        ax.set_xlabel(sp["xlabel"], labelpad=5, fontsize=11.0)
        ax.set_ylabel(sp["ylabel"], labelpad=6, fontsize=11.0)
        ax.set_zlabel(sp["zlabel"], labelpad=5, fontsize=10.8)

        if sp["kind"] == "surface":
            handles = [
                mlines.Line2D([], [], color=it["color"], lw=2.0, marker=it["marker"],
                              mfc="white", mec=it["color"], ms=5.0, mew=1.2, label=it["name"])
                for it in surfaces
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

    def draw_one(ax, sp, x_cutoff=None):
        arts = []
        items = sp["items"]
        xs = np.array([it["x"] for it in items], dtype=float)
        ys = np.array([it["y"] for it in items], dtype=float)
        zs = np.array([it["z"] for it in items], dtype=float)
        if x_cutoff is not None:
            m = xs <= x_cutoff + 1e-9
            xd, yd, zd = xs[m], ys[m], zs[m]
            it_d = [it for it, keep in zip(items, m) if keep]
        else:
            xd, yd, zd = xs, ys, zs
            it_d = items

        if len(xd) >= 2:
            verts = [(xd[0], yd[0], 0.0)] + list(zip(xd, yd, zd)) + [(xd[-1], yd[-1], 0.0)]
            poly = Poly3DCollection([verts], facecolors="#0072B2", edgecolors="none", alpha=0.14)
            ax.add_collection3d(poly)
            ln, = ax.plot(xd, yd, zd, color="#0072B2", lw=2.0, zorder=4)
            arts.extend([poly, ln])

        for it, x0, y0, z0 in zip(it_d, xd, yd, zd):
            pt, = ax.plot([x0], [y0], [z0], linestyle="none", marker=it["marker"],
                          mfc="white", mec=it["color"], ms=5.0, mew=1.3, zorder=5)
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
            xc = None if frac is None else sp["xlim"][0] + (sp["xlim"][1] - sp["xlim"][0]) * frac
            temps.extend(draw_one(ax, sp, x_cutoff=xc))
        frames.append(capture_frame(fig))
        durations.append(DURATION_MS if i < N_FRAMES_TURN - 1 else FINAL_HOLD_MS)
        for a in temps:
            a.remove()

    for ax, sp in zip(axes, specs):
        draw_one(ax, sp, x_cutoff=None)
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

    print(save_gif(frames, durations, FIGS / "fig6b_rf_sd_summary_3d.gif"))


if __name__ == "__main__":
    main()
