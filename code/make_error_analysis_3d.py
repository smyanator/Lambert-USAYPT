"""
Standardized 1x3 3D Error Analysis GIF from data/friction_on_a_roll/Linear Regression.xlsx:
  figures/friction_on_a_roll/fig6_error_analysis_3d.gif
  (Trial-by-Trial Variation: Trial # x Condition x Angular Acceleration)

Matches fig2_braking_friction_3d.gif identically:
  1024x576 exact 16:9, SWEEP_FRAMES=25 (5.0 s intro sweep), N_FRAMES_TURN=280,
  DURATION_MS=200, FINAL_HOLD_MS=3500, N_EXTRA_TURNS=1 -> 559 frames, 118.40 s,
  loop=0, 128 colors, < 48.0 MB, 0 PNGs in repo.
  Vertical ribbons (alpha=0.14), crisp lw=2.0 lines, hollow markers (ms=3.8, mew=1.0),
  no dashed/dotted mean lines.
"""
import re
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
)

SWEEP_FRAMES = 25
N_FRAMES_TURN = 280
DURATION_MS = 200
FINAL_HOLD_MS = 3500
N_EXTRA_TURNS = 1
GIF_DPI = 80
GIF_COLORS = 128
MAX_MB = 48.0

PAL_H = ["#0072B2", "#56B4E9", "#009E73", "#E69F00", "#D55E00", "#CC79A7", "#000000", "#7F7F7F"]
MARK_H = ["o", "s", "^", "D", "v", "P", "X", "<"]

PAL_P = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#000000"]
MARK_P = ["o", "s", "^", "D", "v", "P"]


def parse_trials_ordered(ws, prefix):
    """Return {gid: [(trial_num, val), ...]} sorted by trial_num."""
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)T(\d+)$")
    groups = {}
    for row in ws.iter_rows(min_row=2, max_col=2, values_only=True):
        label, val = row
        if not isinstance(label, str):
            continue
        m = pattern.match(label.strip())
        if not m:
            continue
        gid, tid = int(m.group(1)), int(m.group(2))
        if isinstance(val, (int, float)) and np.isfinite(val):
            groups.setdefault(gid, []).append((tid, float(val)))
    for gid in groups:
        groups[gid].sort(key=lambda kv: kv[0])
    return groups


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


def load_datasets():
    wb = openpyxl.load_workbook(XLSX, data_only=True)
    mu_lookup = pd.read_csv(MU_CSV).set_index("surface")["mu_k_mean"].to_dict()

    h_go = parse_trials_ordered(wb["Height Testing"], "H")
    p_go = parse_trials_ordered(wb["Pressure Testing"], "P")
    s_go = parse_trials_ordered(wb["Surface Testing"], "SC")

    heights = sorted([
        dict(y=float(h_m), trials=h_go[gid])
        for gid, h_m in HEIGHT_MAP_M.items()
    ], key=lambda d: d["y"])

    surfaces = sorted([
        dict(name=meta["name"], color=meta["color"], marker=meta["marker"],
             y=float(mu_lookup[meta["mu_key"]]), trials=s_go[gid])
        for gid, meta in SURFACE_MAP.items()
    ], key=lambda d: d["y"])

    pressures = sorted([
        dict(y=float(psi), trials=p_go[gid])
        for gid, psi in PRESSURE_MAP_PSI.items()
    ], key=lambda d: d["y"])

    return heights, surfaces, pressures


def main():
    heights, surfaces, pressures = load_datasets()
    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig = plt.figure(figsize=(12.8, 7.2), dpi=GIF_DPI, facecolor="white")
    fig.subplots_adjust(left=0.015, right=0.945, bottom=0.06, top=0.77, wspace=0.10)
    fig.suptitle("R.F Error Analysis: Trial-by-Trial Variation", fontsize=25.0, fontweight="bold", y=0.92)
    fig.text(0.012, 0.015, "Code and Graphs by Smyan Reddy", fontsize=10.5, color="#444444", ha="left", va="bottom")

    h_series = [
        dict(y=it["y"], color=PAL_H[i % len(PAL_H)], marker=MARK_H[i % len(MARK_H)],
             xs=np.array([p[0] for p in it["trials"]], float),
             zs=np.array([p[1] for p in it["trials"]], float))
        for i, it in enumerate(heights)
    ]
    s_series = [
        dict(y=it["y"], color=it["color"], marker=it["marker"],
             xs=np.array([p[0] for p in it["trials"]], float),
             zs=np.array([p[1] for p in it["trials"]], float))
        for it in surfaces
    ]
    p_series = [
        dict(y=it["y"], color=PAL_P[i % len(PAL_P)], marker=MARK_P[i % len(MARK_P)],
             xs=np.array([p[0] for p in it["trials"]], float),
             zs=np.array([p[1] for p in it["trials"]], float))
        for i, it in enumerate(pressures)
    ]

    specs = [
        dict(
            title="Height", kind="height", series=h_series,
            ylim=(0.28, 0.52), yticks=[0.30, 0.35, 0.40, 0.45, 0.50],
            ylabel="Ramp Height (m)",
            zlim=(18.0, 29.0), zticks=[18, 21, 24, 27],
        ),
        dict(
            title="Surface", kind="surface", series=s_series,
            ylim=(0.40, 0.82), yticks=[0.4, 0.5, 0.6, 0.7, 0.8],
            ylabel="Friction Coefficient",
            zlim=(0.0, 105.0), zticks=[0, 25, 50, 75, 100],
        ),
        dict(
            title="Pressure", kind="pressure", series=p_series,
            ylim=(3.0, 32.0), yticks=[5, 10, 15, 20, 25, 30],
            ylabel="Tire Pressure (psi)",
            zlim=(12.0, 25.0), zticks=[12, 16, 20, 24],
        ),
    ]

    axes = []
    for idx, sp in enumerate(specs):
        ax = fig.add_subplot(1, 3, idx + 1, projection="3d")
        style_3d_axes(ax)
        ax.set_box_aspect((1.0, 1.0, 1.0), zoom=0.98)
        ax.set_xlim(0.7, 8.3)
        ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8])
        ax.tick_params(axis="x", labelsize=9.5, pad=1)
        ax.set_ylim(*sp["ylim"])
        ax.set_yticks(sp["yticks"])
        ax.tick_params(axis="y", labelsize=9.5, pad=1)
        ax.set_zlim(*sp["zlim"])
        ax.set_zticks(sp["zticks"])
        ax.tick_params(axis="z", labelsize=9.5, pad=2)
        ax.set_xlabel("Trial #", labelpad=5, fontsize=11.5)
        ax.set_ylabel(sp["ylabel"], labelpad=7, fontsize=11.5)
        if idx == 2:
            ax.set_zlabel("Angular Acceleration (°/s²)", labelpad=6, fontsize=11.5)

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

    def draw_ribbons(ax, sp, x_cutoff=None):
        arts = []
        z_floor = sp["zlim"][0]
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
        xc = None if i >= SWEEP_FRAMES - 1 else 1.0 + 7.0 * (i / float(SWEEP_FRAMES - 1))
        temps = []
        for ax, sp in zip(axes, specs):
            ax.view_init(elev=22.0, azim=az)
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

    print(save_gif(frames, durations, FIGS / "fig6_error_analysis_3d.gif"))


if __name__ == "__main__":
    main()
