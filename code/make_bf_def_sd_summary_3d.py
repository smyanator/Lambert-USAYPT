"""
Standardized 3D SD & % CV Summary Line Graphs matching fig6b_rf_sd_summary_3d.gif:
  1. figures/friction_on_a_roll/fig7b_bf_sd_summary_3d.gif
     (1x3 Braking Friction: Speed | Surface | Pressure, avg acceleration SD & % CV)
  2. figures/friction_on_a_roll/fig8b_def_sd_summary_3d.gif
     (1x2 Deformation: Angular Acceleration | Work Against Motion, SD & % CV)

1024x576 exact 16:9, SWEEP_FRAMES=25 (5.0 s intro sweep), N_FRAMES_TURN=280,
DURATION_MS=200, FINAL_HOLD_MS=3500, N_EXTRA_TURNS=1 -> 559 frames, 118.40 s,
loop=0, 128 colors, < 48.0 MB, 0 PNGs left in repo.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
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

from make_def_error_analysis_3d import load_deformation_trials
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


def render_3d_sd_cv(out_name, title, title_size, title_y, top, wspace, specs, surface_legend=None, box_aspect=(1.0, 1.0, 1.0), zoom=0.96):
    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False

    n = len(specs)
    fig = plt.figure(figsize=(12.8, 7.2), dpi=GIF_DPI, facecolor="white")
    fig.subplots_adjust(left=0.055, right=0.945, bottom=0.06, top=top, wspace=wspace)
    fig.suptitle(title, fontsize=title_size, fontweight="bold", y=title_y)
    fig.text(0.012, 0.015, "Code and Graphs by Smyan Reddy", fontsize=10.5, color="#444444", ha="left", va="bottom")

    axes = []
    for idx, sp in enumerate(specs):
        ax = fig.add_subplot(1, n, idx + 1, projection="3d")
        style_3d_axes(ax)
        ax.set_box_aspect(box_aspect, zoom=zoom)
        ax.set_xlim(*sp["xlim"])
        ax.set_xticks(sp["xticks"])
        ax.tick_params(axis="x", labelsize=9.5 if n == 2 else 9.2, pad=1)
        ax.set_ylim(*sp["ylim"])
        ax.set_yticks(sp["yticks"])
        ax.tick_params(axis="y", labelsize=9.5 if n == 2 else 9.2, pad=1)
        ax.set_zlim(*sp["zlim"])
        ax.set_zticks(sp["zticks"])
        ax.tick_params(axis="z", labelsize=9.5 if n == 2 else 9.2, pad=2)
        ax.set_xlabel(sp["xlabel"], labelpad=6 if n == 2 else 5, fontsize=11.5 if n == 2 else 11.0)
        ax.set_ylabel(sp["ylabel"], labelpad=7 if n == 2 else 6, fontsize=11.5 if n == 2 else 11.0)
        ax.set_zlabel(sp["zlabel"], labelpad=6 if n == 2 else 5, fontsize=11.2 if n == 2 else 10.8)

        if surface_legend is not None and sp.get("kind") == "surface":
            handles = [
                mlines.Line2D([], [], color=it["color"], lw=2.0, marker=it["marker"],
                              mfc="white", mec=it["color"], ms=5.0, mew=1.2, label=it["name"])
                for it in surface_legend
            ]
            leg = ax.legend(
                handles=handles, title=sp["title"], title_fontsize=14.5,
                loc="lower center", bbox_to_anchor=(0.5, 0.99),
                ncol=3, columnspacing=0.9, handlelength=1.4, fontsize=9.8, frameon=False,
            )
            leg.get_title().set_fontweight("bold")
        else:
            ax.set_title(sp["title"], fontsize=14.5 if n == 3 else 15.0, fontweight="bold", y=1.06 if n == 3 else 1.04, pad=2)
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

    return save_gif(frames, durations, FIGS / out_name)


def build_fig7b(_):
    raw = pd.read_csv(DATA / "raw_braking_points.csv")
    mu_lookup = pd.read_csv(DATA / "measured_surface_mu.csv").set_index("surface")["mu_k_mean"].to_dict()
    trials = raw.groupby(["kind", "condition", "trial_id"], as_index=False).agg(a_mean=("accel", "mean"))

    def stats_list(kind, items, x_fn, color_mode="blue"):
        out = []
        sub_all = trials[trials["kind"] == kind]
        for it in items:
            sub = sub_all[sub_all["condition"] == it["cond"]]
            if len(sub) < 2:
                continue
            vals = sub["a_mean"].to_numpy(dtype=float)
            sd = float(vals.std(ddof=1))
            cv = 100.0 * sd / float(vals.mean())
            col = it["color"] if color_mode == "item" else "#0072B2"
            mk = it["marker"] if color_mode == "item" else "o"
            out.append(dict(name=it.get("name", it["cond"]), x=float(x_fn(it)), y=sd, z=cv, color=col, marker=mk))
        out.sort(key=lambda d: d["x"])
        return out

    sp_items = stats_list("speed", SPEEDS, lambda it: it["y"])
    sf_items = stats_list("surface", SURFACES, lambda it: mu_lookup[it["mu_key"]], color_mode="item")
    pr_items = stats_list("pressure", PRESSURES, lambda it: it["y"])

    specs = [
        dict(
            title="Speed", kind="speed", items=sp_items,
            xlim=(4.6, 8.2), xticks=[5, 6, 7, 8], xlabel="Speed (rad/s)",
            ylim=(0.0, 0.22), yticks=[0.0, 0.1, 0.2], ylabel="SD (m/s²)",
            zlim=(0.0, 11.0), zticks=[0, 3, 6, 9], zlabel="% CV (%)",
        ),
        dict(
            title="Surface", kind="surface", items=sf_items,
            xlim=(0.40, 0.82), xticks=[0.4, 0.5, 0.6, 0.7, 0.8], xlabel="Friction Coefficient",
            ylim=(0.0, 0.22), yticks=[0.0, 0.1, 0.2], ylabel="SD (m/s²)",
            zlim=(0.0, 14.0), zticks=[0, 4, 8, 12], zlabel="% CV (%)",
        ),
        dict(
            title="Pressure", kind="pressure", items=pr_items,
            xlim=(3.0, 27.0), xticks=[5, 10, 15, 20, 25], xlabel="Tire Pressure (psi)",
            ylim=(0.0, 0.32), yticks=[0.0, 0.1, 0.2, 0.3], ylabel="SD (m/s²)",
            zlim=(0.0, 21.0), zticks=[0, 5, 10, 15, 20], zlabel="% CV (%)",
        ),
    ]
    return render_3d_sd_cv(
        out_name="fig7b_bf_sd_summary_3d.gif",
        title="B.F Error Analysis: Standard Deviation & % CV",
        title_size=24.0, title_y=0.92, top=0.77, wspace=0.14,
        specs=specs, surface_legend=SURFACES,
    )


def build_fig8b(_):
    aa_series, w_series = load_deformation_trials()
    aa_items = [
        dict(x=float(sr["y"]), y=float(sr["zs"].std(ddof=1)),
             z=100.0 * float(sr["zs"].std(ddof=1) / sr["zs"].mean()),
             color="#0072B2", marker="o")
        for sr in aa_series
    ]
    w_items = [
        dict(x=float(sr["y"]), y=float(sr["zs"].std(ddof=1)),
             z=100.0 * float(sr["zs"].std(ddof=1) / sr["zs"].mean()),
             color="#0072B2", marker="o")
        for sr in w_series
    ]

    specs = [
        dict(
            title="Angular Acceleration", kind="aa", items=aa_items,
            xlim=(-1.5, 26.0), xticks=[0, 5, 10, 15, 20, 25], xlabel="Tire Pressure (psi)",
            ylim=(0.0, 0.16), yticks=[0.00, 0.05, 0.10, 0.15], ylabel="SD (rad/s²)",
            zlim=(0.0, 12.5), zticks=[0, 3, 6, 9, 12], zlabel="% CV (%)",
        ),
        dict(
            title="Work Against Motion", kind="work", items=w_items,
            xlim=(-1.5, 26.0), xticks=[0, 5, 10, 15, 20, 25], xlabel="Tire Pressure (psi)",
            ylim=(0.0, 45.0), yticks=[0, 15, 30, 45], ylabel="SD (J)",
            zlim=(0.0, 22.0), zticks=[0, 5, 10, 15, 20], zlabel="% CV (%)",
        ),
    ]
    return render_3d_sd_cv(
        out_name="fig8b_def_sd_summary_3d.gif",
        title="Deformation Error Analysis: Standard Deviation & % CV",
        title_size=23.5, title_y=0.935, top=0.80, wspace=0.14,
        specs=specs, box_aspect=(1.15, 1.05, 0.95), zoom=1.02,
    )


def main():
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(build_fig7b, None), ex.submit(build_fig8b, None)]
        for fut in as_completed(futs):
            print(fut.result())


if __name__ == "__main__":
    main()
