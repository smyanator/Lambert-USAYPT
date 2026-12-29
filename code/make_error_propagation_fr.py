"""
Error Propagation Analysis GIFs (Friction On a Roll):
  1. figures/friction_on_a_roll/fig9a_slip_error_propagation_3d.gif
     (1x3 3D: Speed | Surface | Pressure, 1024x576, 559 frames, 118.40 s)
     From raw_braking_points.csv, gyroscope noise = 0.05 rad/s:
       sigma_s = (sigma_w / w_back) * sqrt(1 + (w_front / w_back)^2)

  2. figures/friction_on_a_roll/fig9b_accel_error_propagation.gif
     (1x3 2D: Height | Surface | Pressure, 1024x576, 60 frames, 6.04 s)
     From Linear Regression.xlsx, wheel radius = 0.33 +/- 0.002 m:
       sigma_a / a = sqrt((sigma_alpha / alpha)^2 + (sigma_r / r)^2)

Pass --only-2d to regenerate only fig9b without re-rendering fig9a.
"""
import re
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
import openpyxl
import pandas as pd
from PIL import Image
import pubstyle as ps

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "friction_on_a_roll"
FIGS = HERE.parent / "figures" / "friction_on_a_roll"
PREVIEW_DIR = Path("/Users/smyan/.gemini/antigravity/brain/9ca8046d-a043-4e4c-987a-606b19be2e7a/scratch")

R_M = 0.33
SIGMA_R_M = 0.002
SIGMA_W = 0.05

PAL5 = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
MARK5 = ["o", "s", "^", "D", "v"]

SPEEDS = [
    dict(cond="<5 rad/s",      y=4.084, color=PAL5[0], marker=MARK5[0]),
    dict(cond="5-6 rad/s",     y=5.034, color=PAL5[1], marker=MARK5[1]),
    dict(cond="6-7 rad/s",     y=5.964, color=PAL5[2], marker=MARK5[2]),
    dict(cond="7-7.5 rad/s",   y=7.192, color=PAL5[3], marker=MARK5[3]),
    dict(cond="7.5-8.5 rad/s", y=7.765, color=PAL5[4], marker=MARK5[4]),
]

BRAKE_SURFACES = [
    dict(cond="School hallway (S1)",    y=0.446, color="#D55E00", marker="v"),
    dict(cond="Classroom floor (S3)",   y=0.584, color="#CC79A7", marker="D"),
    dict(cond="Turf (S5)",              y=0.636, color="#009E73", marker="^"),
    dict(cond="Concrete sidewalk (S2)", y=0.766, color="#E69F00", marker="s"),
    dict(cond="Grass (S4)",             y=0.770, color="#0072B2", marker="o"),
]

BRAKE_PRESSURES = [
    dict(cond="5 PSI",  y=5.0,  color=PAL5[0], marker=MARK5[0]),
    dict(cond="10 PSI", y=10.0, color=PAL5[1], marker=MARK5[1]),
    dict(cond="15 PSI", y=15.0, color=PAL5[2], marker=MARK5[2]),
    dict(cond="20 PSI", y=20.0, color=PAL5[3], marker=MARK5[3]),
    dict(cond="25 PSI", y=25.0, color=PAL5[4], marker=MARK5[4]),
]

HEIGHT_MAP_M = {1: 0.399, 2: 0.450, 3: 0.502, 4: 0.477, 5: 0.426, 6: 0.3765, 7: 0.350, 9: 0.296}
PRESSURE_MAP_PSI = {1: 10.0, 2: 5.0, 3: 15.0, 4: 20.0, 5: 25.0, 6: 30.0}
ROLL_SURFACE_INFO = {
    3: dict(name="Hallway",   mu=0.446, color="#D55E00", marker="v"),
    1: dict(name="Classroom", mu=0.584, color="#CC79A7", marker="D"),
    5: dict(name="Turf",      mu=0.636, color="#009E73", marker="^"),
    6: dict(name="Gravel",    mu=0.665, color="#000000", marker="P"),
    2: dict(name="Concrete",  mu=0.766, color="#E69F00", marker="s"),
    4: dict(name="Grass",     mu=0.770, color="#0072B2", marker="o"),
}

# Standardized 3D animation parameters (1024x576, 559 frames, 118.40 s)
SWEEP_FRAMES = 25
N_FRAMES_TURN = 280
DURATION_MS = 200
FINAL_HOLD_MS = 3500
N_EXTRA_TURNS = 1

# Standardized 2D animation parameters (1024x576, 60 frames, 6.04 s)
N_SWEEP_2D = 60
DURATION_2D_MS = 60
FINAL_HOLD_2D_MS = 2500

WIDTH_PX, HEIGHT_PX = 1024, 576
GIF_DPI = 80
PNG_DPI = 150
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
    img_rgb = Image.frombuffer("RGBA", (w, h), buf, "raw", "RGBA", 0, 1).convert("RGB")
    return img_rgb.quantize(colors=GIF_COLORS, method=Image.Quantize.MEDIANCUT), img_rgb


def save_gif(frames, durations, out_path, loop=0):
    kw = dict(save_all=True, append_images=frames[1:], duration=durations, optimize=True)
    if loop is not None:
        kw["loop"] = loop
    frames[0].save(out_path, **kw)
    sz = out_path.stat().st_size / (1024 * 1024)
    if sz > MAX_MB:
        for fallback in (96, 64):
            qf = [f.convert("RGB").quantize(colors=fallback, method=Image.Quantize.MEDIANCUT) for f in frames]
            qf[0].save(out_path, **kw)
            sz = out_path.stat().st_size / (1024 * 1024)
            if sz <= MAX_MB:
                return f"wrote {out_path.name} | frames={len(frames)}, dur={sum(durations)/1000:.2f} s, size={sz:.2f} MB (c={fallback})"
    return f"wrote {out_path.name} | frames={len(frames)}, dur={sum(durations)/1000:.2f} s, size={sz:.2f} MB"


def build_slip_panels():
    raw = pd.read_csv(DATA / "raw_braking_points.csv")
    raw = raw[(raw["w_back"] > 1.5) & (raw["slip"] >= 0.0)].copy()
    raw["sigma_s"] = (SIGMA_W / raw["w_back"]) * np.sqrt(1.0 + (raw["w_front"] / raw["w_back"]) ** 2)

    panel_defs = [
        dict(
            title="Speed", kind="speed", items=SPEEDS,
            xlim=(0.0, 0.42), xticks=[0.0, 0.2, 0.4],
            ylim=(3.6, 8.3), yticks=[4, 5, 6, 7, 8], yticklabels=["4", "5", "6", "7", "8"],
            ylabel=r"Speed ($rad\,s^{-1}$)",
        ),
        dict(
            title="Surface", kind="surface", items=BRAKE_SURFACES,
            xlim=(0.0, 0.28), xticks=[0.0, 0.1, 0.2],
            ylim=(0.40, 0.82), yticks=[0.4, 0.5, 0.6, 0.7, 0.8], yticklabels=["0.4", "0.5", "0.6", "0.7", "0.8"],
            ylabel=r"Friction coefficient ($\mu_k$)",
        ),
        dict(
            title="Pressure", kind="pressure", items=BRAKE_PRESSURES,
            xlim=(0.0, 0.22), xticks=[0.0, 0.1, 0.2],
            ylim=(3.0, 27.0), yticks=[5, 10, 15, 20, 25], yticklabels=["5", "10", "15", "20", "25"],
            ylabel="Pressure (psi)",
        ),
    ]

    max_sig = 0.030
    for p in panel_defs:
        series = []
        bins = np.arange(0.0, p["xlim"][1] + 0.015, 0.015)
        for it in p["items"]:
            sub = raw[(raw["kind"] == p["kind"]) & (raw["condition"] == it["cond"])]
            if len(sub) == 0:
                continue
            binned = (
                sub.groupby(pd.cut(sub["slip"], bins, include_lowest=True), observed=True)[["slip", "sigma_s"]]
                .agg(slip=("slip", "mean"), sigma_s=("sigma_s", "mean"), n=("slip", "size"))
            )
            binned = binned[binned["n"] >= 2].dropna().reset_index(drop=True).sort_values("slip")
            if len(binned) == 0:
                continue
            xs = binned["slip"].to_numpy(dtype=float)
            zs = binned["sigma_s"].to_numpy(dtype=float)
            max_sig = max(max_sig, float(zs.max()))
            series.append(dict(y=float(it["y"]), color=it["color"], marker=it["marker"], xs=xs, zs=zs))
        p["series"] = series
        p["xlabel"] = "Slip ratio"
        p["zlabel"] = "Slip ratio uncertainty"
        p["x_start"], p["x_end"] = 0.0, p["xlim"][1]

    z_top = max(0.032, float(np.ceil(max_sig * 200.0) / 200.0) + 0.002)
    z_ticks = [0.00, 0.01, 0.02, 0.03] if z_top <= 0.038 else [0.00, 0.02, 0.04]
    for p in panel_defs:
        p["zlim"] = (0.0, z_top)
        p["zticks"] = z_ticks
    print(f"fig9a (Slip Ratio 3D): max binned sigma_s = {max_sig:.4f}, zlim = (0, {z_top:.3f})")
    return panel_defs


def draw_series_3d(ax, series, x_cutoff=None):
    arts = []
    for sr in series:
        xs, zs, yv, col, mk = sr["xs"], sr["zs"], sr["y"], sr["color"], sr["marker"]
        if x_cutoff is not None:
            m = xs <= x_cutoff + 1e-9
            xs_d, zs_d = xs[m], zs[m]
        else:
            xs_d, zs_d = xs, zs

        if len(xs_d) >= 2:
            yg_d = np.full_like(xs_d, yv)
            verts = [(xs_d[0], yv, 0.0)] + list(zip(xs_d, yg_d, zs_d)) + [(xs_d[-1], yv, 0.0)]
            poly = Poly3DCollection([verts], facecolors=col, edgecolors="none", alpha=0.14)
            ax.add_collection3d(poly)
            ln, = ax.plot(xs_d, yg_d, zs_d, color=col, lw=2.0, zorder=4)
            arts.extend([poly, ln])

        if len(xs_d) > 0:
            pt, = ax.plot(
                xs_d, np.full_like(xs_d, yv), zs_d,
                linestyle="none", marker=mk,
                mfc="white", mec=col, ms=3.8, mew=1.0, zorder=5,
            )
            arts.append(pt)
    return arts


def render_slip_3d():
    panel_specs = build_slip_panels()
    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig = plt.figure(figsize=(12.8, 7.2), dpi=GIF_DPI, facecolor="white")
    fig.subplots_adjust(left=0.025, right=0.945, bottom=0.085, top=0.77, wspace=0.10)
    fig.suptitle("Slip Ratio Error Propagation", fontsize=28.0, fontweight="bold", y=0.92)
    fig.text(0.012, 0.015, "Code and Graphs by Smyan Reddy", fontsize=10.5, color="#444444", ha="left", va="bottom")

    axes = []
    for idx, sp in enumerate(panel_specs):
        ax = fig.add_subplot(1, 3, idx + 1, projection="3d")
        style_3d_axes(ax)
        ax.set_box_aspect((1.0, 1.0, 1.0), zoom=0.97)
        ax.set_xlim(*sp["xlim"])
        ax.set_xticks(sp["xticks"])
        ax.set_ylim(*sp["ylim"])
        ax.set_yticks(sp["yticks"])
        ax.set_yticklabels(sp["yticklabels"], fontsize=9.6, va="center")
        ax.set_zlim(*sp["zlim"])
        ax.set_zticks(sp["zticks"])
        ax.tick_params(axis="x", labelsize=9.6, pad=1)
        ax.tick_params(axis="y", pad=1)
        ax.tick_params(axis="z", labelsize=9.6, pad=2)

        ax.set_xlabel(sp["xlabel"], labelpad=5, fontsize=11.0)
        ax.set_ylabel(sp["ylabel"], labelpad=8, fontsize=11.0)
        if idx == 2:
            ax.set_zlabel(sp["zlabel"], labelpad=6, fontsize=11.0)
        ax.set_title(sp["title"], fontsize=14.5, fontweight="bold", y=1.06, pad=2)
        axes.append(ax)

    turn0_q, turn0_dur = [], []
    for i in range(N_FRAMES_TURN):
        t = i / float(N_FRAMES_TURN - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        az = -52.0 + 360.0 * ease
        frac = None if i >= SWEEP_FRAMES else i / float(SWEEP_FRAMES)
        temps = []
        for ax, sp in zip(axes, panel_specs):
            ax.view_init(elev=22.0, azim=az)
            xc = None if frac is None else sp["x_start"] + (sp["x_end"] - sp["x_start"]) * frac
            temps.extend(draw_series_3d(ax, sp["series"], x_cutoff=xc))
        qf, rgb = capture_frame(fig)
        turn0_q.append(qf)
        turn0_dur.append(DURATION_MS if i < N_FRAMES_TURN - 1 else FINAL_HOLD_MS)
        if i == 25:
            rgb.save(PREVIEW_DIR / "preview_fig9a_q25.png")
        elif i == 95:
            rgb.save(PREVIEW_DIR / "preview_fig9a_q95.png")
        for a in temps:
            a.remove()

    for ax, sp in zip(axes, panel_specs):
        draw_series_3d(ax, sp["series"], x_cutoff=None)
    turn1_q, turn1_dur = [], []
    for i in range(1, SWEEP_FRAMES):
        t = i / float(N_FRAMES_TURN - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        az = -52.0 + 360.0 * ease
        for ax in axes:
            ax.view_init(elev=22.0, azim=az)
        qf, _ = capture_frame(fig)
        turn1_q.append(qf)
        turn1_dur.append(DURATION_MS)
    plt.close(fig)

    turn1_q.extend(turn0_q[SWEEP_FRAMES:])
    turn1_dur.extend(turn0_dur[SWEEP_FRAMES:])

    frames = list(turn0_q)
    durations = list(turn0_dur)
    for _ in range(N_EXTRA_TURNS):
        frames.extend(turn1_q)
        durations.extend(turn1_dur)

    print(save_gif(frames, durations, FIGS / "fig9a_slip_error_propagation_3d.gif", loop=0))


def parse_lr_stats(ws, prefix, x_map):
    pat = re.compile(rf"^{re.escape(prefix)}(\d+)T(\d+)$")
    groups = {}
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=1, max_col=2, values_only=True):
        tid, val = row
        if isinstance(tid, str) and isinstance(val, (int, float)) and np.isfinite(val):
            m = pat.match(tid.strip())
            if m:
                gid = int(m.group(1))
                if gid in x_map:
                    groups.setdefault(gid, []).append(float(val))
    gids = sorted(groups.keys(), key=lambda g: x_map[g])
    xs, errs = [], []
    rel_r = SIGMA_R_M / R_M
    for gid in gids:
        arr = np.array(groups[gid], dtype=float)
        if len(arr) >= 2:
            cv = float(arr.std(ddof=1) / arr.mean())
            xs.append(float(x_map[gid]))
            errs.append(float(np.hypot(cv, rel_r) * 100.0))
    return gids, np.array(xs, dtype=float), np.array(errs, dtype=float)


def build_accel_2d_figure(data_panels, dpi):
    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig = plt.figure(figsize=(WIDTH_PX / GIF_DPI, HEIGHT_PX / GIF_DPI), dpi=dpi, facecolor="white")
    fig.subplots_adjust(left=0.075, right=0.97, bottom=0.145, top=0.77, wspace=0.18)
    fig.suptitle("Angular Acceleration Error Propagation", fontsize=26.0, fontweight="bold", y=0.93)
    fig.text(0.012, 0.015, "Code and Graphs by Smyan Reddy", fontsize=10.5, color="#444444", ha="left", va="bottom")

    surf_order = [3, 1, 5, 6, 2, 4]
    handles = [
        mlines.Line2D(
            [], [], color=ROLL_SURFACE_INFO[gid]["color"],
            marker=ROLL_SURFACE_INFO[gid]["marker"],
            mfc="white", mec=ROLL_SURFACE_INFO[gid]["color"],
            ms=6.4, mew=1.5, ls="none", label=ROLL_SURFACE_INFO[gid]["name"],
        )
        for gid in surf_order
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.865),
        ncol=6, columnspacing=1.3, handletextpad=0.35, fontsize=10.2, frameon=False,
    )

    axes = []
    for idx, p in enumerate(data_panels):
        ax = fig.add_subplot(1, 3, idx + 1)
        ax.set_xlim(*p["xlim"])
        ax.set_xticks(p["xticks"])
        ax.set_ylim(0.0, 34.0)
        ax.set_yticks([0, 10, 20, 30])
        ax.tick_params(axis="both", which="both", direction="in", top=True, right=True,
                       length=5.0, width=1.1, labelsize=10.2, pad=5, colors="#111111")
        ax.set_xlabel(p["xlabel"], fontsize=11.5, labelpad=6, color="#111111")
        if idx == 0:
            ax.set_ylabel("Propagated uncertainty (%)", fontsize=11.5, labelpad=6, color="#111111")
        else:
            ax.set_yticklabels([])
        ax.set_title(p["title"], fontsize=14.5, fontweight="bold", pad=8)
        ax.grid(False)
        for sp in ("top", "right", "left", "bottom"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_color("#111111")
            ax.spines[sp].set_linewidth(1.15)
        axes.append(ax)

    return fig, axes


def draw_accel_2d(axes, data_panels, frac):
    arts = []
    for ax, p in zip(axes, data_panels):
        xs, ys = p["xs"], p["ys"]
        x_cut = p["xlim"][0] + (p["xlim"][1] - p["xlim"][0]) * frac if frac < 1.0 else None
        if x_cut is not None:
            m = xs <= x_cut + 1e-9
            xd, yd = xs[m], ys[m]
            gids_d = [g for g, keep in zip(p["gids"], m) if keep]
        else:
            xd, yd, gids_d = xs, ys, p["gids"]

        if len(xd) >= 2:
            fill = ax.fill_between(xd, 0.0, yd, color=p["color"], alpha=0.14, edgecolor="none", zorder=2)
            ln, = ax.plot(xd, yd, color=p["color"], lw=2.2, zorder=3)
            arts.extend([fill, ln])

        if p["is_surface"]:
            for xv, yv, gid in zip(xd, yd, gids_d):
                info = ROLL_SURFACE_INFO[gid]
                pt, = ax.plot(
                    [xv], [yv], linestyle="none", marker=info["marker"],
                    mfc="white", mec=info["color"], ms=6.8, mew=1.7, zorder=4,
                )
                arts.append(pt)
        elif len(xd) > 0:
            pt, = ax.plot(
                xd, yd, linestyle="none", marker=p["marker"],
                mfc="white", mec=p["color"], ms=6.2, mew=1.5, zorder=4,
            )
            arts.append(pt)
    return arts


def render_accel_2d():
    wb = openpyxl.load_workbook(DATA / "Linear Regression.xlsx", data_only=True)
    gh, xh, yh = parse_lr_stats(wb["Height Testing"], "H", HEIGHT_MAP_M)
    gs, xs, ys = parse_lr_stats(wb["Surface Testing"], "SC", {k: v["mu"] for k, v in ROLL_SURFACE_INFO.items()})
    gp, xp, yp = parse_lr_stats(wb["Pressure Testing"], "P", PRESSURE_MAP_PSI)

    data_panels = [
        dict(
            title="Height", gids=gh, xs=xh, ys=yh, color="#0072B2", marker="o",
            xlim=(0.28, 0.52), xticks=[0.30, 0.40, 0.50], xlabel="Height (m)", is_surface=False,
        ),
        dict(
            title="Surface", gids=gs, xs=xs, ys=ys, color="#475569", marker="o",
            xlim=(0.41, 0.80), xticks=[0.4, 0.5, 0.6, 0.7, 0.8], xlabel=r"Friction coefficient ($\mu_k$)", is_surface=True,
        ),
        dict(
            title="Pressure", gids=gp, xs=xp, ys=yp, color="#D55E00", marker="s",
            xlim=(3.0, 32.0), xticks=[5, 10, 15, 20, 25, 30], xlabel="Pressure (psi)", is_surface=False,
        ),
    ]
    print(f"fig9b (Angular Acceleration 2D): height={yh.min():.2f}..{yh.max():.2f}%, surface={ys.min():.2f}..{ys.max():.2f}%, pressure={yp.min():.2f}..{yp.max():.2f}%")

    # Static preview PNG in scratch/
    fig_p, axes_p = build_accel_2d_figure(data_panels, PNG_DPI)
    draw_accel_2d(axes_p, data_panels, 1.0)
    out_png = PREVIEW_DIR / "preview_fig9b_2d.png"
    fig_p.savefig(out_png, dpi=PNG_DPI, facecolor="white")
    plt.close(fig_p)
    print(f"wrote preview {out_png}")

    # Standardized 2D sweep GIF (1024x576, 60 frames, 6.04 s, play-once)
    fig_g, axes_g = build_accel_2d_figure(data_panels, GIF_DPI)
    frames, durations = [], []
    for k in range(N_SWEEP_2D):
        frac = 1.0 if k == N_SWEEP_2D - 1 else k / float(N_SWEEP_2D - 1)
        temps = draw_accel_2d(axes_g, data_panels, frac)
        qf, _ = capture_frame(fig_g)
        frames.append(qf)
        durations.append(DURATION_2D_MS if k < N_SWEEP_2D - 1 else FINAL_HOLD_2D_MS)
        for a in temps:
            a.remove()
    plt.close(fig_g)

    print(save_gif(frames, durations, FIGS / "fig9b_accel_error_propagation.gif", loop=None))


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    only_2d = "--only-2d" in sys.argv
    if not only_2d:
        render_slip_3d()
    render_accel_2d()


if __name__ == "__main__":
    main()
