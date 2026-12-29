"""
Standardized 1x3 3D Error Propagation Analysis GIFs (Friction On a Roll):
  1. figures/friction_on_a_roll/fig9a_slip_error_propagation_3d.gif
     (Speed | Surface | Pressure)
     From raw_braking_points.csv, gyroscope noise = 0.05 rad/s:
       sigma_s = (sigma_w / w_back) * sqrt(1 + (w_front / w_back)^2)

  2. figures/friction_on_a_roll/fig9b_accel_error_propagation_3d.gif
     (Height | Surface | Pressure)
     From Linear Regression.xlsx, wheel radius = 0.33 m:
       sigma_a / a = sqrt((sigma_alpha / alpha)^2 + (sigma_r / r)^2)
       for radius uncertainty in [1, 2, 3, 4, 5] mm

Exact standardized repo 3D animation:
  1024x576 exact 16:9 (12.8 x 7.2 in @ 80 dpi)
  SWEEP_FRAMES=25 (5.0 s intro sweep), N_FRAMES_TURN=280, DURATION_MS=200,
  FINAL_HOLD_MS=3500, N_EXTRA_TURNS=1 -> 559 frames, 118.40 s, loop=0,
  128 colors, < 48.0 MB, 0 PNGs in repo.
"""
import re
import sys
from pathlib import Path

SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))

import matplotlib
matplotlib.use("Agg")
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
SIGMA_W = 0.05
SIGMA_R_MM = [1.0, 2.0, 3.0, 4.0, 5.0]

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
ROLL_SURFACE_MU = {1: 0.584, 2: 0.766, 3: 0.446, 4: 0.770, 5: 0.636, 6: 0.665}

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
    img_rgb = Image.frombuffer("RGBA", (w, h), buf, "raw", "RGBA", 0, 1).convert("RGB")
    return img_rgb.quantize(colors=GIF_COLORS, method=Image.Quantize.MEDIANCUT), img_rgb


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
    print(f"fig9a (Slip Ratio): max binned sigma_s = {max_sig:.4f}, zlim = (0, {z_top:.3f})")
    return panel_defs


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
    xs, cvs = [], []
    for gid in sorted(groups.keys(), key=lambda g: x_map[g]):
        arr = np.array(groups[gid], dtype=float)
        if len(arr) >= 2:
            xs.append(float(x_map[gid]))
            cvs.append(float(arr.std(ddof=1) / arr.mean()))
    return np.array(xs, dtype=float), np.array(cvs, dtype=float)


def build_accel_panels():
    wb = openpyxl.load_workbook(DATA / "Linear Regression.xlsx", data_only=True)
    xh, cvh = parse_lr_stats(wb["Height Testing"], "H", HEIGHT_MAP_M)
    xs, cvs = parse_lr_stats(wb["Surface Testing"], "SC", ROLL_SURFACE_MU)
    xp, cvp = parse_lr_stats(wb["Pressure Testing"], "P", PRESSURE_MAP_PSI)

    raw_defs = [
        dict(
            title="Height", xs=xh, cvs=cvh,
            xlim=(0.28, 0.52), xticks=[0.30, 0.40, 0.50], xlabel="Height (m)",
        ),
        dict(
            title="Surface", xs=xs, cvs=cvs,
            xlim=(0.41, 0.80), xticks=[0.4, 0.5, 0.6, 0.7, 0.8], xlabel=r"Friction coefficient ($\mu_k$)",
        ),
        dict(
            title="Pressure", xs=xp, cvs=cvp,
            xlim=(3.0, 32.0), xticks=[5, 10, 15, 20, 25, 30], xlabel="Pressure (psi)",
        ),
    ]

    max_err = 30.0
    for p in raw_defs:
        series = []
        for sr_mm, col, mk in zip(SIGMA_R_MM, PAL5, MARK5):
            rel_r = (sr_mm / 1000.0) / R_M
            zs = np.hypot(p["cvs"], rel_r) * 100.0
            max_err = max(max_err, float(zs.max()))
            series.append(dict(y=float(sr_mm), color=col, marker=mk, xs=p["xs"], zs=zs))
        p["series"] = series
        p["ylim"] = (0.5, 5.5)
        p["yticks"] = [1, 2, 3, 4, 5]
        p["yticklabels"] = ["1", "2", "3", "4", "5"]
        p["ylabel"] = "Radius uncertainty (mm)"
        p["zlabel"] = "Propagated uncertainty (%)"
        p["x_start"], p["x_end"] = float(p["xs"].min()), float(p["xs"].max())

    z_top = max(32.0, float(np.ceil(max_err / 5.0) * 5.0))
    for p in raw_defs:
        p["zlim"] = (0.0, z_top)
        p["zticks"] = [0, 10, 20, 30] if z_top <= 35.0 else [0, 10, 20, 30, 40]
    print(f"fig9b (Angular Acceleration): max error = {max_err:.2f}%, zlim = (0, {z_top:.0f}%)")
    return raw_defs


def draw_series(ax, series, x_cutoff=None):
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


def render_1x3(panel_specs, out_path, suptitle, title_fs, note_text, preview_prefix):
    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig = plt.figure(figsize=(12.8, 7.2), dpi=GIF_DPI, facecolor="white")
    fig.subplots_adjust(left=0.025, right=0.945, bottom=0.085, top=0.77, wspace=0.10)
    fig.suptitle(suptitle, fontsize=title_fs, fontweight="bold", y=0.92)
    fig.text(0.012, 0.015, "Code and Graphs by Smyan Reddy", fontsize=10.5, color="#444444", ha="left", va="bottom")
    fig.text(0.988, 0.015, note_text, fontsize=9.8, color="#555555", ha="right", va="bottom")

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

    # Turn 0: 5.0 s progressive sweep (i=0..24) + cosine-eased 360 deg turn (i=0..279)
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
            temps.extend(draw_series(ax, sp["series"], x_cutoff=xc))
        qf, rgb = capture_frame(fig)
        turn0_q.append(qf)
        turn0_dur.append(DURATION_MS if i < N_FRAMES_TURN - 1 else FINAL_HOLD_MS)
        if i == 25:
            rgb.save(PREVIEW_DIR / f"{preview_prefix}_q25.png")
        elif i == 95:
            rgb.save(PREVIEW_DIR / f"{preview_prefix}_q95.png")
        for a in temps:
            a.remove()

    # Turn 1: full data for i=1..279 (reuse i=25..279 from Turn 0)
    for ax, sp in zip(axes, panel_specs):
        draw_series(ax, sp["series"], x_cutoff=None)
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

    print(save_gif(frames, durations, out_path))


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    render_1x3(
        panel_specs=build_slip_panels(),
        out_path=FIGS / "fig9a_slip_error_propagation_3d.gif",
        suptitle="Slip Ratio Error Propagation",
        title_fs=28.0,
        note_text="Gyroscope noise = 0.05 rad/s",
        preview_prefix="preview_fig9a",
    )

    render_1x3(
        panel_specs=build_accel_panels(),
        out_path=FIGS / "fig9b_accel_error_propagation_3d.gif",
        suptitle="Angular Acceleration Error Propagation",
        title_fs=26.0,
        note_text="Wheel radius = 0.33 m",
        preview_prefix="preview_fig9b",
    )


if __name__ == "__main__":
    main()
