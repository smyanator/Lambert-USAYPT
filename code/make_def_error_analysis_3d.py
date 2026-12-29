"""
Standardized 1x2 3D Deformation Error Analysis GIF:
  figures/friction_on_a_roll/fig8_deformation_error_analysis_3d.gif
  (Trial-by-Trial Variation: Angular Acceleration | Work Against Motion)

Reads data/friction_on_a_roll/Tire Deflections.xlsx (sheet "Retest") and the 6
finite-pressure deformation CSVs (T1: 0 psi, T2: 5 psi, T3: 10 psi, T4: 15 psi,
T5: 20 psi, T8: 24 psi). Reuses find_clean_trials() and MASS_KG = 84.69 from
make_deformation_work_3d.py so per-trial Work Against Motion matches fig3 identically.

Exact standardized animation matching fig2, fig6, fig7:
  1024x576 exact 16:9, SWEEP_FRAMES=25 (5.0 s intro sweep), N_FRAMES_TURN=280,
  DURATION_MS=200, FINAL_HOLD_MS=3500, N_EXTRA_TURNS=1 -> 559 frames, 118.40 s,
  loop=0, 128 colors, < 48.0 MB, 0 PNGs in repo.
  Vertical ribbons (alpha=0.14), crisp lw=2.0 lines, hollow markers (ms=4.2, mew=1.2),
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
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import openpyxl
import pandas as pd
from PIL import Image
import pubstyle as ps

from make_deformation_work_3d import CSV_DIR, CSV_MAP, DATA, FIGS, MASS_KG, find_clean_trials

PAL6 = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#000000"]
MARK6 = ["o", "s", "^", "D", "v", "P"]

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


def load_deformation_trials():
    wb = openpyxl.load_workbook(DATA / "Tire Deflections.xlsx", data_only=True)
    ws = wb["Retest"]

    aa_groups = {}
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=9, max_col=10, values_only=True):
        trial, aa = row
        if isinstance(trial, (int, float)) and isinstance(aa, (int, float)) and np.isfinite(aa):
            aa_groups.setdefault(int(trial), []).append(float(aa))

    aa_series, w_series = [], []
    finite_rows = []
    for tid, fname in CSV_MAP:
        row_idx = tid + 1
        p_raw = ws.cell(row_idx, 1).value
        if not (isinstance(p_raw, (int, float)) and np.isfinite(p_raw)):
            continue
        p_val = float(p_raw)
        r_loaded = float(ws.cell(row_idx, 3).value)
        aa_vals = np.array(aa_groups[tid], dtype=float)
        alpha_sh = float(aa_vals.mean())

        df_csv = pd.read_csv(CSV_DIR / fname)
        t = df_csv["Elapsed Seconds"].to_numpy(dtype=float)
        w = df_csv["Angular Velocity-Z (radian/s)"].to_numpy(dtype=float)
        runs = find_clean_trials(t, w)
        areas = np.array([r["area"] for r in runs], dtype=float)
        works = MASS_KG * (alpha_sh * r_loaded) * (areas * r_loaded)
        finite_rows.append((p_val, tid, aa_vals, works))

    finite_rows.sort(key=lambda item: item[0])
    for i, (p_val, tid, aa_vals, works) in enumerate(finite_rows):
        col, mk = PAL6[i], MARK6[i]
        print(f"  T{tid} ({p_val:4.0f} psi): n_aa={len(aa_vals)} ({aa_vals.min():.2f}..{aa_vals.max():.2f} rad/s^2) | n_W={len(works)} ({works.min():.1f}..{works.max():.1f} J)")
        aa_series.append(dict(y=p_val, color=col, marker=mk, xs=np.arange(1, len(aa_vals) + 1, dtype=float), zs=aa_vals))
        w_series.append(dict(y=p_val, color=col, marker=mk, xs=np.arange(1, len(works) + 1, dtype=float), zs=works))
    return aa_series, w_series


def main():
    aa_series, w_series = load_deformation_trials()
    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig = plt.figure(figsize=(12.8, 7.2), dpi=GIF_DPI, facecolor="white")
    fig.subplots_adjust(left=0.055, right=0.945, bottom=0.06, top=0.80, wspace=0.14)
    fig.suptitle("Deformation Error Analysis: Trial-by-Trial Variation", fontsize=23.5, fontweight="bold", y=0.935)
    fig.text(0.012, 0.015, "Code and Graphs by Smyan Reddy", fontsize=10.5, color="#444444", ha="left", va="bottom")

    specs = [
        dict(
            title="Angular Acceleration", series=aa_series,
            zlim=(0.0, 1.7), zticks=[0.0, 0.4, 0.8, 1.2, 1.6],
            zlabel="Angular Acceleration (rad/s²)",
        ),
        dict(
            title="Work Against Motion", series=w_series,
            zlim=(100.0, 320.0), zticks=[100, 150, 200, 250, 300],
            zlabel="Work Against Motion (J)",
        ),
    ]

    axes = []
    for idx, sp in enumerate(specs):
        ax = fig.add_subplot(1, 2, idx + 1, projection="3d")
        style_3d_axes(ax)
        ax.set_box_aspect((1.15, 1.05, 0.95), zoom=1.02)
        ax.set_xlim(0.7, 7.3)
        ax.set_xticks([1, 2, 3, 4, 5, 6, 7])
        ax.tick_params(axis="x", labelsize=10.2, pad=2)
        ax.set_ylim(-1.5, 26.0)
        ax.set_yticks([0, 5, 10, 15, 20, 25])
        ax.tick_params(axis="y", labelsize=10.2, pad=2)
        ax.set_zlim(*sp["zlim"])
        ax.set_zticks(sp["zticks"])
        ax.tick_params(axis="z", labelsize=10.0, pad=3)
        ax.set_xlabel("Trial #", labelpad=6, fontsize=12.0)
        ax.set_ylabel("Tire Pressure (psi)", labelpad=8, fontsize=12.0)
        ax.set_zlabel(sp["zlabel"], labelpad=8, fontsize=11.8)
        ax.set_title(sp["title"], fontsize=15.0, fontweight="bold", y=1.04, pad=2)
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
                              mfc="white", mec=col, ms=4.2, mew=1.2, zorder=5)
                arts.append(pt)
        return arts

    frames, durations = [], []
    for i in range(N_FRAMES_TURN):
        t = i / float(N_FRAMES_TURN - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        az = -52.0 + 360.0 * ease
        xc = None if i >= SWEEP_FRAMES - 1 else 1.0 + 6.0 * (i / float(SWEEP_FRAMES - 1))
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

    print(save_gif(frames, durations, FIGS / "fig8_deformation_error_analysis_3d.gif"))


if __name__ == "__main__":
    main()
