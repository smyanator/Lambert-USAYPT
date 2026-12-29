"""
Standing Waves: 3D Grouped Bar Chart of Guitar Fretting % Deviation (all 6 strings x Frets 1-12):
  figures/standing_waves/sw4_guitar_pct_dev_3d.gif

Exact standardized 4:3 3D animation matching the rest of Standing Waves:
  800x600 exact 4:3, SWEEP_FRAMES=25 (5.0 s progressive reveal by fret),
  N_FRAMES_TURN=280, DURATION_MS=200, FINAL_HOLD_MS=3500, N_EXTRA_TURNS=1
  -> 559 frames, ~55.8 s/turn, 118.40 s total, loop=0, 128 colors, < 48.0 MB,
  0 PNGs left in repo.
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
import numpy as np
import pandas as pd
from PIL import Image
import pubstyle as ps

from make_sw_guitar_pct_dev import DATA, FIGS, PAL6, STRINGS

SWEEP_FRAMES = 25
N_FRAMES_TURN = 280
DURATION_MS = 200
FINAL_HOLD_MS = 3500
N_EXTRA_TURNS = 1
DPI = 80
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
    df = pd.read_csv(DATA / "guitar_pct_dev.csv")
    bars = []
    for idx, (_, s_name, s_lbl) in enumerate(STRINGS):
        sub = df[df["string"] == s_name].sort_values("fret")
        for fret, val in zip(sub["fret"].to_numpy(float), sub["pct_dev"].to_numpy(float)):
            bars.append((fret, float(idx + 1), val, PAL6[idx]))

    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False

    fig = plt.figure(figsize=(10.0, 7.5), dpi=DPI, facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(left=0.04, right=0.92, bottom=0.04, top=0.90)
    style_3d_axes(ax)
    ax.set_box_aspect((1.48, 1.15, 0.88), zoom=1.12)

    ax.set_xlim(0.4, 12.6)
    ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    ax.set_ylim(0.4, 6.6)
    ax.set_yticks([1, 2, 3, 4, 5, 6])
    ax.set_yticklabels(["E4", "B3", "G3", "D3", "A2", "E2"], fontsize=10.2, va="center")
    ax.set_zlim(-1.6, 1.8)
    ax.set_zticks([-1.5, -0.5, 0.5, 1.5])
    ax.tick_params(axis="x", labelsize=10.2, pad=2)
    ax.tick_params(axis="z", labelsize=10.2, pad=3)

    ax.set_xlabel("Fret Number", labelpad=9, fontsize=12.5)
    ax.set_ylabel("Guitar String", labelpad=10, fontsize=12.5)
    ax.set_zlabel("Percent Deviation (%)", labelpad=9, fontsize=12.5)

    fig.suptitle("Standing Waves: Pitch Deviation vs. Fret Number and String", y=0.955, fontsize=14.5, fontweight="bold")

    dx, dy = 0.58, 0.52

    def draw_bars(max_fret=None):
        arts = []
        sub = [b for b in bars if max_fret is None or b[0] <= max_fret + 1e-9]
        if not sub:
            return arts
        xs = np.array([b[0] - dx / 2.0 for b in sub], dtype=float)
        ys = np.array([b[1] - dy / 2.0 for b in sub], dtype=float)
        z_vals = np.array([b[2] for b in sub], dtype=float)
        zs = np.minimum(0.0, z_vals)
        dz = np.abs(z_vals)
        cols = [b[3] for b in sub]
        coll = ax.bar3d(xs, ys, zs, dx, dy, dz, color=cols, alpha=0.90,
                        edgecolor="#222222", linewidth=0.4, shade=True)
        arts.append(coll)
        return arts

    frames, durations = [], []
    for i in range(N_FRAMES_TURN):
        t = i / float(N_FRAMES_TURN - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        ax.view_init(elev=24.0, azim=-52.0 + 360.0 * ease)
        mf = None if i >= SWEEP_FRAMES - 1 else 1.0 + 11.0 * (i / float(SWEEP_FRAMES - 1))
        arts = draw_bars(max_fret=mf)
        frames.append(capture_frame(fig))
        durations.append(DURATION_MS if i < N_FRAMES_TURN - 1 else FINAL_HOLD_MS)
        for a in arts:
            a.remove()

    draw_bars(max_fret=None)
    spin_frames, spin_durations = [], []
    for i in range(1, N_FRAMES_TURN):
        t = i / float(N_FRAMES_TURN - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        ax.view_init(elev=24.0, azim=-52.0 + 360.0 * ease)
        spin_frames.append(capture_frame(fig))
        spin_durations.append(DURATION_MS if i < N_FRAMES_TURN - 1 else FINAL_HOLD_MS)
    plt.close(fig)

    for _ in range(N_EXTRA_TURNS):
        frames.extend(spin_frames)
        durations.extend(spin_durations)

    print(save_gif(frames, durations, FIGS / "sw4_guitar_pct_dev_3d.gif"))


if __name__ == "__main__":
    main()
