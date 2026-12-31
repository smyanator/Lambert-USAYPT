"""
Standing Waves: 4 seamless-loop 4:3 physics animations (loop=0, 0 PNGs in repo):
  1. figures/standing_waves/sw9a_harmonics_animation.gif
     (3D turntable of string harmonics n = 1, 2, 3, 4 at L = 1.50 m, 800x600)
  2. figures/standing_waves/sw9b_superposition_animation.gif
     (Forward + reflected traveling waves summing into n = 3 standing wave, 960x720)
  3. figures/standing_waves/sw9c_fretted_guitar_animation.gif
     (6th string E2 at Frets 0, 5, 7, 12 oscillating at measured frequency ratios, 960x720)
  4. figures/standing_waves/sw9d_air_harmonics_animation.gif
     (3D turntable of open-open air column sound harmonics n = 1, 2, 3, 4, 800x600)
"""
import sys
from pathlib import Path

SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import openpyxl
import pandas as pd
from PIL import Image
import pubstyle as ps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data" / "standing_waves"
FIGS = ROOT / "figures" / "standing_waves"
PREVIEW_DIR = Path("/Users/smyan/.gemini/antigravity/brain/9ca8046d-a043-4e4c-987a-606b19be2e7a/scratch")
FIGS.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

WIDTH_PX, HEIGHT_PX = 960, 720
GIF_DPI = 80
GIF_COLORS = 128
MAX_MB = 48.0


def style_journal_ax(ax):
    ax.grid(False)
    ax.tick_params(
        axis="both", which="both", direction="in", top=True, right=True,
        length=4.5, width=1.0, labelsize=10.5, colors="#111111",
    )
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#111111")
        ax.spines[sp].set_linewidth(1.1)


def capture_frame(fig, size=(WIDTH_PX, HEIGHT_PX)):
    fig.canvas.draw()
    buf = fig.canvas.buffer_rgba()
    img_rgb = Image.frombuffer("RGBA", size, buf, "raw", "RGBA", 0, 1).convert("RGB")
    return img_rgb.quantize(colors=GIF_COLORS, method=Image.Quantize.MEDIANCUT), img_rgb


def save_loop_gif(frames, duration_ms, out_path, size=(WIDTH_PX, HEIGHT_PX)):
    frames[0].save(
        out_path, save_all=True, append_images=frames[1:],
        duration=duration_ms, loop=0, optimize=True,
    )
    total_ms = sum(duration_ms) if isinstance(duration_ms, list) else len(frames) * duration_ms
    sz = out_path.stat().st_size / (1024 * 1024)
    print(f"wrote {out_path.name:36s} | {size[0]}x{size[1]} | frames={len(frames)} | dur={total_ms/1000:.2f} s | size={sz:.2f} MB")
    if sz > MAX_MB:
        raise RuntimeError(f"{out_path.name} exceeded {MAX_MB} MB ({sz:.2f} MB)")


def style_3d_ax(ax):
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = True
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 1.0))
        axis.pane.set_edgecolor("#CCCCCC")
        axis._axinfo["grid"]["color"] = (0.85, 0.85, 0.85, 1.0)
        axis._axinfo["grid"]["linewidth"] = 0.6


def build_sw9a_harmonics():
    df = pd.read_csv(DATA / "inv_length_vs_freq.csv")
    L = 1.50
    sub = df[np.isclose(df["length_m"], L)].set_index("harmonic")["freq_Hz"].to_dict()
    f2, f3, f4 = float(sub[2]), float(sub[3]), float(sub[4])
    v_avg = float(np.mean([2.0 * L * f2 / 2.0, 2.0 * L * f3 / 3.0, 2.0 * L * f4 / 4.0]))
    f1 = v_avg / (2.0 * L)
    freqs = {1: f1, 2: f2, 3: f3, 4: f4}
    print(f"sw9a 3D L={L:.2f} m (v={v_avg:.2f} m/s): f1={f1:.1f}, f2={f2:.1f}, f3={f3:.1f}, f4={f4:.1f} Hz")

    colors = {1: "#0072B2", 2: "#E69F00", 3: "#009E73", 4: "#D55E00"}
    w_px, h_px = 800, 600
    n_frames = 280
    duration_ms = 200
    final_hold_ms = 3500
    x = np.linspace(0.0, L, 180)
    amp = 0.85

    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    fig = plt.figure(figsize=(w_px / GIF_DPI, h_px / GIF_DPI), dpi=GIF_DPI, facecolor="white")
    fig.subplots_adjust(left=0.04, right=0.94, bottom=0.06, top=0.86)
    ax = fig.add_subplot(111, projection="3d")
    style_3d_ax(ax)
    ax.set_box_aspect((1.35, 1.15, 0.80), zoom=1.06)

    fig.suptitle("Standing Wave Harmonics", fontsize=20.0, fontweight="bold", y=0.945)
    fig.text(0.018, 0.018, "Code and Graphs by Smyan Reddy", fontsize=10.0, color="#444444", ha="left", va="bottom")

    wave_lines = []
    for n in [1, 2, 3, 4]:
        col = colors[n]
        y_val = freqs[n]
        y_plane = np.full_like(x, y_val)
        env = amp * np.abs(np.sin(n * np.pi * x / L))
        verts = list(zip(x, y_plane, env)) + list(zip(x[::-1], y_plane[::-1], -env[::-1]))
        poly = Poly3DCollection([verts], facecolors=col, edgecolors="none", alpha=0.10)
        ax.add_collection3d(poly)
        ax.plot(x, y_plane, np.zeros_like(x), color="#CCCCCC", lw=0.8, zorder=1)
        ax.plot(x, y_plane, env, color=col, ls=":", lw=0.9, alpha=0.45, zorder=2)
        ax.plot(x, y_plane, -env, color=col, ls=":", lw=0.9, alpha=0.45, zorder=2)
        ln, = ax.plot(x, y_plane, np.zeros_like(x), color=col, lw=2.8, zorder=10)
        wave_lines.append((n, y_val, ln))
        x_nodes = np.linspace(0.0, L, n + 1)
        ax.plot(
            x_nodes, np.full_like(x_nodes, y_val), np.zeros_like(x_nodes),
            linestyle="none", marker="o", mfc="white", mec="#111111",
            ms=5.8, mew=1.4, zorder=12,
        )

    ax.set_xlim(0.0, L)
    ax.set_xticks([0.0, 0.5, 1.0, 1.5])
    ax.set_ylim(8.0, 62.0)
    ax.set_yticks([10, 20, 30, 40, 50, 60])
    ax.set_zlim(-1.1, 1.1)
    ax.set_zticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.tick_params(axis="x", labelsize=10.0, pad=2)
    ax.tick_params(axis="y", labelsize=10.0, pad=2)
    ax.tick_params(axis="z", labelsize=10.0, pad=3)
    ax.set_xlabel("Position along string (m)", labelpad=8, fontsize=11.5)
    ax.set_ylabel("Frequency (Hz)", labelpad=8, fontsize=11.5)
    ax.set_zlabel("Normalized displacement", labelpad=8, fontsize=11.5)

    frames = []
    durations = []
    for k in range(n_frames):
        t = k / float(n_frames - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        az = -52.0 + 360.0 * ease
        ax.view_init(elev=24.0, azim=az)
        for n, y_val, ln in wave_lines:
            z = amp * np.sin(n * np.pi * x / L) * np.cos(2.0 * np.pi * (4 * n) * t)
            ln.set_data_3d(x, np.full_like(x, y_val), z)
        qf, rgb = capture_frame(fig, size=(w_px, h_px))
        frames.append(qf)
        durations.append(duration_ms if k < n_frames - 1 else final_hold_ms)
        if k == 5:
            rgb.save(PREVIEW_DIR / "preview_sw9a_3d_q1.png")
        elif k == 36:
            rgb.save(PREVIEW_DIR / "preview_sw9a_3d_q2.png")
    plt.close(fig)

    save_loop_gif(frames, durations, FIGS / "sw9a_harmonics_animation.gif", size=(w_px, h_px))


def build_sw9b_superposition():
    L = 1.50
    n = 3
    k_w = n * np.pi / L
    x = np.linspace(0.0, L, 300)
    n_frames = 72
    duration_ms = 50

    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    fig = plt.figure(figsize=(WIDTH_PX / GIF_DPI, HEIGHT_PX / GIF_DPI), dpi=GIF_DPI, facecolor="white")
    ax = fig.add_axes([0.105, 0.125, 0.855, 0.68], facecolor="white")
    style_journal_ax(ax)
    fig.suptitle(f"Standing Wave From Wave Superposition (n = {n}, L = {L:.2f} m)", fontsize=20.0, fontweight="bold", y=0.945)
    fig.text(0.016, 0.016, "Code and Graphs by Smyan Reddy", fontsize=10.5, color="#444444", ha="left", va="bottom")

    handles = [
        mlines.Line2D([], [], color="#0072B2", ls="--", lw=2.0, label="Forward wave"),
        mlines.Line2D([], [], color="#E69F00", ls="--", lw=2.0, label="Reflected wave"),
        mlines.Line2D([], [], color="#D55E00", lw=3.0, label="Standing wave (sum)"),
        mlines.Line2D([], [], color="#111111", marker="o", mfc="white", mec="#111111",
                      ms=6.5, mew=1.5, ls="none", label="Node"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.885),
        ncol=4, columnspacing=1.5, handlelength=2.2, fontsize=11.0, frameon=False,
    )

    env = np.abs(np.sin(k_w * x))
    ax.axhline(0.0, color="#CCCCCC", lw=0.9, zorder=1)
    ax.fill_between(x, -env, env, color="#D55E00", alpha=0.10, linewidth=0, zorder=1.2)
    ax.plot(x, env, color="#D55E00", ls=":", lw=1.0, alpha=0.45, zorder=1.5)
    ax.plot(x, -env, color="#D55E00", ls=":", lw=1.0, alpha=0.45, zorder=1.5)

    ln_plus, = ax.plot(x, np.zeros_like(x), color="#0072B2", ls="--", lw=1.9, alpha=0.82, zorder=2.5)
    ln_minus, = ax.plot(x, np.zeros_like(x), color="#E69F00", ls="--", lw=1.9, alpha=0.82, zorder=2.5)
    ln_sum, = ax.plot(x, np.zeros_like(x), color="#D55E00", lw=3.2, zorder=3.5)

    x_nodes = np.linspace(0.0, L, n + 1)
    ax.plot(
        x_nodes, np.zeros_like(x_nodes), linestyle="none",
        marker="o", mfc="white", mec="#111111", ms=7.8, mew=1.7, zorder=4.5,
    )

    ax.set_xlim(-0.03, L + 0.03)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50])
    ax.set_ylim(-1.25, 1.25)
    ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_xlabel("Position along string (m)", fontsize=13.5, labelpad=7)
    ax.set_ylabel("Normalized displacement", fontsize=13.5, labelpad=8)

    frames = []
    for k in range(n_frames):
        phase = 2.0 * np.pi * (k / float(n_frames))
        y_plus = 0.5 * np.sin(k_w * x - phase)
        y_minus = 0.5 * np.sin(k_w * x + phase)
        ln_plus.set_ydata(y_plus)
        ln_minus.set_ydata(y_minus)
        ln_sum.set_ydata(y_plus + y_minus)
        qf, rgb = capture_frame(fig)
        frames.append(qf)
        if k == 8:
            rgb.save(PREVIEW_DIR / "preview_sw9b_superposition.png")
    plt.close(fig)

    save_loop_gif(frames, duration_ms, FIGS / "sw9b_superposition_animation.gif")


def build_sw9c_fretted_guitar():
    ws = openpyxl.load_workbook(DATA / "USAYPT Data Standing Waves.xlsx", data_only=True)["Guitar Data"]
    L0 = float(ws.cell(2, 4).value)  # 0.638 m
    frets_info = [
        (0,  "E2", 6,  "#0072B2"),
        (5,  "A2", 8,  "#E69F00"),
        (7,  "B2", 9,  "#009E73"),
        (12, "E3", 12, "#D55E00"),
    ]
    tracks = []
    for fret, note, cycles, col in frets_info:
        r = 2 + fret
        L_f = float(ws.cell(r, 4).value)
        freq = float(ws.cell(r, 16).value)
        tracks.append(dict(fret=fret, note=note, L=L_f, freq=freq, cycles=cycles, color=col))
        print(f"sw9c Fret {fret:2d} ({note}): L={L_f:.3f} m, f={freq:.2f} Hz, cycles={cycles}")

    n_frames = 96
    duration_ms = 55
    amp = 0.72

    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    fig = plt.figure(figsize=(WIDTH_PX / GIF_DPI, HEIGHT_PX / GIF_DPI), dpi=GIF_DPI, facecolor="white")
    axes = fig.subplots(4, 1, sharex=True)
    fig.subplots_adjust(left=0.075, right=0.96, bottom=0.10, top=0.815, hspace=0.38)
    fig.suptitle("Fretted Guitar String Standing Waves (6th String, E2)", fontsize=20.5, fontweight="bold", y=0.95)
    fig.text(0.016, 0.016, "Code and Graphs by Smyan Reddy", fontsize=10.5, color="#444444", ha="left", va="bottom")

    handles = [
        mlines.Line2D([], [], color="#0072B2", lw=2.8, label="Active vibrating length"),
        mlines.Line2D([], [], color="#AAAAAA", lw=2.2, label="Stopped length"),
        mlines.Line2D([], [], color="#111111", marker="o", mfc="#111111", mec="#111111",
                      ms=6.0, ls="none", label="Fret position"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.892),
        ncol=3, columnspacing=2.2, handlelength=2.2, fontsize=11.5, frameon=False,
    )

    wave_artists = []
    for tr, ax in zip(tracks, axes):
        style_journal_ax(ax)
        x_fret = L0 - tr["L"]
        x_act = np.linspace(x_fret, L0, 220)
        env = amp * np.sin(np.pi * (x_act - x_fret) / tr["L"])

        if x_fret > 1e-6:
            ax.plot([0.0, x_fret], [0.0, 0.0], color="#AAAAAA", lw=2.2, zorder=2)
        ax.fill_between(x_act, -env, env, color=tr["color"], alpha=0.14, linewidth=0, zorder=1.5)
        ax.plot(x_act, env, color=tr["color"], ls=":", lw=1.0, alpha=0.55, zorder=2)
        ax.plot(x_act, -env, color=tr["color"], ls=":", lw=1.0, alpha=0.55, zorder=2)
        ln, = ax.plot(x_act, np.zeros_like(x_act), color=tr["color"], lw=2.8, zorder=3)
        wave_artists.append((tr, x_act, x_fret, ln))

        # Nut, bridge, and fret markers
        ax.axvline(x_fret, color="#222222", lw=1.8, alpha=0.85, zorder=3.5)
        ax.plot([x_fret], [0.0], marker="o", color="#111111", ms=6.2, zorder=4.5)
        ax.plot([L0], [0.0], marker="o", mfc="white", mec="#111111", ms=6.2, mew=1.4, zorder=4.5)

        ax.set_xlim(-0.015, L0 + 0.015)
        ax.set_ylim(-1.05, 1.05)
        ax.set_yticks([])
        ax.set_title(
            f"Fret {tr['fret']} ({tr['note']}): L = {tr['L']:.3f} m, f = {tr['freq']:.1f} Hz",
            fontsize=11.8, fontweight="bold", loc="left", pad=4, color="#111111",
        )

    axes[-1].set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    axes[-1].set_xlabel("Position from nut to bridge (m)", fontsize=13.0, labelpad=6)

    frames = []
    for k in range(n_frames):
        frac = k / float(n_frames)
        for tr, x_act, x_fret, ln in wave_artists:
            y = amp * np.sin(np.pi * (x_act - x_fret) / tr["L"]) * np.cos(2.0 * np.pi * tr["cycles"] * frac)
            ln.set_ydata(y)
        qf, rgb = capture_frame(fig)
        frames.append(qf)
        if k == 1:
            rgb.save(PREVIEW_DIR / "preview_sw9c_fretted_guitar.png")
    plt.close(fig)

    save_loop_gif(frames, duration_ms, FIGS / "sw9c_fretted_guitar_animation.gif")


def build_sw9d_air_harmonics():
    L = 1.00
    v_air = 343.0
    freqs = {n: n * v_air / (2.0 * L) for n in [1, 2, 3, 4]}
    print(
        f"sw9d 3D open-open air column L={L:.2f} m (v={v_air:.1f} m/s): "
        f"f1={freqs[1]:.1f}, f2={freqs[2]:.1f}, f3={freqs[3]:.1f}, f4={freqs[4]:.1f} Hz"
    )

    colors = {1: "#0072B2", 2: "#E69F00", 3: "#009E73", 4: "#D55E00"}
    w_px, h_px = 800, 600
    n_frames = 280
    duration_ms = 200
    final_hold_ms = 3500
    x = np.linspace(0.0, L, 180)
    amp = 0.85

    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    fig = plt.figure(figsize=(w_px / GIF_DPI, h_px / GIF_DPI), dpi=GIF_DPI, facecolor="white")
    fig.subplots_adjust(left=0.04, right=0.94, bottom=0.06, top=0.86)
    ax = fig.add_subplot(111, projection="3d")
    style_3d_ax(ax)
    ax.set_box_aspect((1.35, 1.15, 0.80), zoom=1.06)

    fig.suptitle("Standing Sound Wave Harmonics (Air)", fontsize=19.5, fontweight="bold", y=0.945)
    fig.text(0.018, 0.018, "Code and Graphs by Smyan Reddy", fontsize=10.0, color="#444444", ha="left", va="bottom")

    wave_lines = []
    for n in [1, 2, 3, 4]:
        col = colors[n]
        y_val = freqs[n]
        y_plane = np.full_like(x, y_val)
        env = amp * np.abs(np.cos(n * np.pi * x / L))
        verts = list(zip(x, y_plane, env)) + list(zip(x[::-1], y_plane[::-1], -env[::-1]))
        poly = Poly3DCollection([verts], facecolors=col, edgecolors="none", alpha=0.10)
        ax.add_collection3d(poly)
        ax.plot(x, y_plane, np.zeros_like(x), color="#CCCCCC", lw=0.8, zorder=1)
        ax.plot(x, y_plane, env, color=col, ls=":", lw=0.9, alpha=0.45, zorder=2)
        ax.plot(x, y_plane, -env, color=col, ls=":", lw=0.9, alpha=0.45, zorder=2)
        ln, = ax.plot(x, y_plane, np.zeros_like(x), color=col, lw=2.8, zorder=10)
        wave_lines.append((n, y_val, ln))
        x_nodes = np.array([(2 * j + 1) * L / (2.0 * n) for j in range(n)])
        ax.plot(
            x_nodes, np.full_like(x_nodes, y_val), np.zeros_like(x_nodes),
            linestyle="none", marker="o", mfc="white", mec="#111111",
            ms=5.8, mew=1.4, zorder=12,
        )

    ax.set_xlim(0.0, L)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_ylim(100.0, 760.0)
    ax.set_yticks([200, 350, 500, 650])
    ax.set_zlim(-1.1, 1.1)
    ax.set_zticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.tick_params(axis="x", labelsize=10.0, pad=2)
    ax.tick_params(axis="y", labelsize=10.0, pad=2)
    ax.tick_params(axis="z", labelsize=10.0, pad=3)
    ax.set_xlabel("Position along air column (m)", labelpad=8, fontsize=11.5)
    ax.set_ylabel("Frequency (Hz)", labelpad=8, fontsize=11.5)
    ax.set_zlabel("Normalized air displacement", labelpad=8, fontsize=11.5)

    frames = []
    durations = []
    for k in range(n_frames):
        t = k / float(n_frames - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        az = -52.0 + 360.0 * ease
        ax.view_init(elev=24.0, azim=az)
        for n, y_val, ln in wave_lines:
            z = amp * np.cos(n * np.pi * x / L) * np.cos(2.0 * np.pi * (4 * n) * t)
            ln.set_data_3d(x, np.full_like(x, y_val), z)
        qf, rgb = capture_frame(fig, size=(w_px, h_px))
        frames.append(qf)
        durations.append(duration_ms if k < n_frames - 1 else final_hold_ms)
        if k == 5:
            rgb.save(PREVIEW_DIR / "preview_sw9d_air_3d.png")
    plt.close(fig)

    save_loop_gif(frames, durations, FIGS / "sw9d_air_harmonics_animation.gif", size=(w_px, h_px))


def main():
    build_sw9a_harmonics()
    build_sw9b_superposition()
    build_sw9c_fretted_guitar()
    build_sw9d_air_harmonics()


if __name__ == "__main__":
    main()
