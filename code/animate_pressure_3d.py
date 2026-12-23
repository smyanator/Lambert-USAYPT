"""
Four slow-paced, play-once 3D GIF animations for Braking Friction — Tire Pressure:
  1. figures/friction_on_a_roll/fig13_pressure_3d_turntable_1rev.gif
  2. figures/friction_on_a_roll/fig13_pressure_3d_sequential.gif
  3. figures/friction_on_a_roll/fig13_pressure_3d_slip_sweep.gif
  4. figures/friction_on_a_roll/fig13_pressure_3d_unfold.gif

All GIFs play once and hold on the final frame (GIF89a without NETSCAPE loop extension).
"""
import sys
from pathlib import Path

SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))

import matplotlib
matplotlib.use("Agg")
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

PRESSURES = [
    dict(cond="5 PSI",  psi=5.0,  color=PAL5[0], marker=MARK5[0]),
    dict(cond="10 PSI", psi=10.0, color=PAL5[1], marker=MARK5[1]),
    dict(cond="15 PSI", psi=15.0, color=PAL5[2], marker=MARK5[2]),
    dict(cond="20 PSI", psi=20.0, color=PAL5[3], marker=MARK5[3]),
    dict(cond="25 PSI", psi=25.0, color=PAL5[4], marker=MARK5[4]),
]

TITLE = "Linear Acceleration vs. Slip Ratio and Tire Pressure"
FPS = 12
DURATION_MS = 83
DPI = 140


def burckhardt(s, A, B, C, s0):
    u = s - s0
    return A * (1.0 - np.exp(-B * u)) - C * u


def load_pressure_series():
    fits = pd.read_csv(DATA / "burckhardt_fits_fig1_2_3.csv")
    sub_fits = fits[fits["figure"] == "Figure 2 (Pressure)"].set_index("condition")
    agg = pd.read_csv(DATA / "raw_aggregated_means.csv")
    sub_agg = agg[agg["kind"] == "pressure"]

    series = []
    for it in PRESSURES:
        c = it["cond"]
        d = sub_agg[sub_agg["condition"] == c].sort_values("slip")
        d = d[d["n_runs_in_bin"] >= 2]
        s_b = d["slip"].to_numpy()
        a_b = d["accel"].to_numpy()
        row = sub_fits.loc[c]
        sg = np.linspace(float(s_b.min()), float(s_b.max()), 150)
        zg = burckhardt(sg, float(row["A"]), float(row["B"]), float(row["C"]), float(row["s0"]))
        series.append(dict(
            cond=c, psi=it["psi"], color=it["color"], marker=it["marker"],
            s_b=s_b, a_b=a_b, sg=sg, zg=zg,
        ))
    return series


def make_base_figure():
    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig = plt.figure(figsize=(180 / 25.4, 140 / 25.4), dpi=DPI, facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(left=0.04, right=0.94, bottom=0.05, top=0.90)

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = True
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 1.0))
        axis.pane.set_edgecolor("#CCCCCC")
        axis._axinfo["grid"]["color"] = (0.85, 0.85, 0.85, 1.0)
        axis._axinfo["grid"]["linewidth"] = 0.7

    ax.set_xlim(-0.035, 0.22)
    ax.set_xticks([0.00, 0.05, 0.10, 0.15, 0.20])
    ax.set_ylim(3.0, 27.0)
    ax.set_yticks([5, 10, 15, 20, 25])
    ax.set_zlim(0, 3.5)
    ax.set_zticks([0, 1, 2, 3])

    ax.set_xlabel("Slip ratio", labelpad=8)
    ax.set_ylabel("Tire pressure (psi)", labelpad=8)
    ax.set_zlabel(r"Acceleration ($m\,s^{-2}$)", labelpad=8)
    fig.suptitle(TITLE, y=0.955, fontsize=13)
    return fig, ax


def draw_series(ax, sr, alpha_scale=1.0, s_cutoff=None):
    sg, zg, psi, col = sr["sg"], sr["zg"], sr["psi"], sr["color"]
    s_b, a_b = sr["s_b"], sr["a_b"]

    if s_cutoff is not None:
        m_c = sg <= s_cutoff
        if np.count_nonzero(m_c) < 2:
            return []
        sg_d, zg_d = sg[m_c], zg[m_c]
        m_b = s_b <= s_cutoff
        sb_d, ab_d = s_b[m_b], a_b[m_b]
    else:
        sg_d, zg_d = sg, zg
        sb_d, ab_d = s_b, a_b

    artists = []
    yg_d = np.full_like(sg_d, psi)
    verts = [(sg_d[0], psi, 0.0)] + list(zip(sg_d, yg_d, zg_d)) + [(sg_d[-1], psi, 0.0)]
    poly = Poly3DCollection([verts], facecolors=col, edgecolors="none", alpha=0.14 * alpha_scale)
    ax.add_collection3d(poly)
    artists.append(poly)

    line, = ax.plot(sg_d, yg_d, zg_d, color=col, lw=2.3, alpha=alpha_scale, zorder=4)
    artists.append(line)

    if len(sb_d) > 0:
        pts, = ax.plot(
            sb_d, np.full_like(sb_d, psi), ab_d,
            linestyle="none", marker=sr["marker"],
            mfc="white", mec=col, ms=4.4, mew=1.2, alpha=alpha_scale, zorder=5,
        )
        artists.append(pts)
    return artists


def capture_frame(fig):
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = fig.canvas.buffer_rgba()
    img = Image.frombuffer("RGBA", (w, h), buf, "raw", "RGBA", 0, 1).convert("RGB")
    return img.quantize(colors=256, method=Image.Quantize.MEDIANCUT)


def save_once_gif(frames, out_path):
    # Omit loop kwarg so GIF89a plays exactly once and holds on the final frame
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=DURATION_MS,
        optimize=True,
    )
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"wrote {out_path.name} | frames={len(frames)}, dur={len(frames) * DURATION_MS / 1000:.2f} s, size={size_mb:.2f} MB")


def make_turntable_1rev(series):
    fig, ax = make_base_figure()
    for sr in series:
        draw_series(ax, sr)

    n_frames = 180
    frames = []
    for i in range(n_frames):
        # Rotate -52 -> +308 deg (ends cleanly back on -52 deg after 1 full revolution)
        azim = -52.0 + 360.0 * (i / (n_frames - 1))
        ax.view_init(elev=22.0, azim=azim)
        frames.append(capture_frame(fig))
    plt.close(fig)
    save_once_gif(frames, FIGS / "fig13_pressure_3d_turntable_1rev.gif")


def make_sequential(series):
    fig, ax = make_base_figure()
    ax.view_init(elev=22.0, azim=-52.0)

    fade_frames = 14
    hold_each = 10
    final_hold = 30
    frames = []

    for idx in range(len(series)):
        # Keep already-revealed series drawn permanently
        if idx > 0:
            draw_series(ax, series[idx - 1], alpha_scale=1.0)
        # Fade current series in smoothly
        for f in range(1, fade_frames + 1):
            a = f / fade_frames
            temp = draw_series(ax, series[idx], alpha_scale=a)
            frames.append(capture_frame(fig))
            for art in temp:
                art.remove()
        # Hold after reveal
        temp = draw_series(ax, series[idx], alpha_scale=1.0)
        hold_img = capture_frame(fig)
        for _ in range(hold_each):
            frames.append(hold_img)
        for art in temp:
            art.remove()

    # Final hold with all 5 series visible
    draw_series(ax, series[-1], alpha_scale=1.0)
    final_img = capture_frame(fig)
    for _ in range(final_hold):
        frames.append(final_img)
    plt.close(fig)
    save_once_gif(frames, FIGS / "fig13_pressure_3d_sequential.gif")


def make_slip_sweep(series):
    fig, ax = make_base_figure()
    ax.view_init(elev=22.0, azim=-52.0)

    n_sweep = 120
    final_hold = 30
    s_vals = np.linspace(-0.025, 0.210, n_sweep)
    frames = []

    for s_curr in s_vals:
        temps = []
        for sr in series:
            temps.extend(draw_series(ax, sr, alpha_scale=1.0, s_cutoff=s_curr))
        frames.append(capture_frame(fig))
        for art in temps:
            art.remove()

    # Final hold with complete curves
    for sr in series:
        draw_series(ax, sr, alpha_scale=1.0)
    final_img = capture_frame(fig)
    for _ in range(final_hold):
        frames.append(final_img)
    plt.close(fig)
    save_once_gif(frames, FIGS / "fig13_pressure_3d_slip_sweep.gif")


def make_unfold(series):
    fig, ax = make_base_figure()
    for sr in series:
        draw_series(ax, sr)

    start_hold = 18
    n_move = 84
    end_hold = 30
    frames = []

    # Start flat in 2D Slip Ratio vs. Acceleration view
    ax.view_init(elev=0.0, azim=-90.0)
    start_img = capture_frame(fig)
    for _ in range(start_hold):
        frames.append(start_img)

    # Cosine ease-in-out from (0, -90) to (22, -52)
    for i in range(1, n_move + 1):
        t = i / n_move
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        elev = 0.0 + 22.0 * ease
        azim = -90.0 + 38.0 * ease
        ax.view_init(elev=elev, azim=azim)
        frames.append(capture_frame(fig))

    # Hold final 3D view
    final_img = frames[-1]
    for _ in range(end_hold):
        frames.append(final_img)
    plt.close(fig)
    save_once_gif(frames, FIGS / "fig13_pressure_3d_unfold.gif")


def main():
    old_gif = FIGS / "fig13_pressure_3d.gif"
    if old_gif.exists():
        old_gif.unlink()
        print(f"removed old {old_gif.name}")

    series = load_pressure_series()
    make_turntable_1rev(series)
    make_sequential(series)
    make_slip_sweep(series)
    make_unfold(series)


if __name__ == "__main__":
    main()
