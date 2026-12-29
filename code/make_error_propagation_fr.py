"""
Standardized 1x2 3D Error Propagation Analysis GIF (Friction On a Roll):
  figures/friction_on_a_roll/fig9_error_propagation_3d.gif
  (Panel 1: Slip-Ratio Uncertainty | Panel 2: Rolling Resistance Uncertainty)

Analytical propagation laws plotted as continuous 3D waterfall ribbons:
  1. Slip ratio s = 1 - w_f / w_b:
       sigma_s(w_b, s) = (sigma_w / w_b) * sqrt(1 + (1 - s)^2)
  2. Rolling resistance C_rr = alpha * r / g:
       sigma_Crr / C_rr (alpha, sigma_alpha) = sqrt((sigma_alpha / alpha)^2 + (sigma_r / r)^2)

Standard instrument estimates:
  - Wheel radius:         r = 0.33 +/- 0.002 m  (sigma_r / r = 0.61%)
  - PocketLab gyro noise: sigma_w = 0.05 rad/s

Exact standardized repo 3D animation:
  1024x576 exact 16:9 (12.8 x 7.2 in @ 80 dpi)
  SWEEP_FRAMES=25 (5.0 s intro sweep), N_FRAMES_TURN=280, DURATION_MS=200,
  FINAL_HOLD_MS=3500, N_EXTRA_TURNS=1 -> 559 frames, 118.40 s, loop=0,
  128 colors, < 48.0 MB, 0 PNGs in repo.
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
from PIL import Image
import pubstyle as ps

HERE = Path(__file__).resolve().parent
FIGS = HERE.parent / "figures" / "friction_on_a_roll"
PREVIEW_DIR = Path("/Users/smyan/.gemini/antigravity/brain/9ca8046d-a043-4e4c-987a-606b19be2e7a/scratch")
OUT_GIF = FIGS / "fig9_error_propagation_3d.gif"

R_M = 0.33
SIGMA_R = 0.002
SIGMA_W = 0.05

PAL5 = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
MARK5 = ["o", "s", "^", "D", "v"]

# Panel 1 parameters: Slip-ratio uncertainty
EXP_SPEEDS = np.array([4.084, 5.034, 5.964, 7.192, 7.765], dtype=float)
SLIP_LEVELS = [0.05, 0.10, 0.15, 0.20, 0.30]

# Panel 2 parameters: Rolling-resistance uncertainty (Surface Testing alpha in deg/s^2)
EXP_ALPHAS_DEG = np.array([13.67, 16.73, 17.49, 55.68, 70.76, 80.62], dtype=float)
SIGMA_ALPHA_LEVELS = [0.5, 1.0, 2.0, 4.0, 6.0]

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


def draw_ribbon_series(ax, series, x_cutoff=None):
    arts = []
    for sr in series:
        xg, zg, yv, col, mk = sr["xg"], sr["zg"], sr["y"], sr["color"], sr["marker"]
        xs, zs = sr["xs"], sr["zs"]
        if x_cutoff is not None:
            mg = xg <= x_cutoff + 1e-9
            ms = xs <= x_cutoff + 1e-9
            xg_d, zg_d = xg[mg], zg[mg]
            xs_d, zs_d = xs[ms], zs[ms]
        else:
            xg_d, zg_d = xg, zg
            xs_d, zs_d = xs, zs

        if len(xg_d) >= 2:
            yg_d = np.full_like(xg_d, yv)
            verts = [(xg_d[0], yv, 0.0)] + list(zip(xg_d, yg_d, zg_d)) + [(xg_d[-1], yv, 0.0)]
            poly = Poly3DCollection([verts], facecolors=col, edgecolors="none", alpha=0.14)
            ax.add_collection3d(poly)
            ln, = ax.plot(xg_d, yg_d, zg_d, color=col, lw=2.0, zorder=4)
            arts.extend([poly, ln])

        if len(xs_d) > 0:
            pt, = ax.plot(
                xs_d, np.full_like(xs_d, yv), zs_d,
                linestyle="none", marker=mk,
                mfc="white", mec=col, ms=4.2, mew=1.2, zorder=5,
            )
            arts.append(pt)
    return arts


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    rel_r = SIGMA_R / R_M

    # Panel 1: Slip-Ratio Uncertainty vs Wheel Speed and Slip Ratio
    wg = np.linspace(2.5, 9.0, 140)
    p1_series = []
    for s_val, col, mk in zip(SLIP_LEVELS, PAL5, MARK5):
        zg = (SIGMA_W / wg) * np.sqrt(1.0 + (1.0 - s_val) ** 2)
        zs = (SIGMA_W / EXP_SPEEDS) * np.sqrt(1.0 + (1.0 - s_val) ** 2)
        p1_series.append(dict(y=float(s_val), color=col, marker=mk, xg=wg, zg=zg, xs=EXP_SPEEDS, zs=zs))

    # Panel 2: Rolling Resistance Uncertainty vs Angular Decel. and Slope Uncertainty
    ag = np.linspace(12.0, 85.0, 140)
    p2_series = []
    for sa_val, col, mk in zip(SIGMA_ALPHA_LEVELS, PAL5, MARK5):
        zg = np.sqrt((sa_val / ag) ** 2 + rel_r ** 2) * 100.0
        zs = np.sqrt((sa_val / EXP_ALPHAS_DEG) ** 2 + rel_r ** 2) * 100.0
        p2_series.append(dict(y=float(sa_val), color=col, marker=mk, xg=ag, zg=zg, xs=EXP_ALPHAS_DEG, zs=zs))

    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig = plt.figure(figsize=(12.8, 7.2), dpi=GIF_DPI, facecolor="white")
    fig.subplots_adjust(left=0.055, right=0.935, bottom=0.095, top=0.805, wspace=0.14)
    fig.suptitle("Error Propagation Analysis", fontsize=28.0, fontweight="bold", y=0.93)
    fig.text(0.012, 0.015, "Code and Graphs by Smyan Reddy", fontsize=10.5, color="#444444", ha="left", va="bottom")
    fig.text(
        0.988, 0.015,
        "Estimates: r = 0.33 +/- 0.002 m (0.61%), gyro = 0.05 rad/s",
        fontsize=9.2, color="#555555", ha="right", va="bottom",
    )

    ax1 = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122, projection="3d")
    for ax in (ax1, ax2):
        style_3d_axes(ax)
        ax.set_box_aspect((1.05, 1.05, 0.96), zoom=1.08)
        ax.tick_params(axis="both", labelsize=9.8, pad=1)
        ax.tick_params(axis="z", labelsize=9.8, pad=2)

    # Panel 1: Slip-Ratio Uncertainty
    ax1.set_xlim(2.5, 9.0)
    ax1.set_xticks([3, 5, 7, 9])
    ax1.set_ylim(0.02, 0.33)
    ax1.set_yticks(SLIP_LEVELS)
    ax1.set_yticklabels(["0.05", "0.10", "0.15", "0.20", "0.30"], fontsize=9.2, va="center")
    ax1.set_zlim(0.0, 0.032)
    ax1.set_zticks([0.00, 0.01, 0.02, 0.03])
    ax1.set_xlabel(r"Wheel speed ($rad\,s^{-1}$)", labelpad=6, fontsize=11.5)
    ax1.set_ylabel("Slip ratio", labelpad=8, fontsize=11.5)
    ax1.set_zlabel("Slip uncertainty", labelpad=7, fontsize=11.5)
    ax1.set_title("Slip-Ratio Uncertainty", fontsize=15.0, fontweight="bold", y=1.05, pad=2)

    # Panel 2: Rolling Resistance Uncertainty
    ax2.set_xlim(12.0, 85.0)
    ax2.set_xticks([20, 40, 60, 80])
    ax2.set_ylim(0.0, 6.5)
    ax2.set_yticks(SIGMA_ALPHA_LEVELS)
    ax2.set_yticklabels(["0.5", "1.0", "2.0", "4.0", "6.0"], fontsize=9.2, va="center")
    ax2.set_zlim(0.0, 52.0)
    ax2.set_zticks([0, 10, 20, 30, 40, 50])
    ax2.set_xlabel(r"Angular decel. ($deg\,s^{-2}$)", labelpad=6, fontsize=11.5)
    ax2.set_ylabel(r"Slope uncertainty ($deg\,s^{-2}$)", labelpad=8, fontsize=11.5)
    ax2.set_zlabel("Relative uncertainty (%)", labelpad=7, fontsize=11.5)
    ax2.set_title("Rolling Resistance Uncertainty", fontsize=15.0, fontweight="bold", y=1.05, pad=2)

    # Turn 0: 5.0 s progressive sweep (i=0..24) + cosine-eased 360 deg turn (i=0..279)
    turn0_q, turn0_dur = [], []
    for i in range(N_FRAMES_TURN):
        t = i / float(N_FRAMES_TURN - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        az = -52.0 + 360.0 * ease
        ax1.view_init(elev=22.0, azim=az)
        ax2.view_init(elev=22.0, azim=az)
        frac = None if i >= SWEEP_FRAMES else i / float(SWEEP_FRAMES)
        xc1 = None if frac is None else 2.5 + (9.0 - 2.5) * frac
        xc2 = None if frac is None else 12.0 + (85.0 - 12.0) * frac
        temps = draw_ribbon_series(ax1, p1_series, x_cutoff=xc1) + draw_ribbon_series(ax2, p2_series, x_cutoff=xc2)
        qf, rgb = capture_frame(fig)
        turn0_q.append(qf)
        turn0_dur.append(DURATION_MS if i < N_FRAMES_TURN - 1 else FINAL_HOLD_MS)
        if i == 25:
            rgb.save(PREVIEW_DIR / "preview_fig9_3d_q25.png")
        elif i == 95:
            rgb.save(PREVIEW_DIR / "preview_fig9_3d_q95.png")
        for a in temps:
            a.remove()

    # Turn 1: full data for i=1..279 (reuse i=25..279 from Turn 0)
    draw_ribbon_series(ax1, p1_series, x_cutoff=None)
    draw_ribbon_series(ax2, p2_series, x_cutoff=None)
    turn1_q, turn1_dur = [], []
    for i in range(1, SWEEP_FRAMES):
        t = i / float(N_FRAMES_TURN - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        az = -52.0 + 360.0 * ease
        ax1.view_init(elev=22.0, azim=az)
        ax2.view_init(elev=22.0, azim=az)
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

    print(save_gif(frames, durations, OUT_GIF))


if __name__ == "__main__":
    main()
