"""
Combine fig15 (Angular Acceleration) and fig20 (Work Against Motion in Joules,
m = 84.69 kg, per-trial loaded radius) into two animated 3D GIFs:
  1. figures/friction_on_a_roll/fig21_combined_deformation_3d.gif
     (1x2 side-by-side combined 3D panels)
  2. figures/friction_on_a_roll/fig22_deformation_dual_axis_3d.gif
     (single 3D graph with dual vertical z-axes)

Standard repo 3D animation: 1 simultaneous sweep+spin intro + 4 slow
turntable-and-stop turns (~115.3 s loop, 796 frames, loop=0, tight 8 px trim,
0 PNGs in repo).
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
import numpy as np
import openpyxl
from PIL import Image
from scipy.optimize import curve_fit
import pubstyle as ps

from make_deformation_work_3d import DATA, FIGS, exp_decay, load_data
from trim_gif_whitespace import trim_gif

SWEEP_FRAMES = 25
N_FRAMES_TURN = 280
DURATION_MS = 200
FINAL_HOLD_MS = 3500
N_EXTRA_TURNS = 1
GIF_DPI = 80
GIF_COLORS = 128
MAX_MB = 48.0

COLOR_AA = "#0072B2"
COLOR_W = "#D55E00"
DUAL_SCALE = 200.0  # 0..1.60 rad/s^2 <-> 0..320 J


def style_3d_axes(ax):
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = True
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 1.0))
        axis.pane.set_edgecolor("#CCCCCC")
        axis._axinfo["grid"]["color"] = (0.85, 0.85, 0.85, 1.0)
        axis._axinfo["grid"]["linewidth"] = 0.7


def capture_frame(fig):
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = fig.canvas.buffer_rgba()
    img = Image.frombuffer("RGBA", (w, h), buf, "raw", "RGBA", 0, 1).convert("RGB")
    return img.quantize(colors=GIF_COLORS, method=Image.Quantize.MEDIANCUT)


def load_combined_data():
    df = load_data().copy()

    wb = openpyxl.load_workbook(DATA / "Tire Deflections.xlsx", data_only=True)
    ws = wb["Retest"]
    aa_groups = {}
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=9, max_col=10, values_only=True):
        trial, aa = row
        if isinstance(trial, (int, float)) and isinstance(aa, (int, float)) and np.isfinite(aa):
            aa_groups.setdefault(int(trial), []).append(float(aa))

    aa_means, aa_sds = [], []
    for tid in df["tid"]:
        vals = np.array(aa_groups[int(tid)], dtype=float)
        aa_means.append(float(vals.mean()))
        aa_sds.append(float(vals.std(ddof=1)))
    df["aa_mean"] = aa_means
    df["aa_sd"] = aa_sds

    dp = df[np.isfinite(df["pressure"])].sort_values("pressure")
    popt, _ = curve_fit(
        exp_decay, dp["pressure"].to_numpy(), dp["vdef"].to_numpy(),
        p0=[0.014, 0.025, 0.4], maxfev=10000,
    )
    d_all = df["vdef"].to_numpy()
    s_a, i_a = np.polyfit(d_all, df["aa_mean"].to_numpy(), 1)
    s_w, i_w = np.polyfit(d_all, df["w_mean"].to_numpy(), 1)

    d_hat = exp_decay(dp["pressure"].to_numpy(), *popt)
    r2_d = 1.0 - float(np.sum((dp["vdef"].to_numpy() - d_hat) ** 2)) / float(
        np.sum((dp["vdef"].to_numpy() - dp["vdef"].mean()) ** 2)
    )
    a_hat = s_a * d_all + i_a
    r2_a = 1.0 - float(np.sum((df["aa_mean"].to_numpy() - a_hat) ** 2)) / float(
        np.sum((df["aa_mean"].to_numpy() - df["aa_mean"].mean()) ** 2)
    )
    w_hat = s_w * d_all + i_w
    r2_w = 1.0 - float(np.sum((df["w_mean"].to_numpy() - w_hat) ** 2)) / float(
        np.sum((df["w_mean"].to_numpy() - df["w_mean"].mean()) ** 2)
    )

    print("\n=== Combined Coupled Fits ===")
    print(f"delta(p) = {popt[0]:.5f} + {popt[1]:.5f} * exp(-{popt[2]:.4f} * p), R^2 = {r2_d:.4f}")
    print(f"alpha(delta) = {s_a:.2f} * delta + {i_a:.3f} [rad/s^2], R^2 = {r2_a:.4f}")
    print(f"W(delta) = {s_w:.2f} * delta + {i_w:.2f} [J], R^2 = {r2_w:.4f}")

    pg = np.linspace(0.0, 24.5, 250)
    dg = exp_decay(pg, *popt)
    ag = s_a * dg + i_a
    wg = s_w * dg + i_w

    return dict(
        xp=dp["pressure"].to_numpy(),
        yd=dp["vdef"].to_numpy(),
        za=dp["aa_mean"].to_numpy(),
        zasd=dp["aa_sd"].to_numpy(),
        zw=dp["w_mean"].to_numpy(),
        zwsd=dp["w_sd"].to_numpy(),
        pg=pg, dg=dg, ag=ag, wg=wg,
    )


def save_animation(frames, durations, out_path):
    frames[0].save(
        out_path, save_all=True, append_images=frames[1:],
        duration=durations, loop=0, optimize=True,
    )
    sz = out_path.stat().st_size / (1024 * 1024)
    print(f"wrote {out_path.name} | frames={len(frames)}, dur={sum(durations)/1000:.2f} s, size={sz:.2f} MB")
    if sz > MAX_MB:
        for fallback in (96, 64):
            qf = [f.convert("RGB").quantize(colors=fallback, method=Image.Quantize.MEDIANCUT) for f in frames]
            qf[0].save(out_path, save_all=True, append_images=qf[1:], duration=durations, loop=0, optimize=True)
            sz = out_path.stat().st_size / (1024 * 1024)
            print(f"re-quantized {out_path.name} ({fallback} colors) | size={sz:.2f} MB")
            if sz <= MAX_MB:
                break


def build_combined_fig21(data):
    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig = plt.figure(figsize=(12.8, 7.2), dpi=GIF_DPI, facecolor="white")
    fig.subplots_adjust(left=0.015, right=0.935, bottom=0.04, top=0.84, wspace=0.09)

    ax1 = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122, projection="3d")
    for ax in (ax1, ax2):
        style_3d_axes(ax)
        ax.set_box_aspect((1.12, 1.05, 0.96), zoom=1.12)
        ax.set_xlim(-0.5, 25.5)
        ax.set_xticks([0, 5, 10, 15, 20, 25])
        ax.set_ylim(0.010, 0.042)
        ax.set_yticks([0.01, 0.02, 0.03, 0.04])
        ax.tick_params(axis="both", labelsize=10.5, pad=2)
        ax.tick_params(axis="z", labelsize=10.5, pad=3)
        ax.set_xlabel("Tire pressure (psi)", labelpad=8, fontsize=12.5)
        ax.set_ylabel(r"Deformation ($m$)", labelpad=10, fontsize=12.5)

    ax1.set_zlim(0.0, 1.55)
    ax1.set_zticks([0.0, 0.5, 1.0, 1.5])
    ax1.set_zlabel(r"Angular acceleration ($rad\,s^{-2}$)", labelpad=8, fontsize=12.5)
    ax1.set_title("Angular Acceleration", fontsize=14.5, fontweight="bold", y=1.08, pad=2)

    ax2.set_zlim(0.0, 320.0)
    ax2.set_zticks([0, 100, 200, 300])
    ax2.set_zlabel("Work against motion (J)", labelpad=8, fontsize=12.5)
    ax2.set_title("Work Against Motion", fontsize=14.5, fontweight="bold", y=1.08, pad=2)

    handles = [
        mlines.Line2D([], [], color=COLOR_W, lw=2.6, label="Fit"),
        mlines.Line2D([], [], color=COLOR_AA, marker="o", mfc="white", mec=COLOR_AA,
                      ms=6.6, mew=1.6, ls="none", label=r"Measured (Mean $\pm$ SD)"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center", bbox_to_anchor=(0.5, 0.98),
        ncol=2, columnspacing=1.8, handlelength=2.0,
        fontsize=12.0, frameon=False,
    )

    xp, yd = data["xp"], data["yd"]
    za, zasd = data["za"], data["zasd"]
    zw, zwsd = data["zw"], data["zwsd"]
    pg, dg, ag, wg = data["pg"], data["dg"], data["ag"], data["wg"]

    def draw_panel(ax, z_arr, sd_arr, g_arr, p_cut=None):
        arts = []
        if p_cut is None:
            ln, = ax.plot(pg, dg, g_arr, color=COLOR_W, lw=2.4, zorder=3)
            arts.append(ln)
        else:
            m_c = pg <= p_cut
            if np.count_nonzero(m_c) >= 2:
                ln, = ax.plot(pg[m_c], dg[m_c], g_arr[m_c], color=COLOR_W, lw=2.4, zorder=3)
                arts.append(ln)
        for p_i, d_i, z_i, sd_i in zip(xp, yd, z_arr, sd_arr):
            if p_cut is None or p_i <= p_cut + 1e-9:
                dl, = ax.plot([p_i, p_i], [d_i, d_i], [0.0, max(0.0, z_i - sd_i)], color="#999999", ls=":", lw=1.0, zorder=1)
                eb, = ax.plot([p_i, p_i], [d_i, d_i], [max(0.0, z_i - sd_i), z_i + sd_i], color=COLOR_AA, lw=1.5, zorder=4)
                fl, = ax.plot([p_i], [d_i], [0.0], marker=".", color="#999999", ms=4.0, zorder=1)
                pt, = ax.plot([p_i], [d_i], [z_i], linestyle="none", marker="o", mfc="white", mec=COLOR_AA, ms=6.0, mew=1.6, zorder=5)
                arts.extend([dl, eb, fl, pt])
        return arts

    frames, durations = [], []
    # Turn 0: simultaneous sweep + spin
    for i in range(N_FRAMES_TURN):
        t = i / (N_FRAMES_TURN - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        az = -55.0 + 360.0 * ease
        ax1.view_init(elev=26.0, azim=az)
        ax2.view_init(elev=26.0, azim=az)
        p_curr = 24.5 if i == N_FRAMES_TURN - 1 else 24.5 * t
        arts = draw_panel(ax1, za, zasd, ag, p_curr) + draw_panel(ax2, zw, zwsd, wg, p_curr)
        frames.append(capture_frame(fig))
        durations.append(DURATION_MS if i < N_FRAMES_TURN - 1 else FINAL_HOLD_MS)
        for a in arts:
            a.remove()

    # Pure turntable turn
    draw_panel(ax1, za, zasd, ag, None)
    draw_panel(ax2, zw, zwsd, wg, None)
    spin_frames, spin_durations = [], []
    for i in range(1, N_FRAMES_TURN):
        t = i / (N_FRAMES_TURN - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        az = -55.0 + 360.0 * ease
        ax1.view_init(elev=26.0, azim=az)
        ax2.view_init(elev=26.0, azim=az)
        spin_frames.append(capture_frame(fig))
        spin_durations.append(DURATION_MS if i < N_FRAMES_TURN - 1 else FINAL_HOLD_MS)
    plt.close(fig)

    for _ in range(N_EXTRA_TURNS):
        frames.extend(spin_frames)
        durations.extend(spin_durations)

    save_animation(frames, durations, FIGS / "fig21_combined_deformation_3d.gif")


def build_dual_axis_fig22(data):
    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig = plt.figure(figsize=(12.8, 7.2), dpi=GIF_DPI, facecolor="white")
    ax1 = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(left=0.055, right=0.925, bottom=0.065, top=0.84)
    style_3d_axes(ax1)
    ax1.set_box_aspect((1.48, 1.15, 0.88), zoom=1.09)

    ax1.set_xlim(-0.5, 25.5)
    ax1.set_xticks([0, 5, 10, 15, 20, 25])
    ax1.set_ylim(0.010, 0.042)
    ax1.set_yticks([0.01, 0.02, 0.03, 0.04])
    ax1.set_zlim(0.0, 1.60)
    ax1.set_zticks([0.0, 0.5, 1.0, 1.5])
    ax1.tick_params(axis="both", labelsize=11.0, pad=3)
    ax1.tick_params(axis="z", labelsize=11.0, pad=4, colors=COLOR_AA)
    ax1.set_xlabel("Tire pressure (psi)", labelpad=9, fontsize=13.0)
    ax1.set_ylabel(r"Deformation ($m$)", labelpad=11, fontsize=13.0)

    ax1.zaxis.set_ticks_position("lower")
    ax1.zaxis.set_label_position("lower")
    ax1.set_zlabel(r"Angular acceleration ($rad\,s^{-2}$)", labelpad=10, fontsize=13.0, color=COLOR_AA)
    ax1.zaxis.line.set_color(COLOR_AA)

    ax2 = fig.add_axes(ax1.get_position(), projection="3d")
    ax2.set_box_aspect((1.48, 1.15, 0.88), zoom=1.09)
    ax2.patch.set_alpha(0.0)
    for axis in (ax2.xaxis, ax2.yaxis, ax2.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor((0, 0, 0, 0))
    ax2.grid(False)
    ax2.xaxis.line.set_visible(False)
    ax2.yaxis.line.set_visible(False)
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.set_xlim(*ax1.get_xlim())
    ax2.set_ylim(*ax1.get_ylim())
    ax2.set_zlim(0.0, 320.0)
    ax2.set_zticks([0, 100, 200, 300])
    ax2.zaxis.set_ticks_position("upper")
    ax2.zaxis.set_label_position("upper")
    ax2.set_zlabel("Work against motion (J)", labelpad=10, fontsize=13.0, color=COLOR_W)
    ax2.tick_params(axis="z", labelsize=11.0, pad=4, colors=COLOR_W)
    ax2.zaxis.line.set_color(COLOR_W)

    handles = [
        mlines.Line2D([], [], color=COLOR_AA, lw=2.6, marker="o", mfc="white", mec=COLOR_AA,
                      ms=6.4, mew=1.6, label=r"Angular acceleration (Fit, Mean $\pm$ SD)"),
        mlines.Line2D([], [], color=COLOR_W, lw=2.6, marker="s", mfc="white", mec=COLOR_W,
                      ms=6.2, mew=1.6, label=r"Work against motion (Fit, Mean $\pm$ SD)"),
    ]
    fig.suptitle("Angular Acceleration & Work vs. Deformation & Pressure", fontsize=22.0, fontweight="bold", y=0.95)
    fig.legend(
        handles=handles,
        loc="upper center", bbox_to_anchor=(0.5, 0.89),
        ncol=2, columnspacing=1.5, handlelength=2.0,
        fontsize=11.5, frameon=False,
    )
    fig.text(0.012, 0.015, "Code and Graphs by Smyan Reddy", fontsize=10.5, color="#444444", ha="left", va="bottom")

    xp, yd = data["xp"], data["yd"]
    za, zasd = data["za"], data["zasd"]
    zw_s, zwsd_s = data["zw"] / DUAL_SCALE, data["zwsd"] / DUAL_SCALE
    pg, dg, ag = data["pg"], data["dg"], data["ag"]
    wg_s = data["wg"] / DUAL_SCALE

    def draw_dual(p_cut=None):
        arts = []
        if p_cut is None:
            l1, = ax1.plot(pg, dg, ag, color=COLOR_AA, lw=2.4, zorder=3)
            l2, = ax1.plot(pg, dg, wg_s, color=COLOR_W, lw=2.4, zorder=3)
            arts.extend([l1, l2])
        else:
            m_c = pg <= p_cut
            if np.count_nonzero(m_c) >= 2:
                l1, = ax1.plot(pg[m_c], dg[m_c], ag[m_c], color=COLOR_AA, lw=2.4, zorder=3)
                l2, = ax1.plot(pg[m_c], dg[m_c], wg_s[m_c], color=COLOR_W, lw=2.4, zorder=3)
                arts.extend([l1, l2])
        for p_i, d_i, a_i, asd_i, w_i, wsd_i in zip(xp, yd, za, zasd, zw_s, zwsd_s):
            if p_cut is None or p_i <= p_cut + 1e-9:
                low_bot = max(0.0, min(a_i - asd_i, w_i - wsd_i))
                dl, = ax1.plot([p_i, p_i], [d_i, d_i], [0.0, low_bot], color="#999999", ls=":", lw=1.0, zorder=1)
                fl, = ax1.plot([p_i], [d_i], [0.0], marker=".", color="#999999", ms=4.0, zorder=1)
                eb_a, = ax1.plot([p_i, p_i], [d_i, d_i], [max(0.0, a_i - asd_i), a_i + asd_i], color=COLOR_AA, lw=1.5, zorder=4)
                pt_a, = ax1.plot([p_i], [d_i], [a_i], linestyle="none", marker="o", mfc="white", mec=COLOR_AA, ms=5.8, mew=1.5, zorder=5)
                eb_w, = ax1.plot([p_i, p_i], [d_i, d_i], [max(0.0, w_i - wsd_i), w_i + wsd_i], color=COLOR_W, lw=1.5, zorder=4)
                pt_w, = ax1.plot([p_i], [d_i], [w_i], linestyle="none", marker="s", mfc="white", mec=COLOR_W, ms=5.4, mew=1.5, zorder=5)
                arts.extend([dl, fl, eb_a, pt_a, eb_w, pt_w])
        return arts

    # 1 simultaneous sweep+spin intro turn + N_EXTRA_TURNS ultra-slow turntable turn (1024x576 16:9)
    frames, durations = [], []
    for i in range(N_FRAMES_TURN):
        t = i / float(N_FRAMES_TURN - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        az = -55.0 + 360.0 * ease
        ax1.view_init(elev=26.0, azim=az)
        ax2.view_init(elev=26.0, azim=az)
        p_curr = None if i >= SWEEP_FRAMES - 1 else 24.5 * (i / float(SWEEP_FRAMES - 1))
        arts = draw_dual(p_curr)
        frames.append(capture_frame(fig))
        durations.append(DURATION_MS if i < N_FRAMES_TURN - 1 else FINAL_HOLD_MS)
        for a in arts:
            a.remove()

    draw_dual(None)
    spin_frames, spin_durations = [], []
    for i in range(1, N_FRAMES_TURN):
        t = i / float(N_FRAMES_TURN - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        az = -55.0 + 360.0 * ease
        ax1.view_init(elev=26.0, azim=az)
        ax2.view_init(elev=26.0, azim=az)
        spin_frames.append(capture_frame(fig))
        spin_durations.append(DURATION_MS if i < N_FRAMES_TURN - 1 else FINAL_HOLD_MS)
    plt.close(fig)

    for _ in range(N_EXTRA_TURNS):
        frames.extend(spin_frames)
        durations.extend(spin_durations)

    save_animation(frames, durations, FIGS / "fig3_deformation_dual_axis_3d.gif")


def main():
    data = load_combined_data()
    build_dual_axis_fig22(data)


if __name__ == "__main__":
    main()
