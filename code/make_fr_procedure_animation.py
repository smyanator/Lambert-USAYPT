"""
Friction On a Roll: minimalist 16:9 animation for the Experimental Procedures
and Data Collection slide, showing a sleek line-art bicycle with paired front
and rear PocketLab hub sensors moving through Ramp, Coast, and Brake phases
synchronized with a live angular velocity readout.

Output (1280x720 exact 16:9, loop=0, 0 PNGs in repo):
  figures/friction_on_a_roll/fig0b_experimental_procedure.gif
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
import numpy as np
from PIL import Image
import pubstyle as ps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIGS = ROOT / "figures" / "friction_on_a_roll"
PREVIEW_DIR = Path(
    "/Users/smyan/.gemini/antigravity/brain/9ca8046d-a043-4e4c-987a-606b19be2e7a/scratch"
)
FIGS.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

WIDTH_PX, HEIGHT_PX = 1280, 720
GIF_DPI = 80
GIF_COLORS = 128
MAX_MB = 48.0

N_FRAMES = 120
DURATION_MS = 50
FINAL_HOLD_MS = 1200
T_TOTAL = 6.0

# Track geometry: ramp from (0.4, 1.65) to (3.2, 0.25) with smooth C1 cosine fillet [2.6, 3.8]
X_START = 0.4
X_END = 11.6
X_F1 = 2.6
X_F2 = 3.8
Y_FLAT = 0.25
SLOPE_RAMP = -0.50

# Bicycle geometry
WB = 1.15
R_W = 0.34
N_SPOKES = 4

# Okabe-Ito minimalist palette
C_REAR = "#0072B2"
C_FRONT = "#D55E00"
C_INK = "#222222"
C_DARK = "#111111"
C_MUTED = "#666666"
C_SPOKE = "#888888"
C_DIV = "#CCCCCC"
C_FILL = "#F5F5F5"


def track_slope_scalar(x):
    if x <= X_F1:
        return SLOPE_RAMP
    if x >= X_F2:
        return 0.0
    u = (x - X_F1) / (X_F2 - X_F1)
    return 0.5 * SLOPE_RAMP * (1.0 + np.cos(np.pi * u))


def track_y_scalar(x):
    if x >= X_F2:
        return Y_FLAT
    if x >= X_F1:
        L = X_F2 - X_F1
        # Integral of -0.5 * SLOPE_RAMP * (1 + cos(pi*(s-X_F1)/L)) from x to X_F2
        dx = X_F2 - x
        u = (x - X_F1) / L
        return Y_FLAT + (-0.5 * SLOPE_RAMP) * (dx - (L / np.pi) * np.sin(np.pi * u))
    # At x = X_F1, exact height is Y_FLAT + (-0.5 * SLOPE_RAMP) * (X_F2 - X_F1) = 0.55
    y_f1 = Y_FLAT + (-0.5 * SLOPE_RAMP) * (X_F2 - X_F1)
    return y_f1 + SLOPE_RAMP * (x - X_F1)


def hub_from_contact(x_c):
    m = track_slope_scalar(x_c)
    inv_len = 1.0 / np.sqrt(1.0 + m * m)
    nx, ny = -m * inv_len, inv_len
    return np.array([x_c + R_W * nx, track_y_scalar(x_c) + R_W * ny])


def solve_front_contact(x_r, h_r):
    lo = x_r + 0.55 * WB
    hi = x_r + 1.40 * WB
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        h_f = hub_from_contact(mid)
        d = np.hypot(h_f[0] - h_r[0], h_f[1] - h_r[1])
        if d < WB:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def compute_kinematics():
    t_norm = np.linspace(0.0, 1.0, N_FRAMES)
    t_sec = t_norm * T_TOTAL
    t_ramp = 0.30
    t_coast = 0.62

    v_norm = np.zeros(N_FRAMES)
    for i, t in enumerate(t_norm):
        if t <= t_ramp:
            v_norm[i] = 0.5 * (1.0 - np.cos(np.pi * t / t_ramp))
        elif t <= t_coast:
            frac = (t - t_ramp) / (t_coast - t_ramp)
            v_norm[i] = 1.0 - 0.14 * frac
        else:
            frac = (t - t_coast) / (1.0 - t_coast)
            v_norm[i] = 0.86 * 0.5 * (1.0 + np.cos(np.pi * frac))

    # Integrate arc-like x_r progress and scale so x_r runs from 0.85 to 10.05
    cum_s = np.zeros(N_FRAMES)
    cum_s[1:] = np.cumsum(0.5 * (v_norm[:-1] + v_norm[1:]) * np.diff(t_norm))
    x_r = 0.85 + (10.05 - 0.85) * (cum_s / cum_s[-1])

    w_rear = v_norm.copy()
    w_front = v_norm.copy()
    slip = np.zeros(N_FRAMES)
    for i, t in enumerate(t_norm):
        if t > t_coast:
            u_b = (t - t_coast) / (1.0 - t_coast)
            slip[i] = 0.48 * (np.sin(np.pi * u_b) ** 0.85)
            w_front[i] = w_rear[i] * (1.0 - slip[i])

    # Compute exact hubs and arc-length rotation angles
    h_rear = np.zeros((N_FRAMES, 2))
    h_front = np.zeros((N_FRAMES, 2))
    for i in range(N_FRAMES):
        hr = hub_from_contact(x_r[i])
        xf = solve_front_contact(x_r[i], hr)
        hf = hub_from_contact(xf)
        h_rear[i] = hr
        h_front[i] = hf

    ds = np.zeros(N_FRAMES)
    ds[1:] = np.hypot(np.diff(h_rear[:, 0]), np.diff(h_rear[:, 1]))
    # Clockwise rotation is negative angle
    theta_rear = -np.cumsum(ds / R_W)
    s_mid = 0.5 * (slip[:-1] + slip[1:])
    dtheta_front = np.zeros(N_FRAMES)
    dtheta_front[1:] = -(1.0 - s_mid) * (ds[1:] / R_W)
    theta_front = np.cumsum(dtheta_front)

    return dict(
        t_norm=t_norm,
        t_sec=t_sec,
        t_ramp_s=t_ramp * T_TOTAL,
        t_coast_s=t_coast * T_TOTAL,
        v_norm=v_norm,
        w_rear=w_rear,
        w_front=w_front,
        h_rear=h_rear,
        h_front=h_front,
        theta_rear=theta_rear,
        theta_front=theta_front,
    )


def local_to_world(pts_local, h_r, h_f):
    ex = (h_f - h_r) / WB
    ey = np.array([-ex[1], ex[0]])
    return h_r + pts_local[:, 0:1] * ex + pts_local[:, 1:2] * ey


def capture_frame(fig):
    fig.canvas.draw()
    buf = fig.canvas.buffer_rgba()
    img_rgb = Image.frombuffer("RGBA", (WIDTH_PX, HEIGHT_PX), buf, "raw", "RGBA", 0, 1).convert("RGB")
    return img_rgb.quantize(colors=GIF_COLORS, method=Image.Quantize.MEDIANCUT), img_rgb


def main():
    kin = compute_kinematics()
    t_sec = kin["t_sec"]
    t_ramp_s = kin["t_ramp_s"]
    t_coast_s = kin["t_coast_s"]

    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    fig = plt.figure(figsize=(WIDTH_PX / GIF_DPI, HEIGHT_PX / GIF_DPI), dpi=GIF_DPI, facecolor="white")

    fig.suptitle(
        "Experimental Procedure and Data Collection",
        fontsize=20.5, fontweight="bold", y=0.945, color=C_DARK,
    )
    fig.text(
        0.015, 0.018, "Code and Graphs by Smyan Reddy",
        fontsize=10.5, color="#444444", ha="left", va="bottom",
    )

    # Top band: minimalist track and line-art bicycle
    ax_top = fig.add_axes([0.055, 0.49, 0.89, 0.39], facecolor="white")
    ax_top.set_xlim(0.0, 12.0)
    ax_top.set_ylim(-0.04, 3.22)
    ax_top.set_aspect("equal")
    ax_top.axis("off")

    xs_tr = np.linspace(X_START, X_END, 300)
    ys_tr = np.array([track_y_scalar(x) for x in xs_tr])
    ax_top.fill_between(xs_tr, 0.0, ys_tr, color=C_FILL, linewidth=0, zorder=0.5)
    ax_top.plot(xs_tr, ys_tr, color=C_INK, lw=2.3, solid_capstyle="round", zorder=1.5)

    # Phase divider x-positions at bike midpoint when transitioning Ramp->Coast and Coast->Brake
    idx_ramp = int(np.argmin(np.abs(t_sec - t_ramp_s)))
    idx_coast = int(np.argmin(np.abs(t_sec - t_coast_s)))
    x_div1 = 0.5 * (kin["h_rear"][idx_ramp, 0] + kin["h_front"][idx_ramp, 0])
    x_div2 = 0.5 * (kin["h_rear"][idx_coast, 0] + kin["h_front"][idx_coast, 0])

    ax_top.plot([x_div1, x_div1], [0.25, 3.00], color=C_DIV, ls=":", lw=1.2, zorder=1.0)
    ax_top.plot([x_div2, x_div2], [0.25, 3.00], color=C_DIV, ls=":", lw=1.2, zorder=1.0)
    ax_top.text(0.5 * (X_START + x_div1), 2.86, "Ramp", fontsize=11.5, fontweight="bold", color=C_MUTED, ha="center", va="center")
    ax_top.text(0.5 * (x_div1 + x_div2), 2.86, "Coast", fontsize=11.5, fontweight="bold", color=C_MUTED, ha="center", va="center")
    ax_top.text(0.5 * (x_div2 + X_END), 2.86, "Brake", fontsize=11.5, fontweight="bold", color=C_MUTED, ha="center", va="center")

    # Minimalist bicycle artists
    wheel_r = mpatches.Circle((0, 0), R_W, facecolor="none", edgecolor=C_INK, lw=2.7, zorder=4.0)
    wheel_f = mpatches.Circle((0, 0), R_W, facecolor="none", edgecolor=C_INK, lw=2.7, zorder=4.0)
    ax_top.add_patch(wheel_r)
    ax_top.add_patch(wheel_f)

    spokes_r = [ax_top.plot([], [], color=C_SPOKE, lw=1.15, zorder=3.5)[0] for _ in range(N_SPOKES)]
    spokes_f = [ax_top.plot([], [], color=C_SPOKE, lw=1.15, zorder=3.5)[0] for _ in range(N_SPOKES)]

    # Minimalist frame segments (in local coordinates)
    frame_segments_local = [
        np.array([[0.0, 0.0], [0.46, -0.03]]),     # chainstay
        np.array([[0.0, 0.0], [0.30, 0.49]]),      # seatstay
        np.array([[0.46, -0.03], [0.30, 0.49]]),   # seat tube
        np.array([[0.46, -0.03], [0.90, 0.50]]),   # down tube
        np.array([[0.30, 0.49], [0.90, 0.50]]),    # top tube
        np.array([[0.90, 0.50], [WB, 0.0]]),       # fork
        np.array([[0.30, 0.49], [0.26, 0.63]]),    # seat post
        np.array([[0.15, 0.63], [0.37, 0.63]]),    # saddle
        np.array([[0.90, 0.50], [0.94, 0.64]]),    # stem
        np.array([[0.86, 0.65], [1.04, 0.65]]),    # handlebar
    ]
    frame_lines = [
        ax_top.plot([], [], color=C_INK, lw=2.2, solid_capstyle="round", solid_joinstyle="round", zorder=4.5)[0]
        for _ in frame_segments_local
    ]

    # Paired PocketLab hub sensor dots
    dot_r, = ax_top.plot([], [], marker="o", ms=9.5, mfc=C_REAR, mec="white", mew=1.4, ls="none", zorder=6.0)
    dot_f, = ax_top.plot([], [], marker="o", ms=9.5, mfc=C_FRONT, mec="white", mew=1.4, ls="none", zorder=6.0)

    # Bottom band: live minimalist angular velocity readout
    ax_bot = fig.add_axes([0.095, 0.115, 0.85, 0.315], facecolor="white")
    ax_bot.grid(False)
    ax_bot.spines["top"].set_visible(False)
    ax_bot.spines["right"].set_visible(False)
    ax_bot.spines["left"].set_color(C_DARK)
    ax_bot.spines["left"].set_linewidth(1.1)
    ax_bot.spines["bottom"].set_color(C_DARK)
    ax_bot.spines["bottom"].set_linewidth(1.1)
    ax_bot.tick_params(
        axis="both", which="both", direction="in", top=False, right=False,
        length=4.5, width=1.0, labelsize=10.5, colors=C_DARK,
    )

    ax_bot.set_xlim(0.0, T_TOTAL)
    ax_bot.set_xticks([0, 1, 2, 3, 4, 5, 6])
    ax_bot.set_xlabel("Time (s)", fontsize=12.0, labelpad=6, color=C_DARK)
    ax_bot.set_ylim(0.0, 1.22)
    ax_bot.set_yticks([0.0, 0.5, 1.0])
    ax_bot.set_ylabel("Normalized angular velocity", fontsize=12.0, labelpad=8, color=C_DARK)

    ax_bot.axvline(t_ramp_s, color=C_DIV, ls=":", lw=1.2, zorder=1.0)
    ax_bot.axvline(t_coast_s, color=C_DIV, ls=":", lw=1.2, zorder=1.0)
    ax_bot.text(0.5 * t_ramp_s, 1.13, "Ramp", fontsize=10.5, fontweight="bold", color=C_MUTED, ha="center", va="center")
    ax_bot.text(0.5 * (t_ramp_s + t_coast_s), 1.13, "Coast", fontsize=10.5, fontweight="bold", color=C_MUTED, ha="center", va="center")
    ax_bot.text(0.5 * (t_coast_s + T_TOTAL), 1.13, "Brake", fontsize=10.5, fontweight="bold", color=C_MUTED, ha="center", va="center")

    leg_handles = [
        mlines.Line2D([], [], color=C_REAR, lw=2.6, marker="o", ms=6.0, mfc=C_REAR, mec="white", mew=0.8, label="Rear sensor"),
        mlines.Line2D([], [], color=C_FRONT, lw=2.3, marker="o", ms=6.0, mfc=C_FRONT, mec="white", mew=0.8, label="Front sensor"),
    ]
    ax_bot.legend(handles=leg_handles, loc="upper left", bbox_to_anchor=(0.015, 0.90), frameon=False, fontsize=11.0, handlelength=2.2)

    ln_rear, = ax_bot.plot([], [], color=C_REAR, lw=3.6, solid_capstyle="round", zorder=3.0)
    ln_front, = ax_bot.plot([], [], color=C_FRONT, lw=1.9, solid_capstyle="round", zorder=3.2)
    head_r, = ax_bot.plot([], [], marker="o", ms=7.2, mfc=C_REAR, mec="white", mew=1.1, ls="none", zorder=4.0)
    head_f, = ax_bot.plot([], [], marker="o", ms=7.2, mfc=C_FRONT, mec="white", mew=1.1, ls="none", zorder=4.0)

    slip_poly = mpatches.Polygon(
        np.array([[0.0, 0.0]]), closed=True,
        facecolor=C_FRONT, edgecolor="none", alpha=0.14, zorder=2.0, visible=False,
    )
    ax_bot.add_patch(slip_poly)
    slip_txt = ax_bot.text(
        4.35, 0.55, "Braking\nslip",
        fontsize=9.8, fontweight="bold", color=C_FRONT, ha="center", va="center", visible=False, zorder=5.0,
    )

    frames = []
    durations = []
    for k in range(N_FRAMES):
        hr = kin["h_rear"][k]
        hf = kin["h_front"][k]
        tr = kin["theta_rear"][k]
        tf = kin["theta_front"][k]

        wheel_r.center = (hr[0], hr[1])
        wheel_f.center = (hf[0], hf[1])
        dot_r.set_data([hr[0]], [hr[1]])
        dot_f.set_data([hf[0]], [hf[1]])

        for i, ln in enumerate(spokes_r):
            a = tr + i * (np.pi / 2.0)
            ln.set_data(
                [hr[0] - R_W * 0.96 * np.cos(a), hr[0] + R_W * 0.96 * np.cos(a)],
                [hr[1] - R_W * 0.96 * np.sin(a), hr[1] + R_W * 0.96 * np.sin(a)],
            )
        for i, ln in enumerate(spokes_f):
            a = tf + i * (np.pi / 2.0)
            ln.set_data(
                [hf[0] - R_W * 0.96 * np.cos(a), hf[0] + R_W * 0.96 * np.cos(a)],
                [hf[1] - R_W * 0.96 * np.sin(a), hf[1] + R_W * 0.96 * np.sin(a)],
            )

        for seg_local, ln in zip(frame_segments_local, frame_lines):
            seg_w = local_to_world(seg_local, hr, hf)
            ln.set_data(seg_w[:, 0], seg_w[:, 1])

        # Live angular velocity curves
        t_cur = t_sec[: k + 1]
        wr_cur = kin["w_rear"][: k + 1]
        wf_cur = kin["w_front"][: k + 1]
        ln_rear.set_data(t_cur, wr_cur)
        ln_front.set_data(t_cur, wf_cur)
        head_r.set_data([t_sec[k]], [kin["w_rear"][k]])
        head_f.set_data([t_sec[k]], [kin["w_front"][k]])

        if k > idx_coast:
            ts = t_sec[idx_coast : k + 1]
            wr_s = kin["w_rear"][idx_coast : k + 1]
            wf_s = kin["w_front"][idx_coast : k + 1]
            verts = np.vstack([
                np.column_stack([ts, wr_s]),
                np.column_stack([ts[::-1], wf_s[::-1]]),
            ])
            slip_poly.set_xy(verts)
            slip_poly.set_visible(True)
        else:
            slip_poly.set_visible(False)

        slip_txt.set_visible(k >= 92)

        qf, rgb = capture_frame(fig)
        frames.append(qf)
        durations.append(DURATION_MS if k < N_FRAMES - 1 else FINAL_HOLD_MS)

        if k == 90:
            rgb.save(PREVIEW_DIR / "preview_fig0b_mid.png")
        elif k == N_FRAMES - 1:
            rgb.save(PREVIEW_DIR / "preview_fig0b_end.png")

    plt.close(fig)

    out_path = FIGS / "fig0b_experimental_procedure.gif"
    frames[0].save(
        out_path, save_all=True, append_images=frames[1:],
        duration=durations, loop=0, optimize=True,
    )
    total_ms = sum(durations)
    sz = out_path.stat().st_size / (1024 * 1024)
    print(
        f"wrote {out_path.name} | {WIDTH_PX}x{HEIGHT_PX} | "
        f"frames={len(frames)} | dur={total_ms/1000:.2f} s | size={sz:.2f} MB"
    )
    if sz > MAX_MB:
        raise RuntimeError(f"{out_path.name} exceeded {MAX_MB} MB ({sz:.2f} MB)")


if __name__ == "__main__":
    main()
