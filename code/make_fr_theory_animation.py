"""
Friction On a Roll: seamless 16:9 physics animation for the Introduction and
Theory slide, contrasting rolling resistance (tire hysteresis deformation) and
braking friction (longitudinal slip).

Output (1280x720 exact 16:9, loop=0, 0 PNGs in repo):
  figures/friction_on_a_roll/fig0_theory_rolling_vs_braking.gif
"""
import sys
from pathlib import Path

SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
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

N_FRAMES = 96
DURATION_MS = 50

# Wheel and road geometry
R_OUT = 1.00
R_RIM = 0.78
R_HUB = 0.13
Y_ROAD = -0.88
X_CONTACT = float(np.sqrt(R_OUT**2 - Y_ROAD**2))
N_SPOKES = 8
N_TREAD = 24
DX_ROAD = R_OUT * (np.pi / 4.0)  # Exact arc length of one spoke pitch

# Okabe-Ito palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_RED = "#D55E00"
C_DARK = "#111111"
C_TIRE = "#2F353B"
C_RIM = "#E6E9EC"
C_GRAY = "#444444"
C_ROAD_FILL = "#F2F2F2"


def style_panel(ax, title):
    ax.set_xlim(-2.10, 2.10)
    ax.set_ylim(-1.82, 2.20)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color(C_DARK)
        ax.spines[sp].set_linewidth(1.1)
    ax.set_title(title, fontsize=15.5, fontweight="bold", pad=10, color=C_DARK)


def build_tire_polygon():
    angles = np.linspace(0.0, 2.0 * np.pi, 240, endpoint=False)
    xs = R_OUT * np.cos(angles)
    ys = np.maximum(R_OUT * np.sin(angles), Y_ROAD)
    return np.column_stack([xs, ys])


def ray_to_tire(angle):
    dx, dy = np.cos(angle), np.sin(angle)
    r = R_OUT
    if dy < 0.0:
        r_hit = Y_ROAD / dy
        if r_hit < r:
            r = r_hit
    return r * dx, r * dy


def make_wheel_artists(ax, draw_undeformed_arc=False):
    # Subtle road slab fill below road surface
    road_rect = Rectangle(
        (-2.10, Y_ROAD - 0.24), 4.20, 0.24,
        facecolor=C_ROAD_FILL, edgecolor="none", zorder=0.5,
    )
    ax.add_patch(road_rect)
    ax.plot([-2.10, 2.10], [Y_ROAD, Y_ROAD], color="#333333", lw=2.0, zorder=2.0)

    # Scrolling pavement tick marks spaced by DX_ROAD
    n_ticks = 9
    road_ticks = []
    for _ in range(n_ticks):
        ln, = ax.plot([], [], color="#777777", lw=1.6, zorder=1.6)
        road_ticks.append(ln)

    if draw_undeformed_arc:
        # Dashed undeformed bottom arc to visualize tire deflection delta
        ang_bot = np.linspace(-np.pi / 2.0 - 0.62, -np.pi / 2.0 + 0.62, 60)
        ax.plot(
            R_OUT * np.cos(ang_bot), R_OUT * np.sin(ang_bot),
            color=C_ORANGE, ls="--", lw=1.4, alpha=0.85, zorder=2.4,
        )

    # Outer flattened tire contour
    tire_poly = mpatches.Polygon(
        build_tire_polygon(), closed=True,
        facecolor=C_TIRE, edgecolor=C_DARK, lw=1.6, zorder=3.0,
    )
    ax.add_patch(tire_poly)

    # Metallic rim
    rim_circle = mpatches.Circle(
        (0.0, 0.0), R_RIM,
        facecolor=C_RIM, edgecolor="#333333", lw=1.4, zorder=3.5,
    )
    ax.add_patch(rim_circle)

    # Inner spoke cavity (white)
    inner_circle = mpatches.Circle(
        (0.0, 0.0), R_RIM - 0.08,
        facecolor="white", edgecolor="#999999", lw=0.8, zorder=3.7,
    )
    ax.add_patch(inner_circle)

    # 8 symmetric spokes
    spokes = []
    for _ in range(N_SPOKES):
        ln, = ax.plot([], [], color="#4A5158", lw=1.9, solid_capstyle="round", zorder=4.0)
        spokes.append(ln)

    # 24 radial tread ticks along tire perimeter
    treads = []
    for _ in range(N_TREAD):
        ln, = ax.plot([], [], color="#B8C0C8", lw=1.5, solid_capstyle="round", zorder=4.2)
        treads.append(ln)

    # Central hub and axle pin
    hub = mpatches.Circle(
        (0.0, 0.0), R_HUB,
        facecolor="#333333", edgecolor=C_DARK, lw=1.2, zorder=5.0,
    )
    pin = mpatches.Circle(
        (0.0, 0.0), 0.045,
        facecolor="white", edgecolor=C_DARK, lw=1.0, zorder=5.2,
    )
    ax.add_patch(hub)
    ax.add_patch(pin)

    return spokes, treads, road_ticks


def update_wheel_artists(spokes, treads, road_ticks, theta, road_shift):
    for i, ln in enumerate(spokes):
        a = theta + i * (2.0 * np.pi / N_SPOKES)
        ln.set_data(
            [R_HUB * np.cos(a), (R_RIM - 0.08) * np.cos(a)],
            [R_HUB * np.sin(a), (R_RIM - 0.08) * np.sin(a)],
        )

    for i, ln in enumerate(treads):
        a = theta + i * (2.0 * np.pi / N_TREAD)
        x0, y0 = (R_RIM + 0.03) * np.cos(a), (R_RIM + 0.03) * np.sin(a)
        x1, y1 = ray_to_tire(a)
        if y0 > Y_ROAD + 0.015:
            # Draw short outer tick only so tread matches rubber band thickness
            frac_in = 0.35
            xs = x1 - frac_in * (x1 - x0)
            ys = y1 - frac_in * (y1 - y0)
            ln.set_data([xs, x1], [ys, y1])
        else:
            ln.set_data([], [])

    # Tile road ticks evenly across [-2.2, 2.2] wrapped cleanly by DX_ROAD
    x_start = -2.20 - (road_shift % DX_ROAD)
    for i, ln in enumerate(road_ticks):
        xt = x_start + i * DX_ROAD
        if -2.06 <= xt <= 2.06:
            ln.set_data([xt, xt], [Y_ROAD, Y_ROAD - 0.11])
        else:
            ln.set_data([], [])


def add_left_annotations(ax):
    # Forward velocity arrow above wheel
    ax.add_patch(FancyArrowPatch(
        (-0.52, 1.32), (0.56, 1.32),
        arrowstyle="-|>,head_length=8,head_width=5",
        color=C_BLUE, lw=2.8, zorder=6.0,
    ))
    ax.text(
        0.02, 1.44, r"Velocity $v = \omega R$",
        fontsize=12.0, fontweight="bold", color=C_BLUE, ha="center", va="bottom", zorder=8.0,
    )

    # Clockwise rotation curved arrow on upper right
    ax.add_patch(FancyArrowPatch(
        (0.84, 0.84), (1.16, 0.14),
        connectionstyle="arc3,rad=-0.28",
        arrowstyle="-|>,head_length=7,head_width=4.5",
        color=C_BLUE, lw=2.4, zorder=6.0,
    ))
    ax.text(
        1.20, 0.56, r"$\omega$",
        fontsize=13.5, fontweight="bold", color=C_BLUE, ha="left", va="center", zorder=8.0,
    )

    # Asymmetric normal pressure distribution right below contact patch
    x_p = np.linspace(-X_CONTACT, X_CONTACT, 120)
    u = x_p / X_CONTACT
    p_raw = np.maximum(0.0, (1.0 - u**2) * (1.0 + 0.90 * u))
    p_depth = 0.22 * (p_raw / p_raw.max())
    ax.fill_between(
        x_p, Y_ROAD - p_depth, Y_ROAD,
        color=C_GREEN, alpha=0.28, linewidth=0, zorder=2.2,
    )
    ax.plot(x_p, Y_ROAD - p_depth, color=C_GREEN, lw=1.8, zorder=2.5)

    # Downward weight arrow from axle
    ax.add_patch(FancyArrowPatch(
        (0.0, -0.15), (0.0, -0.82),
        arrowstyle="-|>,head_length=7,head_width=4.5",
        color=C_GRAY, lw=2.5, zorder=6.5,
    ))
    ax.text(
        -0.08, -0.38, "Weight\n(mg)",
        fontsize=10.5, fontweight="bold", color=C_GRAY, ha="right", va="center",
        zorder=8.5, bbox=dict(facecolor="white", edgecolor="none", pad=1.4, alpha=0.92),
    )

    # Forward-shifted upward normal force arrow at x = +0.24
    x_fn = 0.24
    ax.add_patch(FancyArrowPatch(
        (x_fn, Y_ROAD + 0.01), (x_fn, -0.18),
        arrowstyle="-|>,head_length=7.5,head_width=4.8",
        color=C_GREEN, lw=2.7, zorder=6.5,
    ))
    ax.text(
        0.31, -0.36, "Normal\nforce",
        fontsize=10.5, fontweight="bold", color=C_GREEN, ha="left", va="center",
        zorder=8.5, bbox=dict(facecolor="white", edgecolor="none", pad=1.4, alpha=0.92),
    )

    # Offset marker d between x = 0 and x = +0.24
    ax.plot([0.0, x_fn], [-0.62, -0.62], color=C_GREEN, lw=1.7, zorder=7.0)
    ax.plot([0.0, 0.0], [-0.67, -0.57], color=C_GREEN, lw=1.5, zorder=7.0)
    ax.plot([x_fn, x_fn], [-0.67, -0.57], color=C_GREEN, lw=1.5, zorder=7.0)
    ax.text(
        0.5 * x_fn, -0.54, r"$d$",
        fontsize=11.0, fontweight="bold", color=C_GREEN, ha="center", va="bottom",
        zorder=8.5, bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.92),
    )

    # Deflection bracket delta at left edge of contact patch
    xb = -X_CONTACT - 0.14
    ax.plot([xb, xb], [-R_OUT, Y_ROAD], color=C_ORANGE, lw=1.9, zorder=6.5)
    ax.plot([xb - 0.06, xb + 0.06], [-R_OUT, -R_OUT], color=C_ORANGE, lw=1.6, zorder=6.5)
    ax.plot([xb - 0.06, xb + 0.06], [Y_ROAD, Y_ROAD], color=C_ORANGE, lw=1.6, zorder=6.5)
    ax.text(
        xb - 0.12, 0.5 * (-R_OUT + Y_ROAD) - 0.02, r"$\delta$",
        fontsize=12.5, fontweight="bold", color=C_ORANGE, ha="right", va="center", zorder=8.5,
    )

    # Leftward rolling resistance arrow along contact patch
    ax.add_patch(FancyArrowPatch(
        (-0.50, Y_ROAD + 0.06), (-1.40, Y_ROAD + 0.06),
        arrowstyle="-|>,head_length=7.5,head_width=4.8",
        color=C_RED, lw=2.6, zorder=6.2,
    ))
    ax.text(
        -1.36, -0.60, "Rolling\nresistance",
        fontsize=10.8, fontweight="bold", color=C_RED, ha="center", va="bottom", zorder=8.5,
    )

    # Bottom summary text
    ax.text(
        0.0, -1.42,
        r"No slip: $v = \omega R$   |   Tire deflection $\delta$ shifts normal force forward",
        fontsize=10.2, fontweight="bold", color=C_DARK, ha="center", va="center", zorder=8.0,
    )
    ax.text(
        0.0, -1.64,
        r"Opposing torque $\tau = F_N d$   ($C_{rr} = d / R$)",
        fontsize=10.2, color=C_GRAY, ha="center", va="center", zorder=8.0,
    )


def add_right_annotations(ax):
    # Brake caliper graphic gripping the top of the rim
    caliper_body = mpatches.FancyBboxPatch(
        (-0.24, 0.84), 0.48, 0.24,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor="#555555", edgecolor=C_DARK, lw=1.3, zorder=5.8,
    )
    pad_left = Rectangle(
        (-0.15, 0.76), 0.10, 0.12,
        facecolor=C_RED, edgecolor=C_DARK, lw=1.0, zorder=5.6,
    )
    pad_right = Rectangle(
        (0.05, 0.76), 0.10, 0.12,
        facecolor=C_RED, edgecolor=C_DARK, lw=1.0, zorder=5.6,
    )
    ax.add_patch(pad_left)
    ax.add_patch(pad_right)
    ax.add_patch(caliper_body)

    # Forward velocity arrow cleanly above the caliper
    ax.add_patch(FancyArrowPatch(
        (-0.52, 1.44), (0.56, 1.44),
        arrowstyle="-|>,head_length=8,head_width=5",
        color=C_BLUE, lw=2.8, zorder=6.0,
    ))
    ax.text(
        0.02, 1.56, r"Bicycle speed $v$",
        fontsize=12.0, fontweight="bold", color=C_BLUE, ha="center", va="bottom", zorder=8.0,
    )

    # Counter-clockwise brake torque arrow on upper left
    ax.add_patch(FancyArrowPatch(
        (-0.52, 1.07), (-1.08, 0.46),
        connectionstyle="arc3,rad=0.26",
        arrowstyle="-|>,head_length=7,head_width=4.5",
        color=C_RED, lw=2.5, zorder=6.0,
    ))
    ax.text(
        -1.08, 0.90, "Brake\ntorque",
        fontsize=10.8, fontweight="bold", color=C_RED, ha="right", va="center", zorder=8.0,
    )

    # Shorter clockwise rotation arrow on upper right showing slower spin
    ax.add_patch(FancyArrowPatch(
        (0.92, 0.73), (1.14, 0.30),
        connectionstyle="arc3,rad=-0.20",
        arrowstyle="-|>,head_length=7,head_width=4.5",
        color=C_BLUE, lw=2.3, zorder=6.0,
    ))
    ax.text(
        1.19, 0.56, "Slower rotation\n" + r"($\omega R < v$)",
        fontsize=10.4, fontweight="bold", color=C_BLUE, ha="left", va="center", zorder=8.0,
    )

    # Animated warm contact-patch energy dissipation glow
    glow_outer = mpatches.Ellipse(
        (0.0, Y_ROAD), width=2.0 * X_CONTACT + 0.34, height=0.28,
        facecolor=C_RED, edgecolor="none", alpha=0.22, zorder=2.6,
    )
    glow_inner = mpatches.Ellipse(
        (0.0, Y_ROAD), width=2.0 * X_CONTACT + 0.08, height=0.14,
        facecolor=C_ORANGE, edgecolor="none", alpha=0.35, zorder=2.7,
    )
    ax.add_patch(glow_outer)
    ax.add_patch(glow_inner)

    # Leftward braking friction arrow at contact patch
    ax.add_patch(FancyArrowPatch(
        (-0.50, Y_ROAD + 0.06), (-1.40, Y_ROAD + 0.06),
        arrowstyle="-|>,head_length=7.5,head_width=4.8",
        color=C_RED, lw=2.8, zorder=6.2,
    ))
    ax.text(
        -1.36, -0.60, "Braking\nfriction",
        fontsize=10.8, fontweight="bold", color=C_RED, ha="center", va="bottom", zorder=8.5,
    )

    # Rightward slip velocity arrow along interface
    ax.add_patch(FancyArrowPatch(
        (0.50, Y_ROAD + 0.06), (1.38, Y_ROAD + 0.06),
        arrowstyle="-|>,head_length=7.5,head_width=4.8",
        color=C_ORANGE, lw=2.5, zorder=6.2,
    ))
    ax.text(
        1.34, -0.60, "Slip velocity\n" + r"($v - \omega R$)",
        fontsize=10.4, fontweight="bold", color=C_ORANGE, ha="center", va="bottom", zorder=8.5,
    )

    # Bottom summary text
    ax.text(
        0.0, -1.42,
        r"Longitudinal slip: $s = (v - \omega R) / v$   ($0 < s \leq 1$)",
        fontsize=10.2, fontweight="bold", color=C_DARK, ha="center", va="center", zorder=8.0,
    )
    ax.text(
        0.0, -1.64,
        r"Braking deceleration $a(s)$ and slip energy loss $E_{\mathrm{slip}}$",
        fontsize=10.2, color=C_GRAY, ha="center", va="center", zorder=8.0,
    )

    return glow_outer, glow_inner


def capture_frame(fig):
    fig.canvas.draw()
    buf = fig.canvas.buffer_rgba()
    img_rgb = Image.frombuffer("RGBA", (WIDTH_PX, HEIGHT_PX), buf, "raw", "RGBA", 0, 1).convert("RGB")
    return img_rgb.quantize(colors=GIF_COLORS, method=Image.Quantize.MEDIANCUT), img_rgb


def main():
    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    fig = plt.figure(figsize=(WIDTH_PX / GIF_DPI, HEIGHT_PX / GIF_DPI), dpi=GIF_DPI, facecolor="white")

    ax1 = fig.add_axes([0.04, 0.09, 0.44, 0.76], facecolor="white")
    ax2 = fig.add_axes([0.52, 0.09, 0.44, 0.76], facecolor="white")

    style_panel(ax1, "Rolling Resistance (Tire Hysteresis)")
    style_panel(ax2, "Braking Friction (Longitudinal Slip)")

    fig.suptitle(
        "Friction On a Roll: Rolling Resistance and Braking Slip",
        fontsize=21.0, fontweight="bold", y=0.955, color=C_DARK,
    )
    fig.text(
        0.015, 0.018, "Code and Graphs by Smyan Reddy",
        fontsize=10.5, color=C_GRAY, ha="left", va="bottom",
    )

    left_wheel = make_wheel_artists(ax1, draw_undeformed_arc=True)
    right_wheel = make_wheel_artists(ax2, draw_undeformed_arc=False)
    add_left_annotations(ax1)
    glow_outer, glow_inner = add_right_annotations(ax2)

    frames = []
    for k in range(N_FRAMES):
        frac = k / float(N_FRAMES)
        road_shift = 2.0 * DX_ROAD * frac
        theta_left = (np.pi / 8.0) - 2.0 * (np.pi / 4.0) * frac
        theta_right = (np.pi / 8.0) - 1.0 * (np.pi / 4.0) * frac

        update_wheel_artists(*left_wheel, theta_left, road_shift)
        update_wheel_artists(*right_wheel, theta_right, road_shift)

        pulse = np.sin(4.0 * np.pi * frac)
        glow_outer.set_alpha(0.22 + 0.12 * pulse)
        glow_inner.set_alpha(0.32 + 0.14 * pulse)

        qf, rgb = capture_frame(fig)
        frames.append(qf)
        if k == 0:
            rgb.save(PREVIEW_DIR / "preview_fig0_theory.png")

    plt.close(fig)

    out_path = FIGS / "fig0_theory_rolling_vs_braking.gif"
    frames[0].save(
        out_path, save_all=True, append_images=frames[1:],
        duration=DURATION_MS, loop=0, optimize=True,
    )
    sz = out_path.stat().st_size / (1024 * 1024)
    total_s = (N_FRAMES * DURATION_MS) / 1000.0
    print(
        f"wrote {out_path.name} | {WIDTH_PX}x{HEIGHT_PX} | "
        f"frames={len(frames)} | dur={total_s:.2f} s | size={sz:.2f} MB"
    )
    if sz > MAX_MB:
        raise RuntimeError(f"{out_path.name} exceeded {MAX_MB} MB ({sz:.2f} MB)")


if __name__ == "__main__":
    main()
