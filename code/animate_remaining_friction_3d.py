"""
Slow-paced, play-once progressive-sweep 3D GIF animations for remaining
Friction On a Roll 3D figures:
  1. figures/friction_on_a_roll/fig16_surface_3d_slip_sweep.gif
  2. figures/friction_on_a_roll/fig17_speed_3d_slip_sweep.gif
  3. figures/friction_on_a_roll/fig15_deformation_3d_sweep.gif

All GIFs play once at 12 fps (83 ms/frame) and hold on the final frame.
"""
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
from scipy.optimize import curve_fit
import pubstyle as ps

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "friction_on_a_roll"
FIGS = HERE.parent / "figures" / "friction_on_a_roll"
FIGS.mkdir(parents=True, exist_ok=True)

PAL5 = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
MARK5 = ["o", "s", "^", "D", "v"]

SURFACES = [
    dict(cond="School hallway (S1)",    y=0.0, tick="Hallway (0.446)",   color="#D55E00", marker="v"),
    dict(cond="Classroom floor (S3)",   y=1.0, tick="Classroom (0.584)", color="#CC79A7", marker="D"),
    dict(cond="Turf (S5)",              y=2.0, tick="Turf (0.636)",      color="#009E73", marker="^"),
    dict(cond="Gravel/Asphalt (S6)",    y=3.0, tick="Gravel (0.665)",    color="#000000", marker="P"),
    dict(cond="Concrete sidewalk (S2)", y=4.0, tick="Concrete (0.766)",  color="#E69F00", marker="s"),
    dict(cond="Grass (S4)",             y=5.0, tick="Grass (0.770)",     color="#0072B2", marker="o"),
]

SPEEDS = [
    dict(cond="<5 rad/s",      y=0.0, tick="<5",      color=PAL5[0], marker=MARK5[0]),
    dict(cond="5-6 rad/s",     y=1.0, tick="5–6",     color=PAL5[1], marker=MARK5[1]),
    dict(cond="6-7 rad/s",     y=2.0, tick="6–7",     color=PAL5[2], marker=MARK5[2]),
    dict(cond="7-7.5 rad/s",   y=3.0, tick="7–7.5",   color=PAL5[3], marker=MARK5[3]),
    dict(cond="7.5-8.5 rad/s", y=4.0, tick="7.5–8.5", color=PAL5[4], marker=MARK5[4]),
]

DURATION_MS = 83
DPI = 140
N_SWEEP = 120
FINAL_HOLD = 30


def burckhardt(s, A, B, C, s0):
    u = s - s0
    return A * (1.0 - np.exp(-B * u)) - C * u


def exp_decay(p, a, b, c):
    return a + b * np.exp(-c * p)


def get_bins(kind, cond, agg, s6_pts):
    if kind == "surface" and cond == "Gravel/Asphalt (S6)":
        bins = np.arange(-0.02, 0.12, 0.010)
        d = s6_pts.groupby(pd.cut(s6_pts["slip"], bins, include_lowest=True), observed=True)[["slip", "accel"]].mean().dropna()
        return d["slip"].to_numpy(), d["accel"].to_numpy()
    sub = agg[(agg["kind"] == kind) & (agg["condition"] == cond)].sort_values("slip")
    min_runs = min(2, int(sub["n_total_runs"].iloc[0])) if kind == "speed" else 2
    sub = sub[sub["n_runs_in_bin"] >= min_runs]
    return sub["slip"].to_numpy(), sub["accel"].to_numpy()


def capture_frame(fig):
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = fig.canvas.buffer_rgba()
    img = Image.frombuffer("RGBA", (w, h), buf, "raw", "RGBA", 0, 1).convert("RGB")
    return img.quantize(colors=256, method=Image.Quantize.MEDIANCUT)


def save_once_gif(frames, out_path):
    frames[0].save(
        out_path, save_all=True, append_images=frames[1:],
        duration=DURATION_MS, optimize=True,
    )
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"wrote {out_path.name} | frames={len(frames)}, dur={len(frames) * DURATION_MS / 1000:.2f} s, size={size_mb:.2f} MB")


def style_3d_axes(ax):
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = True
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 1.0))
        axis.pane.set_edgecolor("#CCCCCC")
        axis._axinfo["grid"]["color"] = (0.85, 0.85, 0.85, 1.0)
        axis._axinfo["grid"]["linewidth"] = 0.7


def animate_braking_sweep(
    out_name, title, items, kind, fig_key, fits, agg, s6_pts,
    xlim, xticks, ylim, ylabel, zlim, zticks,
    s_start, s_end, ylabelpad=12, ytick_size=9.5, elev=22.0, azim=-52.0,
):
    sub_fits = fits[fits["figure"] == fig_key].set_index("condition")
    series = []
    for it in items:
        s_b, a_b = get_bins(kind, it["cond"], agg, s6_pts)
        row = sub_fits.loc[it["cond"]]
        sg = np.linspace(float(s_b.min()), float(s_b.max()), 150)
        zg = burckhardt(sg, float(row["A"]), float(row["B"]), float(row["C"]), float(row["s0"]))
        series.append(dict(
            y=float(it["y"]), color=it["color"], marker=it["marker"],
            s_b=s_b, a_b=a_b, sg=sg, zg=zg,
        ))

    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig = plt.figure(figsize=(185 / 25.4, 145 / 25.4), dpi=DPI, facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(left=0.04, right=0.92, bottom=0.05, top=0.90)
    style_3d_axes(ax)

    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_ylim(*ylim)
    ax.set_yticks([it["y"] for it in items])
    ax.set_yticklabels([it["tick"] for it in items], fontsize=ytick_size, ha="left", va="center")
    ax.set_zlim(*zlim)
    ax.set_zticks(zticks)

    ax.set_xlabel("Slip ratio", labelpad=8)
    ax.set_ylabel(ylabel, labelpad=ylabelpad)
    ax.set_zlabel(r"Acceleration ($m\,s^{-2}$)", labelpad=8)
    fig.suptitle(title, y=0.955, fontsize=12.8)
    ax.view_init(elev=elev, azim=azim)

    def draw_at(s_curr):
        artists = []
        for sr in series:
            sg, zg, yv, col = sr["sg"], sr["zg"], sr["y"], sr["color"]
            m_c = sg <= s_curr
            if np.count_nonzero(m_c) < 2:
                continue
            sg_d, zg_d = sg[m_c], zg[m_c]
            yg_d = np.full_like(sg_d, yv)
            verts = [(sg_d[0], yv, 0.0)] + list(zip(sg_d, yg_d, zg_d)) + [(sg_d[-1], yv, 0.0)]
            poly = Poly3DCollection([verts], facecolors=col, edgecolors="none", alpha=0.14)
            ax.add_collection3d(poly)
            artists.append(poly)
            ln, = ax.plot(sg_d, yg_d, zg_d, color=col, lw=2.3, zorder=4)
            artists.append(ln)
            m_b = sr["s_b"] <= s_curr
            if np.any(m_b):
                sb_d, ab_d = sr["s_b"][m_b], sr["a_b"][m_b]
                pt, = ax.plot(
                    sb_d, np.full_like(sb_d, yv), ab_d,
                    linestyle="none", marker=sr["marker"],
                    mfc="white", mec=col, ms=4.4, mew=1.2, zorder=5,
                )
                artists.append(pt)
        return artists

    frames = []
    for s_curr in np.linspace(s_start, s_end, N_SWEEP):
        arts = draw_at(s_curr)
        frames.append(capture_frame(fig))
        for a in arts:
            a.remove()

    draw_at(1e9)
    final_img = capture_frame(fig)
    for _ in range(FINAL_HOLD):
        frames.append(final_img)
    plt.close(fig)
    save_once_gif(frames, FIGS / out_name)


def animate_deformation_sweep():
    wb = openpyxl.load_workbook(DATA / "Tire Deflections.xlsx", data_only=True)
    ws = wb["Retest"]

    aa_groups = {}
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=9, max_col=10, values_only=True):
        trial, aa = row
        if isinstance(trial, (int, float)) and isinstance(aa, (int, float)) and np.isfinite(aa):
            aa_groups.setdefault(int(trial), []).append(float(aa))

    rows = []
    for idx in range(2, 10):
        tid = idx - 1
        p_raw = ws.cell(idx, 1).value
        vdef = float(ws.cell(idx, 5).value)
        p_num = float(p_raw) if isinstance(p_raw, (int, float)) and np.isfinite(p_raw) else np.nan
        vals = np.array(aa_groups[tid], dtype=float)
        rows.append(dict(pressure=p_num, vdef=vdef, aa_mean=float(vals.mean()), aa_sd=float(vals.std(ddof=1))))
    df = pd.DataFrame(rows)

    dp = df[np.isfinite(df["pressure"])].sort_values("pressure")
    popt, _ = curve_fit(exp_decay, dp["pressure"].to_numpy(), dp["vdef"].to_numpy(), p0=[0.014, 0.025, 0.4], maxfev=10000)
    slope, intercept = np.polyfit(df["vdef"].to_numpy(), df["aa_mean"].to_numpy(), 1)

    xp = dp["pressure"].to_numpy()
    yd = dp["vdef"].to_numpy()
    za = dp["aa_mean"].to_numpy()
    zsd = dp["aa_sd"].to_numpy()

    pg = np.linspace(0.0, 24.5, 250)
    dg = exp_decay(pg, *popt)
    ag = slope * dg + intercept

    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig = plt.figure(figsize=(185 / 25.4, 145 / 25.4), dpi=DPI, facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(left=0.04, right=0.92, bottom=0.05, top=0.87)
    style_3d_axes(ax)

    ax.set_xlim(-0.5, 25.5)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_ylim(0.010, 0.042)
    ax.set_yticks([0.01, 0.02, 0.03, 0.04])
    ax.set_zlim(0.0, 1.55)
    ax.set_zticks([0.0, 0.5, 1.0, 1.5])

    ax.set_xlabel("Tire pressure (psi)", labelpad=8)
    ax.set_ylabel(r"Deformation ($m$)", labelpad=10)
    ax.set_zlabel(r"Angular acceleration ($rad\,s^{-2}$)", labelpad=8)

    handles = [
        mlines.Line2D([], [], color="#D55E00", lw=2.4, label="Fit"),
        mlines.Line2D([], [], color="#0072B2", marker="o", mfc="white", mec="#0072B2",
                      ms=6.0, mew=1.5, ls="none", label=r"Measured (Mean $\pm$ SD)"),
    ]
    fig.legend(
        handles=handles,
        title="Angular Acceleration vs. Deformation and Tire Pressure",
        loc="upper center", bbox_to_anchor=(0.5, 0.98),
        ncol=2, columnspacing=1.4, handlelength=1.8,
        fontsize=10.2, title_fontsize=12.0, frameon=False,
    )
    ax.view_init(elev=26.0, azim=-55.0)

    def draw_at(p_curr):
        artists = []
        m_c = pg <= p_curr
        if np.count_nonzero(m_c) >= 2:
            ln, = ax.plot(pg[m_c], dg[m_c], ag[m_c], color="#D55E00", lw=2.4, zorder=3)
            artists.append(ln)
        for p_i, d_i, z_i, sd_i in zip(xp, yd, za, zsd):
            if p_i <= p_curr + 1e-9:
                dl, = ax.plot([p_i, p_i], [d_i, d_i], [0.0, max(0.0, z_i - sd_i)], color="#999999", ls=":", lw=1.0, zorder=1)
                eb, = ax.plot([p_i, p_i], [d_i, d_i], [z_i - sd_i, z_i + sd_i], color="#0072B2", lw=1.5, zorder=4)
                fl, = ax.plot([p_i], [d_i], [0.0], marker=".", color="#999999", ms=4.0, zorder=1)
                pt, = ax.plot([p_i], [d_i], [z_i], linestyle="none", marker="o", mfc="white", mec="#0072B2", ms=6.0, mew=1.6, zorder=5)
                artists.extend([dl, eb, fl, pt])
        return artists

    frames = []
    for p_curr in np.linspace(0.0, 24.5, N_SWEEP):
        arts = draw_at(p_curr)
        frames.append(capture_frame(fig))
        for a in arts:
            a.remove()

    draw_at(100.0)
    final_img = capture_frame(fig)
    for _ in range(FINAL_HOLD):
        frames.append(final_img)
    plt.close(fig)
    save_once_gif(frames, FIGS / "fig15_deformation_3d_sweep.gif")


def main():
    fits = pd.read_csv(DATA / "burckhardt_fits_fig1_2_3.csv")
    agg = pd.read_csv(DATA / "raw_aggregated_means.csv")
    dig = pd.read_csv(DATA / "digitized_braking_points.csv")
    s6_pts = dig[dig["condition"] == "Surface 6"].copy()

    animate_braking_sweep(
        out_name="fig16_surface_3d_slip_sweep.gif",
        title="Linear Acceleration vs. Slip Ratio and Surface Condition",
        items=SURFACES, kind="surface", fig_key="Figure 1 (Surface)",
        fits=fits, agg=agg, s6_pts=s6_pts,
        xlim=(-0.02, 0.285), xticks=[0.00, 0.05, 0.10, 0.15, 0.20, 0.25],
        ylim=(-0.4, 5.4), ylabel=r"Surface condition ($\mu_k$)",
        zlim=(0, 3.6), zticks=[0, 1, 2, 3],
        s_start=-0.015, s_end=0.270, ylabelpad=22, ytick_size=8.6,
    )

    animate_braking_sweep(
        out_name="fig17_speed_3d_slip_sweep.gif",
        title="Linear Acceleration vs. Slip Ratio and Initial Speed",
        items=SPEEDS, kind="speed", fig_key="Figure 3 (Speed)",
        fits=fits, agg=agg, s6_pts=s6_pts,
        xlim=(-0.015, 0.42), xticks=[0.0, 0.1, 0.2, 0.3, 0.4],
        ylim=(-0.4, 4.4), ylabel=r"Initial speed ($rad\,s^{-1}$)",
        zlim=(0, 4.4), zticks=[0, 1, 2, 3, 4],
        s_start=0.000, s_end=0.405, ylabelpad=12, ytick_size=9.5,
    )

    animate_deformation_sweep()


if __name__ == "__main__":
    main()
