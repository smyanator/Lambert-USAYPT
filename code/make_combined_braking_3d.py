"""
Standardized 16:9 3D Braking Friction GIFs with true 3D elliptical
uncertainty tubes across slip ratio (sigma_s), condition axis (sigma_y),
and acceleration (RMSE):
  1. figures/friction_on_a_roll/fig2_braking_friction_3d.gif
     (1x2 side-by-side: Speed | Pressure)
  2. figures/friction_on_a_roll/fig2_braking_friction_surface_3d.gif
     (1x1 standalone: Surface)

Exact standardized repo 3D animation:
  1024x576 exact 16:9 (12.8 x 7.2 in @ 80 dpi)
  SWEEP_FRAMES=25 (5.0 s intro sweep), N_FRAMES_TURN=280, DURATION_MS=200,
  FINAL_HOLD_MS=3500, N_EXTRA_TURNS=1 -> 559 frames, 118.40 s, loop=0,
  128 colors, < 48.0 MB, 0 PNGs in repo.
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
import pandas as pd
from PIL import Image
import pubstyle as ps

from uncertainty_bands import build_tube_mesh_planar, standard_legend_handles

DATA = HERE.parent / "data" / "friction_on_a_roll"
FIGS = HERE.parent / "figures" / "friction_on_a_roll"
PREVIEW_DIR = Path("/Users/smyan/.gemini/antigravity/brain/9ca8046d-a043-4e4c-987a-606b19be2e7a/scratch")
FIGS.mkdir(parents=True, exist_ok=True)

PAL5 = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
MARK5 = ["o", "s", "^", "D", "v"]

SURFACES = [
    dict(cond="School hallway (S1)",    mu_key="School hallway",    y=0.446, tick="Hallway",   mu="0.446", color="#D55E00", marker="v"),
    dict(cond="Classroom floor (S3)",   mu_key="Classroom floor",   y=0.584, tick="Classroom", mu="0.584", color="#CC79A7", marker="D"),
    dict(cond="Turf (S5)",              mu_key="Turf",              y=0.636, tick="Turf",      mu="0.636", color="#009E73", marker="^"),
    dict(cond="Gravel/Asphalt (S6)",    mu_key="Gravel/Asphalt",    y=0.665, tick="Gravel",    mu="0.665", color="#000000", marker="P"),
    dict(cond="Concrete sidewalk (S2)", mu_key="Concrete sidewalk", y=0.766, tick="Concrete",  mu="0.766", color="#E69F00", marker="s"),
    dict(cond="Grass (S4)",             mu_key="Grass",             y=0.770, tick="Grass",     mu="0.770", color="#0072B2", marker="o"),
]

PRESSURES = [
    dict(cond="5 PSI",  y=5.0,  tick="5",  color=PAL5[0], marker=MARK5[0]),
    dict(cond="10 PSI", y=10.0, tick="10", color=PAL5[1], marker=MARK5[1]),
    dict(cond="15 PSI", y=15.0, tick="15", color=PAL5[2], marker=MARK5[2]),
    dict(cond="20 PSI", y=20.0, tick="20", color=PAL5[3], marker=MARK5[3]),
    dict(cond="25 PSI", y=25.0, tick="25", color=PAL5[4], marker=MARK5[4]),
]

SPEEDS = [
    dict(cond="<5 rad/s",      y=4.084, tick="4.08", color=PAL5[0], marker=MARK5[0]),
    dict(cond="5-6 rad/s",     y=5.034, tick="5.03", color=PAL5[1], marker=MARK5[1]),
    dict(cond="6-7 rad/s",     y=5.964, tick="5.96", color=PAL5[2], marker=MARK5[2]),
    dict(cond="7-7.5 rad/s",   y=7.192, tick="7.19", color=PAL5[3], marker=MARK5[3]),
    dict(cond="7.5-8.5 rad/s", y=7.765, tick="7.77", color=PAL5[4], marker=MARK5[4]),
]

SIGMA_W = 0.05  # rad/s (PocketLab gyroscope precision)
SIGMA_P = 1.0   # psi (standard bicycle pump gauge uncertainty)
N_CURVE = 65
N_PHI = 18

SWEEP_FRAMES = 25
N_FRAMES_TURN = 280
DURATION_MS = 200
FINAL_HOLD_MS = 3500
N_EXTRA_TURNS = 1
GIF_DPI = 80
GIF_COLORS = 128
MAX_MB = 48.0


def burckhardt(s, A, B, C, s0):
    u = s - s0
    return A * (1.0 - np.exp(-B * u)) - C * u


def get_bins(kind, cond, agg, s6_pts):
    if kind == "surface" and cond == "Gravel/Asphalt (S6)":
        bins = np.arange(-0.02, 0.12, 0.010)
        d = (
            s6_pts.groupby(pd.cut(s6_pts["slip"], bins, include_lowest=True), observed=True)[["slip", "accel"]]
            .mean()
            .dropna()
        )
        return d["slip"].to_numpy(dtype=float), d["accel"].to_numpy(dtype=float)
    sub = agg[(agg["kind"] == kind) & (agg["condition"] == cond)].sort_values("slip")
    min_runs = min(2, int(sub["n_total_runs"].iloc[0])) if kind == "speed" else 2
    sub = sub[sub["n_runs_in_bin"] >= min_runs]
    return sub["slip"].to_numpy(dtype=float), sub["accel"].to_numpy(dtype=float)


def get_sigma_s(kind, cond, raw_pts, sg):
    if kind == "surface" and cond == "Gravel/Asphalt (S6)":
        return np.full_like(sg, 0.015, dtype=float)
    sub = raw_pts[
        (raw_pts["kind"] == kind)
        & (raw_pts["condition"] == cond)
        & (raw_pts["w_back"] > 0.5)
    ].copy()
    if len(sub) == 0:
        return np.full_like(sg, 0.015, dtype=float)
    sub["sigma_s"] = (SIGMA_W / sub["w_back"]) * np.sqrt(1.0 + (1.0 - sub["slip"]) ** 2)

    s_min, s_max = float(sg.min()), float(sg.max())
    edges = np.linspace(s_min, s_max, 11)
    sub_in = sub[(sub["slip"] >= s_min) & (sub["slip"] <= s_max)].copy()
    if len(sub_in) == 0:
        return np.clip(np.full_like(sg, float(sub["sigma_s"].median())), 0.004, 0.05)
    sub_in["bin"] = pd.cut(sub_in["slip"], bins=edges, include_lowest=True)
    binned = (
        sub_in.groupby("bin", observed=True)
        .agg(slip=("slip", "mean"), sigma_s=("sigma_s", "median"))
        .reset_index(drop=True)
        .dropna()
        .sort_values("slip")
    )
    if len(binned) >= 2:
        sig_interp = np.interp(sg, binned["slip"].to_numpy(dtype=float), binned["sigma_s"].to_numpy(dtype=float))
    elif len(binned) == 1:
        sig_interp = np.full_like(sg, float(binned["sigma_s"].iloc[0]))
    else:
        sig_interp = np.full_like(sg, float(sub["sigma_s"].median()))
    return np.clip(sig_interp, 0.004, 0.05)


def get_sigma_y(kind, it, summary, mu_lookup):
    if kind == "pressure":
        return SIGMA_P
    if kind == "surface":
        return max(float(mu_lookup.loc[it["mu_key"], "mu_k_se"]), 0.010)
    vals = summary[(summary["kind"] == "speed") & (summary["condition"] == it["cond"])]["w0_rad_s"].dropna().to_numpy(dtype=float)
    if len(vals) >= 2:
        return float(np.std(vals, ddof=1))
    return SIGMA_W


def style_3d_axes(ax):
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = True
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 1.0))
        axis.pane.set_edgecolor("#CCCCCC")
        axis._axinfo["grid"]["color"] = (0.85, 0.85, 0.85, 1.0)
        axis._axinfo["grid"]["linewidth"] = 0.6


def prepare_all_specs():
    fits = pd.read_csv(DATA / "burckhardt_fits_fig1_2_3.csv")
    agg = pd.read_csv(DATA / "raw_aggregated_means.csv")
    dig = pd.read_csv(DATA / "digitized_braking_points.csv")
    raw_pts = pd.read_csv(DATA / "raw_braking_points.csv")
    summary = pd.read_csv(DATA / "slip_energy_loss_summary.csv")
    mu_lookup = pd.read_csv(DATA / "measured_surface_mu.csv").set_index("surface")
    s6_pts = dig[dig["condition"] == "Surface 6"].copy()

    specs = {
        "speed": dict(
            title="Speed", kind="speed", fig_key="Figure 3 (Speed)", items=SPEEDS,
            xlim=(-0.015, 0.42), xticks=[0.0, 0.2, 0.4], ylim=(3.6, 8.3),
            yticks=[4, 5, 6, 7, 8], yticklabels=["4", "5", "6", "7", "8"],
            ylabel=r"Speed ($rad\,s^{-1}$)", zlim=(0, 4.2), zticks=[0, 1, 2, 3, 4],
            s_start=0.000, s_end=0.405, ylabelpad=8, ytick_size=9.8,
        ),
        "surface": dict(
            title="Surface", kind="surface", fig_key="Figure 1 (Surface)", items=SURFACES,
            xlim=(-0.02, 0.285), xticks=[0.00, 0.10, 0.20], ylim=(0.40, 0.82),
            yticks=[0.4, 0.5, 0.6, 0.7, 0.8], yticklabels=["0.4", "0.5", "0.6", "0.7", "0.8"],
            ylabel=r"Friction coefficient ($\mu_k$)", zlim=(0, 4.2), zticks=[0, 1, 2, 3, 4],
            s_start=-0.015, s_end=0.270, ylabelpad=8, ytick_size=10.2,
        ),
        "pressure": dict(
            title="Pressure", kind="pressure", fig_key="Figure 2 (Pressure)", items=PRESSURES,
            xlim=(-0.035, 0.22), xticks=[0.00, 0.10, 0.20], ylim=(3.0, 27.0),
            ylabel="Pressure (psi)", zlim=(0, 4.2), zticks=[0, 1, 2, 3, 4],
            s_start=-0.025, s_end=0.210, ylabelpad=6, ytick_size=9.8,
        ),
    }

    for sp in specs.values():
        sub_fits = fits[fits["figure"] == sp["fig_key"]].set_index("condition")
        series = []
        for it in sp["items"]:
            s_b, a_b = get_bins(sp["kind"], it["cond"], agg, s6_pts)
            row = sub_fits.loc[it["cond"]]
            rmse = float(row["rmse_bins"])
            sg = np.linspace(float(s_b.min()), float(s_b.max()), N_CURVE)
            zg = np.clip(burckhardt(sg, float(row["A"]), float(row["B"]), float(row["C"]), float(row["s0"])), 0.0, None)
            sig_s = get_sigma_s(sp["kind"], it["cond"], raw_pts, sg)
            sig_y = get_sigma_y(sp["kind"], it, summary, mu_lookup)
            series.append(dict(
                y=float(it["y"]), color=it["color"], marker=it["marker"],
                s_b=s_b, a_b=a_b, sg=sg, zg=zg,
                sig_s=sig_s, sig_y=sig_y, sig_a=rmse,
            ))
        sp["series"] = series
    return specs


def prepare_panels():
    specs = prepare_all_specs()
    return [specs["speed"], specs["pressure"], specs["surface"]]


def build_figure(panel_specs, suptitle, layout_cfg, dpi):
    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    n_panels = len(panel_specs)
    fig = plt.figure(figsize=(12.8, 7.2), dpi=dpi, facecolor="white")
    fig.subplots_adjust(**layout_cfg["adjust"])
    fig.suptitle(suptitle, fontsize=layout_cfg["title_fs"], fontweight="bold", y=layout_cfg["title_y"])
    fig.text(0.012, 0.015, "Code and Graphs by Smyan Reddy", fontsize=10.5, color="#444444", ha="left", va="bottom")

    fig.legend(
        handles=standard_legend_handles(),
        loc="upper center", bbox_to_anchor=(0.50, layout_cfg["std_leg_y"]),
        ncol=3, columnspacing=2.0, handlelength=2.0, fontsize=11.0, frameon=False,
    )

    axes = []
    for idx, sp in enumerate(panel_specs):
        ax = fig.add_subplot(1, n_panels, idx + 1, projection="3d")
        style_3d_axes(ax)
        ax.set_box_aspect(layout_cfg["box_aspect"], zoom=layout_cfg["zoom"])
        ax.set_xlim(*sp["xlim"])
        ax.set_xticks(sp["xticks"])
        ax.tick_params(axis="x", labelsize=layout_cfg["tick_fs"], pad=1)
        ax.set_ylim(*sp["ylim"])
        ax.set_yticks(sp.get("yticks", [it["y"] for it in sp["items"]]))
        ax.set_yticklabels(sp.get("yticklabels", [it["tick"] for it in sp["items"]]),
                           fontsize=layout_cfg["tick_fs"], va="center")
        ax.tick_params(axis="y", pad=1)
        ax.set_zlim(*sp["zlim"])
        ax.set_zticks(sp["zticks"])
        ax.tick_params(axis="z", labelsize=layout_cfg["tick_fs"], pad=2)

        ax.set_xlabel("Slip ratio", labelpad=5, fontsize=layout_cfg["label_fs"])
        ax.set_ylabel(sp["ylabel"], labelpad=sp["ylabelpad"] + 1, fontsize=layout_cfg["label_fs"])
        if idx == n_panels - 1:
            ax.set_zlabel(r"Acceleration ($m\,s^{-2}$)", labelpad=6, fontsize=layout_cfg["label_fs"])

        if sp["kind"] == "surface":
            handles = [
                mlines.Line2D(
                    [], [], color=it["color"], lw=2.4,
                    marker=it["marker"], mfc="white", mec=it["color"],
                    ms=5.8, mew=1.3, label=it["tick"],
                )
                for it in sp["items"]
            ]
            fig.legend(
                handles=handles,
                loc="upper center", bbox_to_anchor=(0.50, layout_cfg["surf_leg_y"]),
                ncol=6, columnspacing=1.4, handlelength=1.8,
                fontsize=10.5, frameon=False,
            )
        else:
            ax.set_title(sp["title"], fontsize=15.0, fontweight="bold", y=1.05, pad=2)
        axes.append(ax)

    return fig, axes


def draw_panel(ax, series, s_cutoff=None):
    artists = []
    for sr in series:
        sg, zg, sig_s = sr["sg"], sr["zg"], sr["sig_s"]
        yv, col = sr["y"], sr["color"]
        if s_cutoff is not None:
            m_c = sg <= s_cutoff
            if np.count_nonzero(m_c) < 2:
                continue
            sg_d, zg_d, sig_s_d = sg[m_c], zg[m_c], sig_s[m_c]
            m_b = sr["s_b"] <= s_cutoff
            sb_d, ab_d = sr["s_b"][m_b], sr["a_b"][m_b]
        else:
            sg_d, zg_d, sig_s_d = sg, zg, sig_s
            sb_d, ab_d = sr["s_b"], sr["a_b"]

        X, Y, Z = build_tube_mesh_planar(sg_d, zg_d, yv, sig_s_d, sr["sig_y"], sr["sig_a"], n_phi=N_PHI, z_min=0.0)
        surf = ax.plot_surface(
            X, Y, Z, color=col, alpha=0.045, linewidth=0, antialiased=True,
            shade=True, rstride=1, cstride=1,
        )
        ln_main, = ax.plot(sg_d, np.full_like(sg_d, yv), zg_d, color=col, lw=2.2, zorder=10)
        artists.extend([surf, ln_main])

        if len(sb_d) > 0:
            pt, = ax.plot(
                sb_d, np.full_like(sb_d, yv), ab_d,
                linestyle="none", marker=sr["marker"],
                mfc="white", mec=col, ms=3.8, mew=1.0, zorder=12,
            )
            artists.append(pt)
    return artists


def capture_frame(fig):
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = fig.canvas.buffer_rgba()
    img_rgb = Image.frombuffer("RGBA", (w, h), buf, "raw", "RGBA", 0, 1).convert("RGB")
    return img_rgb.quantize(colors=GIF_COLORS, method=Image.Quantize.MEDIANCUT), img_rgb


def render_braking_3d(panel_specs, out_path, suptitle, layout_cfg, preview_prefix):
    fig, axes = build_figure(panel_specs, suptitle, layout_cfg, dpi=GIF_DPI)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    turn0_q, turn0_dur = [], []
    for i in range(N_FRAMES_TURN):
        t = i / float(N_FRAMES_TURN - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        azim = -52.0 + 360.0 * ease
        temps = []
        for ax, sp in zip(axes, panel_specs):
            ax.view_init(elev=22.0, azim=azim)
            s_curr = None if i >= SWEEP_FRAMES else sp["s_start"] + (sp["s_end"] - sp["s_start"]) * (i / float(SWEEP_FRAMES))
            temps.extend(draw_panel(ax, sp["series"], s_cutoff=s_curr))
        qf, rgb = capture_frame(fig)
        turn0_q.append(qf)
        turn0_dur.append(DURATION_MS if i < N_FRAMES_TURN - 1 else FINAL_HOLD_MS)
        if i == 25:
            rgb.save(PREVIEW_DIR / f"{preview_prefix}_q25.png")
        elif i == 95:
            rgb.save(PREVIEW_DIR / f"{preview_prefix}_q95.png")
        for art in temps:
            art.remove()

    turn1_q, turn1_dur = [], []
    for ax, sp in zip(axes, panel_specs):
        draw_panel(ax, sp["series"], s_cutoff=None)
    for i in range(1, SWEEP_FRAMES):
        t = i / float(N_FRAMES_TURN - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        azim = -52.0 + 360.0 * ease
        for ax in axes:
            ax.view_init(elev=22.0, azim=azim)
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


def main():
    specs = prepare_all_specs()

    render_braking_3d(
        panel_specs=[specs["speed"], specs["pressure"]],
        out_path=FIGS / "fig2_braking_friction_3d.gif",
        suptitle="Braking Friction: Linear Acceleration vs. Slip Ratio",
        layout_cfg=dict(
            adjust=dict(left=0.055, right=0.935, bottom=0.08, top=0.77, wspace=0.14),
            box_aspect=(1.05, 1.05, 0.96),
            zoom=1.08,
            title_fs=25.5,
            title_y=0.935,
            std_leg_y=0.855,
            tick_fs=10.0,
            label_fs=12.0,
        ),
        preview_prefix="fig2_sp",
    )

    render_braking_3d(
        panel_specs=[specs["surface"]],
        out_path=FIGS / "fig2_braking_friction_surface_3d.gif",
        suptitle="Braking Friction: Linear Acceleration vs. Slip Ratio (Surface)",
        layout_cfg=dict(
            adjust=dict(left=0.12, right=0.88, bottom=0.06, top=0.73),
            box_aspect=(1.15, 1.15, 0.95),
            zoom=1.08,
            title_fs=23.5,
            title_y=0.950,
            std_leg_y=0.880,
            surf_leg_y=0.825,
            tick_fs=10.5,
            label_fs=12.5,
        ),
        preview_prefix="fig2_surf",
    )


if __name__ == "__main__":
    main()
