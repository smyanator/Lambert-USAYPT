"""
1x3 3D Model for Energy Loss Due to Slip vs. Average Slip Ratio (65 trials)
with true 3D elliptical uncertainty tubes:
  figures/friction_on_a_roll/fig5_slip_model_3d.gif
  (Speed | Surface | Pressure, 1024x576 exact 16:9)

Exact standardized repo 3D animation:
  SWEEP_FRAMES=25 (5.0 s progressive reveal along average slip ratio)
  N_FRAMES_TURN=280, DURATION_MS=200, FINAL_HOLD_MS=3500, N_EXTRA_TURNS=1
  -> 559 frames, 118.40 s total, loop=0, 128 colors, < 48.0 MB, 0 PNGs in repo.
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

MASS_KG = 84.69
R_WHEEL = 0.33
SIGMA_W = 0.05
SIGMA_P = 1.0
SIGMA_S_MEAN = 0.004
N_CURVE = 40
N_PHI = 18

PAL5 = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
MARK5 = ["o", "s", "^", "D", "v"]

SPEEDS = [
    dict(cond="<5 rad/s",      y=4.084, color=PAL5[0], marker=MARK5[0]),
    dict(cond="5-6 rad/s",     y=5.034, color=PAL5[1], marker=MARK5[1]),
    dict(cond="6-7 rad/s",     y=5.964, color=PAL5[2], marker=MARK5[2]),
    dict(cond="7-7.5 rad/s",   y=7.192, color=PAL5[3], marker=MARK5[3]),
    dict(cond="7.5-8.5 rad/s", y=7.765, color=PAL5[4], marker=MARK5[4]),
]

SURFACES = [
    dict(cond="School hallway (S1)",    name="Hallway",   mu_key="School hallway",    color="#D55E00", marker="v"),
    dict(cond="Classroom floor (S3)",   name="Classroom", mu_key="Classroom floor",   color="#CC79A7", marker="D"),
    dict(cond="Turf (S5)",              name="Turf",      mu_key="Turf",              color="#009E73", marker="^"),
    dict(cond="Concrete sidewalk (S2)", name="Concrete",  mu_key="Concrete sidewalk", color="#E69F00", marker="s"),
    dict(cond="Grass (S4)",             name="Grass",     mu_key="Grass",             color="#0072B2", marker="o"),
]

PRESSURES = [
    dict(cond="5 PSI",  y=5.0,  color=PAL5[0], marker=MARK5[0]),
    dict(cond="10 PSI", y=10.0, color=PAL5[1], marker=MARK5[1]),
    dict(cond="15 PSI", y=15.0, color=PAL5[2], marker=MARK5[2]),
    dict(cond="20 PSI", y=20.0, color=PAL5[3], marker=MARK5[3]),
    dict(cond="25 PSI", y=25.0, color=PAL5[4], marker=MARK5[4]),
]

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


def load_trials():
    df = pd.read_csv(DATA / "raw_braking_points.csv")
    mu_lookup = pd.read_csv(DATA / "measured_surface_mu.csv").set_index("surface")["mu_k_mean"].to_dict()

    rows = []
    for (kind, cond, tid), g in df.groupby(["kind", "condition", "trial_id"]):
        g = g.sort_values("t")
        t = g["t"].to_numpy(dtype=float)
        wf = g["w_front"].to_numpy(dtype=float)
        wb = g["w_back"].to_numpy(dtype=float)
        s = np.maximum(0.0, g["slip"].to_numpy(dtype=float))
        a = g["accel"].to_numpy(dtype=float)
        if len(t) < 5:
            continue
        v_slip = np.maximum(0.0, (wb - wf) * R_WHEEL)
        E_exact = float(np.trapezoid(MASS_KG * a * v_slip, t))
        rows.append(dict(kind=kind, condition=cond, trial_id=tid, s_mean=float(np.mean(s)), E=E_exact))
    return pd.DataFrame(rows), mu_lookup


def get_sigma_y(kind, it, summary, mu_se):
    if kind == "pressure":
        return SIGMA_P
    if kind == "surface":
        return max(float(mu_se[it["mu_key"]]), 0.010)
    vals = summary[(summary["kind"] == "speed") & (summary["condition"] == it["cond"])]["w0_rad_s"].dropna().to_numpy(dtype=float)
    if len(vals) >= 2:
        return float(np.std(vals, ddof=1))
    return SIGMA_W


def make_slices(res, kind, items, y_fn, summary, mu_se):
    sub_all = res[res["kind"] == kind]
    series = []
    for it in items:
        sub = sub_all[sub_all["condition"] == it["cond"]]
        xs = sub["s_mean"].to_numpy(dtype=float)
        zs = sub["E"].to_numpy(dtype=float)
        yv = float(y_fn(it))
        sig_y = get_sigma_y(kind, it, summary, mu_se)
        if len(xs) >= 2:
            sl, ic = np.polyfit(xs, zs, 1)
            xg = np.linspace(float(xs.min()), float(xs.max()), N_CURVE)
            zg = np.clip(sl * xg + ic, 0.0, 22.0)
            z_hat = sl * xs + ic
            rmse = float(np.sqrt(np.mean((zs - z_hat) ** 2)))
            sig_z = max(rmse, 0.6) if len(xs) <= 2 else max(rmse, 0.35)
        else:
            xg, zg = np.array([], dtype=float), np.array([], dtype=float)
            sig_z = 0.6
        series.append(dict(
            y=yv, color=it["color"], marker=it["marker"],
            xs=xs, zs=zs, xg=xg, zg=zg,
            sig_x=SIGMA_S_MEAN, sig_y=sig_y, sig_z=sig_z,
        ))
    return series


def build_figure(res, mu_lookup, dpi):
    summary = pd.read_csv(DATA / "slip_energy_loss_summary.csv")
    mu_se = pd.read_csv(DATA / "measured_surface_mu.csv").set_index("surface")["mu_k_se"].to_dict()

    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig = plt.figure(figsize=(12.8, 7.2), dpi=dpi, facecolor="white")
    fig.subplots_adjust(left=0.015, right=0.945, bottom=0.06, top=0.73, wspace=0.10)
    fig.suptitle("Model for Energy Loss Due to Slip", fontsize=26.0, fontweight="bold", y=0.935)
    fig.legend(
        handles=standard_legend_handles(),
        loc="upper center", bbox_to_anchor=(0.50, 0.855),
        ncol=3, columnspacing=2.0, handlelength=2.0, fontsize=11.0, frameon=False,
    )
    fig.text(0.012, 0.015, "Code and Graphs by Smyan Reddy", fontsize=10.5, color="#444444", ha="left", va="bottom")

    panel_specs = [
        dict(
            title="Speed", kind="speed",
            xlim=(-0.005, 0.17), xticks=[0.00, 0.05, 0.10, 0.15],
            ylim=(3.6, 8.3), yticks=[4, 5, 6, 7, 8],
            yticklabels=["4", "5", "6", "7", "8"],
            ylabel=r"Speed ($rad\,s^{-1}$)", ylabelpad=8,
            s_start=0.00, s_end=0.165,
            series=make_slices(res, "speed", SPEEDS, lambda it: it["y"], summary, mu_se),
        ),
        dict(
            title="Surface", kind="surface",
            xlim=(-0.005, 0.105), xticks=[0.00, 0.05, 0.10],
            ylim=(0.40, 0.82), yticks=[0.4, 0.5, 0.6, 0.7, 0.8],
            yticklabels=["0.4", "0.5", "0.6", "0.7", "0.8"],
            ylabel=r"Friction coefficient ($\mu_k$)", ylabelpad=8,
            s_start=0.00, s_end=0.100,
            series=make_slices(res, "surface", SURFACES, lambda it: mu_lookup[it["mu_key"]], summary, mu_se),
        ),
        dict(
            title="Pressure", kind="pressure",
            xlim=(-0.003, 0.070), xticks=[0.00, 0.02, 0.04, 0.06],
            ylim=(3.0, 27.0), yticks=[5, 10, 15, 20, 25],
            yticklabels=["5", "10", "15", "20", "25"],
            ylabel="Pressure (psi)", ylabelpad=6,
            s_start=0.00, s_end=0.066,
            series=make_slices(res, "pressure", PRESSURES, lambda it: it["y"], summary, mu_se),
        ),
    ]

    axes = []
    for idx, sp in enumerate(panel_specs):
        ax = fig.add_subplot(1, 3, idx + 1, projection="3d")
        style_3d_axes(ax)
        ax.set_box_aspect((1.0, 1.0, 1.0), zoom=0.98)
        ax.set_xlim(*sp["xlim"])
        ax.set_xticks(sp["xticks"])
        ax.tick_params(axis="x", labelsize=9.8, pad=1)
        ax.set_ylim(*sp["ylim"])
        ax.set_yticks(sp["yticks"])
        ax.set_yticklabels(sp["yticklabels"], fontsize=9.8, va="center")
        ax.tick_params(axis="y", pad=1)
        ax.set_zlim(0, 22)
        ax.set_zticks([0, 5, 10, 15, 20])
        ax.tick_params(axis="z", labelsize=9.8, pad=2)

        ax.set_xlabel(r"Average slip ratio ($\bar{s}$)", labelpad=5, fontsize=11.5)
        ax.set_ylabel(sp["ylabel"], labelpad=sp["ylabelpad"] + 1, fontsize=11.5)
        if idx == 2:
            ax.set_zlabel("Slip energy loss (J)", labelpad=5, fontsize=11.5)

        if sp["kind"] == "surface":
            handles = [
                mlines.Line2D(
                    [], [], color=it["color"], lw=2.2,
                    marker=it["marker"], mfc="white", mec=it["color"],
                    ms=5.0, mew=1.2, label=it["name"],
                )
                for it in SURFACES
            ]
            leg = ax.legend(
                handles=handles, title=sp["title"], title_fontsize=14.0,
                loc="lower center", bbox_to_anchor=(0.5, 0.99),
                ncol=3, columnspacing=0.9, handlelength=1.4,
                fontsize=9.6, frameon=False,
            )
            leg.get_title().set_fontweight("bold")
        else:
            ax.set_title(sp["title"], fontsize=14.5, fontweight="bold", y=1.06, pad=2)
        axes.append(ax)

    return fig, axes, panel_specs


def draw_slices(ax, series, s_cutoff=None):
    arts = []
    for sr in series:
        yv, col, mk = sr["y"], sr["color"], sr["marker"]
        if s_cutoff is not None:
            mc = sr["xg"] <= s_cutoff + 1e-9
            mp = sr["xs"] <= s_cutoff + 1e-9
            xg_d, zg_d = sr["xg"][mc], sr["zg"][mc]
            xs_d, zs_d = sr["xs"][mp], sr["zs"][mp]
        else:
            xg_d, zg_d = sr["xg"], sr["zg"]
            xs_d, zs_d = sr["xs"], sr["zs"]

        if len(xg_d) >= 2:
            X, Y, Z = build_tube_mesh_planar(xg_d, zg_d, yv, sr["sig_x"], sr["sig_y"], sr["sig_z"], n_phi=N_PHI, z_min=0.0)
            surf = ax.plot_surface(
                X, Y, Z, color=col, alpha=0.075, linewidth=0, antialiased=True,
                shade=True, rstride=1, cstride=1,
            )
            ln, = ax.plot(xg_d, np.full_like(xg_d, yv), zg_d, color=col, lw=2.2, zorder=10)
            arts.extend([surf, ln])

        if len(xs_d) > 0:
            pt, = ax.plot(
                xs_d, np.full_like(xs_d, yv), zs_d,
                linestyle="none", marker=mk,
                mfc="white", mec=col, ms=3.8, mew=1.0, zorder=12,
            )
            arts.append(pt)
    return arts


def main():
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    res, mu_lookup = load_trials()
    fig, axes, panel_specs = build_figure(res, mu_lookup, dpi=GIF_DPI)

    turn0_q, turn0_dur = [], []
    for i in range(N_FRAMES_TURN):
        t = i / float(N_FRAMES_TURN - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        azim = -52.0 + 360.0 * ease
        frac = None if i >= SWEEP_FRAMES else i / float(SWEEP_FRAMES)

        temps = []
        for ax, sp in zip(axes, panel_specs):
            ax.view_init(elev=22.0, azim=azim)
            sc = None if frac is None else sp["s_start"] + (sp["s_end"] - sp["s_start"]) * frac
            temps.extend(draw_slices(ax, sp["series"], s_cutoff=sc))

        qf, rgb = capture_frame(fig)
        turn0_q.append(qf)
        turn0_dur.append(DURATION_MS if i < N_FRAMES_TURN - 1 else FINAL_HOLD_MS)
        if i == 25:
            rgb.save(PREVIEW_DIR / "preview_fig5_q25.png")
        for art in temps:
            art.remove()

    for ax, sp in zip(axes, panel_specs):
        draw_slices(ax, sp["series"], s_cutoff=None)

    turn1_q, turn1_dur = [], []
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

    gif_out = FIGS / "fig5_slip_model_3d.gif"
    frames[0].save(
        gif_out, save_all=True, append_images=frames[1:],
        duration=durations, loop=0, optimize=True,
    )
    sz = gif_out.stat().st_size / (1024 * 1024)
    print(f"wrote {gif_out.name} | frames={len(frames)}, dur={sum(durations)/1000:.2f} s, size={sz:.2f} MB")
    if sz > MAX_MB:
        for fallback in (96, 64):
            qf = [f.convert("RGB").quantize(colors=fallback, method=Image.Quantize.MEDIANCUT) for f in frames]
            qf[0].save(gif_out, save_all=True, append_images=qf[1:], duration=durations, loop=0, optimize=True)
            sz = gif_out.stat().st_size / (1024 * 1024)
            print(f"re-quantized {gif_out.name} ({fallback} colors) | size={sz:.2f} MB")
            if sz <= MAX_MB:
                break


if __name__ == "__main__":
    main()
