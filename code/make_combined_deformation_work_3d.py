"""
Combined dual-axis 3D Deformation figure with true 3D elliptical uncertainty tubes:
  figures/friction_on_a_roll/fig3_deformation_dual_axis_3d.gif
  (Angular Acceleration & Work Against Motion vs. Deformation & Pressure, m = 84.69 kg)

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
import openpyxl
import pandas as pd
from PIL import Image
from scipy.optimize import curve_fit
import pubstyle as ps

from uncertainty_bands import build_tube_mesh_3d, standard_legend_handles

DATA = HERE.parent / "data" / "friction_on_a_roll"
FIGS = HERE.parent / "figures" / "friction_on_a_roll"
CSV_DIR = DATA / "deformation_csvs"
PREVIEW_DIR = Path("/Users/smyan/.gemini/antigravity/brain/9ca8046d-a043-4e4c-987a-606b19be2e7a/scratch")
FIGS.mkdir(parents=True, exist_ok=True)

CSV_MAP = [
    (1, "trial1_0psi.csv"),
    (2, "trial2_5psi.csv"),
    (3, "trial3_10psi.csv"),
    (4, "trial4_15psi.csv"),
    (5, "trial5_20psi.csv"),
    (6, "trial6_5to10psi.csv"),
    (7, "trial7_0to5psi.csv"),
    (8, "trial8_24psi.csv"),
]

MASS_KG = 84.69
SIGMA_P = 1.0     # psi (bicycle pump gauge uncertainty)
SIGMA_D = 0.001   # m (loaded/unloaded radius ruler uncertainty)
N_CURVE = 70
N_PHI = 18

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


def exp_decay(p, a, b, c):
    return a + b * np.exp(-c * p)


def find_clean_trials(t, w):
    """Find clean coast-down runs: peak > 5.0 rad/s, monotonic descent (R^2 >= 0.94)."""
    w_sm = np.convolve(w, np.ones(5) / 5.0, mode="same")
    n = len(w)
    win = 20
    peaks = []
    for idx in range(3, n - 5):
        if w[idx] > 5.0 and w[idx] == np.max(w[max(0, idx - win):min(n, idx + win + 1)]):
            if not peaks or idx - peaks[-1] > 30:
                peaks.append(idx)

    trials = []
    for pk in peaks:
        run_min = w[pk]
        end = pk
        for k in range(pk + 1, n):
            if w[k] < run_min:
                run_min = w[k]
            if w[k] < 2.0:
                end = k
                break
            if w_sm[k] > run_min + 1.0 and k - pk > 10:
                break
            end = k

        tw = t[pk:end + 1] - t[pk]
        ww = w[pk:end + 1]
        if len(tw) < 25 or tw[-1] < 1.5 or run_min >= 2.8:
            continue

        sl, ic = np.polyfit(tw, ww, 1)
        ss_res = float(np.sum((ww - (sl * tw + ic)) ** 2))
        ss_tot = float(np.sum((ww - ww.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        if r2 >= 0.94:
            trials.append(dict(
                t_pk=float(t[pk]), w_pk=float(w[pk]), w_end=float(ww[-1]),
                dt=float(tw[-1]), alpha=float(-sl), r2=float(r2),
                area=float(np.trapezoid(ww, tw)),
            ))
    return trials


def load_data():
    wb = openpyxl.load_workbook(DATA / "Tire Deflections.xlsx", data_only=True)
    ws = wb["Retest"]

    aa_groups = {}
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=9, max_col=10, values_only=True):
        trial, aa = row
        if isinstance(trial, (int, float)) and isinstance(aa, (int, float)) and np.isfinite(aa):
            aa_groups.setdefault(int(trial), []).append(float(aa))

    rows = []
    print("=== Verified Trial Audit (T1-T8) ===")
    for tid, fname in CSV_MAP:
        row_idx = tid + 1
        p_raw = ws.cell(row_idx, 1).value
        r_loaded = float(ws.cell(row_idx, 3).value)
        vdef = float(ws.cell(row_idx, 5).value)
        p_num = float(p_raw) if isinstance(p_raw, (int, float)) and np.isfinite(p_raw) else np.nan
        alpha_sh = float(np.mean(aa_groups[tid]))

        df_csv = pd.read_csv(CSV_DIR / fname)
        t = df_csv["Elapsed Seconds"].to_numpy(dtype=float)
        w = df_csv["Angular Velocity-Z (radian/s)"].to_numpy(dtype=float)
        runs = find_clean_trials(t, w)
        areas = np.array([r["area"] for r in runs], dtype=float)
        fit_as = np.array([r["alpha"] for r in runs], dtype=float)
        a_lin = alpha_sh * r_loaded
        force = MASS_KG * a_lin
        dists = areas * r_loaded
        works = force * dists
        print(
            f"  T{tid} ({str(p_raw):>6s}, def={vdef:.3f} m, r={r_loaded:.3f} m): n={len(runs)} | "
            f"fit_a={fit_as.mean():.3f} vs sheet_a={alpha_sh:.3f} | F={force:.2f} N | "
            f"d={dists.mean():.2f} +/- {dists.std(ddof=1):.2f} m | W={works.mean():.2f} +/- {works.std(ddof=1):.2f} J"
        )
        rows.append(dict(
            tid=tid, pressure=p_num, vdef=vdef, r_loaded=r_loaded,
            n_runs=len(runs), w_mean=float(works.mean()), w_sd=float(works.std(ddof=1)),
        ))
    return pd.DataFrame(rows)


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
    rmse_a = float(np.sqrt(np.mean((df["aa_mean"].to_numpy() - a_hat) ** 2)))
    w_hat = s_w * d_all + i_w
    r2_w = 1.0 - float(np.sum((df["w_mean"].to_numpy() - w_hat) ** 2)) / float(
        np.sum((df["w_mean"].to_numpy() - df["w_mean"].mean()) ** 2)
    )
    rmse_w = float(np.sqrt(np.mean((df["w_mean"].to_numpy() - w_hat) ** 2)))

    print("\n=== Combined Coupled Fits ===")
    print(f"delta(p) = {popt[0]:.5f} + {popt[1]:.5f} * exp(-{popt[2]:.4f} * p), R^2 = {r2_d:.4f}")
    print(f"alpha(delta) = {s_a:.2f} * delta + {i_a:.3f} [rad/s^2], R^2 = {r2_a:.4f}, RMSE = {rmse_a:.4f}")
    print(f"W(delta) = {s_w:.2f} * delta + {i_w:.2f} [J], R^2 = {r2_w:.4f}, RMSE = {rmse_w:.2f}")

    pg = np.linspace(0.0, 24.5, N_CURVE)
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
        rmse_a=rmse_a, rmse_w=rmse_w,
        sig_p=SIGMA_P, sig_d=SIGMA_D,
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


def build_dual_axis_fig3(data):
    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig = plt.figure(figsize=(12.8, 7.2), dpi=GIF_DPI, facecolor="white")
    ax1 = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(left=0.055, right=0.925, bottom=0.065, top=0.79)
    style_3d_axes(ax1)
    ax1.set_box_aspect((1.48, 1.15, 0.88), zoom=1.08)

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
    ax2.set_box_aspect((1.48, 1.15, 0.88), zoom=1.08)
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

    fig.suptitle("Angular Acceleration & Work vs. Deformation & Pressure", fontsize=22.0, fontweight="bold", y=0.95)
    fig.legend(
        handles=standard_legend_handles(),
        loc="upper center", bbox_to_anchor=(0.50, 0.895),
        ncol=3, columnspacing=2.0, handlelength=2.0, fontsize=11.0, frameon=False,
    )
    series_handles = [
        mlines.Line2D([], [], color=COLOR_AA, lw=2.4, marker="o", mfc="white", mec=COLOR_AA,
                      ms=6.0, mew=1.5, label="Angular acceleration"),
        mlines.Line2D([], [], color=COLOR_W, lw=2.4, marker="s", mfc="white", mec=COLOR_W,
                      ms=5.8, mew=1.5, label="Work against motion"),
    ]
    fig.legend(
        handles=series_handles,
        loc="upper center", bbox_to_anchor=(0.50, 0.845),
        ncol=2, columnspacing=1.8, handlelength=2.0, fontsize=11.0, frameon=False,
    )
    fig.text(0.012, 0.015, "Code and Graphs by Smyan Reddy", fontsize=10.5, color="#444444", ha="left", va="bottom")

    xp, yd = data["xp"], data["yd"]
    za, zasd = data["za"], data["zasd"]
    zw_s, zwsd_s = data["zw"] / DUAL_SCALE, data["zwsd"] / DUAL_SCALE
    pg, dg, ag = data["pg"], data["dg"], data["ag"]
    wg_s = data["wg"] / DUAL_SCALE
    rmse_a = data["rmse_a"]
    rmse_w_s = data["rmse_w"] / DUAL_SCALE

    def draw_dual(p_cut=None):
        arts = []
        if p_cut is None:
            pg_d, dg_d, ag_d, wg_d = pg, dg, ag, wg_s
        else:
            m_c = pg <= p_cut
            pg_d, dg_d, ag_d, wg_d = pg[m_c], dg[m_c], ag[m_c], wg_s[m_c]

        if len(pg_d) >= 2:
            Xa, Ya, Za = build_tube_mesh_3d(pg_d, dg_d, ag_d, SIGMA_P, SIGMA_D, rmse_a, n_phi=N_PHI, z_min=0.0)
            Xw, Yw, Zw = build_tube_mesh_3d(pg_d, dg_d, wg_d, SIGMA_P, SIGMA_D, rmse_w_s, n_phi=N_PHI, z_min=0.0)
            sa = ax1.plot_surface(Xa, Ya, Za, color=COLOR_AA, alpha=0.075, linewidth=0, antialiased=True, shade=True, rstride=1, cstride=1)
            sw = ax1.plot_surface(Xw, Yw, Zw, color=COLOR_W, alpha=0.075, linewidth=0, antialiased=True, shade=True, rstride=1, cstride=1)
            l1, = ax1.plot(pg_d, dg_d, ag_d, color=COLOR_AA, lw=2.4, zorder=10)
            l2, = ax1.plot(pg_d, dg_d, wg_d, color=COLOR_W, lw=2.4, zorder=10)
            arts.extend([sa, sw, l1, l2])

        for p_i, d_i, a_i, asd_i, w_i, wsd_i in zip(xp, yd, za, zasd, zw_s, zwsd_s):
            if p_cut is None or p_i <= p_cut + 1e-9:
                low_bot = max(0.0, min(a_i - asd_i, w_i - wsd_i))
                dl, = ax1.plot([p_i, p_i], [d_i, d_i], [0.0, low_bot], color="#999999", ls=":", lw=1.0, zorder=1)
                fl, = ax1.plot([p_i], [d_i], [0.0], marker=".", color="#999999", ms=4.0, zorder=1)
                eb_a, = ax1.plot([p_i, p_i], [d_i, d_i], [max(0.0, a_i - asd_i), a_i + asd_i], color=COLOR_AA, lw=1.5, zorder=11)
                pt_a, = ax1.plot([p_i], [d_i], [a_i], linestyle="none", marker="o", mfc="white", mec=COLOR_AA, ms=5.8, mew=1.5, zorder=12)
                eb_w, = ax1.plot([p_i, p_i], [d_i, d_i], [max(0.0, w_i - wsd_i), w_i + wsd_i], color=COLOR_W, lw=1.5, zorder=11)
                pt_w, = ax1.plot([p_i], [d_i], [w_i], linestyle="none", marker="s", mfc="white", mec=COLOR_W, ms=5.4, mew=1.5, zorder=12)
                arts.extend([dl, fl, eb_a, pt_a, eb_w, pt_w])
        return arts

    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    turn0_q, turn0_dur = [], []
    for i in range(N_FRAMES_TURN):
        t = i / float(N_FRAMES_TURN - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        az = -55.0 + 360.0 * ease
        ax1.view_init(elev=26.0, azim=az)
        ax2.view_init(elev=26.0, azim=az)
        p_curr = None if i >= SWEEP_FRAMES else 24.5 * (i / float(SWEEP_FRAMES))
        arts = draw_dual(p_curr)
        qf, rgb = capture_frame(fig)
        turn0_q.append(qf)
        turn0_dur.append(DURATION_MS if i < N_FRAMES_TURN - 1 else FINAL_HOLD_MS)
        if i == 25:
            rgb.save(PREVIEW_DIR / "preview_fig3_q25.png")
        for a in arts:
            a.remove()

    draw_dual(None)
    turn1_q, turn1_dur = [], []
    for i in range(1, SWEEP_FRAMES):
        t = i / float(N_FRAMES_TURN - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        az = -55.0 + 360.0 * ease
        ax1.view_init(elev=26.0, azim=az)
        ax2.view_init(elev=26.0, azim=az)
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

    save_animation(frames, durations, FIGS / "fig3_deformation_dual_axis_3d.gif")


def main():
    data = load_combined_data()
    build_dual_axis_fig3(data)


if __name__ == "__main__":
    main()
