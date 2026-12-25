"""
3D Work Against Motion vs. Deformation and Tire Pressure (standard looping GIF):
  figures/friction_on_a_roll/fig20_deformation_work_3d.gif

Reads:
  data/friction_on_a_roll/Tire Deflections.xlsx (sheet "Retest")
  data/friction_on_a_roll/deformation_csvs/trial*.csv (8 PocketLab CSVs)

Detects every clean linear coast-down trial (> 5.0 rad/s down to < 2.0 rad/s,
monotonic descent R^2 >= 0.94, rejecting carrying/reset noise spikes),
computes area under omega(t) (delta_theta = int w dt), converts angular
acceleration and displacement to linear quantities using each trial's exact
loaded radius r_loaded from Tire Deflections.xlsx (Retest, col 3), and
computes work against motion in Joules:
  W = F * d = (m * |alpha| * r_loaded) * (delta_theta * r_loaded)
    = m * r_loaded^2 * |alpha| * delta_theta
with bike + rider mass m = 84.69 kg.

Standard repo 3D animation: 1 sweep+spin intro + 4 slow turntable-and-stop turns
(~115.3 s loop, 796 frames, loop=0, tight 8 px trim, 0 PNGs).
"""
import sys
from pathlib import Path

SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))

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

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "friction_on_a_roll"
CSV_DIR = DATA / "deformation_csvs"
FIGS = HERE.parent / "figures" / "friction_on_a_roll"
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
DURATION_MS = 130
N_FRAMES_TURN = 160
FINAL_HOLD_MS = 2500
N_EXTRA_TURNS = 4
DPI = 80
GIF_COLORS = 128


def exp_decay(p, a, b, c):
    return a + b * np.exp(-c * p)


def find_clean_trials(t, w):
    """Find clean coast-down runs: peak > 5.0 rad/s, monotonic descent (R^2 >= 0.94) to < 2.0 rad/s (or uptick near bottom < 2.8)."""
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
        if sl < -0.2 and r2 >= 0.94:
            trials.append(dict(
                t_pk=float(t[pk]), w_pk=float(w[pk]), w_end=float(run_min),
                dt=float(tw[-1]), alpha=-float(sl), r2=r2,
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
            f"  T{tid} ({str(p_raw):>6s}, def={vdef:.3f} m, r={r_loaded:.3f} m): n={len(runs)} "
            f"| fit_a={fit_as.mean():.3f} vs sheet_a={alpha_sh:.3f} "
            f"| F={force:.2f} N | d={dists.mean():.2f} +/- {dists.std(ddof=1):.2f} m "
            f"| W={works.mean():.2f} +/- {works.std(ddof=1):.2f} J"
        )
        rows.append(dict(
            tid=tid, p_str=str(p_raw), pressure=p_num, vdef=vdef,
            r_loaded=r_loaded, alpha=alpha_sh, a_lin=a_lin, force=force, n=len(runs),
            area_mean=float(areas.mean()), area_sd=float(areas.std(ddof=1)),
            dist_mean=float(dists.mean()), dist_sd=float(dists.std(ddof=1)),
            w_mean=float(works.mean()), w_sd=float(works.std(ddof=1)),
        ))
    return pd.DataFrame(rows)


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


def main():
    df = load_data()
    dp = df[np.isfinite(df["pressure"])].sort_values("pressure")

    popt, _ = curve_fit(
        exp_decay, dp["pressure"].to_numpy(), dp["vdef"].to_numpy(),
        p0=[0.014, 0.025, 0.4], maxfev=10000,
    )
    slope, intercept = np.polyfit(df["vdef"].to_numpy(), df["w_mean"].to_numpy(), 1)
    y_hat_all = slope * df["vdef"].to_numpy() + intercept
    r2_w = 1.0 - float(np.sum((df["w_mean"].to_numpy() - y_hat_all) ** 2)) / float(
        np.sum((df["w_mean"].to_numpy() - df["w_mean"].mean()) ** 2)
    )
    d_hat = exp_decay(dp["pressure"].to_numpy(), *popt)
    r2_d = 1.0 - float(np.sum((dp["vdef"].to_numpy() - d_hat) ** 2)) / float(
        np.sum((dp["vdef"].to_numpy() - dp["vdef"].mean()) ** 2)
    )

    print(f"\n=== 3D Coupled Fits ===")
    print(f"delta(p) = {popt[0]:.5f} + {popt[1]:.5f} * exp(-{popt[2]:.4f} * p), R^2 = {r2_d:.4f}")
    print(f"W(delta) = {slope:.2f} * delta + {intercept:.2f} [J], R^2 = {r2_w:.4f}")
    print(f"W(p) = {slope * popt[0] + intercept:.2f} + {slope * popt[1]:.2f} * exp(-{popt[2]:.4f} * p) [J]")

    xp = dp["pressure"].to_numpy()
    yd = dp["vdef"].to_numpy()
    zw = dp["w_mean"].to_numpy()
    zsd = dp["w_sd"].to_numpy()

    pg = np.linspace(0.0, 24.5, 250)
    dg = exp_decay(pg, *popt)
    wg = slope * dg + intercept

    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig = plt.figure(figsize=(12.8, 7.2), dpi=DPI, facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(left=0.03, right=0.93, bottom=0.04, top=0.86)
    style_3d_axes(ax)
    ax.set_box_aspect((1.48, 1.15, 0.88), zoom=1.18)

    ax.set_xlim(-0.5, 25.5)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_ylim(0.010, 0.042)
    ax.set_yticks([0.01, 0.02, 0.03, 0.04])
    ax.set_zlim(0.0, 320.0)
    ax.set_zticks([0, 100, 200, 300])
    ax.tick_params(axis="both", labelsize=11.0, pad=3)
    ax.tick_params(axis="z", labelsize=11.0, pad=4)
    ax.set_xlabel("Tire pressure (psi)", labelpad=9, fontsize=13.0)
    ax.set_ylabel(r"Deformation ($m$)", labelpad=11, fontsize=13.0)
    ax.set_zlabel("Work against motion (J)", labelpad=10, fontsize=13.0)

    handles = [
        mlines.Line2D([], [], color="#D55E00", lw=2.6, label="Fit"),
        mlines.Line2D([], [], color="#0072B2", marker="o", mfc="white", mec="#0072B2",
                      ms=6.8, mew=1.7, ls="none", label=r"Measured (Mean $\pm$ SD)"),
    ]
    fig.legend(
        handles=handles,
        title="Work Against Motion vs. Deformation and Tire Pressure",
        loc="upper center", bbox_to_anchor=(0.5, 0.98),
        ncol=2, columnspacing=1.5, handlelength=2.0,
        fontsize=11.5, title_fontsize=14.5, frameon=False,
    )

    frames, durations = [], []
    # Turn 0: simultaneous progressive pressure sweep + 360-deg eased spin + hold
    for i in range(N_FRAMES_TURN):
        t = i / (N_FRAMES_TURN - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        ax.view_init(elev=26.0, azim=-55.0 + 360.0 * ease)
        p_curr = 24.5 if i == N_FRAMES_TURN - 1 else 24.5 * t

        arts = []
        m_c = pg <= p_curr
        if np.count_nonzero(m_c) >= 2:
            ln, = ax.plot(pg[m_c], dg[m_c], wg[m_c], color="#D55E00", lw=2.4, zorder=3)
            arts.append(ln)
        for p_i, d_i, z_i, sd_i in zip(xp, yd, zw, zsd):
            if p_i <= p_curr + 1e-9:
                dl, = ax.plot([p_i, p_i], [d_i, d_i], [0.0, max(0.0, z_i - sd_i)], color="#999999", ls=":", lw=1.0, zorder=1)
                eb, = ax.plot([p_i, p_i], [d_i, d_i], [max(0.0, z_i - sd_i), z_i + sd_i], color="#0072B2", lw=1.5, zorder=4)
                fl, = ax.plot([p_i], [d_i], [0.0], marker=".", color="#999999", ms=4.0, zorder=1)
                pt, = ax.plot([p_i], [d_i], [z_i], linestyle="none", marker="o", mfc="white", mec="#0072B2", ms=6.0, mew=1.6, zorder=5)
                arts.extend([dl, eb, fl, pt])
        frames.append(capture_frame(fig))
        durations.append(DURATION_MS if i < N_FRAMES_TURN - 1 else FINAL_HOLD_MS)
        for a in arts:
            a.remove()

    # Pure turntable turn (rendered once, appended N_EXTRA_TURNS times)
    ax.plot(pg, dg, wg, color="#D55E00", lw=2.4, zorder=3)
    for p_i, d_i, z_i, sd_i in zip(xp, yd, zw, zsd):
        ax.plot([p_i, p_i], [d_i, d_i], [0.0, max(0.0, z_i - sd_i)], color="#999999", ls=":", lw=1.0, zorder=1)
        ax.plot([p_i, p_i], [d_i, d_i], [max(0.0, z_i - sd_i), z_i + sd_i], color="#0072B2", lw=1.5, zorder=4)
        ax.plot([p_i], [d_i], [0.0], marker=".", color="#999999", ms=4.0, zorder=1)
        ax.plot([p_i], [d_i], [z_i], linestyle="none", marker="o", mfc="white", mec="#0072B2", ms=6.0, mew=1.6, zorder=5)

    spin_frames, spin_durations = [], []
    for i in range(1, N_FRAMES_TURN):
        t = i / (N_FRAMES_TURN - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        ax.view_init(elev=26.0, azim=-55.0 + 360.0 * ease)
        spin_frames.append(capture_frame(fig))
        spin_durations.append(DURATION_MS if i < N_FRAMES_TURN - 1 else FINAL_HOLD_MS)
    plt.close(fig)

    for _ in range(N_EXTRA_TURNS):
        frames.extend(spin_frames)
        durations.extend(spin_durations)

    out_path = FIGS / "fig20_deformation_work_3d.gif"
    frames[0].save(
        out_path, save_all=True, append_images=frames[1:],
        duration=durations, loop=0, optimize=True,
    )
    sz = out_path.stat().st_size / (1024 * 1024)
    print(f"wrote {out_path.name} | frames={len(frames)}, dur={sum(durations)/1000:.2f} s, size={sz:.2f} MB")
    if sz > 48.0:
        q96 = [f.convert("RGB").quantize(colors=96, method=Image.Quantize.MEDIANCUT) for f in frames]
        q96[0].save(out_path, save_all=True, append_images=q96[1:], duration=durations, loop=0, optimize=True)
        sz = out_path.stat().st_size / (1024 * 1024)
        print(f"re-quantized {out_path.name} (96 colors) | size={sz:.2f} MB")


if __name__ == "__main__":
    main()
