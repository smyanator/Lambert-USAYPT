"""
Standardized 1x2 3D Error Propagation Analysis GIF (Friction On a Roll):
  figures/friction_on_a_roll/fig9_error_propagation_3d.gif
  (Panel 1: Slip-Ratio Uncertainty | Panel 2: Propagated Uncertainty Budget)

Exact mirror of fig2_braking_friction_3d.gif, fig6b, fig7b, and fig8b:
  1024x576 exact 16:9 (12.8 x 7.2 in @ 80 dpi)
  SWEEP_FRAMES=25 (5.0 s intro sweep), N_FRAMES_TURN=280, DURATION_MS=200,
  FINAL_HOLD_MS=3500, N_EXTRA_TURNS=1 -> 559 frames, 118.40 s, loop=0,
  128 colors, < 48.0 MB, 0 PNGs in repo.
  Translucent vertical ribbons (alpha=0.14), crisp lw=2.0 lines, hollow markers
  (ms=4.2, mew=1.2), white 3D panes, pubstyle("poster"), italic CM math font.

Standard instrument estimates:
  - Wheel radius:         r = 0.33 +/- 0.002 m   (sigma_r / r = 0.61%)
  - Bike + rider mass:    m = 84.69 +/- 0.20 kg  (sigma_m / m = 0.24%)
  - PocketLab gyro noise: sigma_omega = 0.05 rad/s
Repeatability terms computed directly from Linear Regression.xlsx,
Tire Deflections.xlsx, deformation_csvs/, and slip_energy_loss_summary.csv.
"""
import re
import sys
from pathlib import Path

SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import openpyxl
import pandas as pd
from PIL import Image
import pubstyle as ps

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "friction_on_a_roll"
FIGS = HERE.parent / "figures" / "friction_on_a_roll"
PREVIEW_DIR = Path("/Users/smyan/.gemini/antigravity/brain/9ca8046d-a043-4e4c-987a-606b19be2e7a/scratch")
OUT_GIF = FIGS / "fig9_error_propagation_3d.gif"

R_M = 0.33
SIGMA_R = 0.002
M_KG = 84.69
SIGMA_M = 0.20
SIGMA_W = 0.05

PAL5 = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
MARK5 = ["o", "s", "^", "D", "v"]
EXP_SPEEDS = np.array([4.084, 5.034, 5.964, 7.192, 7.765], dtype=float)
SLIP_LEVELS = [0.05, 0.10, 0.15, 0.20, 0.30]

SWEEP_FRAMES = 25
N_FRAMES_TURN = 280
DURATION_MS = 200
FINAL_HOLD_MS = 3500
N_EXTRA_TURNS = 1
GIF_DPI = 80
GIF_COLORS = 128
MAX_MB = 48.0


def find_clean_trials(t, w_raw):
    w = np.abs(np.asarray(w_raw, dtype=float))
    t = np.asarray(t, dtype=float)
    n = len(w)
    runs = []
    i = 0
    while i < n:
        if w[i] > 5.0:
            pk = i
            while pk + 1 < n and w[pk + 1] >= w[pk]:
                pk += 1
            j = pk
            while j + 1 < n and w[j + 1] > 1.8 and w[j + 1] <= w[j] + 0.5:
                j += 1
            if j - pk >= 8 and w[pk] > 5.0 and w[j] < 2.2:
                tt = t[pk:j + 1]
                ww = w[pk:j + 1]
                slope, intercept = np.polyfit(tt, ww, 1)
                pred = slope * tt + intercept
                ss_res = np.sum((ww - pred) ** 2)
                ss_tot = np.sum((ww - ww.mean()) ** 2)
                r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
                if slope < 0 and r2 >= 0.94:
                    area = float(np.trapezoid(ww, tt)) if hasattr(np, "trapezoid") else float(np.trapz(ww, tt))
                    runs.append(area)
            i = j + 1
        else:
            i += 1
    return runs


def compute_budget():
    rel_r = SIGMA_R / R_M
    rel_m = SIGMA_M / M_KG

    # 1. C_rr = alpha * r / g
    wb_lr = openpyxl.load_workbook(DATA / "Linear Regression.xlsx", data_only=True)
    cv_list = []
    for sheet, pat in [
        ("Height Testing", r"^H(\d+)T(\d+)$"),
        ("Pressure Testing", r"^P(\d+)T(\d+)$"),
        ("Surface Testing", r"^SC(\d+)T(\d+)$"),
    ]:
        ws = wb_lr[sheet]
        groups = {}
        for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=1, max_col=2, values_only=True):
            tid, val = row
            if isinstance(tid, str) and isinstance(val, (int, float)) and np.isfinite(val):
                m = re.match(pat, tid.strip())
                if m:
                    groups.setdefault(int(m.group(1)), []).append(float(val))
        for vals in groups.values():
            if len(vals) >= 2:
                a = np.array(vals, dtype=float)
                cv_list.append(float(a.std(ddof=1) / a.mean()))
    rel_alpha_crr = float(np.median(cv_list))
    inst_crr = rel_r
    rep_crr = rel_alpha_crr
    tot_crr = float(np.hypot(inst_crr, rep_crr))

    # 2. Slip ratio s = 1 - w_f / w_b at typical w_b = 6.5 rad/s, s = 0.15
    wb_typ, s_typ = 6.5, 0.15
    sig_s_typ = (SIGMA_W / wb_typ) * np.sqrt(1.0 + (1.0 - s_typ) ** 2)
    inst_s = float(sig_s_typ / s_typ)
    rep_s = 0.0
    tot_s = inst_s

    # 3. Deformation work W = m * alpha * r^2 * dtheta
    wb_td = openpyxl.load_workbook(DATA / "Tire Deflections.xlsx", data_only=True)
    ws_td = wb_td["Retest"]
    aa_groups = {}
    for row in ws_td.iter_rows(min_row=2, max_row=ws_td.max_row, min_col=9, max_col=10, values_only=True):
        trial, aa = row
        if isinstance(trial, (int, float)) and isinstance(aa, (int, float)) and np.isfinite(aa):
            aa_groups.setdefault(int(trial), []).append(float(aa))
    aa_cvs, dth_cvs = [], []
    csv_map = [
        (1, "trial1_0psi.csv"), (2, "trial2_5psi.csv"), (3, "trial3_10psi.csv"),
        (4, "trial4_15psi.csv"), (5, "trial5_20psi.csv"), (8, "trial8_24psi.csv"),
    ]
    for tid, fname in csv_map:
        vals = np.array(aa_groups[tid], dtype=float)
        if len(vals) >= 2:
            aa_cvs.append(float(vals.std(ddof=1) / vals.mean()))
        df_c = pd.read_csv(DATA / "deformation_csvs" / fname)
        areas = find_clean_trials(df_c["Elapsed Seconds"], df_c["Angular Velocity-Z (radian/s)"])
        if len(areas) >= 2:
            arr = np.array(areas, dtype=float)
            dth_cvs.append(float(arr.std(ddof=1) / arr.mean()))
    rel_alpha_w = float(np.median(aa_cvs))
    rel_dth_w = float(np.median(dth_cvs)) if dth_cvs else 0.05
    inst_w = float(np.hypot(rel_m, 2.0 * rel_r))
    rep_w = float(np.hypot(rel_alpha_w, rel_dth_w))
    tot_w = float(np.hypot(inst_w, rep_w))

    # 4. Slip energy loss E_slip ~ m * a_mean * d_slip
    es = pd.read_csv(DATA / "slip_energy_loss_summary.csv")
    a_cvs, d_cvs = [], []
    for _, g in es.groupby(["kind", "condition"]):
        if len(g) >= 2:
            a_cvs.append(float(g["a_mean_m_s2"].std(ddof=1) / g["a_mean_m_s2"].mean()))
            d_cvs.append(float(g["d_slip_m"].std(ddof=1) / g["d_slip_m"].mean()))
    rel_a_e = float(np.median(a_cvs))
    rel_d_e = float(np.median(d_cvs))
    inst_e = rel_m
    rep_e = float(np.hypot(rel_a_e, rel_d_e))
    tot_e = float(np.hypot(inst_e, rep_e))

    inst_pct = np.array([inst_crr, inst_s, inst_w, inst_e]) * 100.0
    rep_pct = np.array([rep_crr, rep_s, rep_w, rep_e]) * 100.0
    tot_pct = np.array([tot_crr, tot_s, tot_w, tot_e]) * 100.0

    print("=== 3D Error Propagation Budget (%) ===")
    for nm, iv, rv, tv in zip(["C_rr", "Slip s", "Work W", "E_slip"], inst_pct, rep_pct, tot_pct):
        print(f"  {nm:7s}: Inst={iv:5.2f}%, Repeat={rv:5.2f}%, Total={tv:5.2f}%")
    return inst_pct, rep_pct, tot_pct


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
    inst_pct, rep_pct, tot_pct = compute_budget()

    # Build Panel 1 series: Slip-Ratio Uncertainty vs Wheel Speed and Slip Ratio
    wg = np.linspace(2.5, 9.0, 140)
    p1_series = []
    for s_val, col, mk in zip(SLIP_LEVELS, PAL5, MARK5):
        zg = (SIGMA_W / wg) * np.sqrt(1.0 + (1.0 - s_val) ** 2)
        zs = (SIGMA_W / EXP_SPEEDS) * np.sqrt(1.0 + (1.0 - s_val) ** 2)
        p1_series.append(dict(y=float(s_val), color=col, marker=mk, xg=wg, zg=zg, xs=EXP_SPEEDS, zs=zs))

    # Build Panel 2 series: Propagated Uncertainty Budget (Instrument | Repeat. | Total)
    qx = np.array([1.0, 2.0, 3.0, 4.0], dtype=float)
    q_grid = np.linspace(1.0, 4.0, 120)
    p2_series = [
        dict(y=1.0, color="#009E73", marker="^", xg=q_grid, zg=np.interp(q_grid, qx, inst_pct), xs=qx, zs=inst_pct),
        dict(y=2.0, color="#0072B2", marker="o", xg=q_grid, zg=np.interp(q_grid, qx, rep_pct), xs=qx, zs=rep_pct),
        dict(y=3.0, color="#D55E00", marker="s", xg=q_grid, zg=np.interp(q_grid, qx, tot_pct), xs=qx, zs=tot_pct),
    ]

    # Build 1x2 3D figure matching fig2 / fig6b / fig7b / fig8b identically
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
        "Estimates: r = 0.33 +/- 0.002 m, m = 84.69 +/- 0.20 kg, gyro = 0.05 rad/s",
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

    # Panel 2: Propagated Uncertainty Budget
    ax2.set_xlim(0.75, 4.25)
    ax2.set_xticks([1, 2, 3, 4])
    ax2.set_xticklabels([r"$C_{rr}$", "Slip $s$", "Work $W$", r"$E_{slip}$"], fontsize=9.4)
    ax2.set_ylim(0.65, 3.35)
    ax2.set_yticks([1, 2, 3])
    ax2.set_yticklabels(["Instrument", "Repeat.", "Total"], fontsize=9.4, va="center")
    ax2.set_zlim(0.0, 38.0)
    ax2.set_zticks([0, 10, 20, 30])
    ax2.set_xlabel("Quantity", labelpad=6, fontsize=11.5)
    ax2.set_ylabel("Error source", labelpad=9, fontsize=11.5)
    ax2.set_zlabel("Relative uncertainty (%)", labelpad=7, fontsize=11.5)
    ax2.set_title("Propagated Uncertainty Budget", fontsize=15.0, fontweight="bold", y=1.05, pad=2)

    # Standardized Turn 0: 5.0 s progressive sweep (i=0..24) + cosine-eased 360 deg turn (i=0..279)
    turn0_q, turn0_dur = [], []
    for i in range(N_FRAMES_TURN):
        t = i / float(N_FRAMES_TURN - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        az = -52.0 + 360.0 * ease
        ax1.view_init(elev=22.0, azim=az)
        ax2.view_init(elev=22.0, azim=az)
        frac = None if i >= SWEEP_FRAMES else i / float(SWEEP_FRAMES)
        xc1 = None if frac is None else 2.5 + (9.0 - 2.5) * frac
        xc2 = None if frac is None else 1.0 + (4.0 - 1.0) * frac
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

    # Standardized Turn 1: full data for i=1..279 (reuse i=25..279 from Turn 0)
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
