"""
Friction On a Roll: Error Propagation and Uncertainty Budget GIF
  figures/friction_on_a_roll/fig9_error_propagation.gif (1024x576 exact 16:9)

Computes propagated relative uncertainties from real experimental datasets
using documented standard instrument uncertainties:
  - Wheel radius:        r = 0.33 +/- 0.002 m   (sigma_r / r = 0.61%)
  - Bike + rider mass:   m = 84.69 +/- 0.20 kg  (sigma_m / m = 0.24%)
  - PocketLab gyro noise: sigma_omega = 0.05 rad/s
Repeatability terms are extracted directly from Linear Regression.xlsx,
Tire Deflections.xlsx, deformation_csvs/, and slip_energy_loss_summary.csv.

Standardized 2D animation: 60 frames, 60 ms/frame, 2500 ms hold = 6.04 s, play-once.
"""
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "friction_on_a_roll"
FIGS = HERE.parent / "figures" / "friction_on_a_roll"
PREVIEW_DIR = Path("/Users/smyan/.gemini/antigravity/brain/9ca8046d-a043-4e4c-987a-606b19be2e7a/scratch")
OUT_GIF = FIGS / "fig9_error_propagation.gif"
OUT_PNG = PREVIEW_DIR / "preview_fig9_error_propagation.png"

# Standard instrument uncertainty estimates
R_M = 0.33
SIGMA_R = 0.002
M_KG = 84.69
SIGMA_M = 0.20
SIGMA_W = 0.05  # rad/s PocketLab gyro noise

# Standardized 2D animation settings (1024x576 exact 16:9, 6.04 s play-once)
WIDTH_PX, HEIGHT_PX = 1024, 576
GIF_DPI = 80
PNG_DPI = 150
N_SWEEP = 60
DURATION_MS = 60
FINAL_HOLD_MS = 2500
GIF_COLORS = 128

# Okabe-Ito colorblind-safe palette
C_REPEAT = "#0072B2"   # Trial-to-trial / alpha or a_mean repeatability
C_GEOM = "#E69F00"     # Radius r (geometry)
C_MASS = "#009E73"     # Mass m
C_GYRO = "#CC79A7"     # Gyro / slip distance / coast-down angle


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


def compute_uncertainty_budget():
    rel_r = SIGMA_R / R_M
    rel_m = SIGMA_M / M_KG

    # 1. C_rr = alpha * r / g (median relative SD across all Height, Pressure, Surface conditions)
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
    tot_crr = float(np.hypot(rel_alpha_crr, rel_r))

    # 2. Braking slip ratio s = 1 - w_f / w_b at typical w_b = 6.5 rad/s, s = 0.15
    wb_typ = 6.5
    s_typ = 0.15
    s_wf_term = SIGMA_W / wb_typ
    s_wb_term = (1.0 - s_typ) * SIGMA_W / wb_typ
    tot_s_abs = float(np.hypot(s_wf_term, s_wb_term))
    rel_s_wf = s_wf_term / s_typ
    rel_s_wb = s_wb_term / s_typ
    tot_s_rel = tot_s_abs / s_typ

    # 3. Deformation work W = m * alpha * r^2 * dtheta (median across finite-pressure Retest trials)
    wb_td = openpyxl.load_workbook(DATA / "Tire Deflections.xlsx", data_only=True)
    ws_td = wb_td["Retest"]
    aa_groups = {}
    for row in ws_td.iter_rows(min_row=2, max_row=ws_td.max_row, min_col=9, max_col=10, values_only=True):
        trial, aa = row
        if isinstance(trial, (int, float)) and isinstance(aa, (int, float)) and np.isfinite(aa):
            aa_groups.setdefault(int(trial), []).append(float(aa))
    aa_cvs = []
    dth_cvs = []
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
    rel_2r = 2.0 * rel_r
    tot_w = float(np.sqrt(rel_m ** 2 + rel_alpha_w ** 2 + rel_2r ** 2 + rel_dth_w ** 2))

    # 4. Slip energy loss E_slip ~ m * a_mean * d_slip (median condition CV across slip_energy_loss_summary.csv)
    es = pd.read_csv(DATA / "slip_energy_loss_summary.csv")
    a_cvs, d_cvs = [], []
    for _, g in es.groupby(["kind", "condition"]):
        if len(g) >= 2:
            a_cvs.append(float(g["a_mean_m_s2"].std(ddof=1) / g["a_mean_m_s2"].mean()))
            d_cvs.append(float(g["d_slip_m"].std(ddof=1) / g["d_slip_m"].mean()))
    rel_a_e = float(np.median(a_cvs))
    rel_d_e = float(np.median(d_cvs))
    tot_e = float(np.sqrt(rel_m ** 2 + rel_a_e ** 2 + rel_d_e ** 2))

    # Variance-share stacked segments scaled to total relative uncertainty (%)
    def make_entry(label, total_rel, terms):
        var_sum = sum(v ** 2 for _, v, _ in terms)
        segs = [(name, (v ** 2 / var_sum) * (total_rel * 100.0), col) for name, v, col in terms]
        return dict(label=label, total_pct=total_rel * 100.0, segs=segs)

    entries = [
        make_entry("Slip Energy\n$E_{slip}$", tot_e, [
            ("Mass m", rel_m, C_MASS),
            ("Accel. / alpha", rel_a_e, C_REPEAT),
            ("Slip dist. / angle / gyro", rel_d_e, C_GYRO),
        ]),
        make_entry("Deform. Work\n$W$", tot_w, [
            ("Mass m", rel_m, C_MASS),
            ("Radius r", rel_2r, C_GEOM),
            ("Accel. / alpha", rel_alpha_w, C_REPEAT),
            ("Slip dist. / angle / gyro", rel_dth_w, C_GYRO),
        ]),
        make_entry("Slip Ratio\n$s$ (at 0.15)", tot_s_rel, [
            ("Slip dist. / angle / gyro", np.hypot(rel_s_wf, rel_s_wb), C_GYRO),
        ]),
        make_entry("Rolling Res.\n$C_{rr}$", tot_crr, [
            ("Radius r", rel_r, C_GEOM),
            ("Accel. / alpha", rel_alpha_crr, C_REPEAT),
        ]),
    ]

    print("=== Friction On a Roll Error Propagation Budget ===")
    print(f"  C_rr  : sigma_alpha/alpha={rel_alpha_crr*100:.2f}%, sigma_r/r={rel_r*100:.2f}% -> total={tot_crr*100:.2f}%")
    print(f"  Slip s: sigma_s={tot_s_abs:.4f} (at s=0.15, w_b=6.5 rad/s) -> total rel={tot_s_rel*100:.2f}%")
    print(f"  Work W: sigma_m/m={rel_m*100:.2f}%, sigma_a/a={rel_alpha_w*100:.2f}%, 2*sigma_r/r={rel_2r*100:.2f}%, sigma_dth/dth={rel_dth_w*100:.2f}% -> total={tot_w*100:.2f}%")
    print(f"  E_slip: sigma_m/m={rel_m*100:.2f}%, sigma_a/a={rel_a_e*100:.2f}%, sigma_d/d={rel_d_e*100:.2f}% -> total={tot_e*100:.2f}%")

    return entries


def build_figure(entries, dpi):
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["mathtext.fontset"] = "cm"

    fig = plt.figure(figsize=(WIDTH_PX / GIF_DPI, HEIGHT_PX / GIF_DPI), dpi=dpi, facecolor="white")
    ax1 = fig.add_axes([0.135, 0.165, 0.375, 0.625], facecolor="white")
    ax2 = fig.add_axes([0.595, 0.165, 0.375, 0.625], facecolor="white")

    fig.text(0.50, 0.945, "Friction On a Roll: Error Propagation Analysis",
             ha="center", va="top", fontsize=22.0, fontweight="bold", color="#111111")

    # Legend for Panel A variance components
    leg_handles = [
        mpatches.Patch(color=C_REPEAT, label=r"Accel. repeatability ($\alpha$, $\bar{a}$)"),
        mpatches.Patch(color=C_GYRO, label=r"Gyro / motion ($\omega$, $\Delta\theta$, $d_{\mathrm{slip}}$)"),
        mpatches.Patch(color=C_GEOM, label=r"Radius ($r$)"),
        mpatches.Patch(color=C_MASS, label=r"Mass ($m$)"),
    ]
    fig.legend(
        handles=leg_handles, loc="upper center", bbox_to_anchor=(0.50, 0.875),
        ncol=4, frameon=False, fontsize=9.2, columnspacing=1.3, handlelength=1.4,
    )

    # Panel A static styling
    y_pos = np.arange(len(entries))
    max_pct = max(e["total_pct"] for e in entries)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([e["label"] for e in entries], fontsize=9.8, fontweight="bold", color="#1F2937")
    ax1.set_xlim(0.0, max_pct * 1.24)
    ax1.set_ylim(-0.55, len(entries) - 0.45)
    ax1.set_xlabel("Propagated Relative Uncertainty (%)", fontsize=10.8, fontweight="bold", labelpad=6)
    ax1.set_title("A. Uncertainty Budget (Variance Share)", fontsize=12.0, fontweight="bold", pad=8)
    ax1.grid(axis="x", color="#E5E7EB", lw=0.8, zorder=0)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)
    ax1.spines["left"].set_color("#333333")
    ax1.spines["bottom"].set_color("#333333")
    ax1.tick_params(axis="x", labelsize=9.5)

    # Panel B static styling
    ax2.set_xlim(2.5, 9.0)
    ax2.set_ylim(0.0, 0.032)
    ax2.set_xlabel(r"Rear Wheel Speed, $\omega_b$ (rad/s)", fontsize=10.8, fontweight="bold", labelpad=6)
    ax2.set_ylabel(r"Propagated Slip Uncertainty, $\sigma_s$", fontsize=10.8, fontweight="bold", labelpad=6)
    ax2.set_title(r"B. Slip-Ratio Uncertainty vs. Speed", fontsize=12.0, fontweight="bold", pad=8)
    ax2.grid(color="#E5E7EB", lw=0.8, zorder=0)
    ax2.axvspan(4.08, 7.77, color="#0072B2", alpha=0.08, zorder=1)
    ax2.text(5.925, 0.0298, "Experimental braking range\n(4.08 to 7.77 rad/s)",
             ha="center", va="top", fontsize=8.0, color="#005A8D", fontweight="bold")
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    ax2.spines["left"].set_color("#333333")
    ax2.spines["bottom"].set_color("#333333")
    ax2.tick_params(labelsize=9.5)

    # Footnote documenting standard estimates + credit
    fig.text(
        0.50, 0.048,
        r"Standard instrument estimates: $r = 0.33 \pm 0.002$ m (0.61%), "
        r"$m = 84.69 \pm 0.20$ kg (0.24%), PocketLab gyro $\sigma_\omega = 0.05$ rad/s; "
        r"repeatability from median condition SD across trials.",
        ha="center", va="bottom", fontsize=8.2, color="#4B5563",
    )
    fig.text(0.015, 0.012, "Code and Graphs by Smyan Reddy",
             fontsize=8.8, color="#666666", ha="left", va="bottom")

    return fig, ax1, ax2


def draw_frame(ax1, ax2, entries, frac):
    arts = []
    # Panel A: grow horizontal stacked bars smoothly
    for yi, e in enumerate(entries):
        left = 0.0
        for _, width, col in e["segs"]:
            w_now = width * frac
            if w_now > 0:
                bars = ax1.barh([yi], [w_now], left=left, height=0.56, color=col,
                                edgecolor="white", linewidth=0.7, zorder=3)
                arts.extend(bars)
            left += w_now
        if frac > 0.05:
            txt = ax1.text(
                left + 0.018 * ax1.get_xlim()[1], yi,
                f"{e['total_pct'] * frac:.1f}%",
                ha="left", va="center", fontsize=9.2, fontweight="bold", color="#111827", zorder=5,
            )
            arts.append(txt)

    # Panel B: sweep analytical curves left-to-right across omega_b
    wb_full = np.linspace(2.5, 9.0, 200)
    wb_cut = 2.5 + (9.0 - 2.5) * frac
    m = wb_full <= wb_cut + 1e-9
    wb_d = wb_full[m]
    curves = [
        (0.05, "#D55E00", "-", "s = 0.05"),
        (0.15, "#0072B2", "--", "s = 0.15"),
        (0.30, "#009E73", ":", "s = 0.30"),
    ]
    if len(wb_d) >= 2:
        for s_val, col, ls, lbl in curves:
            sig_s = (SIGMA_W / wb_d) * np.sqrt(1.0 + (1.0 - s_val) ** 2)
            ln, = ax2.plot(wb_d, sig_s, color=col, ls=ls, lw=2.3, label=lbl, zorder=4)
            arts.append(ln)
    if frac >= 0.999:
        leg = ax2.legend(loc="upper right", bbox_to_anchor=(0.99, 0.80), frameon=True,
                         facecolor="white", edgecolor="#E5E7EB", fontsize=8.8)
        arts.append(leg)
    return arts


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    entries = compute_uncertainty_budget()

    # Static crisp PNG preview in scratch/
    fig_png, ax1_p, ax2_p = build_figure(entries, PNG_DPI)
    draw_frame(ax1_p, ax2_p, entries, 1.0)
    fig_png.savefig(OUT_PNG, dpi=PNG_DPI, facecolor="white")
    plt.close(fig_png)
    print(f"Wrote preview {OUT_PNG}")

    # Standardized 2D sweep GIF in repo (0 PNGs in repo)
    fig_gif, ax1_g, ax2_g = build_figure(entries, GIF_DPI)
    frames, durations = [], []
    for k in range(N_SWEEP):
        t = k / float(N_SWEEP - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        temps = draw_frame(ax1_g, ax2_g, entries, ease if k < N_SWEEP - 1 else 1.0)
        fig_gif.canvas.draw()
        buf = fig_gif.canvas.buffer_rgba()
        img = Image.frombuffer("RGBA", (WIDTH_PX, HEIGHT_PX), buf, "raw", "RGBA", 0, 1).convert("RGB")
        frames.append(img.quantize(colors=GIF_COLORS, method=Image.Quantize.MEDIANCUT))
        durations.append(DURATION_MS if k < N_SWEEP - 1 else FINAL_HOLD_MS)
        for a in temps:
            a.remove()
    plt.close(fig_gif)

    frames[0].save(OUT_GIF, save_all=True, append_images=frames[1:], duration=durations, optimize=True)
    sz = OUT_GIF.stat().st_size / (1024 * 1024)
    print(f"Wrote {OUT_GIF.name} | size=({WIDTH_PX}, {HEIGHT_PX}), frames={len(frames)}, dur={sum(durations)/1000:.2f} s, size={sz:.2f} MB")


if __name__ == "__main__":
    main()
