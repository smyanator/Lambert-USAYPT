"""
Standing Waves — Single-Harmonic (3rd harmonic, n = 3) scaling-law graphs:
  1. sw1_mass_vs_base_freq_n3.png          (Hanging mass vs. Base frequency f_0, n=3, N=17)
  2. sw2_mass_density2_vs_base_freq_n3.png (Mass Density-2 vs. Base frequency f_0, n=3, N=6)
  3. sw3_inv_length_vs_freq_n3.png         (Inverse length 1/L vs. Frequency f, n=3, N=13)

Reads directly from data/standing_waves/*.xlsx in Lambert-USAYPT.
Styled with pro-figures (pubstyle.py, "poster" mode, 180 x 130 mm, 300 dpi PNG).
"""
import sys
from pathlib import Path

SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import openpyxl
from scipy import stats
from scipy.optimize import least_squares
import pubstyle as ps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data" / "standing_waves"
FIGS = ROOT / "figures" / "standing_waves"
FIGS.mkdir(parents=True, exist_ok=True)

COL_N3 = "#E69F00"  # Matches n=3 colour across Standing Waves set
MARK_N3 = "s"       # Matches n=3 marker across Standing Waves set


def save_and_audit(fig, stem):
    problems = ps.audit(fig)
    paths = ps.save(fig, FIGS / stem, formats=("png",))
    print(f"wrote {', '.join(p.name for p in paths)} | audit issues: {len(problems)}")
    for p in problems:
        print("  AUDIT:", p)
    return len(problems)


def main():
    total_issues = 0

    # --------------------------------------------------------------
    # 1. Mass vs Base Frequency (n = 3 -> Set 2, rows 16-32, N = 17)
    # --------------------------------------------------------------
    ws_t = openpyxl.load_workbook(
        DATA / "USAYPT Standing Waves - Tension vs Frequency Scaling Law .xlsx", data_only=True
    )["Sheet1"]
    m_list, f0_list = [], []
    for r in range(16, 33):
        mv, fv = ws_t.cell(r, 1).value, ws_t.cell(r, 2).value
        if mv is not None and fv is not None:
            m_list.append(float(mv))
            f0_list.append(float(fv))
    m = np.array(m_list)
    f0 = np.array(f0_list)

    res = least_squares(lambda p: p[0] * m ** p[1] - f0, [1.6, 0.5], bounds=([0, 0], [50, 2]))
    a_fit, b_fit = res.x
    pred = a_fit * m ** b_fit
    ss_res = float(np.sum((f0 - pred) ** 2))
    r2_1 = 1.0 - ss_res / float(np.sum((f0 - f0.mean()) ** 2))
    rmse_1 = float(np.sqrt(ss_res / len(f0)))
    cov = (ss_res / (len(f0) - 2)) * np.linalg.inv(res.jac.T @ res.jac)
    se = np.sqrt(np.diag(cov))

    ps.apply_style("poster")
    fig, axes = ps.subplots(1, 1, width_mm=240, height_mm=135)
    ax = axes[0]
    mg = np.linspace(18, 104, 200)
    ax.plot(mg, a_fit * mg ** b_fit, color=ps.GREY55, ls="--", lw=1.8,
            label="Power-law fit (n = 3)", zorder=1)
    ax.plot(m, f0, marker=MARK_N3, linestyle="none",
            mfc="white", mec=COL_N3, ms=7.0, mew=1.5,
            label=f"3rd harmonic (N={len(m)})", zorder=3)
    ax.set_xlim(15, 105)
    ax.set_xticks([20, 40, 60, 80, 100])
    ax.set_ylim(6, 18)
    ax.set_yticks([6, 8, 10, 12, 14, 16, 18])
    ax.set_xlabel("Hanging mass, $m$ (g)")
    ax.set_ylabel(r"Base frequency, $f_0$ (Hz)")
    ax.legend(title="Hanging Mass vs. Base Frequency (3rd Harmonic)",
              loc="lower center", bbox_to_anchor=(0.5, 1.03),
              ncol=2, columnspacing=1.2, handlelength=1.8, frameon=False)
    total_issues += save_and_audit(fig, "sw1_mass_vs_base_freq_n3")
    print(f"SW1 (n=3, N={len(m)}): f0 = ({a_fit:.4f}+/-{se[0]:.4f}) * m^({b_fit:.4f}+/-{se[1]:.4f}) | R^2={r2_1:.4f}, RMSE={rmse_1:.4f} Hz")

    # --------------------------------------------------------------
    # 2. Mass Density-2 vs Base Frequency (n = 3 across all 6 strings, N = 6)
    # --------------------------------------------------------------
    ws_m = openpyxl.load_workbook(
        DATA / "USAYPT Standing Waves - Mass Density vs Frequency Scaling Law .xlsx", data_only=True
    )["Sheet1"]
    x_m, y_m = [], []
    # Top blocks: cols (1,2,3), (5,6,7), (9,10,11), (13,14,15), (17,18,19), (21,22,23)
    # Row 4 is Harmonic = 3 for every string
    for c0 in (1, 5, 9, 13, 17, 21):
        for r in range(2, 16):
            mu = ws_m.cell(r, c0).value
            fv = ws_m.cell(r, c0 + 1).value
            hv = ws_m.cell(r, c0 + 2).value
            if mu is not None and fv is not None and hv is not None and int(round(float(hv))) == 3:
                x_m.append(float(mu) ** -0.5)
                y_m.append(float(fv) / 3.0)
    x_m = np.array(x_m)
    y_m = np.array(y_m)
    lr_m = stats.linregress(x_m, y_m)
    rmse_2 = float(np.sqrt(np.mean((y_m - (lr_m.intercept + lr_m.slope * x_m)) ** 2)))

    ps.apply_style("poster")
    fig, axes = ps.subplots(1, 1, width_mm=240, height_mm=135)
    ax = axes[0]
    xg = np.linspace(25, 200, 200)
    ax.plot(xg, lr_m.intercept + lr_m.slope * xg, color=ps.GREY55, ls="--", lw=1.8,
            label="Linear fit (n = 3)", zorder=1)
    ax.plot(x_m, y_m, marker=MARK_N3, linestyle="none",
            mfc="white", mec=COL_N3, ms=7.0, mew=1.5,
            label=f"3rd harmonic (N={len(x_m)})", zorder=3)
    ax.set_xlim(20, 205)
    ax.set_xticks([40, 80, 120, 160, 200])
    ax.set_ylim(0, 28)
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.set_xlabel(r"Inverse square root of mass density, $\mu^{-1/2}$ (m$^{1/2}$ kg$^{-1/2}$)")
    ax.set_ylabel(r"Base frequency, $f_0$ (Hz)")
    ax.legend(title="Mass Density-2 vs. Base Frequency (3rd Harmonic)",
              loc="lower center", bbox_to_anchor=(0.5, 1.03),
              ncol=2, columnspacing=1.2, handlelength=1.8, frameon=False)
    total_issues += save_and_audit(fig, "sw2_mass_density2_vs_base_freq_n3")
    print(
        f"SW2 (n=3, N={len(x_m)}): f0 = ({lr_m.slope:.5f}+/-{lr_m.stderr:.5f}) * mu^(-1/2) "
        f"{lr_m.intercept:+.4f} (+/-{lr_m.intercept_stderr:.4f}) | R^2={lr_m.rvalue**2:.4f}, RMSE={rmse_2:.4f} Hz"
    )

    # --------------------------------------------------------------
    # 3. Inverse Length vs Frequency (n = 3, rows 17-29, N = 13)
    # --------------------------------------------------------------
    ws_l = openpyxl.load_workbook(
        DATA / "USAYPT Standing Waves - Length vs Frequency Scaling Law .xlsx", data_only=True
    )["Sheet1"]
    x_l, y_l = [], []
    for r in range(2, ws_l.max_row + 1):
        Lv = ws_l.cell(r, 1).value
        fv = ws_l.cell(r, 3).value
        hv = ws_l.cell(r, 4).value
        if Lv is not None and fv is not None and hv is not None and int(round(float(hv))) == 3:
            x_l.append(1.0 / float(Lv))
            y_l.append(float(fv))
    x_l = np.array(x_l)
    y_l = np.array(y_l)
    lr_l = stats.linregress(x_l, y_l)
    rmse_3 = float(np.sqrt(np.mean((y_l - (lr_l.intercept + lr_l.slope * x_l)) ** 2)))

    ps.apply_style("poster")
    fig, axes = ps.subplots(1, 1, width_mm=240, height_mm=135)
    ax = axes[0]
    xg_l = np.linspace(0.54, 0.85, 120)
    ax.plot(xg_l, lr_l.intercept + lr_l.slope * xg_l, color=ps.GREY55, ls="--", lw=1.8,
            label="Linear fit (n = 3)", zorder=1)
    ax.plot(x_l, y_l, marker=MARK_N3, linestyle="none",
            mfc="white", mec=COL_N3, ms=7.0, mew=1.5,
            label=f"3rd harmonic (N={len(x_l)})", zorder=3)
    ax.set_xlim(0.52, 0.87)
    ax.set_xticks([0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85])
    ax.set_ylim(32, 56)
    ax.set_yticks([35, 40, 45, 50, 55])
    ax.set_xlabel(r"Inverse string length, $1/L$ (m$^{-1}$)")
    ax.set_ylabel("Frequency, $f$ (Hz)")
    ax.legend(title="Inverse Length vs. Frequency (3rd Harmonic)",
              loc="lower center", bbox_to_anchor=(0.5, 1.03),
              ncol=2, columnspacing=1.2, handlelength=1.8, frameon=False)
    total_issues += save_and_audit(fig, "sw3_inv_length_vs_freq_n3")
    print(
        f"SW3 (n=3, N={len(x_l)}): f = ({lr_l.slope:.3f}+/-{lr_l.stderr:.3f}) * (1/L) "
        f"{lr_l.intercept:+.3f} (+/-{lr_l.intercept_stderr:.3f}) | R^2={lr_l.rvalue**2:.4f}, RMSE={rmse_3:.4f} Hz"
    )

    if total_issues:
        sys.exit(1)


if __name__ == "__main__":
    main()
