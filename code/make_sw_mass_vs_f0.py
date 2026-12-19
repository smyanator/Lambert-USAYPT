"""
Standing Waves - Figure 1: hanging mass (x) vs. base frequency f_0 (y).

Data source: ONLY "USAYPT Standing Waves - Tension vs Frequency Scaling Law .xlsx"
(Sheet1). The sheet holds three stacked blocks of (mass, f_0):
  Set 1: rows 2-13   (12 points, 45-100 g)
  Set 2: rows 16-32  (17 points, 20-100 g)   [header says "kg"; values are 20-100, treated as g]
  Set 3: rows 35-39  (5 points, 20-40 g)     [header says "kg"; same treatment]
The sheet gives no uncertainties and does not label the harmonic, so none are drawn
or assumed. Fit: power law f_0 = a * m^b on all 34 points (nonlinear least squares).

Style: pro-figures (pubstyle.py, "poster" mode, 180 x 130 mm, 300 dpi PNG + PDF).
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
from scipy.optimize import least_squares
import pubstyle as ps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
XLSX = ROOT / "raw_data" / "standing_waves" / "USAYPT Standing Waves - Tension vs Frequency Scaling Law .xlsx"
DATA = ROOT / "data" / "standing_waves"
FIGS = ROOT / "figures" / "standing_waves"
DATA.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

PAL3 = ["#0072B2", "#E69F00", "#009E73"]
MARK3 = ["o", "s", "^"]
BLOCKS = [(2, 13, "Set 1"), (16, 32, "Set 2"), (35, 39, "Set 3")]


def load():
    ws = openpyxl.load_workbook(XLSX, data_only=True)["Sheet1"]
    rows = []
    for r0, r1, name in BLOCKS:
        for r in range(r0, r1 + 1):
            m, f0 = ws.cell(r, 1).value, ws.cell(r, 2).value
            if m is not None and f0 is not None:
                rows.append(dict(set=name, sheet_row=r, mass_g=float(m), base_freq_Hz=float(f0)))
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "mass_vs_base_freq.csv", index=False)
    return df


def main():
    df = load()
    m = df["mass_g"].to_numpy()
    f0 = df["base_freq_Hz"].to_numpy()

    res = least_squares(lambda p: p[0] * m ** p[1] - f0, [1.6, 0.5], bounds=([0, 0], [50, 2]))
    a_fit, b_fit = res.x
    pred = a_fit * m ** b_fit
    ss_res = float(np.sum((f0 - pred) ** 2))
    r2 = 1.0 - ss_res / float(np.sum((f0 - f0.mean()) ** 2))
    rmse = float(np.sqrt(ss_res / len(f0)))
    cov = (ss_res / (len(f0) - 2)) * np.linalg.inv(res.jac.T @ res.jac)
    se = np.sqrt(np.diag(cov))

    ps.apply_style("poster")
    fig, axes = ps.subplots(1, 1, width_mm=180, height_mm=130)
    ax = axes[0]
    mg = np.linspace(18, 104, 200)
    ax.plot(mg, a_fit * mg ** b_fit, color=ps.GREY55, ls="--", lw=1.8,
            label="Power-law fit (all sets)", zorder=1)
    for i, (_, _, name) in enumerate(BLOCKS):
        sub = df[df["set"] == name]
        ax.plot(sub["mass_g"], sub["base_freq_Hz"], marker=MARK3[i], linestyle="none",
                mfc="white", mec=PAL3[i], ms=7.0, mew=1.5,
                label=f"{name} (N={len(sub)})", zorder=3)
    ax.set_xlim(15, 105)
    ax.set_xticks([20, 40, 60, 80, 100])
    ax.set_ylim(6, 18)
    ax.set_yticks([6, 8, 10, 12, 14, 16, 18])
    ax.set_xlabel("Hanging mass, $m$ (g)")
    ax.set_ylabel(r"Base frequency, $f_0$ (Hz)")
    ax.legend(title="Hanging Mass vs. Base Frequency", loc="lower center",
              bbox_to_anchor=(0.5, 1.03), ncol=2, columnspacing=1.2,
              handlelength=1.8, frameon=False)

    problems = ps.audit(fig)
    paths = ps.save(fig, FIGS / "sw1_mass_vs_base_freq", formats=("png", "pdf"))
    print(f"wrote {', '.join(p.name for p in paths)} | audit issues: {len(problems)}")
    for p in problems:
        print("  AUDIT:", p)
    print(f"f0 = a*m^b: a={a_fit:.4f}+/-{se[0]:.4f}, b={b_fit:.4f}+/-{se[1]:.4f} | "
          f"R^2={r2:.4f}, RMSE={rmse:.4f} Hz, N={len(df)}")
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
