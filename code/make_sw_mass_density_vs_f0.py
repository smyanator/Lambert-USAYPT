"""
Standing Waves — Mass Density-2 (mu^-1/2, x) vs. Base Frequency f_0 (Hz, y).

Data source: ONLY "USAYPT Standing Waves - Mass Density vs Frequency Scaling Law .xlsx"
(Sheet1, columns A, D, E, rows 18-79; N = 62 points across 6 strings).
Column D ("Mass Density-2") is =POW(mu, -0.5) in m^(1/2) kg^(-1/2).

Style: pro-figures (pubstyle.py, "poster" mode, 180 x 130 mm, 300 dpi PNG + PDF,
CVD-verified Okabe-Ito 6-colour palette + secondary marker channel).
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
import pubstyle as ps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
XLSX = ROOT / "raw_data" / "standing_waves" / "USAYPT Standing Waves - Mass Density vs Frequency Scaling Law .xlsx"
DATA = ROOT / "data" / "standing_waves"
FIGS = ROOT / "figures" / "standing_waves"
DATA.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

PAL6 = ["#0072B2", "#E69F00", "#000000", "#009E73", "#CC79A7", "#D55E00"]
MARK6 = ["o", "s", "P", "^", "D", "v"]


def load():
    ws = openpyxl.load_workbook(XLSX, data_only=True)["Sheet1"]
    rows = []
    for r in range(18, ws.max_row + 1):
        mu = ws.cell(r, 1).value
        x_val = ws.cell(r, 4).value
        y_val = ws.cell(r, 5).value
        if x_val is not None and y_val is not None:
            rows.append(dict(
                sheet_row=r,
                mass_density_kg_m=float(mu) if mu is not None else float(x_val) ** (-2.0),
                mass_density_inv_sqrt=float(x_val),
                base_freq_Hz=float(y_val),
            ))
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "mass_density2_vs_base_freq.csv", index=False)
    return df


def main():
    df = load()
    x = df["mass_density_inv_sqrt"].to_numpy()
    y = df["base_freq_Hz"].to_numpy()

    lr = stats.linregress(x, y)
    pred = lr.intercept + lr.slope * x
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))

    mu_vals = sorted(df["mass_density_kg_m"].unique(), reverse=True)

    ps.apply_style("poster")
    fig, axes = ps.subplots(1, 1, width_mm=180, height_mm=130)
    ax = axes[0]

    xg = np.linspace(25, 200, 200)
    ax.plot(
        xg, lr.intercept + lr.slope * xg,
        color=ps.GREY55, ls="--", lw=1.8,
        label="Linear fit (all points)", zorder=1,
    )

    rng = np.random.default_rng(7)
    for idx, mu in enumerate(mu_vals):
        sub = df[df["mass_density_kg_m"] == mu]
        xv = float(sub["mass_density_inv_sqrt"].iloc[0])
        jitter = rng.uniform(-2.0, 2.0, size=len(sub))
        ax.scatter(
            xv + jitter, sub["base_freq_Hz"],
            s=30, marker=MARK6[idx], facecolor="white", edgecolor=PAL6[idx],
            linewidth=1.1, zorder=2,
        )
        mu_gm = mu * 1000.0
        ax.errorbar(
            xv, float(sub["base_freq_Hz"].mean()),
            yerr=float(sub["base_freq_Hz"].std(ddof=1)),
            fmt=MARK6[idx], color=PAL6[idx], ms=7.0, elinewidth=1.6, capsize=0,
            label=f"μ = {mu_gm:.3f} g/m (N={len(sub)})", zorder=3,
        )

    ax.set_xlim(20, 205)
    ax.set_xticks([40, 80, 120, 160, 200])
    ax.set_ylim(0, 28)
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.set_xlabel(r"Inverse square root of mass density, $\mu^{-1/2}$ (m$^{1/2}$ kg$^{-1/2}$)")
    ax.set_ylabel(r"Base frequency, $f_0$ (Hz)")
    ax.legend(
        title="Mass Density-2 vs. Base Frequency (mean ± SD)",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=2, columnspacing=1.0, handlelength=1.6, frameon=False,
    )

    problems = ps.audit(fig)
    paths = ps.save(fig, FIGS / "sw2_mass_density2_vs_base_freq", formats=("png", "pdf"))
    print(f"wrote {', '.join(p.name for p in paths)} | audit issues: {len(problems)}")
    for p in problems:
        print("  AUDIT:", p)
    print(
        f"Linear fit (N={len(df)}): f0 = {lr.slope:.5f} * mu^(-1/2) {lr.intercept:+.4f} "
        f"(slope SE={lr.stderr:.5f}, intercept SE={lr.intercept_stderr:.4f}) | "
        f"R^2={lr.rvalue**2:.4f}, RMSE={rmse:.4f} Hz, p={lr.pvalue:.2e}"
    )
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
