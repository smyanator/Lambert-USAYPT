"""
Standing Waves — Inverse Length 1/L (m^-1, x) vs. Frequency f (Hz, y)
across harmonics n = 2, 3, 4.

Data source: ONLY "USAYPT Standing Waves - Length vs Frequency Scaling Law .xlsx"
(Sheet1, rows 2-14, 17-29, 32-44; N = 39 points, 13 per harmonic).

Style: pro-figures (pubstyle.py, "poster" mode, 180 x 130 mm, 300 dpi PNG + PDF,
CVD-verified Okabe-Ito palette + secondary marker channel).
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
XLSX = ROOT / "raw_data" / "standing_waves" / "USAYPT Standing Waves - Length vs Frequency Scaling Law .xlsx"
DATA = ROOT / "data" / "standing_waves"
FIGS = ROOT / "figures" / "standing_waves"
DATA.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

PAL3 = ["#0072B2", "#E69F00", "#009E73"]
MARK3 = ["o", "s", "^"]


def load():
    ws = openpyxl.load_workbook(XLSX, data_only=True)["Sheet1"]
    rows = []
    for r in range(2, ws.max_row + 1):
        L = ws.cell(r, 1).value
        invL = ws.cell(r, 2).value
        f = ws.cell(r, 3).value
        h = ws.cell(r, 4).value
        if L is not None and f is not None and h is not None:
            L_val = float(L)
            invL_val = float(invL) if invL is not None else 1.0 / L_val
            rows.append(dict(
                sheet_row=r,
                length_m=L_val,
                inv_length_m=invL_val,
                freq_Hz=float(f),
                harmonic=int(round(float(h))),
            ))
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "inv_length_vs_freq.csv", index=False)
    return df


def main():
    df = load()
    ps.apply_style("poster")
    fig, axes = ps.subplots(1, 1, width_mm=180, height_mm=130)
    ax = axes[0]

    xg = np.linspace(0.54, 0.85, 120)
    for idx, h in enumerate([2, 3, 4]):
        sub = df[df["harmonic"] == h].sort_values("inv_length_m")
        x = sub["inv_length_m"].to_numpy()
        y = sub["freq_Hz"].to_numpy()
        lr = stats.linregress(x, y)
        rmse = float(np.sqrt(np.mean((y - (lr.intercept + lr.slope * x)) ** 2)))
        print(
            f"n={h} (N={len(sub)}): f = ({lr.slope:.3f} +/- {lr.stderr:.3f})*(1/L) "
            f"{lr.intercept:+.3f} (+/- {lr.intercept_stderr:.3f}) | "
            f"R^2={lr.rvalue**2:.4f}, RMSE={rmse:.3f} Hz, p={lr.pvalue:.2e}"
        )
        ax.plot(xg, lr.intercept + lr.slope * xg, color=PAL3[idx], lw=1.8, ls="--", zorder=2)
        ax.plot(
            x, y,
            marker=MARK3[idx], linestyle="none",
            mfc="white", mec=PAL3[idx], ms=6.5, mew=1.5,
            label=f"n = {h} (N={len(sub)})", zorder=3,
        )

    ax.set_xlim(0.52, 0.87)
    ax.set_xticks([0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85])
    ax.set_ylim(18, 78)
    ax.set_yticks([20, 30, 40, 50, 60, 70])
    ax.set_xlabel(r"Inverse string length, $1/L$ (m$^{-1}$)")
    ax.set_ylabel("Frequency, $f$ (Hz)")
    ax.legend(
        title="Inverse Length vs. Frequency (linear fits by harmonic)",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=3, columnspacing=1.2, handlelength=1.6, frameon=False,
    )

    problems = ps.audit(fig)
    paths = ps.save(fig, FIGS / "sw3_inv_length_vs_freq", formats=("png", "pdf"))
    print(f"wrote {', '.join(p.name for p in paths)} | audit issues: {len(problems)}")
    for p in problems:
        print("  AUDIT:", p)
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
