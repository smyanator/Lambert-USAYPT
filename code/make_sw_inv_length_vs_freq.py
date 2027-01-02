"""
Standing Waves: Inverse Length 1/L (m^-1, x) vs. Frequency f (Hz, y)
across harmonics n = 2, 3, 4.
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
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import openpyxl
import pubstyle as ps

from animate_all_2d import make_2d_sweep_gif
from uncertainty_bands import draw_2d_uncertainty_band

ROOT = HERE.parent
XLSX = ROOT / "data" / "standing_waves" / "USAYPT Standing Waves - Length vs Frequency Scaling Law .xlsx"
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
    fig, axes = ps.subplots(1, 1, width_mm=200, height_mm=150)
    ax = axes[0]

    xg = np.linspace(0.54, 0.85, 120)
    handles = [
        mpatches.Patch(facecolor=ps.GREY55, edgecolor=ps.GREY55, alpha=0.12, label="Uncertainty"),
        mlines.Line2D([], [], color=ps.GREY55, ls="--", lw=1.8, label="Main fit"),
    ]
    for idx, h in enumerate([2, 3, 4]):
        sub = df[df["harmonic"] == h].sort_values("inv_length_m")
        x = sub["inv_length_m"].to_numpy()
        y = sub["freq_Hz"].to_numpy()
        a = float(np.sum(x * y) / np.sum(x * x))
        resid = y - a * x
        s2 = float(np.sum(resid ** 2)) / (len(x) - 1)
        se_a = float(np.sqrt(s2 / np.sum(x * x)))
        rmse = float(np.sqrt(np.mean(resid ** 2)))
        r2 = 1.0 - float(np.sum(resid ** 2)) / float(np.sum((y - y.mean()) ** 2))
        print(
            f"n={h} (N={len(sub)}): f = ({a:.3f} +/- {se_a:.3f})*(1/L) | "
            f"R^2={r2:.4f}, RMSE={rmse:.3f} Hz"
        )
        draw_2d_uncertainty_band(
            ax, xg, a * xg,
            0.005 * (xg ** 2), rmse, color=PAL3[idx], alpha=0.08, y_min=0.0, zorder=1.5,
        )
        ax.plot(xg, a * xg, color=PAL3[idx], lw=1.8, ls="--", zorder=2)
        ax.plot(
            x, y,
            marker=MARK3[idx], linestyle="none",
            mfc="white", mec=PAL3[idx], ms=6.5, mew=1.5, zorder=3,
        )
        handles.append(mlines.Line2D(
            [], [], color=PAL3[idx], marker=MARK3[idx], mfc="white", mec=PAL3[idx],
            ms=6.0, mew=1.5, ls="none", label=f"n = {h} (N={len(sub)})",
        ))

    ax.set_xlim(0.52, 0.87)
    ax.set_xticks([0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85])
    ax.set_ylim(18, 78)
    ax.set_yticks([20, 30, 40, 50, 60, 70])
    ax.set_xlabel(r"Inverse string length, $1/L$ (m$^{-1}$)")
    ax.set_ylabel("Frequency, $f$ (Hz)")
    ax.legend(
        handles=handles,
        title="Inverse Length vs. Frequency (origin-forced fits by harmonic)",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=3, columnspacing=1.1, handlelength=1.7, fontsize=10.5, frameon=False,
    )

    problems = ps.audit(fig)
    png_path = FIGS / "sw3_inv_length_vs_freq.png"
    fig.savefig(png_path, dpi=200, facecolor="white")
    print(f"wrote {png_path.name} (temp) | audit issues: {len(problems)}")
    for p in problems:
        print("  AUDIT:", p)
    if problems:
        png_path.unlink(missing_ok=True)
        sys.exit(1)

    make_2d_sweep_gif(png_path, target_size=(960, 720))
    png_path.unlink()


if __name__ == "__main__":
    main()
