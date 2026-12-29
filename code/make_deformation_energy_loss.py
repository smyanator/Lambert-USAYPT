"""
Energy Loss per Revolution vs. Tire Deformation (2D, 16:9):
  figures/friction_on_a_roll/fig3b_deformation_energy_loss.gif

Reads data/friction_on_a_roll/Tire Deflections.xlsx (sheet "Retest"), computes
per-trial energy loss per wheel revolution:
  E_lost = 2 * pi * m * r_loaded^2 * alpha   (m = 84.69 kg)
across all 8 tire-pressure conditions (T1 through T8), plots Mean +/- 1 SD with
ordinary least-squares linear fit and 95% confidence band.

Standardized 2D animation: 1024x576 exact 16:9, 60 frames, 60 ms/frame,
2500 ms final hold = 6.04 s, play-once, 0 PNGs in repo.
"""
import sys
from pathlib import Path

SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from PIL import Image
from scipy import stats
import pubstyle as ps

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "friction_on_a_roll"
FIGS = HERE.parent / "figures" / "friction_on_a_roll"
PREVIEW_DIR = Path("/Users/smyan/.gemini/antigravity/brain/9ca8046d-a043-4e4c-987a-606b19be2e7a/scratch")
OUT_GIF = FIGS / "fig3b_deformation_energy_loss.gif"
OUT_PNG = PREVIEW_DIR / "preview_fig3b_deformation_energy_loss.png"

MASS_KG = 84.69
G_ACCEL = 9.81

WIDTH_PX, HEIGHT_PX = 1024, 576
GIF_DPI = 80
PNG_DPI = 150
N_SWEEP = 60
DURATION_MS = 60
FINAL_HOLD_MS = 2500
GIF_COLORS = 128

C_DATA = "#0072B2"
C_FIT = "#D55E00"


def load_data():
    wb = openpyxl.load_workbook(DATA / "Tire Deflections.xlsx", data_only=True)
    ws = wb["Retest"]

    aa_groups = {}
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=9, max_col=10, values_only=True):
        trial, aa = row
        if isinstance(trial, (int, float)) and isinstance(aa, (int, float)) and np.isfinite(aa):
            aa_groups.setdefault(int(trial), []).append(float(aa))

    deltas, means, sds = [], [], []
    for tid in range(1, 9):
        r = tid + 1
        r_loaded = float(ws.cell(r, 3).value)
        vdef = float(ws.cell(r, 5).value)
        vals = np.array(aa_groups[tid], dtype=float)
        e_vals = 2.0 * np.pi * MASS_KG * (r_loaded ** 2) * vals
        deltas.append(vdef)
        means.append(float(e_vals.mean()))
        sds.append(float(e_vals.std(ddof=1)))
        print(f"  T{tid}: delta={vdef:.3f} m | E_lost={e_vals.mean():.2f} +/- {e_vals.std(ddof=1):.2f} J (n={len(vals)})")

    d = np.array(deltas, dtype=float)
    y = np.array(means, dtype=float)
    sd = np.array(sds, dtype=float)
    order = np.argsort(d)
    d, y, sd = d[order], y[order], sd[order]

    slope, intercept = np.polyfit(d, y, 1)
    y_hat = slope * d + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    rmse = float(np.sqrt(np.mean((y - y_hat) ** 2)))
    n = len(d)
    s_err = float(np.sqrt(ss_res / (n - 2)))
    t_crit = float(stats.t.ppf(0.975, n - 2))
    beta = 2.0 * slope / (MASS_KG * G_ACCEL)

    print(f"OLS fit: E_lost(delta) = {slope:.2f} * delta + {intercept:.2f} J | R^2 = {r2:.4f} | RMSE = {rmse:.2f} J | beta = {beta:.3f}")

    xg = np.linspace(0.012, 0.041, 200)
    yg = slope * xg + intercept
    d_mean = float(d.mean())
    sxx = float(np.sum((d - d_mean) ** 2))
    ci = t_crit * s_err * np.sqrt(1.0 / n + ((xg - d_mean) ** 2) / sxx)

    return dict(d=d, y=y, sd=sd, xg=xg, yg=yg, ci=ci, slope=slope, intercept=intercept, r2=r2, rmse=rmse, n=n)


def build_figure(data, dpi):
    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig = plt.figure(figsize=(WIDTH_PX / GIF_DPI, HEIGHT_PX / GIF_DPI), dpi=dpi, facecolor="white")
    ax = fig.add_axes([0.115, 0.145, 0.84, 0.705], facecolor="white")
    fig.suptitle("Energy Loss per Revolution vs. Tire Deformation", fontsize=24.0, fontweight="bold", y=0.94)
    fig.text(0.012, 0.015, "Code and Graphs by Smyan Reddy", fontsize=10.5, color="#444444", ha="left", va="bottom")

    ax.set_xlim(0.011, 0.042)
    ax.set_xticks([0.015, 0.020, 0.025, 0.030, 0.035, 0.040])
    ax.set_ylim(0.0, 82.0)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.tick_params(labelsize=11.5)
    ax.set_xlabel("Tire deformation (m)", fontsize=13.5, labelpad=7)
    ax.set_ylabel("Energy loss per revolution (J)", fontsize=13.5, labelpad=8)
    ax.grid(color="#E5E7EB", lw=0.8, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")

    eq_text = (
        rf"$E_{{\mathrm{{lost}}}}(\delta) = {data['slope']:.1f}\,\delta + {data['intercept']:.2f}\ \mathrm{{J}}$" + "\n"
        rf"$R^2 = {data['r2']:.3f}$,  RMSE $= {data['rmse']:.2f}$ J,  $n = {data['n']}$ conditions"
    )
    ax.text(
        0.04, 0.93, eq_text, transform=ax.transAxes,
        ha="left", va="top", fontsize=11.5, color="#1F2937",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#D1D5DB", linewidth=0.9, alpha=0.95),
        zorder=6,
    )

    return fig, ax


def draw_frame(ax, data, frac):
    arts = []
    xg, yg, ci = data["xg"], data["yg"], data["ci"]
    x_cut = 0.011 + (0.042 - 0.011) * frac if frac < 1.0 else None

    if x_cut is not None:
        mg = xg <= x_cut + 1e-9
        md = data["d"] <= x_cut + 1e-9
        xg_d, yg_d, ci_d = xg[mg], yg[mg], ci[mg]
        d_d, y_d, sd_d = data["d"][md], data["y"][md], data["sd"][md]
    else:
        xg_d, yg_d, ci_d = xg, yg, ci
        d_d, y_d, sd_d = data["d"], data["y"], data["sd"]

    if len(xg_d) >= 2:
        band = ax.fill_between(xg_d, yg_d - ci_d, yg_d + ci_d, color=C_FIT, alpha=0.14,
                               edgecolor="none", label="95% confidence band", zorder=2)
        ln, = ax.plot(xg_d, yg_d, color=C_FIT, lw=2.5, label="Linear fit", zorder=3)
        arts.extend([band, ln])

    if len(d_d) > 0:
        eb = ax.errorbar(
            d_d, y_d, yerr=sd_d, fmt="o", color=C_DATA, ecolor=C_DATA,
            mfc="white", mec=C_DATA, ms=7.8, mew=1.8, elinewidth=1.6,
            capsize=4.0, label="Measured (mean +/- standard deviation)", zorder=4,
        )
        arts.append(eb)

    if frac >= 0.999:
        leg = ax.legend(loc="lower right", frameon=True, facecolor="white",
                        edgecolor="#E5E7EB", fontsize=10.5)
        arts.append(leg)

    return arts


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()

    # Crisp static PNG preview in scratch/
    fig_p, ax_p = build_figure(data, PNG_DPI)
    draw_frame(ax_p, data, 1.0)
    fig_p.savefig(OUT_PNG, dpi=PNG_DPI, facecolor="white")
    plt.close(fig_p)
    print(f"wrote preview {OUT_PNG}")

    # Standardized 2D sweep GIF (1024x576 exact 16:9, 60 frames, 6.04 s, play-once)
    fig_g, ax_g = build_figure(data, GIF_DPI)
    frames, durations = [], []
    for k in range(N_SWEEP):
        frac = 1.0 if k == N_SWEEP - 1 else k / float(N_SWEEP - 1)
        temps = draw_frame(ax_g, data, frac)
        fig_g.canvas.draw()
        buf = fig_g.canvas.buffer_rgba()
        img = Image.frombuffer("RGBA", (WIDTH_PX, HEIGHT_PX), buf, "raw", "RGBA", 0, 1).convert("RGB")
        frames.append(img.quantize(colors=GIF_COLORS, method=Image.Quantize.MEDIANCUT))
        durations.append(DURATION_MS if k < N_SWEEP - 1 else FINAL_HOLD_MS)
        for a in temps:
            a.remove()
    plt.close(fig_g)

    frames[0].save(OUT_GIF, save_all=True, append_images=frames[1:], duration=durations, optimize=True)
    sz = OUT_GIF.stat().st_size / (1024 * 1024)
    print(f"wrote {OUT_GIF.name} | size=({WIDTH_PX}, {HEIGHT_PX}), frames={len(frames)}, dur={sum(durations)/1000:.2f} s, size={sz:.2f} MB")


if __name__ == "__main__":
    main()
