"""
Energy Loss per Revolution vs. Tire Deformation (2D, 16:9) with 2D elliptical
uncertainty band:
  figures/friction_on_a_roll/fig3b_deformation_energy_loss.gif

Reads data/friction_on_a_roll/Tire Deflections.xlsx (sheet "Retest"), computes
per-trial energy loss per wheel revolution:
  E_lost = 2 * pi * m * r_loaded^2 * alpha   (m = 84.69 kg)
across all 8 tire-pressure conditions (T1 through T8).

Standardized 2D animation: 1024x576 exact 16:9, 60 frames, 60 ms/frame,
2500 ms final hold = 6.04 s, play-once, 0 PNGs in repo.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))
sys.path.insert(0, str(HERE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from PIL import Image
import pubstyle as ps

from uncertainty_bands import draw_2d_uncertainty_band, standard_legend_handles

DATA = HERE.parent / "data" / "friction_on_a_roll"
FIGS = HERE.parent / "figures" / "friction_on_a_roll"
PREVIEW_DIR = Path("/Users/smyan/.gemini/antigravity/brain/9ca8046d-a043-4e4c-987a-606b19be2e7a/scratch")
OUT_GIF = FIGS / "fig3b_deformation_energy_loss.gif"
OUT_PNG = PREVIEW_DIR / "preview_fig3b_deformation_energy_loss.png"

MASS_KG = 84.69
G_ACCEL = 9.81
SIGMA_D = 0.001  # m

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
    r2 = 1.0 - float(np.sum((y - y_hat) ** 2)) / float(np.sum((y - y.mean()) ** 2))
    rmse = float(np.sqrt(np.mean((y - y_hat) ** 2)))
    beta = 2.0 * slope / (MASS_KG * G_ACCEL)
    print(f"OLS fit: E_lost(delta) = {slope:.2f} * delta + {intercept:.2f} J | R^2 = {r2:.4f} | RMSE = {rmse:.2f} J | beta = {beta:.3f}")

    xg = np.linspace(0.012, 0.041, 200)
    yg = slope * xg + intercept
    return dict(d=d, y=y, sd=sd, xg=xg, yg=yg, rmse=rmse)


def build_figure(dpi):
    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig = plt.figure(figsize=(WIDTH_PX / GIF_DPI, HEIGHT_PX / GIF_DPI), dpi=dpi, facecolor="white")
    ax = fig.add_axes([0.11, 0.145, 0.845, 0.665], facecolor="white")
    fig.suptitle("Energy Loss per Revolution vs. Tire Deformation", fontsize=24.0, fontweight="bold", y=0.95)
    fig.text(0.012, 0.015, "Code and Graphs by Smyan Reddy", fontsize=10.5, color="#444444", ha="left", va="bottom")

    fig.legend(
        handles=standard_legend_handles(patch_color=C_FIT, line_color=C_FIT, marker_color=C_DATA),
        loc="upper center", bbox_to_anchor=(0.52, 0.885),
        ncol=3, columnspacing=2.2, handlelength=2.2, fontsize=11.5, frameon=False,
    )

    ax.set_xlim(0.011, 0.042)
    ax.set_xticks([0.015, 0.020, 0.025, 0.030, 0.035, 0.040])
    ax.set_ylim(0.0, 82.0)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.tick_params(axis="both", which="both", direction="in", top=True, right=True,
                   length=5.5, width=1.1, labelsize=12.0, pad=6, colors="#111111")
    ax.set_xlabel("Tire deformation (m)", fontsize=14.0, labelpad=8, color="#111111")
    ax.set_ylabel("Energy loss per revolution (J)", fontsize=14.0, labelpad=9, color="#111111")
    ax.grid(False)
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#111111")
        ax.spines[sp].set_linewidth(1.15)

    return fig, ax


def draw_frame(ax, data, frac):
    arts = []
    xg, yg = data["xg"], data["yg"]
    x_cut = 0.011 + (0.042 - 0.011) * frac if frac < 1.0 else None

    if x_cut is not None:
        mg = xg <= x_cut + 1e-9
        md = data["d"] <= x_cut + 1e-9
        xg_d, yg_d = xg[mg], yg[mg]
        d_d, y_d, sd_d = data["d"][md], data["y"][md], data["sd"][md]
    else:
        xg_d, yg_d = xg, yg
        d_d, y_d, sd_d = data["d"], data["y"], data["sd"]

    if len(xg_d) >= 2:
        band = draw_2d_uncertainty_band(ax, xg_d, yg_d, SIGMA_D, data["rmse"], C_FIT, alpha=0.08, y_min=0.0, zorder=1.5)
        if band is not None:
            arts.append(band)
        ln, = ax.plot(xg_d, yg_d, color=C_FIT, lw=2.4, zorder=2)
        arts.append(ln)

    if len(d_d) > 0:
        eb = ax.errorbar(
            d_d, y_d, yerr=sd_d, fmt="o", color=C_DATA, ecolor=C_DATA,
            mfc="white", mec=C_DATA, ms=7.5, mew=1.8, elinewidth=1.6,
            capsize=4.0, zorder=3,
        )
        arts.append(eb)

    return arts


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()

    fig_p, ax_p = build_figure(PNG_DPI)
    draw_frame(ax_p, data, 1.0)
    fig_p.savefig(OUT_PNG, dpi=PNG_DPI, facecolor="white")
    plt.close(fig_p)
    print(f"wrote preview {OUT_PNG}")

    fig_g, ax_g = build_figure(GIF_DPI)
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
