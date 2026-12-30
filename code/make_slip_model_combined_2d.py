"""
Combined single-panel 2D Model for Energy Loss Due to Slip (all 65 trials)
with light 2D elliptical uncertainty bands:
  figures/friction_on_a_roll/fig5b_slip_model_combined_2d.gif

Leaves fig5_slip_model_3d.gif and appendix/fig5_slip_model_2d.gif intact.
Deletes temporary PNG immediately (0 PNGs left in repo).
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
import numpy as np
import pubstyle as ps

from animate_all_2d import make_2d_sweep_gif
from make_slip_model import FIGS, SIGMA_S_MEAN, load_trials
from uncertainty_bands import draw_2d_uncertainty_band, standard_legend_handles

PREVIEW_DIR = Path("/Users/smyan/.gemini/antigravity/brain/9ca8046d-a043-4e4c-987a-606b19be2e7a/scratch")

GROUPS = [
    dict(kind="pressure", label="Pressure", color="#0072B2", marker="o"),
    dict(kind="surface",  label="Surface",  color="#009E73", marker="s"),
    dict(kind="speed",    label="Speed",    color="#D55E00", marker="^"),
]


def ols_line(x, y):
    sl, ic = np.polyfit(x, y, 1)
    y_hat = sl * x + ic
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    rmse = float(np.sqrt(ss_res / len(y)))
    return sl, ic, r2, rmse


def style_journal_2d(ax):
    ax.grid(False)
    ax.tick_params(axis="both", which="both", direction="in", top=True, right=True,
                   length=5.0, width=1.05, labelsize=11.2, colors="#111111")
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#111111")
        ax.spines[sp].set_linewidth(1.1)


def main():
    res, _ = load_trials()
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig, axes = ps.subplots(1, 1, width_mm=240, height_mm=135)
    ax = axes[0]
    style_journal_2d(ax)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.095, right=0.97, bottom=0.145, top=0.72)
    fig.suptitle("Model for Energy Loss Due to Slip", fontsize=20.0, fontweight="bold", y=0.96)
    fig.legend(
        handles=standard_legend_handles(),
        loc="upper center", bbox_to_anchor=(0.53, 0.895),
        ncol=3, columnspacing=2.2, handlelength=2.2, fontsize=10.6, frameon=False,
    )
    fig.text(0.015, 0.018, "Code and Graphs by Smyan Reddy", fontsize=10.0, color="#444444", ha="left", va="bottom")

    # Overall fit (all 65 trials)
    x_all = res["s_mean"].to_numpy(dtype=float)
    y_all = res["E"].to_numpy(dtype=float)
    sl_a, ic_a, r2_a, rmse_a = ols_line(x_all, y_all)
    xg_a = np.linspace(max(0.0, float(x_all.min()) - 0.002), float(x_all.max()) + 0.004, 150)
    yg_a = sl_a * xg_a + ic_a
    draw_2d_uncertainty_band(ax, xg_a, yg_a, SIGMA_S_MEAN, rmse_a, "#555555", alpha=0.06, y_min=0.0, zorder=1.2)
    ax.plot(xg_a, yg_a, color="#111111", ls=":", lw=2.0, zorder=2.0)
    print(f"All (n={len(x_all)}): E = {sl_a:.2f} * s_mean + ({ic_a:.2f}) | R^2 = {r2_a:.4f} | RMSE = {rmse_a:.2f} J")

    row2_handles = [
        mlines.Line2D([], [], color="#111111", ls=":", lw=2.0, label=rf"All fit ($R^2={r2_a:.2f}$)"),
    ]

    for g in GROUPS:
        sub = res[res["kind"] == g["kind"]]
        xs = sub["s_mean"].to_numpy(dtype=float)
        ys = sub["E"].to_numpy(dtype=float)
        sl, ic, r2, rmse = ols_line(xs, ys)
        xg = np.linspace(max(0.0, float(xs.min()) - 0.002), float(xs.max()) + 0.004, 120)
        yg = sl * xg + ic
        draw_2d_uncertainty_band(ax, xg, yg, SIGMA_S_MEAN, rmse, g["color"], alpha=0.075, y_min=0.0, zorder=1.5)
        ax.plot(xg, yg, color=g["color"], ls="--", lw=2.1, zorder=2.2)
        ax.scatter(
            xs, ys, s=48, marker=g["marker"],
            facecolors="white", edgecolors=g["color"], linewidths=1.5, zorder=3.0,
        )
        print(f"{g['label']:8s} (n={len(xs):2d}): E = {sl:.2f} * s_mean + ({ic:.2f}) | R^2 = {r2:.4f} | RMSE = {rmse:.2f} J")
        row2_handles.append(
            mlines.Line2D(
                [], [], color=g["color"], ls="--", lw=2.1,
                marker=g["marker"], mfc="white", mec=g["color"],
                ms=5.8, mew=1.4, label=rf"{g['label']} (n={len(xs)}, $R^2={r2:.2f}$)",
            )
        )

    ax.set_xlim(-0.005, 0.172)
    ax.set_xticks([0.00, 0.04, 0.08, 0.12, 0.16])
    ax.set_ylim(-1.0, 29.0)
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.set_xlabel(r"Average slip ratio ($\bar{s}$)", fontsize=13.0)
    ax.set_ylabel("Slip energy loss (J)", fontsize=13.0)
    ax.legend(
        handles=row2_handles,
        loc="lower center", bbox_to_anchor=(0.5, 1.02),
        ncol=4, columnspacing=1.0, handlelength=1.6,
        fontsize=10.0, frameon=False,
    )

    problems = ps.audit(fig)
    preview_path = PREVIEW_DIR / "preview_fig5b_slip_model_combined_2d.png"
    png_path = FIGS / "fig5b_slip_model_combined_2d.png"
    fig.savefig(preview_path, dpi=150, facecolor="white")
    fig.savefig(png_path, dpi=200, facecolor="white")
    print(f"wrote {png_path.name} (temp) | audit issues: {len(problems)}")
    for prob in problems:
        print("  AUDIT:", prob)
    if problems:
        png_path.unlink(missing_ok=True)
        sys.exit(1)

    make_2d_sweep_gif(png_path)
    png_path.unlink()


if __name__ == "__main__":
    main()
