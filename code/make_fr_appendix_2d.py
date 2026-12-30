"""
2D Appendix versions (1280x720 exact 16:9, standardized 60-frame / 6.04 s sweep GIFs)
with 2D elliptical uncertainty bands for all 3 3D Friction On a Roll graphs:
  1. figures/friction_on_a_roll/appendix/fig2_braking_friction_2d.gif
  2. figures/friction_on_a_roll/appendix/fig3_deformation_dual_axis_2d.gif
  3. figures/friction_on_a_roll/appendix/fig5_slip_model_2d.gif

Deletes temporary PNGs immediately (0 PNGs left in repo).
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
from make_combined_braking_3d import prepare_panels
from make_combined_deformation_work_3d import COLOR_AA, COLOR_W, SIGMA_D, SIGMA_P, load_combined_data
from make_slip_model import PRESSURES, SIGMA_S_MEAN, SPEEDS, SURFACES, load_trials
from uncertainty_bands import draw_2d_uncertainty_band, standard_legend_handles

APPENDIX_DIR = HERE.parent / "figures" / "friction_on_a_roll" / "appendix"
APPENDIX_DIR.mkdir(parents=True, exist_ok=True)


def ols_line(x, y):
    sl, ic = np.polyfit(x, y, 1)
    y_hat = sl * x + ic
    r2 = 1.0 - float(np.sum((y - y_hat) ** 2)) / float(np.sum((y - y.mean()) ** 2))
    rmse = float(np.sqrt(np.mean((y - y_hat) ** 2)))
    return sl, ic, r2, rmse


def setup_rc():
    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"


def style_journal_2d(ax):
    ax.grid(False)
    ax.tick_params(axis="both", which="both", direction="in", top=True, right=True,
                   length=5.0, width=1.05, labelsize=11.0, colors="#111111")
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#111111")
        ax.spines[sp].set_linewidth(1.1)


def finalize_gif(fig, stem):
    problems = ps.audit(fig)
    png_path = APPENDIX_DIR / f"{stem}.png"
    fig.savefig(png_path, dpi=200, facecolor="white")
    print(f"wrote {png_path.name} (temp) | audit issues: {len(problems)}")
    for prob in problems:
        print("  AUDIT:", prob)
    if problems:
        png_path.unlink(missing_ok=True)
        sys.exit(1)
    make_2d_sweep_gif(png_path)
    png_path.unlink()


def make_fig2_braking_2d():
    setup_rc()
    specs = prepare_panels()
    fig, axes = ps.subplots(1, 3, width_mm=320, height_mm=180, sharey=True)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.068, right=0.985, bottom=0.135, top=0.69, wspace=0.10)
    fig.suptitle("Braking Friction: Linear Acceleration vs. Slip Ratio (2D)", fontsize=21.0, fontweight="bold", y=0.965)
    fig.legend(
        handles=standard_legend_handles(),
        loc="upper center", bbox_to_anchor=(0.51, 0.905),
        ncol=3, columnspacing=2.2, handlelength=2.2, fontsize=11.0, frameon=False,
    )
    fig.text(0.012, 0.015, "Code and Graphs by Smyan Reddy", fontsize=10.5, color="#444444", ha="left", va="bottom")

    for idx, (ax, sp) in enumerate(zip(axes, specs)):
        style_journal_2d(ax)
        handles = []
        for it, sr in zip(sp["items"], sp["series"]):
            col, mk = sr["color"], sr["marker"]
            draw_2d_uncertainty_band(ax, sr["sg"], sr["zg"], sr["sig_s"], sr["sig_a"], col, alpha=0.045, y_min=0.0)
            ax.plot(sr["sg"], sr["zg"], color=col, lw=2.0, zorder=2)
            ax.plot(
                sr["s_b"], sr["a_b"], linestyle="none", marker=mk,
                mfc="white", mec=col, ms=4.8, mew=1.2, zorder=3,
            )
            lbl = it["tick"] if sp["kind"] == "surface" else (f"{it['tick']} rad/s" if sp["kind"] == "speed" else f"{it['tick']} psi")
            handles.append(
                mlines.Line2D([], [], color=col, lw=2.0, marker=mk, mfc="white", mec=col, ms=4.8, mew=1.2, label=lbl)
            )
        ax.set_xlim(*sp["xlim"])
        ax.set_xticks(sp["xticks"])
        ax.set_ylim(0, 4.2)
        ax.set_yticks([0, 1, 2, 3, 4])
        ax.set_xlabel("Slip ratio", fontsize=12.5)
        if idx == 0:
            ax.set_ylabel(r"Linear acceleration ($m\,s^{-2}$)", fontsize=12.5)
        leg = ax.legend(
            handles=handles, title=sp["title"], title_fontsize=13.5,
            loc="lower center", bbox_to_anchor=(0.5, 1.02),
            ncol=3, columnspacing=0.7, handlelength=1.2,
            fontsize=10.0, frameon=False,
        )
        leg.get_title().set_fontweight("bold")

    finalize_gif(fig, "fig2_braking_friction_2d")


def make_fig3_deformation_2d():
    setup_rc()
    data = load_combined_data()
    xp, yd = data["xp"], data["yd"]
    za, zasd = data["za"], data["zasd"]
    zw, zwsd = data["zw"], data["zwsd"]
    pg, dg, ag, wg = data["pg"], data["dg"], data["ag"], data["wg"]
    rmse_a, rmse_w = data["rmse_a"], data["rmse_w"]

    fig, axes = ps.subplots(1, 2, width_mm=320, height_mm=180, sharey=False)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.075, right=0.915, bottom=0.135, top=0.72, wspace=0.22)
    fig.suptitle("Angular Acceleration & Work vs. Deformation & Pressure (2D)", fontsize=20.0, fontweight="bold", y=0.965)
    fig.legend(
        handles=standard_legend_handles(),
        loc="upper center", bbox_to_anchor=(0.50, 0.905),
        ncol=3, columnspacing=2.2, handlelength=2.2, fontsize=11.0, frameon=False,
    )
    fig.text(0.012, 0.015, "Code and Graphs by Smyan Reddy", fontsize=10.5, color="#444444", ha="left", va="bottom")

    # Left: Deformation vs. Pressure
    ax = axes[0]
    style_journal_2d(ax)
    d_interp = np.interp(xp, pg, dg)
    rmse_d = float(np.sqrt(np.mean((yd - d_interp) ** 2)))
    draw_2d_uncertainty_band(ax, pg, dg, SIGMA_P, max(rmse_d, SIGMA_D), "#0072B2", alpha=0.08, y_min=0.0)
    ax.plot(pg, dg, color="#000000", ls="-", lw=2.1, zorder=2)
    ax.plot(xp, yd, linestyle="none", marker="o", mfc="white", mec="#0072B2", ms=7.0, mew=1.7, zorder=3)
    ax.set_xlim(-0.5, 25.5)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_ylim(0.010, 0.042)
    ax.set_yticks([0.01, 0.02, 0.03, 0.04])
    ax.set_xlabel("Tire pressure (psi)", fontsize=12.5)
    ax.set_ylabel(r"Tire deformation ($m$)", fontsize=12.5)
    ax.set_title("Deformation vs. Pressure", fontsize=13.0, fontweight="bold", pad=10)

    # Right: Dual y-axis
    ax1 = axes[1]
    ax2 = ax1.twinx()
    style_journal_2d(ax1)
    ax2.grid(False)

    order = np.argsort(dg)
    dg_s, ag_s, wg_s = dg[order], ag[order], wg[order]

    draw_2d_uncertainty_band(ax1, dg_s, ag_s, SIGMA_D, rmse_a, COLOR_AA, alpha=0.075, y_min=0.0)
    ax1.plot(dg_s, ag_s, color=COLOR_AA, lw=2.2, zorder=2)
    ax1.errorbar(
        yd, za, yerr=zasd, fmt="o", color=COLOR_AA, ecolor=COLOR_AA,
        mfc="white", mec=COLOR_AA, ms=6.8, mew=1.6, elinewidth=1.5, capsize=3.2, zorder=3,
    )
    draw_2d_uncertainty_band(ax2, dg_s, wg_s, SIGMA_D, rmse_w, COLOR_W, alpha=0.075, y_min=0.0)
    ax2.plot(dg_s, wg_s, color=COLOR_W, lw=2.2, zorder=2)
    ax2.errorbar(
        yd, zw, yerr=zwsd, fmt="s", color=COLOR_W, ecolor=COLOR_W,
        mfc="white", mec=COLOR_W, ms=6.4, mew=1.6, elinewidth=1.5, capsize=3.2, zorder=3,
    )

    ax1.set_xlim(0.0085, 0.042)
    ax1.set_xticks([0.01, 0.02, 0.03, 0.04])
    ax1.set_ylim(0.0, 1.65)
    ax1.set_yticks([0.0, 0.4, 0.8, 1.2, 1.6])
    ax1.tick_params(axis="y", colors=COLOR_AA)
    ax1.set_xlabel(r"Tire deformation ($m$)", fontsize=12.5)
    ax1.set_ylabel(r"Angular acceleration ($rad\,s^{-2}$)", fontsize=12.5, color=COLOR_AA)

    ax2.set_ylim(0.0, 330.0)
    ax2.set_yticks([0, 80, 160, 240, 320])
    ax2.tick_params(axis="y", which="both", direction="in", length=5.0, width=1.05, labelsize=11.0, colors=COLOR_W)
    ax2.set_ylabel("Work against motion (J)", fontsize=12.5, color=COLOR_W)

    for sp_name in ("top", "bottom", "left", "right"):
        ax1.spines[sp_name].set_visible(True)
        ax1.spines[sp_name].set_color("#111111")
        ax2.spines[sp_name].set_visible(True)
        ax2.spines[sp_name].set_color("#111111")

    handles = [
        mlines.Line2D([], [], color=COLOR_AA, lw=2.2, marker="o", mfc="white", mec=COLOR_AA, ms=6.4, mew=1.6, label="Angular acceleration"),
        mlines.Line2D([], [], color=COLOR_W, lw=2.2, marker="s", mfc="white", mec=COLOR_W, ms=6.0, mew=1.6, label="Work against motion"),
    ]
    leg2 = ax1.legend(
        handles=handles, title="Loss Metrics vs. Deformation", title_fontsize=13.0,
        loc="lower center", bbox_to_anchor=(0.5, 1.02),
        ncol=2, columnspacing=1.0, handlelength=1.6,
        fontsize=10.2, frameon=False,
    )
    leg2.get_title().set_fontweight("bold")

    finalize_gif(fig, "fig3_deformation_dual_axis_2d")


def make_fig5_slip_model_2d():
    setup_rc()
    res, _ = load_trials()
    fig, axes = ps.subplots(1, 3, width_mm=320, height_mm=180, sharey=True)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.068, right=0.985, bottom=0.135, top=0.69, wspace=0.10)
    fig.suptitle("Model for Energy Loss Due to Slip (2D)", fontsize=21.5, fontweight="bold", y=0.965)
    fig.legend(
        handles=standard_legend_handles(patch_color="#555555", line_color="#222222", marker_color="#333333"),
        loc="upper center", bbox_to_anchor=(0.51, 0.905),
        ncol=3, columnspacing=2.2, handlelength=2.2, fontsize=11.0, frameon=False,
    )
    fig.text(0.012, 0.015, "Code and Graphs by Smyan Reddy", fontsize=10.5, color="#444444", ha="left", va="bottom")

    panel_specs = [
        dict(title="Speed", kind="speed", items=SPEEDS, xlim=(-0.005, 0.17), xticks=[0.00, 0.05, 0.10, 0.15]),
        dict(title="Surface", kind="surface", items=SURFACES, xlim=(-0.005, 0.105), xticks=[0.00, 0.05, 0.10]),
        dict(title="Pressure", kind="pressure", items=PRESSURES, xlim=(-0.003, 0.070), xticks=[0.00, 0.02, 0.04, 0.06]),
    ]

    for idx, (ax, sp) in enumerate(zip(axes, panel_specs)):
        style_journal_2d(ax)
        sub_all = res[res["kind"] == sp["kind"]]
        x_all = sub_all["s_mean"].to_numpy(dtype=float)
        y_all = sub_all["E"].to_numpy(dtype=float)
        sl, ic, r2, rmse = ols_line(x_all, y_all)
        xg = np.linspace(max(0.0, float(x_all.min()) - 0.002), float(x_all.max()) + 0.003, 100)
        yg = sl * xg + ic
        draw_2d_uncertainty_band(ax, xg, yg, SIGMA_S_MEAN, rmse, "#555555", alpha=0.075, y_min=0.0)
        ax.plot(xg, yg, color="#000000", ls="-", lw=2.0, zorder=2)

        handles = []
        for it in sp["items"]:
            sub = sub_all[sub_all["condition"] == it["cond"]]
            if len(sub) == 0:
                continue
            col, mk = it["color"], it["marker"]
            ax.scatter(
                sub["s_mean"], sub["E"], s=46, marker=mk,
                facecolors="white", edgecolors=col, linewidths=1.5, zorder=3,
            )
            lbl = it["name"] if sp["kind"] == "surface" else it["cond"]
            handles.append(
                mlines.Line2D([], [], color=col, ls="none", marker=mk, mfc="white", mec=col, ms=5.0, mew=1.3, label=lbl)
            )

        ax.set_xlim(*sp["xlim"])
        ax.set_xticks(sp["xticks"])
        ax.set_ylim(-1.0, 22.0)
        ax.set_yticks([0, 5, 10, 15, 20])
        ax.set_xlabel(r"Average slip ratio ($\bar{s}$)", fontsize=12.5)
        if idx == 0:
            ax.set_ylabel("Slip energy loss (J)", fontsize=12.5)
        leg = ax.legend(
            handles=handles, title=sp["title"], title_fontsize=13.5,
            loc="lower center", bbox_to_anchor=(0.5, 1.02),
            ncol=3, columnspacing=0.65, handlelength=1.2,
            fontsize=10.0, frameon=False,
        )
        leg.get_title().set_fontweight("bold")

    finalize_gif(fig, "fig5_slip_model_2d")


def main():
    make_fig2_braking_2d()
    make_fig3_deformation_2d()
    make_fig5_slip_model_2d()


if __name__ == "__main__":
    main()
