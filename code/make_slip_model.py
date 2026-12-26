"""
Single-panel Model for Energy Loss Due to Slip vs. Average Slip Ratio (65 trials):
  figures/friction_on_a_roll/fig5_slip_model.gif

Reads:
  data/friction_on_a_roll/raw_braking_points.csv (m = 84.69 kg, r = 0.33 m)

Computes per-trial trapezoidal slip energy loss:
  v_slip(t) = max(0, (w_back - w_front) * r)
  E_exact   = int m * a(t) * v_slip(t) dt
  s_mean    = mean(max(0, slip))

Standardized HD 1280x720 (exact 16:9) play-once progressive sweep GIF matching
fig1-fig4 (100 frames, 10.72 s, bold title, bottom-left author credit, 0 PNGs).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))
sys.path.insert(0, str(HERE))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pubstyle as ps

from animate_all_2d import make_2d_sweep_gif

DATA = HERE.parent / "data" / "friction_on_a_roll"
FIGS = HERE.parent / "figures" / "friction_on_a_roll"
FIGS.mkdir(parents=True, exist_ok=True)

MASS_KG = 84.69
R_WHEEL = 0.33


def ols_line(x, y):
    sl, ic = np.polyfit(x, y, 1)
    r2 = 1.0 - float(np.sum((y - (sl * x + ic)) ** 2)) / float(np.sum((y - y.mean()) ** 2))
    return sl, ic, r2


def main():
    df = pd.read_csv(DATA / "raw_braking_points.csv")
    rows = []
    for (kind, cond, tid), g in df.groupby(["kind", "condition", "trial_id"]):
        g = g.sort_values("t")
        t = g["t"].to_numpy(dtype=float)
        wf = g["w_front"].to_numpy(dtype=float)
        wb = g["w_back"].to_numpy(dtype=float)
        s = np.maximum(0.0, g["slip"].to_numpy(dtype=float))
        a = g["accel"].to_numpy(dtype=float)
        if len(t) < 5:
            continue
        v_slip = np.maximum(0.0, (wb - wf) * R_WHEEL)
        E_exact = float(np.trapezoid(MASS_KG * a * v_slip, t))
        s_mean = float(np.mean(s))
        rows.append(dict(kind=kind, condition=cond, trial_id=tid, s_mean=s_mean, E=E_exact))

    res = pd.DataFrame(rows)
    pr = res[res["kind"] == "pressure"]
    sf = res[res["kind"] == "surface"]
    sp = res[res["kind"] == "speed"]
    sl_all, ic_all, r2_all = ols_line(res["s_mean"].to_numpy(), res["E"].to_numpy())
    sl_pr, ic_pr, r2_pr = ols_line(pr["s_mean"].to_numpy(), pr["E"].to_numpy())
    sl_sf, ic_sf, r2_sf = ols_line(sf["s_mean"].to_numpy(), sf["E"].to_numpy())
    sl_sp, ic_sp, r2_sp = ols_line(sp["s_mean"].to_numpy(), sp["E"].to_numpy())

    print(f"n={len(res)} trials")
    print(f"  All 65 OLS:    E = {sl_all:.2f} * s_bar + ({ic_all:.2f}) [J], R^2 = {r2_all:.4f}")
    print(f"  Pressure (28): E = {sl_pr:.2f} * s_bar + ({ic_pr:.2f}) [J], R^2 = {r2_pr:.4f}")
    print(f"  Surface (24):  E = {sl_sf:.2f} * s_bar + ({ic_sf:.2f}) [J], R^2 = {r2_sf:.4f}")
    print(f"  Speed (13):    E = {sl_sp:.2f} * s_bar + ({ic_sp:.2f}) [J], R^2 = {r2_sp:.4f}")

    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig, axes = ps.subplots(1, 1, width_mm=240, height_mm=135)
    ax = axes[0]
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.095, right=0.97, bottom=0.145, top=0.77)
    fig.suptitle("Model for Energy Loss Due to Slip", fontsize=20.0, fontweight="bold", y=0.955)
    fig.text(0.015, 0.018, "Code and Graphs by Smyan Reddy", fontsize=10.0, color="#444444", ha="left", va="bottom")

    styles = [
        ("pressure", "Pressure (n=28)", "#0072B2", "o"),
        ("surface",  "Surface (n=24)",  "#009E73", "s"),
        ("speed",    "Speed (n=13)",    "#D55E00", "^"),
    ]

    xg_all = np.linspace(0.0, 0.145, 100)
    xg_pr = np.linspace(0.0, float(pr["s_mean"].max()) + 0.005, 100)
    xg_sf = np.linspace(0.0, float(sf["s_mean"].max()) + 0.005, 100)
    xg_sp = np.linspace(float(sp["s_mean"].min()) - 0.005, float(sp["s_mean"].max()) + 0.005, 100)

    ax.plot(xg_all, sl_all * xg_all + ic_all, color="#000000", ls=":", lw=1.9, zorder=2, label=f"All fit ($R^2={r2_all:.2f}$)")
    ax.plot(xg_pr, sl_pr * xg_pr + ic_pr, color="#0072B2", ls="--", lw=2.1, zorder=2, label=f"Pressure ($R^2={r2_pr:.2f}$)")
    ax.plot(xg_sf, sl_sf * xg_sf + ic_sf, color="#009E73", ls="--", lw=2.1, zorder=2, label=f"Surface ($R^2={r2_sf:.2f}$)")
    ax.plot(xg_sp, sl_sp * xg_sp + ic_sp, color="#D55E00", ls="--", lw=2.1, zorder=2, label=f"Speed ($R^2={r2_sp:.2f}$)")

    for kind, lbl, col, mk in styles:
        sub = res[res["kind"] == kind]
        ax.scatter(sub["s_mean"], sub["E"], s=52, marker=mk, facecolors="white", edgecolors=col, linewidths=1.6, zorder=3, label=lbl)

    ax.set_xlim(-0.005, 0.155)
    ax.set_xticks([0.00, 0.03, 0.06, 0.09, 0.12, 0.15])
    ax.set_ylim(-1.0, 26.0)
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.tick_params(axis="both", labelsize=11.0)
    ax.set_xlabel(r"Average slip ratio ($\bar{s}$)", fontsize=12.5)
    ax.set_ylabel("Slip energy loss (J)", fontsize=12.5)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=4, columnspacing=1.0, handlelength=1.6,
        fontsize=10.2, frameon=False,
    )

    problems = ps.audit(fig)
    png_path = FIGS / "fig5_slip_model.png"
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
