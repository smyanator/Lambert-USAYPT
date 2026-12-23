"""
Rolling Friction: Rigid vs. Deformable Surfaces figure:
  figures/friction_on_a_roll/fig19_rolling_regimes.png

Reads data/friction_on_a_roll/Linear Regression.xlsx (sheet "Surface Testing")
and data/friction_on_a_roll/measured_surface_mu.csv.
Follows /pro-figures (pubstyle "poster", 180 x 130 mm, 300 dpi PNG only,
italic Computer Modern math font).
"""
import re
import sys
from pathlib import Path

SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import numpy as np
import openpyxl
import pandas as pd
import pubstyle as ps

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "friction_on_a_roll"
FIGS = HERE.parent / "figures" / "friction_on_a_roll"
FIGS.mkdir(parents=True, exist_ok=True)


def main():
    wb = openpyxl.load_workbook(DATA / "Linear Regression.xlsx", data_only=True)
    ws = wb["Surface Testing"]
    mu_lookup = pd.read_csv(DATA / "measured_surface_mu.csv").set_index("surface")

    surface_map = {
        1: dict(name="Classroom", mu_key="Classroom floor",   color="#CC79A7", marker="D", regime="Rigid"),
        2: dict(name="Concrete",  mu_key="Concrete sidewalk", color="#E69F00", marker="s", regime="Rigid"),
        3: dict(name="Hallway",   mu_key="School hallway",    color="#D55E00", marker="v", regime="Rigid"),
        4: dict(name="Grass",     mu_key="Grass",             color="#0072B2", marker="o", regime="Deformable"),
        5: dict(name="Turf",      mu_key="Turf",              color="#009E73", marker="^", regime="Deformable"),
        6: dict(name="Gravel",    mu_key="Gravel/Asphalt",    color="#000000", marker="P", regime="Deformable"),
    }

    pattern = re.compile(r"^SC(\d+)T(\d+)$")
    groups = {}
    for row in ws.iter_rows(min_row=2, max_col=2, values_only=True):
        label, val = row
        if isinstance(label, str):
            m = pattern.match(label.strip())
            if m and isinstance(val, (int, float)) and np.isfinite(val):
                groups.setdefault(int(m.group(1)), []).append(float(val))

    rows = []
    for gid, meta in surface_map.items():
        vals = np.array(groups[gid], dtype=float)
        rows.append(dict(
            name=meta["name"], color=meta["color"], marker=meta["marker"], regime=meta["regime"],
            mu_k=float(mu_lookup.loc[meta["mu_key"], "mu_k_mean"]),
            mean=float(vals.mean()), sd=float(vals.std(ddof=1)),
        ))
    rows.sort(key=lambda r: r["mu_k"])

    rigid_vals = [r["mean"] for r in rows if r["regime"] == "Rigid"]
    deform_vals = [r["mean"] for r in rows if r["regime"] == "Deformable"]
    rigid_mean, rigid_sd = float(np.mean(rigid_vals)), float(np.std(rigid_vals, ddof=1))
    deform_mean, deform_sd = float(np.mean(deform_vals)), float(np.std(deform_vals, ddof=1))
    print(f"Rigid mean:      {rigid_mean:.2f} ± {rigid_sd:.2f} deg/s^2 (Hallway, Classroom, Concrete)")
    print(f"Deformable mean: {deform_mean:.2f} ± {deform_sd:.2f} deg/s^2 (Grass, Turf, Gravel)")

    ps.apply_style("poster")
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig, axes = ps.subplots(1, 1, width_mm=180, height_mm=130)
    ax = axes[0]

    ax.axhspan(10.0, 21.5, color="#0072B2", alpha=0.09, zorder=0)
    ax.axhline(rigid_mean, color="#0072B2", ls="--", lw=1.6, zorder=1)
    ax.axhspan(49.5, 92.5, color="#D55E00", alpha=0.09, zorder=0)
    ax.axhline(deform_mean, color="#D55E00", ls="--", lw=1.6, zorder=1)

    for r in rows:
        ax.errorbar(
            r["mu_k"], r["mean"], yerr=r["sd"],
            fmt=r["marker"], color=r["color"], ecolor=r["color"],
            mfc="white", mec=r["color"], ms=6.6, mew=1.5,
            elinewidth=1.5, capsize=3.5, label=r["name"], zorder=3,
        )

    ax.set_xlim(0.38, 0.82)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel(r"Kinetic friction coefficient ($\mu_k$)")
    ax.set_ylabel(r"Angular acceleration ($^\circ\,s^{-2}$)")

    handles, _ = ax.get_legend_handles_labels()
    handles.extend([
        mlines.Line2D([], [], color="#0072B2", ls="--", lw=1.8, label=f"Rigid mean ({rigid_mean:.1f})"),
        mlines.Line2D([], [], color="#D55E00", ls="--", lw=1.8, label=f"Deform. mean ({deform_mean:.1f})"),
    ])
    ax.legend(
        handles=handles,
        title="Rolling Friction: Rigid vs. Deformable Surfaces",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=3, columnspacing=1.0, handlelength=1.6,
        fontsize=10.0, title_fontsize=12.0, frameon=False,
    )

    problems = ps.audit(fig)
    paths = ps.save(fig, FIGS / "fig19_rolling_regimes", formats=("png",))
    print(f"wrote {', '.join(p.name for p in paths)} | audit issues: {len(problems)}")
    for p in problems:
        print("  AUDIT:", p)
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
