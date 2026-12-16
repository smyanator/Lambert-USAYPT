"""
Step 3: Build the three publication-style figures (Pressure, Speed, Surface)
directly from data/raw_aggregated_means.csv using the updated pro-figures
pubstyle.py helper (CVD-verified Okabe-Ito palette + secondary marker channel
for B/W printability, automated ps.audit() layout check, 300 dpi PNG + PDF).

Outputs:
  figures/fig1_pressure.{png,pdf}
  figures/fig2_speed.{png,pdf}
  figures/fig3_surface.{png,pdf}

Project colour mapping (Okabe-Ito 5-colour subset; cvd.py min dE2000 = 10.9):
  PAL5 = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
  MARKERS = ["o", "s", "^", "D", "v"]
  - Pressure (5 levels): 5 PSI -> #0072B2 (o), 10 PSI -> #E69F00 (s),
                         15 PSI -> #009E73 (^), 20 PSI -> #CC79A7 (D),
                         25 PSI -> #D55E00 (v)
  - Speed (5 levels):    <5 rad/s -> #0072B2 (o), 5-6 rad/s -> #E69F00 (s),
                         6-7 rad/s -> #009E73 (^), 7-7.5 rad/s -> #CC79A7 (D),
                         7.5-8.5 rad/s -> #D55E00 (v)
  - Surface (5 paired levels, ordered by kinetic mu_k, high to low; matches fig4-fig6):
                         Grass (S4, mu_k=0.77)             -> #0072B2 (o)
                         Concrete sidewalk (S2, mu_k=0.77) -> #E69F02/#E69F00 (s)
                         Turf (S5, mu_k=0.61)              -> #009E73 (^)
                         Classroom floor (S3, mu_k=0.58)   -> #CC79A7 (D)
                         School hallway (S1, mu_k=0.45)    -> #D55E00 (v)
"""
import sys
from pathlib import Path

SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))

import matplotlib
matplotlib.use("Agg")
import pandas as pd
import pubstyle as ps

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
FIGS = HERE.parent / "figures"
FIGS.mkdir(exist_ok=True)

# CVD-verified Okabe-Ito 5-colour palette (cvd.py smallest dE2000 = 10.9 across all CVD types)
PAL5 = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
MARKERS = ["o", "s", "^", "D", "v"]

DECEL_LABEL = r"Deceleration (m s$^{-2}$)"
SLIP_LABEL = "Slip ratio"


def build_raw_figure(agg, kind, items, legend_title, stem, xlim, xticks, ymax, yticks, ncol):
    ps.apply_style("poster")
    fig, axes = ps.subplots(1, 1, width_mm=175, height_mm=125)
    ax = axes[0]
    sub = agg[agg["kind"] == kind]

    for it in items:
        d = sub[sub["condition"] == it["cond"]].sort_values("slip")
        if len(d) == 0:
            continue
        min_runs = min(2, int(d["n_total_runs"].iloc[0]))
        d = d[d["n_runs_in_bin"] >= min_runs]
        ax.plot(
            d["slip"], d["accel"],
            color=it["color"], lw=2.0, ls="-",
            marker=it["marker"], ms=4.5, markevery=max(1, len(d) // 6),
            mfc="white", mec=it["color"], mew=1.3,
            label=it["label"],
        )

    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_ylim(0, ymax)
    ax.set_yticks(yticks)
    ax.set_xlabel(SLIP_LABEL)
    ax.set_ylabel(DECEL_LABEL)

    ax.legend(
        title=legend_title,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=ncol,
        columnspacing=1.1,
        handlelength=1.8,
        handletextpad=0.5,
        frameon=False,
    )

    problems = ps.audit(fig)
    paths = ps.save(fig, FIGS / stem, formats=("png", "pdf"))
    print(f"wrote {', '.join(p.name for p in paths)} | audit issues: {len(problems)}")
    for p in problems:
        print("  AUDIT:", p)
    return len(problems)


def main():
    agg = pd.read_csv(DATA / "raw_aggregated_means.csv")
    total_issues = 0

    # 1. Tire pressure (28 paired trials)
    pressure_items = [
        dict(cond="5 PSI",  label="5 PSI (n=5)",  color=PAL5[0], marker=MARKERS[0]),
        dict(cond="10 PSI", label="10 PSI (n=5)", color=PAL5[1], marker=MARKERS[1]),
        dict(cond="15 PSI", label="15 PSI (n=6)", color=PAL5[2], marker=MARKERS[2]),
        dict(cond="20 PSI", label="20 PSI (n=6)", color=PAL5[3], marker=MARKERS[3]),
        dict(cond="25 PSI", label="25 PSI (n=6)", color=PAL5[4], marker=MARKERS[4]),
    ]
    total_issues += build_raw_figure(
        agg, "pressure", pressure_items,
        legend_title="Tire pressure:",
        stem="fig1_pressure",
        xlim=(-0.035, 0.22), xticks=[0.00, 0.05, 0.10, 0.15, 0.20],
        ymax=3.6, yticks=[0, 1, 2, 3], ncol=3,
    )

    # 2. Initial wheel speed (13 paired trials)
    speed_items = [
        dict(cond="<5 rad/s",      label="<5 rad/s (n=1)",      color=PAL5[0], marker=MARKERS[0]),
        dict(cond="5-6 rad/s",     label="5–6 rad/s (n=3)",     color=PAL5[1], marker=MARKERS[1]),
        dict(cond="6-7 rad/s",     label="6–7 rad/s (n=3)",     color=PAL5[2], marker=MARKERS[2]),
        dict(cond="7-7.5 rad/s",   label="7–7.5 rad/s (n=3)",   color=PAL5[3], marker=MARKERS[3]),
        dict(cond="7.5-8.5 rad/s", label="7.5–8.5 rad/s (n=3)", color=PAL5[4], marker=MARKERS[4]),
    ]
    total_issues += build_raw_figure(
        agg, "speed", speed_items,
        legend_title="Initial wheel speed:",
        stem="fig2_speed",
        xlim=(-0.015, 0.42), xticks=[0.0, 0.1, 0.2, 0.3, 0.4],
        ymax=4.5, yticks=[0, 1, 2, 3, 4], ncol=3,
    )

    # 3. Surface (24 paired trials; ordered by kinetic mu_k, high to low)
    surface_items = [
        dict(cond="Grass (S4)",             label=r"Grass (S4, $\mu_k$=0.77, n=5)",             color=PAL5[0], marker=MARKERS[0]),
        dict(cond="Concrete sidewalk (S2)", label=r"Concrete sidewalk (S2, $\mu_k$=0.77, n=4)", color=PAL5[1], marker=MARKERS[1]),
        dict(cond="Turf (S5)",              label=r"Turf (S5, $\mu_k$=0.61, n=5)",              color=PAL5[2], marker=MARKERS[2]),
        dict(cond="Classroom floor (S3)",   label=r"Classroom floor (S3, $\mu_k$=0.58, n=5)",   color=PAL5[3], marker=MARKERS[3]),
        dict(cond="School hallway (S1)",    label=r"School hallway (S1, $\mu_k$=0.45, n=5)",    color=PAL5[4], marker=MARKERS[4]),
    ]
    total_issues += build_raw_figure(
        agg, "surface", surface_items,
        legend_title=r"Surface (ordered by kinetic $\mu_k$):",
        stem="fig3_surface",
        xlim=(-0.02, 0.285), xticks=[0.00, 0.05, 0.10, 0.15, 0.20, 0.25],
        ymax=3.6, yticks=[0, 1, 2, 3], ncol=2,
    )

    if total_issues:
        sys.exit(1)


if __name__ == "__main__":
    main()
