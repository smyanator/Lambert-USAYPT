"""
Friction On a Roll — Final 3 figures with individual, equal-weighted, shelf-free
Burckhardt nonlinear least-squares fits (40 starts per curve):

  a(s) = A * (1 - exp(-B * (s - s0))) - C * (s - s0)

Outputs (300 dpi PNG):
  figures/friction_on_a_roll/fig1_surface.png   (Surface condition, 6 curves)
  figures/friction_on_a_roll/fig2_pressure.png  (Tire pressure, 5 curves)
  figures/friction_on_a_roll/fig3_speed.png     (Initial wheel speed, 5 curves)
  data/friction_on_a_roll/burckhardt_fits_fig1_2_3.csv
"""
import sys
from pathlib import Path

SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
import pubstyle as ps

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "friction_on_a_roll"
FIGS = HERE.parent / "figures" / "friction_on_a_roll"
FIGS.mkdir(parents=True, exist_ok=True)

PAL5 = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
MARK5 = ["o", "s", "^", "D", "v"]

SURFACES = [
    dict(cond="Gravel/Asphalt (S6)",    label=r"$C_{rr} = 0.0473$ Gravel/Asphalt",    color="#000000", marker="P"),
    dict(cond="Turf (S5)",              label=r"$C_{rr} = 0.0416$ Turf",              color="#009E73", marker="^"),
    dict(cond="Grass (S4)",             label=r"$C_{rr} = 0.0327$ Grass",             color="#0072B2", marker="o"),
    dict(cond="Classroom floor (S3)",   label=r"$C_{rr} = 0.0103$ Classroom floor",   color="#CC79A7", marker="D"),
    dict(cond="School hallway (S1)",    label=r"$C_{rr} = 0.0098$ School hallway",    color="#D55E00", marker="v"),
    dict(cond="Concrete sidewalk (S2)", label=r"$C_{rr} = 0.0080$ Concrete sidewalk", color="#E69F00", marker="s"),
]

PRESSURES = [
    dict(cond="5 PSI",  label=r"$p_1$ 5 psi",  color=PAL5[0], marker=MARK5[0]),
    dict(cond="10 PSI", label=r"$p_2$ 10 psi", color=PAL5[1], marker=MARK5[1]),
    dict(cond="15 PSI", label=r"$p_3$ 15 psi", color=PAL5[2], marker=MARK5[2]),
    dict(cond="20 PSI", label=r"$p_4$ 20 psi", color=PAL5[3], marker=MARK5[3]),
    dict(cond="25 PSI", label=r"$p_5$ 25 psi", color=PAL5[4], marker=MARK5[4]),
]

SPEEDS = [
    dict(cond="<5 rad/s",      label=r"$v_1$ <5 $rad\,s^{-1}$",      color=PAL5[0], marker=MARK5[0]),
    dict(cond="5-6 rad/s",     label=r"$v_2$ 5–6 $rad\,s^{-1}$",     color=PAL5[1], marker=MARK5[1]),
    dict(cond="6-7 rad/s",     label=r"$v_3$ 6–7 $rad\,s^{-1}$",     color=PAL5[2], marker=MARK5[2]),
    dict(cond="7-7.5 rad/s",   label=r"$v_4$ 7–7.5 $rad\,s^{-1}$",   color=PAL5[3], marker=MARK5[3]),
    dict(cond="7.5-8.5 rad/s", label=r"$v_5$ 7.5–8.5 $rad\,s^{-1}$", color=PAL5[4], marker=MARK5[4]),
]


def burckhardt(s, A, B, C, s0):
    u = s - s0
    return A * (1.0 - np.exp(-B * u)) - C * u


def fit_curve_multistart(s_bin, a_bin, n_starts=40, seed=42):
    """40-start nonlinear least-squares Burckhardt fit on equal-weighted bins (no flat shelf)."""
    rng = np.random.default_rng(seed)
    s_min = float(s_bin.min())
    a_max = float(a_bin.max())
    # Keep s0 <= s_min + 0.015 so exponent stays well-conditioned and curve is smooth over plotted domain
    lb = np.array([0.5,  1.0,  0.0, s_min - 0.08], dtype=float)
    ub = np.array([15.0, 80.0, 25.0, s_min + 0.015], dtype=float)
    p0_base = np.array([max(a_max * 1.15, 2.0), 18.0, 1.5, s_min - 0.01], dtype=float)
    p0_base = np.clip(p0_base, lb + 1e-5, ub - 1e-5)

    best = None
    for i in range(n_starts):
        if i == 0:
            p0 = p0_base.copy()
        else:
            p0 = rng.uniform(lb + 1e-4, ub - 1e-4)
        try:
            res = least_squares(
                lambda p: burckhardt(s_bin, p[0], p[1], p[2], p[3]) - a_bin,
                p0, bounds=(lb, ub), max_nfev=4000,
            )
            ss = float(np.sum(res.fun ** 2))
            if best is None or ss < best["ss"]:
                best = dict(p=res.x, ss=ss)
        except Exception:
            pass
    return best["p"]


def r2_rmse(y_true, y_pred):
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    rmse = float(np.sqrt(ss_res / len(y_true)))
    return r2, rmse


def save_and_audit(fig, stem):
    problems = ps.audit(fig)
    paths = ps.save(fig, FIGS / stem, formats=("png",))
    print(f"wrote {', '.join(p.name for p in paths)} | audit issues: {len(problems)}")
    for p in problems:
        print("  AUDIT:", p)
    return len(problems)


def build_panel(fig_name, stem, items, get_bins, get_raw, xlim, xticks, ylim, yticks, title, ncol):
    ps.apply_style("poster")
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"
    fig, axes = ps.subplots(1, 1, width_mm=180, height_mm=130)
    ax = axes[0]

    rows = []
    all_bt, all_bp, all_rt, all_rp = [], [], [], []

    for it in items:
        c = it["cond"]
        s_b, a_b, sd_b = get_bins(c)
        s_r, a_r = get_raw(c)
        A, B, C, s0 = fit_curve_multistart(s_b, a_b)

        pred_b = burckhardt(s_b, A, B, C, s0)
        pred_r = burckhardt(s_r, A, B, C, s0)
        r2_b, rmse_b = r2_rmse(a_b, pred_b)
        r2_r, rmse_r = r2_rmse(a_r, pred_r)

        all_bt.append(a_b); all_bp.append(pred_b)
        all_rt.append(a_r); all_rp.append(pred_r)

        rows.append(dict(
            figure=fig_name, condition=c,
            A=A, B=B, C=C, s0=s0,
            n_bins=len(s_b), r2_bins=r2_b, rmse_bins=rmse_b,
            n_raw=len(s_r), r2_raw=r2_r, rmse_raw=rmse_r,
        ))

        ax.errorbar(
            s_b, a_b, yerr=sd_b,
            fmt=it["marker"], linestyle="none",
            color=it["color"], ecolor=it["color"],
            mfc="white", mec=it["color"], ms=4.8, mew=1.2,
            elinewidth=0.9, capsize=2.0, alpha=0.65, zorder=2,
        )
        sg = np.linspace(float(s_b.min()), float(s_b.max()), 150)
        ax.plot(
            sg, burckhardt(sg, A, B, C, s0),
            color=it["color"], lw=2.0, ls="-", label=it["label"], zorder=3,
        )

    agg_r2_b, agg_rmse_b = r2_rmse(np.concatenate(all_bt), np.concatenate(all_bp))
    agg_r2_r, agg_rmse_r = r2_rmse(np.concatenate(all_rt), np.concatenate(all_rp))
    print(
        f"{fig_name:20s} | POOLED BINS (n={sum(len(x) for x in all_bt):3d}): "
        f"R^2={agg_r2_b:.4f}, RMSE={agg_rmse_b:.4f} m/s^2 | "
        f"RAW (n={sum(len(x) for x in all_rt):4d}): R^2={agg_r2_r:.4f}, RMSE={agg_rmse_r:.4f} m/s^2"
    )

    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_xlabel("Slip ratio")
    ax.set_ylabel(r"Acceleration ($m\,s^{-2}$)")
    ax.legend(
        title=title,
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=ncol, columnspacing=1.0, handlelength=1.6, frameon=False,
    )
    issues = save_and_audit(fig, stem)
    return rows, issues


def main():
    pts = pd.read_csv(DATA / "raw_braking_points.csv")
    agg = pd.read_csv(DATA / "raw_aggregated_means.csv")
    dig = pd.read_csv(DATA / "digitized_braking_points.csv")
    s6_pts = dig[dig["condition"] == "Surface 6"].copy()

    all_rows = []
    total_issues = 0

    # 1. Figure 1: Surface Condition
    sub_agg_s = agg[agg["kind"] == "surface"]
    sub_pts_s = pts[pts["kind"] == "surface"]

    def get_bins_s(c):
        if c != "Gravel/Asphalt (S6)":
            d = sub_agg_s[sub_agg_s["condition"] == c].sort_values("slip")
            d = d[d["n_runs_in_bin"] >= 2]
            sd = (d["accel_se"] * np.sqrt(d["n_runs_in_bin"])).fillna(0.0).to_numpy()
            return d["slip"].to_numpy(), d["accel"].to_numpy(), sd
        else:
            bins = np.arange(-0.02, 0.12, 0.010)
            g = s6_pts.groupby(pd.cut(s6_pts["slip"], bins, include_lowest=True), observed=True)
            d = g[["slip", "accel"]].mean().dropna()
            sd = g["accel"].std(ddof=1).reindex(d.index).fillna(0.0).to_numpy()
            return d["slip"].to_numpy(), d["accel"].to_numpy(), sd

    def get_raw_s(c):
        d = s6_pts if c == "Gravel/Asphalt (S6)" else sub_pts_s[sub_pts_s["condition"] == c]
        return d["slip"].to_numpy(), d["accel"].to_numpy()

    r1, i1 = build_panel(
        "Figure 1 (Surface)", "fig1_surface", SURFACES, get_bins_s, get_raw_s,
        xlim=(-0.02, 0.285), xticks=[0.00, 0.05, 0.10, 0.15, 0.20, 0.25],
        ylim=(0, 3.6), yticks=[0, 1, 2, 3],
        title="Linear Acceleration vs. Slip Ratio | Varying Surfaces", ncol=2,
    )
    all_rows.extend(r1); total_issues += i1

    # 2. Figure 2: Tire Pressure
    sub_agg_p = agg[agg["kind"] == "pressure"]
    sub_pts_p = pts[pts["kind"] == "pressure"]

    def get_bins_p(c):
        d = sub_agg_p[sub_agg_p["condition"] == c].sort_values("slip")
        d = d[d["n_runs_in_bin"] >= 2]
        sd = (d["accel_se"] * np.sqrt(d["n_runs_in_bin"])).fillna(0.0).to_numpy()
        return d["slip"].to_numpy(), d["accel"].to_numpy(), sd

    def get_raw_p(c):
        d = sub_pts_p[sub_pts_p["condition"] == c]
        return d["slip"].to_numpy(), d["accel"].to_numpy()

    r2, i2 = build_panel(
        "Figure 2 (Pressure)", "fig2_pressure", PRESSURES, get_bins_p, get_raw_p,
        xlim=(-0.035, 0.22), xticks=[0.00, 0.05, 0.10, 0.15, 0.20],
        ylim=(0, 3.6), yticks=[0, 1, 2, 3],
        title="Linear Acceleration vs. Slip Ratio | Varying Pressure", ncol=3,
    )
    all_rows.extend(r2); total_issues += i2

    # 3. Figure 3: Initial Speed
    sub_agg_v = agg[agg["kind"] == "speed"]
    sub_pts_v = pts[pts["kind"] == "speed"]

    def get_bins_v(c):
        d = sub_agg_v[sub_agg_v["condition"] == c].sort_values("slip")
        min_runs = min(2, int(d["n_total_runs"].iloc[0]))
        d = d[d["n_runs_in_bin"] >= min_runs]
        sd = (d["accel_se"] * np.sqrt(d["n_runs_in_bin"])).fillna(0.0).to_numpy()
        return d["slip"].to_numpy(), d["accel"].to_numpy(), sd

    def get_raw_v(c):
        d = sub_pts_v[sub_pts_v["condition"] == c]
        return d["slip"].to_numpy(), d["accel"].to_numpy()

    r3, i3 = build_panel(
        "Figure 3 (Speed)", "fig3_speed", SPEEDS, get_bins_v, get_raw_v,
        xlim=(-0.015, 0.42), xticks=[0.0, 0.1, 0.2, 0.3, 0.4],
        ylim=(0, 5.0), yticks=[0, 1, 2, 3, 4, 5],
        title="Linear Acceleration vs. Slip Ratio | Varying Speed", ncol=3,
    )
    all_rows.extend(r3); total_issues += i3

    out_df = pd.DataFrame(all_rows)
    out_df.to_csv(DATA / "burckhardt_fits_fig1_2_3.csv", index=False)
    print("\nSaved per-condition fits to data/friction_on_a_roll/burckhardt_fits_fig1_2_3.csv")
    print(out_df[["figure", "condition", "A", "B", "C", "s0", "r2_bins", "rmse_bins", "r2_raw"]].to_string(index=False))

    if total_issues:
        sys.exit(1)


if __name__ == "__main__":
    main()
