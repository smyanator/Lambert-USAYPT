"""
Tire Deflection (Retest) figures from data/friction_on_a_roll/Tire Deflections.xlsx:
  figures/friction_on_a_roll/fig7_deflection_pressure_vs_lnp.png
  figures/friction_on_a_roll/fig8_deflection_pressure_vs_vdef.png
  figures/friction_on_a_roll/fig9_deflection_vdef_vs_aa.png
  figures/friction_on_a_roll/fig10_deflection_def2_vs_aa.png

Follows /pro-figures (pubstyle "poster", 180 x 130 mm, 300 dpi PNG only,
italic Computer Modern math font).
"""
import sys
from pathlib import Path

SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import openpyxl
import pandas as pd
from scipy.optimize import curve_fit
import pubstyle as ps

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "friction_on_a_roll"
FIGS = HERE.parent / "figures" / "friction_on_a_roll"
FIGS.mkdir(parents=True, exist_ok=True)

XLSX = DATA / "Tire Deflections.xlsx"


def setup_style():
    ps.apply_style("poster")
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"


def save_and_audit(fig, stem):
    problems = ps.audit(fig)
    paths = ps.save(fig, FIGS / stem, formats=("png",))
    print(f"wrote {', '.join(p.name for p in paths)} | audit issues: {len(problems)}")
    for p in problems:
        print("  AUDIT:", p)
    return len(problems)


def r2_rmse(y_true, y_pred):
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    rmse = float(np.sqrt(ss_res / len(y_true)))
    return r2, rmse


def ols_line(x, y):
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    r2, rmse = r2_rmse(y, y_hat)
    return slope, intercept, r2, rmse


def load_retest():
    wb = openpyxl.load_workbook(XLSX, data_only=True)
    ws = wb["Retest"]

    # Parse raw Angular Acceleration trials from cols I (9) and J (10)
    aa_groups = {}
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=9, max_col=10, values_only=True):
        trial, aa = row
        if isinstance(trial, (int, float)) and isinstance(aa, (int, float)) and np.isfinite(aa):
            aa_groups.setdefault(int(trial), []).append(float(aa))

    # Parse sheet summary Average AA from cols L (12) and M (13) for cross-check
    sheet_avg = {}
    for row in ws.iter_rows(min_row=2, max_row=15, min_col=12, max_col=13, values_only=True):
        trial, avg = row
        if isinstance(trial, (int, float)) and isinstance(avg, (int, float)) and np.isfinite(avg):
            sheet_avg[int(trial)] = float(avg)

    # Parse main Retest table rows 2..9 (Trials 1..8)
    rows = []
    for idx in range(2, 10):
        trial_id = idx - 1
        p_raw = ws.cell(idx, 1).value
        lnp_raw = ws.cell(idx, 2).value
        loaded = ws.cell(idx, 3).value
        unloaded = ws.cell(idx, 4).value
        vdef = ws.cell(idx, 5).value
        def2 = ws.cell(idx, 8).value

        p_num = float(p_raw) if isinstance(p_raw, (int, float)) and np.isfinite(p_raw) else np.nan
        if isinstance(lnp_raw, (int, float)) and np.isfinite(lnp_raw):
            lnp_num = float(lnp_raw)
        elif np.isfinite(p_num) and p_num > 0:
            lnp_num = float(np.log(p_num))
        else:
            lnp_num = np.nan

        vals = np.array(aa_groups[trial_id], dtype=float)
        rows.append(dict(
            trial=trial_id,
            p_raw=p_raw,
            pressure=p_num,
            ln_pressure=lnp_num,
            loaded=float(loaded),
            unloaded=float(unloaded),
            vdef=float(vdef),
            def2=float(def2),
            aa_mean=float(vals.mean()),
            aa_sd=float(vals.std(ddof=1)),
            n=len(vals),
            sheet_avg=sheet_avg.get(trial_id, np.nan),
        ))

    df = pd.DataFrame(rows)
    print("=== Retest Summary (Trials 1-8) ===")
    for _, r in df.iterrows():
        diff = abs(r["aa_mean"] - r["sheet_avg"]) if np.isfinite(r["sheet_avg"]) else 0.0
        flag = " [MISMATCH!]" if diff > 0.01 else ""
        print(
            f"  T{int(r['trial'])} (p={str(r['p_raw']):>6s}): "
            f"vdef={r['vdef']:.3f} m, def2={r['def2']:.4f}, "
            f"AA={r['aa_mean']:.4f} ± {r['aa_sd']:.4f} (n={int(r['n'])}, sheet {r['sheet_avg']:.4f}){flag}"
        )
    return df


def make_fig7(df):
    d = df[np.isfinite(df["pressure"]) & (df["pressure"] > 0)].sort_values("pressure")
    x = d["pressure"].to_numpy()
    y = d["ln_pressure"].to_numpy()

    setup_style()
    fig, axes = ps.subplots(1, 1, width_mm=180, height_mm=130)
    ax = axes[0]

    xg = np.linspace(4.0, 25.0, 200)
    ax.plot(xg, np.log(xg), color="#000000", ls="--", lw=1.8, label=r"$y = \ln(p)$", zorder=2)
    ax.plot(
        x, y, linestyle="none", marker="o",
        color="#0072B2", mfc="white", mec="#0072B2", ms=6.6, mew=1.6,
        label="Measured pressures", zorder=3,
    )

    print("\n=== Figure 7: Pressure vs ln(Pressure) ===")
    for px, py in zip(x, y):
        print(f"  p={px:.0f} psi -> ln(p)={py:.4f}")

    ax.set_xlim(3.0, 26.0)
    ax.set_xticks([5, 10, 15, 20, 25])
    ax.set_ylim(1.3, 3.45)
    ax.set_yticks([1.5, 2.0, 2.5, 3.0, 3.5])
    ax.set_xlabel("Pressure (psi)")
    ax.set_ylabel(r"$\ln(\mathrm{Pressure})$")
    ax.legend(
        title=r"Retest: $\ln(\mathrm{Pressure})$ vs. Tire Pressure",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=2, columnspacing=1.6, handlelength=1.8, frameon=False,
    )
    return save_and_audit(fig, "fig7_deflection_pressure_vs_lnp")


def exp_decay(p, a, b, c):
    return a + b * np.exp(-c * p)


def make_fig8(df):
    d = df[np.isfinite(df["pressure"])].sort_values("pressure")
    x = d["pressure"].to_numpy()
    y = d["vdef"].to_numpy()

    p0 = [0.014, 0.025, 0.4]
    popt, _ = curve_fit(exp_decay, x, y, p0=p0, maxfev=10000)
    a, b, c = popt
    y_hat = exp_decay(x, a, b, c)
    r2, rmse = r2_rmse(y, y_hat)
    print(f"\n=== Figure 8: Pressure vs Vertical Deflection (n={len(x)}) ===")
    print(f"  Exp decay: y = {a:.5f} + {b:.5f} * exp(-{c:.4f} * p), R^2 = {r2:.4f}, RMSE = {rmse:.5f} m")

    setup_style()
    fig, axes = ps.subplots(1, 1, width_mm=180, height_mm=130)
    ax = axes[0]

    xg = np.linspace(0.0, 25.0, 200)
    ax.plot(xg, exp_decay(xg, a, b, c), color="#000000", ls="--", lw=1.8, label="Exponential fit", zorder=2)
    ax.plot(
        x, y, linestyle="none", marker="o",
        color="#0072B2", mfc="white", mec="#0072B2", ms=6.6, mew=1.6,
        label="Measured data", zorder=3,
    )

    ax.set_xlim(-1.2, 26.0)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_ylim(0.008, 0.044)
    ax.set_yticks([0.01, 0.02, 0.03, 0.04])
    ax.set_xlabel("Pressure (psi)")
    ax.set_ylabel(r"Vertical deflection ($m$)")
    ax.legend(
        title="Retest: Vertical Deflection vs. Tire Pressure",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=2, columnspacing=1.6, handlelength=1.8, frameon=False,
    )
    return save_and_audit(fig, "fig8_deflection_pressure_vs_vdef")


def make_fig9(df):
    d = df.sort_values("vdef")
    x = d["vdef"].to_numpy()
    y = d["aa_mean"].to_numpy()
    yerr = d["aa_sd"].to_numpy()

    slope, intercept, r2, rmse = ols_line(x, y)
    print(f"\n=== Figure 9: Vertical Deflection vs Angular Acceleration (n={len(x)}) ===")
    print(f"  OLS: alpha = {slope:.4f} * vdef + {intercept:.4f}, R^2 = {r2:.4f}, RMSE = {rmse:.4f} rad s^-2")

    setup_style()
    fig, axes = ps.subplots(1, 1, width_mm=180, height_mm=130)
    ax = axes[0]

    xg = np.linspace(x.min() - 0.0015, x.max() + 0.0015, 100)
    ax.plot(xg, slope * xg + intercept, color="#000000", ls="--", lw=1.8, label="Linear fit", zorder=2)
    ax.errorbar(
        x, y, yerr=yerr,
        fmt="o", color="#0072B2", ecolor="#0072B2",
        mfc="white", mec="#0072B2", ms=6.2, mew=1.5,
        elinewidth=1.4, capsize=3, label=r"Mean $\pm$ SD", zorder=3,
    )

    ax.set_xlim(0.011, 0.042)
    ax.set_xticks([0.015, 0.020, 0.025, 0.030, 0.035, 0.040])
    ax.set_ylim(0.25, 1.70)
    ax.set_yticks([0.4, 0.7, 1.0, 1.3, 1.6])
    ax.set_xlabel(r"Vertical deflection ($m$)")
    ax.set_ylabel(r"Angular acceleration ($rad\,s^{-2}$)")
    ax.legend(
        title="Retest: Angular Acceleration vs. Vertical Deflection",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=2, columnspacing=1.6, handlelength=1.8, frameon=False,
    )
    return save_and_audit(fig, "fig9_deflection_vdef_vs_aa")


def make_fig10(df):
    d = df.sort_values("def2")
    x = d["def2"].to_numpy()
    y = d["aa_mean"].to_numpy()
    yerr = d["aa_sd"].to_numpy()

    slope, intercept, r2, rmse = ols_line(x, y)
    print(f"\n=== Figure 10: Deflection 2 vs Angular Acceleration (n={len(x)}) ===")
    print(f"  OLS: alpha = {slope:.4f} * def2 + {intercept:.4f}, R^2 = {r2:.4f}, RMSE = {rmse:.4f} rad s^-2")

    setup_style()
    fig, axes = ps.subplots(1, 1, width_mm=180, height_mm=130)
    ax = axes[0]

    xg = np.linspace(x.min() - 0.004, x.max() + 0.004, 100)
    ax.plot(xg, slope * xg + intercept, color="#000000", ls="--", lw=1.8, label="Linear fit", zorder=2)
    ax.errorbar(
        x, y, yerr=yerr,
        fmt="o", color="#0072B2", ecolor="#0072B2",
        mfc="white", mec="#0072B2", ms=6.2, mew=1.5,
        elinewidth=1.4, capsize=3, label=r"Mean $\pm$ SD", zorder=3,
    )

    ax.set_xlim(1.032, 1.138)
    ax.set_xticks([1.04, 1.06, 1.08, 1.10, 1.12])
    ax.set_ylim(0.25, 1.70)
    ax.set_yticks([0.4, 0.7, 1.0, 1.3, 1.6])
    ax.set_xlabel("Deflection 2 (Unloaded / Loaded)")
    ax.set_ylabel(r"Angular acceleration ($rad\,s^{-2}$)")
    ax.legend(
        title="Retest: Angular Acceleration vs. Deflection 2",
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=2, columnspacing=1.6, handlelength=1.8, frameon=False,
    )
    return save_and_audit(fig, "fig10_deflection_def2_vs_aa")


def main():
    df = load_retest()
    issues = 0
    issues += make_fig7(df)
    issues += make_fig8(df)
    issues += make_fig9(df)
    issues += make_fig10(df)
    if issues:
        sys.exit(1)


if __name__ == "__main__":
    main()
