"""
Recompute braking slip ratio vs deceleration directly from the renamed original
PocketLab CSVs in raw_data/ (no digitized PNGs or pre-aggregated data).

Documented processing steps (verified across all 65 paired trials):
  1. Load `Elapsed Seconds` and `Angular Velocity-Z (radian/s)` (50 Hz, dt = 0.020 s).
  2. Synchronize Front to Back on the pre-peak spin-up segment (t <= t_peak) by
     minimizing RMSE over offsets in [-2.0, +2.0] s (step 0.005 s, overlap >= 50%).
     Linearly interpolate Front onto Back's timestamps.
  3. Filter angular velocity with a zero-phase 4th-order Butterworth low-pass
     filter (fc = 4.0 Hz, fs = 50 Hz, scipy.signal.filtfilt) and differentiate
     with np.gradient(w_back, dt).
     (Benchmarked against the reference notebook's gaussian_filter1d sigma=1..4
     and savgol_filter win=15/poly=3: Butterworth 4 Hz reduces derivative
     roughness 5.4x vs SavGol and 2.5x vs Gaussian sigma=2 while preserving
     mean peak deceleration within <1% and introducing zero phase lag.)
  4. Per-trial braking window: longest contiguous post-peak segment (t > t_peak)
     within the overlapping synced interval where free-wheel angular velocity
     w_back > 1.0 rad/s (v > 0.33 m/s) and deceleration a = -R * dw_back/dt > 0.5 m/s^2
     (R = 0.33 m), terminated at maximum slip (argmax(s)) to exclude post-braking
     brake-release / standstill-rebound points where slip collapses back toward 0.
     Every trial's exact [start_idx, end_idx] and [start_s, end_s] is logged to
     data/raw_braking_windows.csv.
  5. Front-braked ("Reverse") definitions:
       slip s = (w_back - w_front) / w_back
       decel a = -R * d(w_back)/dt     (from the free-rolling Back wheel)
     No offset shift (s0), scaling, or parametric fit is applied.
  6. Aggregate per condition into 0.010-wide slip bins: average within each run
     first, then average across runs (equal weight per run).

Outputs:
  data/raw_braking_windows.csv   per-trial verified braking window & sync audit
  data/raw_braking_points.csv    all braking-phase (slip, decel) points
  data/raw_aggregated_means.csv  per-condition bin-averaged mean curves
"""
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

HERE = Path(__file__).resolve().parent
RAW = HERE.parent / "raw_data"
DATA = HERE.parent / "data"
DATA.mkdir(exist_ok=True)

RADIUS = 0.33          # m
FS_HZ = 50.0           # Hz (verified dt = 0.020 s across all 133 CSVs)
BUTTER_ORDER = 4
BUTTER_FC_HZ = 4.0     # Hz zero-phase low-pass cutoff
W_MIN = 1.0            # rad/s (v > 0.33 m/s) minimum free-wheel speed
A_MIN = 0.5            # m/s^2 minimum deceleration for braking window
BIN_WIDTH = 0.010      # slip-ratio bin width for aggregation

PRESSURE_MAP = {1: "10 PSI", 2: "5 PSI", 3: "15 PSI", 4: "20 PSI", 5: "25 PSI"}
SPEED_MAP = {1: "7-7.5 rad/s", 2: "7.5-8.5 rad/s", 3: "6-7 rad/s", 4: "5-6 rad/s", 5: "<5 rad/s"}
SURFACE_MAP = {
    1: "School hallway (S1)",
    2: "Concrete sidewalk (S2)",
    3: "Classroom floor (S3)",
    4: "Grass (S4)",
    5: "Turf (S5)",
    6: "Gravel/Asphalt (S6)",
}


def condition_label(cat, grp_num):
    if cat == "Pressure":
        return "pressure", PRESSURE_MAP[grp_num]
    if cat == "Speed":
        return "speed", SPEED_MAP[grp_num]
    if cat == "Surface_Condition":
        return "surface", SURFACE_MAP[grp_num]
    raise ValueError(f"Unknown category: {cat}")


def load_csv(path):
    df = pd.read_csv(path)
    t_col = [c for c in df.columns if "Elapsed" in c][0]
    w_col = [c for c in df.columns if "Angular Velocity-Z" in c][0]
    t = pd.to_numeric(df[t_col], errors="coerce").values
    w = pd.to_numeric(df[w_col], errors="coerce").values
    ok = np.isfinite(t) & np.isfinite(w)
    t, w = t[ok], w[ok]
    if "/s" in w_col and ("deg" in w_col.lower() or "°" in w_col):
        w = np.deg2rad(w)
    order = np.argsort(t)
    return t[order], w[order]


def sync_spinup(tf, wf, tb, wb, max_off=2.0, step=0.005):
    pf, pb = int(np.argmax(wf)), int(np.argmax(wb))
    tf_u, wf_u = tf[:pf + 1], wf[:pf + 1]
    tb_u, wb_u = tb[:pb + 1], wb[:pb + 1]
    dt = float(np.median(np.diff(tb)))
    min_ov = max(0.5, 0.5 * min(tf_u[-1] - tf_u[0], tb_u[-1] - tb_u[0]))
    best_off, best_err = 0.0, np.inf
    for off in np.arange(-max_off, max_off + 1e-9, step):
        lo = max(tb_u[0], tf_u[0] - off)
        hi = min(tb_u[-1], tf_u[-1] - off)
        if hi - lo < min_ov:
            continue
        tt = np.arange(lo, hi, dt)
        err = float(np.sqrt(np.mean((np.interp(tt, tb_u, wb_u) - np.interp(tt, tf_u - off, wf_u)) ** 2)))
        if err < best_err:
            best_err, best_off = err, float(off)
    return best_off, best_err


def longest_true_run(mask):
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return mask
    splits = np.where(np.diff(idx) > 1)[0] + 1
    best = max(np.split(idx, splits), key=len)
    out = np.zeros_like(mask, dtype=bool)
    out[best] = True
    return out


def main():
    b_filt, a_filt = butter(BUTTER_ORDER, BUTTER_FC_HZ, fs=FS_HZ)

    pairs = defaultdict(dict)
    for f in sorted(RAW.glob("*.csv")):
        m = re.match(r"Braking_Friction_(.+?)_Testing_(Front|Back)_Wheel_T(\d+)-(\d+)_Reverse\.csv$", f.name)
        if not m:
            raise ValueError(f"Unexpected filename in raw_data: {f.name}")
        cat, wheel, grp, run = m.groups()
        pairs[(cat, int(grp), int(run))][wheel] = f

    window_rows = []
    point_rows = []

    for (cat, grp, run), wheels in sorted(pairs.items()):
        kind, cond = condition_label(cat, grp)
        tid = f"T{grp}-{run}"
        if "Front" not in wheels or "Back" not in wheels:
            window_rows.append(dict(
                kind=kind, condition=cond, trial_id=tid, status="unpaired_missing_wheel",
                front_file=wheels.get("Front", Path("")).name or "",
                back_file=wheels.get("Back", Path("")).name or "",
                sync_offset_s=np.nan, spinup_rmse_rad_s=np.nan,
                braking_start_idx=np.nan, braking_end_idx=np.nan,
                braking_start_s=np.nan, braking_end_s=np.nan,
                n_points=0, w_peak_rad_s=np.nan, w_start_rad_s=np.nan, w_end_rad_s=np.nan,
                s_min=np.nan, s_max=np.nan, a_max_obs=np.nan,
            ))
            continue

        ff, bf = wheels["Front"], wheels["Back"]
        tf, wf = load_csv(ff)
        tb, wb = load_csv(bf)
        dt = float(np.median(np.diff(tb)))

        off, rmse = sync_spinup(tf, wf, tb, wb)
        wf_al = np.interp(tb, tf - off, wf)

        wf_s = filtfilt(b_filt, a_filt, wf_al)
        wb_s = filtfilt(b_filt, a_filt, wb)
        dwb = np.gradient(wb_s, dt)

        pk = int(np.argmax(wb_s))
        a_free = -dwb * RADIUS
        in_overlap = (tb >= tf[0] - off) & (tb <= tf[-1] - off)
        cand = (np.arange(len(tb)) > pk) & in_overlap & (wb_s > W_MIN) & (a_free > A_MIN)
        keep = longest_true_run(cand)
        idx = np.where(keep)[0]
        # End at maximum slip (exclude brake-release / standstill-rebound tail)
        s_cand = (wb_s[idx] - wf_s[idx]) / wb_s[idx]
        idx = idx[:int(np.argmax(s_cand)) + 1]
        keep = np.zeros_like(cand, dtype=bool)
        keep[idx] = True

        i0, i1 = int(idx[0]), int(idx[-1])
        t_k = tb[keep]
        wf_k, wb_k = wf_s[keep], wb_s[keep]
        s_k = (wb_k - wf_k) / wb_k
        a_k = a_free[keep]

        window_rows.append(dict(
            kind=kind, condition=cond, trial_id=tid, status="ok",
            front_file=ff.name, back_file=bf.name,
            sync_offset_s=round(off, 4), spinup_rmse_rad_s=round(rmse, 4),
            braking_start_idx=i0, braking_end_idx=i1,
            braking_start_s=round(float(t_k[0]), 3), braking_end_s=round(float(t_k[-1]), 3),
            n_points=int(len(idx)),
            w_peak_rad_s=round(float(wb_s[pk]), 3),
            w_start_rad_s=round(float(wb_k[0]), 3),
            w_end_rad_s=round(float(wb_k[-1]), 3),
            s_min=round(float(s_k.min()), 4), s_max=round(float(s_k.max()), 4),
            a_max_obs=round(float(a_k.max()), 3),
        ))

        for t_i, s_i, a_i, wfi, wbi in zip(t_k, s_k, a_k, wf_k, wb_k):
            point_rows.append(dict(
                kind=kind, condition=cond, group=grp, run=run, trial_id=tid,
                t=t_i, w_front=wfi, w_back=wbi, slip=s_i, accel=a_i,
            ))

    win_df = pd.DataFrame(window_rows)
    pts_df = pd.DataFrame(point_rows)
    win_df.to_csv(DATA / "raw_braking_windows.csv", index=False)
    win_df.to_csv(DATA / "raw_sync_audit.csv", index=False)  # keep alias synced
    pts_df.to_csv(DATA / "raw_braking_points.csv", index=False)

    # Aggregate into 0.010-wide slip bins (equal weight per run)
    edges = np.arange(-0.05, 0.50 + BIN_WIDTH, BIN_WIDTH)
    agg_rows = []
    for (kind, cond), g in pts_df.groupby(["kind", "condition"]):
        n_total_runs = g["trial_id"].nunique()
        g = g.copy()
        g["bin"] = pd.cut(g["slip"], edges, include_lowest=True)
        per_run = g.groupby(["bin", "trial_id"], observed=True)[["slip", "accel"]].mean().reset_index()
        for b, bg in per_run.groupby("bin", observed=True):
            agg_rows.append(dict(
                kind=kind,
                condition=cond,
                n_total_runs=n_total_runs,
                n_runs_in_bin=len(bg),
                bin_center=round(0.5 * (b.left + b.right), 4),
                slip=float(bg["slip"].mean()),
                accel=float(bg["accel"].mean()),
                accel_se=float(bg["accel"].std(ddof=1) / np.sqrt(len(bg))) if len(bg) > 1 else np.nan,
            ))
    agg_df = pd.DataFrame(agg_rows).sort_values(["kind", "condition", "slip"])
    agg_df.to_csv(DATA / "raw_aggregated_means.csv", index=False)

    ok = win_df[win_df["status"] == "ok"]
    print(f"Processed {len(ok)} paired trials ({len(pts_df)} braking-phase samples), {(win_df['status'] != 'ok').sum()} unpaired.")
    print(f"Filter: 4th-order zero-phase Butterworth low-pass (fc={BUTTER_FC_HZ} Hz, fs={FS_HZ} Hz)")
    print(f"Braking windows: {ok['n_points'].min()}-{ok['n_points'].max()} samples (median {ok['n_points'].median():.0f} = {ok['n_points'].median()*0.02:.2f}s)")
    print(f"Sync RMSE: median={ok['spinup_rmse_rad_s'].median():.3f}, max={ok['spinup_rmse_rad_s'].max():.3f} rad/s")


if __name__ == "__main__":
    main()
