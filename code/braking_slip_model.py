"""
Friction On a Roll: slip ratio vs deceleration model, from raw PocketLab CSVs.

Usage:
    python braking_slip_model.py front.csv back.csv --start 153 --end 223 [--radius 0.33]

Rear wheel = braked, front wheel = free-rolling reference.
  slip s      = (w_front - w_rear) / w_front
  decel a     = R * |d w_front / dt|     (ALWAYS from the free FRONT wheel)
Model fitted:
  a(s) = A*(1 - exp(-B*(s - s0))) - C*(s - s0)      (Burckhardt + slip offset s0)
Tire mu for rear-only braking (weight transfer):
  mu = a / (g*f_r - a*h/L)
"""
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

G = 9.81


def load(path):
    df = pd.read_csv(path)
    t = [c for c in df.columns if "Elapsed" in c][0]
    w = [c for c in df.columns if "Angular Velocity-Z" in c][0]
    out = pd.DataFrame({"t": pd.to_numeric(df[t], errors="coerce"),
                        "w": pd.to_numeric(df[w], errors="coerce")}).dropna()
    if "/s" in w and ("°" in w or "deg" in w.lower() or "&#xb0;" in w):
        out["w"] = np.deg2rad(out["w"])          # convert deg/s to rad/s ONCE
    if abs(out["w"].min()) > abs(out["w"].max()):
        out["w"] = -out["w"]                     # flip sign if sensor recorded negative spin
    return out.sort_values("t").reset_index(drop=True)


def sync(front, back, max_offset=1.5):
    """Shift front so its spin-up matches back (minimizing RMSE over >=50% overlap before peak)."""
    f = front.loc[:front.w.idxmax()]
    b = back.loc[:back.w.idxmax()]
    dt = min(np.median(np.diff(f.t)), np.median(np.diff(b.t)))
    min_overlap = max(10 * dt, 0.5 * min(f.t.max() - f.t.min(), b.t.max() - b.t.min()))
    best, best_err = 0.0, np.inf
    for off in np.arange(-max_offset, max_offset, dt / 2):
        lo, hi = max(b.t.min(), f.t.min() - off), min(b.t.max(), f.t.max() - off)
        if hi - lo < min_overlap:
            continue
        tt = np.arange(lo, hi, dt)
        err = float(np.sqrt(np.mean((np.interp(tt, b.t, b.w) - np.interp(tt, f.t - off, f.w)) ** 2)))
        if np.isfinite(err) and err < best_err:
            best, best_err = off, err
    return best


def burck(s, A, B, C, s0):
    x = np.clip(s - s0, 0, None)
    return A * (1 - np.exp(-B * x)) - C * x


def fit(s, a):
    m = (s > -0.05) & (s < 1.05)
    s, a = s[m], a[m]
    best = None
    for B0 in (10, 30, 80):
        r = least_squares(lambda p: burck(s, *p) - a, [a.max(), B0, 0.5, 0.0],
                          bounds=([0, 1, 0, -0.05], [15, 600, 20, 0.05]),
                          loss="soft_l1", f_scale=0.3)
        if best is None or r.cost < best.cost:
            best = r
    A, B, C, s0 = best.x
    s_peak = np.log(A * B / C) / B + s0 if C > 0 and A * B > C else np.inf
    reached = s_peak <= s.max()
    s_eval = s_peak if reached else s.max()
    hit_bound = bool((A >= 14.99) or (B <= 1.01) or (B >= 599.9) or (C <= 1e-3) or (C >= 19.99) or (abs(s0) >= 0.0499))
    return dict(A=A, B=B, C=C, s0=s0, k0=A * B - C,
                s_peak=s_peak if reached else np.nan,
                a_peak=float(burck(np.array([s_eval]), A, B, C, s0)[0]),
                peak_reached=bool(reached), hit_bound=hit_bound)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("front"); ap.add_argument("back")
    ap.add_argument("--start", type=int, required=True, help="braking start index (back-wheel timeline)")
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--radius", type=float, default=0.33)
    ap.add_argument("--fr", type=float, default=None, help="measured rear static load share (omit to skip mu)")
    ap.add_argument("--hL", type=float, default=None, help="measured CG height / wheelbase (omit to skip mu)")
    ap.add_argument("--vmin", type=float, default=0.5, help="drop points below this speed (m/s)")
    ap.add_argument("--smooth-sec", type=float, default=0.25, help="Savitzky-Golay window in seconds")
    a = ap.parse_args()

    front, back = load(a.front), load(a.back)
    off = sync(front, back)
    t = back.t.values
    dt = float(np.median(np.diff(t)))
    win = max(5, int(round(a.smooth_sec / dt)) | 1)  # odd window >= 5
    wf_raw = np.interp(t, front.t - off, front.w)
    wf = savgol_filter(wf_raw, win, 3)
    wr = savgol_filter(back.w.values, win, 3)
    dwf = savgol_filter(wf_raw, win, 3, deriv=1, delta=dt)

    i = np.arange(a.start, min(a.end, len(t)))
    v = wf[i] * a.radius
    keep = v > a.vmin
    s = ((wf[i] - wr[i]) / wf[i])[keep]
    acc = (-dwf[i] * a.radius)[keep]

    r = fit(s, acc)
    print(f"time offset {off:+.3f} s | win={win} ({win*dt:.2f} s) | points {keep.sum()} | slip outside [0,1]: {np.mean((s < 0) | (s > 1)):.1%}")
    for k, val in r.items():
        print(f"{k:>12}: {val:.4f}" if isinstance(val, float) else f"{k:>12}: {val}")
    if a.fr is not None and a.hL is not None:
        denom = G * a.fr - r["a_peak"] * a.hL
        mu = r["a_peak"] / denom if denom > 0 else np.nan
        print(f"{'mu_rear':>12}: {mu:.3f}   (f_r={a.fr}, h/L={a.hL})")
    else:
        print(f"{'mu_rear':>12}: skipped (pass measured --fr and --hL)")
    pd.DataFrame({"slip": s, "decel": acc}).to_csv("slip_decel_points.csv", index=False)


if __name__ == "__main__":
    main()
