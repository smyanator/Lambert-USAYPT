"""
Step 1: digitize the team's braking plots (PNG) into numbers.

Reads the "Radius=0.33" folder downloaded from Drive and writes:
  data/digitized_braking_points.csv  every blue scatter point from each per-run plot
  data/aggregated_means.csv          the black dashed "Mean" line from each Aggregated plot

How it works:
  - finds the axes box from the long black spine lines
  - reads the tick labels with Tesseract OCR and fits pixel -> value for each axis
    (tick labels that disagree with the line by > 3 px are dropped as OCR misreads)
  - per-run plots: blue (#1f77b4) marker blobs; blobs bigger than one marker are split
    with k-means into round(area / median marker area) points
  - aggregated plots: near-black pixels inside the axes (legend masked out), median
    height per pixel column = the team's mean curve

Needs: numpy, pandas, pillow, scipy, opencv-python, pytesseract + the tesseract program.
Usage:
  python digitize_plots.py "/path/to/Radius=0.33"
"""
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytesseract
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"

PRESSURE = {1: "10 PSI", 2: "5 PSI", 3: "15 PSI", 4: "20 PSI", 5: "25 PSI"}
SPEED = {1: "7-7.5 rad/s", 2: "7.5-8.5 rad/s", 3: "6-7 rad/s", 4: "5+ rad/s"}


def load(p):
    return np.array(Image.open(p).convert("RGB")).astype(int)


def longest_run(arr):
    best = cur = 0
    for v in arr:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def find_spines(im):
    dark = im.sum(axis=2) < 250
    H, W = dark.shape
    rows = [y for y in range(H) if longest_run(dark[y]) > 0.4 * W]
    cols = [x for x in range(W) if longest_run(dark[:, x]) > 0.4 * H]
    return rows, cols


def ocr_numbers(crop, scale=4):
    crop = np.pad(crop.astype(np.uint8), ((10, 10), (20, 10), (0, 0)), constant_values=255)
    g = Image.fromarray(crop).convert("L")
    g = g.resize((g.width * scale, g.height * scale), Image.LANCZOS)
    d = pytesseract.image_to_data(
        g, config="--psm 11 -c tessedit_char_whitelist=0123456789.-−",
        output_type=pytesseract.Output.DICT)
    out = []
    for t, l, tp, w, h, c in zip(d["text"], d["left"], d["top"], d["width"], d["height"], d["conf"]):
        t = t.strip().replace("−", "-")
        if re.fullmatch(r"-?\d*\.?\d+", t) and float(c) > 30:
            out.append((float(t), (l + w / 2) / scale - 20, (tp + h / 2) / scale - 10))
    return out


def robust_line(pairs):
    """Fit pixel = a*value + b, dropping OCR misreads. Returns (a, b) or None."""
    if len(pairs) < 3:
        return None
    v = np.array([p[0] for p in pairs])
    px = np.array([p[1] for p in pairs])
    keep = np.ones(len(v), bool)
    for _ in range(4):
        a, b = np.polyfit(v[keep], px[keep], 1)
        new = np.abs(px - (a * v + b)) < 3
        if new.sum() < 2 or (new == keep).all():
            break
        keep = new
    return (a, b) if keep.sum() >= 3 else None


def gridline_y(im, top, bot, left, right):
    """Fallback for the y axis: light-grey horizontal gridlines (pixel rows)."""
    inner = im[top + 2:bot - 1, left + 2:right - 2]
    grey = ((inner.min(axis=2) > 180) & (inner.max(axis=2) < 235) & (np.ptp(inner, axis=2) < 12)).sum(axis=1)
    rows = np.where(grey > 0.15 * inner.shape[1])[0] + top + 2
    groups = np.split(rows, np.where(np.diff(rows) > 2)[0] + 1)
    return sorted(g.mean() for g in groups if len(g))


def calibrate(im, y_fallback_values=None):
    rows, cols = find_spines(im)
    top, bot, left, right = min(rows), max(rows), min(cols), max(cols)
    H, W, _ = im.shape
    x0 = max(0, left - 30)
    xl = [(v, cx + x0) for v, cx, _ in ocr_numbers(im[bot + 2:min(H, bot + 30), x0:W])]
    fx = robust_line(xl)
    fy = None
    for w in (60, 40, 30, 24, 20):  # narrow crops avoid the rotated axis title
        y0, xx = max(0, top - 12), max(0, left - w)
        yl = [(v, cy + y0) for v, _, cy in ocr_numbers(im[y0:min(H, bot + 12), xx:left - 3])]
        fy = robust_line(yl)
        if fy:
            break
    if fy is None and y_fallback_values is not None:
        g = gridline_y(im, top, bot, left, right)
        if len(g) != len(y_fallback_values):
            raise ValueError(f"y-axis OCR failed and gridline count ({len(g)}) != fallback ({len(y_fallback_values)})")
        print(f"  [warning] y-axis OCR failed; using {len(g)} gridlines with fallback {y_fallback_values}")
        a, b = np.polyfit(y_fallback_values, g, 1)
        fy = (a, b)
    if fx is None or fy is None:
        raise ValueError("axis calibration failed")
    return fx, fy, (top, bot, left, right)


def blue_points(im, box):
    top, bot, left, right = box
    sub = im[top + 2:bot - 1, left + 2:right - 1]
    r, g, b = sub[..., 0], sub[..., 1], sub[..., 2]
    mask = (b > 140) & (r < 120) & (g > 80) & (g < 170) & (b - r > 60)
    lab, n = ndimage.label(mask)
    if n == 0:
        return np.empty((0, 2))
    objs = ndimage.find_objects(lab)
    areas = np.array([(lab[o] == i + 1).sum() for i, o in enumerate(objs)])
    single = np.median(areas[areas >= 6])
    pts = []
    for i, (o, A) in enumerate(zip(objs, areas)):
        if A < 6:
            continue
        comp = np.argwhere(lab[o] == i + 1) + np.array([o[0].start, o[1].start])
        k = max(1, int(round(A / single)))
        if k == 1:
            cy, cx = comp.mean(0)
            pts.append((cx, cy))
        else:
            Z = comp[:, ::-1].astype(np.float32)
            cv2.setRNGSeed(0)
            crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
            _, _, centers = cv2.kmeans(Z, min(k, len(Z)), None, crit, 3, cv2.KMEANS_PP_CENTERS)
            pts += [tuple(c) for c in centers]
    return np.array(pts) + np.array([left + 2, top + 2])


def to_data(px, fx, fy):
    return (px[:, 0] - fx[1]) / fx[0], (px[:, 1] - fy[1]) / fy[0]


def condition(kind, cond):
    if kind == "pressure":
        return PRESSURE[cond]
    if kind == "speed":
        return SPEED[cond]
    return f"Surface {cond}"


def digitize_runs(base):
    groups = {"REVERSE-PRESSURE": "pressure", "REVERSE-SURFACE": "surface", "REVERSE-SPEED": "speed"}
    rows = []
    for folder, kind in groups.items():
        for f in sorted((base / folder).glob("*.png")):
            m = re.search(r"_T(\d+)-(\d+)", f.name)
            im = load(f)
            fx, fy, box = calibrate(im)
            xs, ys = to_data(blue_points(im, box), fx, fy)
            for x, y in zip(xs, ys):
                rows.append(dict(kind=kind, cond=int(m.group(1)), run=int(m.group(2)), file=f.name,
                                 condition=condition(kind, int(m.group(1))), slip=x, accel=y))
            print(f"{f.name}: {len(xs)} points")
    return pd.DataFrame(rows)


def digitize_aggregated(base):
    out = []
    for folder, kind in {"Aggregated Pressure": "pressure", "Aggregated Speed": "speed",
                         "Aggregated Surface": "surface"}.items():
        for f in sorted((base / folder).glob("*.png")):
            im = load(f)
            # the 7-7.5 rad/s plot's y ticks (0..4) defeat OCR; fall back to its gridlines
            fx, fy, (top, bot, left, right) = calibrate(im, y_fallback_values=[4, 3, 2, 1, 0])
            d = pytesseract.image_to_data(Image.fromarray(im.astype(np.uint8)),
                                          output_type=pytesseract.Output.DICT)
            words = [(l, tp, w, h) for t, l, tp, w, h in
                     zip(d["text"], d["left"], d["top"], d["width"], d["height"])
                     if t.strip() in ("Trial", "Mean", "Run")]
            mask = np.zeros(im.shape[:2], bool)
            mask[top + 3:bot - 2, left + 3:right - 2] = True
            if words:  # mask out the legend (text plus its line samples)
                lx = min(w[0] for w in words) - 60
                ty = min(w[1] for w in words) - 8
                ly = max(w[1] + w[3] for w in words) + 8
                mask[max(0, ty):ly, lx:] = False
            ys, xs = np.where((im.max(axis=2) < 70) & mask)
            cols = np.unique(xs)
            cy = np.array([np.median(ys[xs == c]) for c in cols])
            out.append(pd.DataFrame({"kind": kind, "file": f.name,
                                     "slip": (cols - fx[1]) / fx[0],
                                     "accel": (cy - fy[1]) / fy[0]}))
            print(f"{f.name}: mean line, {len(cols)} columns")
    return pd.concat(out)


if __name__ == "__main__":
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "plots" / "Radius=0.33"
    DATA.mkdir(exist_ok=True)
    digitize_runs(base).to_csv(DATA / "digitized_braking_points.csv", index=False)
    digitize_aggregated(base).to_csv(DATA / "aggregated_means.csv", index=False)
    print("written to", DATA)
