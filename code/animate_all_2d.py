"""
Unified play-once left-to-right progressive sweep GIF generator for ALL 2D PNGs
in figures/friction_on_a_roll/ and figures/standing_waves/ (excluding *_3d.png).

Automatically detects the exact inner axis rectangle(s) inside the black spines
of every 1-panel, 1x2, and 1x3 figure so titles, legends, spines, and axis labels
stay crisp and static while data, error bars, and trendlines reveal smoothly.
"""
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIG_DIRS = [
    ROOT / "figures" / "friction_on_a_roll",
    ROOT / "figures" / "standing_waves",
]

N_SWEEP = 100
DURATION_MS = 83       # ~12 fps (~8.3 s sweep)
FINAL_HOLD_MS = 2000   # 2.0 s hold on completed graph
TARGET_WIDTH = 1080    # Crisp PowerPoint size, fast rendering


def detect_plot_boxes(arr_rgb):
    """Find inner (x0, y0, x1, y1) rectangles inside solid dark axis spines."""
    h, w, _ = arr_rgb.shape
    dark = (arr_rgb[:, :, 0] < 110) & (arr_rgb[:, :, 1] < 110) & (arr_rgb[:, :, 2] < 110)

    # Vertical runs >= 35% of image height identify left/right panel spines
    col_frac = dark.mean(axis=0)
    v_cols = np.where(col_frac > 0.35)[0]
    if len(v_cols) < 2:
        raise RuntimeError(f"Could not detect vertical spines (found {len(v_cols)} cols)")

    # Group contiguous spine columns into spine bands
    v_groups = []
    for c in v_cols:
        if not v_groups or c > v_groups[-1][-1] + 8:
            v_groups.append([int(c)])
        else:
            v_groups[-1].append(int(c))
    v_edges = [(g[0], g[-1]) for g in v_groups]

    boxes = []
    for i in range(len(v_edges) - 1):
        xl = v_edges[i][1] + 1
        xr = v_edges[i + 1][0] - 1
        if xr - xl < int(w * 0.12):
            continue
        sub = dark[:, xl:xr + 1]
        row_frac = sub.mean(axis=1)
        h_rows = np.where(row_frac > 0.80)[0]
        if len(h_rows) < 2:
            continue
        yt = int(h_rows[0]) + 1
        yb = int(h_rows[-1]) - 1
        if yb - yt < int(h * 0.25):
            continue
        boxes.append((xl + 1, yt + 1, xr - 1, yb - 1))

    if not boxes:
        raise RuntimeError("No plot boxes detected!")
    return boxes


def make_2d_sweep_gif(png_path):
    im = Image.open(png_path).convert("RGB")
    w0, h0 = im.size
    # Detect spines at full resolution before downsampling so thin spines never soften out
    orig_boxes = detect_plot_boxes(np.asarray(im))

    scale = TARGET_WIDTH / float(w0)
    new_w = TARGET_WIDTH
    new_h = int(round(h0 * scale))
    im_r = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
    boxes = [
        (int(np.ceil(x0 * scale)) + 1, int(np.ceil(y0 * scale)) + 1,
         int(np.floor(x1 * scale)) - 1, int(np.floor(y1 * scale)) - 1)
        for (x0, y0, x1, y1) in orig_boxes
    ]
    arr = np.asarray(im_r)

    # Blank base image: keep spines, ticks/labels/titles/legends untouched, fill inner box(es) white
    blank = arr.copy()
    for (x0, y0, x1, y1) in boxes:
        blank[y0:y1 + 1, x0:x1 + 1] = 255

    # Build shared adaptive palette from the final frame so colours never shift
    pal_ref = im_r.quantize(colors=256, method=Image.Quantize.MEDIANCUT)

    frames = []
    durations = []
    for f in range(N_SWEEP):
        t = f / float(N_SWEEP - 1)
        frame_arr = blank.copy()
        for (x0, y0, x1, y1) in boxes:
            x_end = int(round(x0 + (x1 - x0) * t))
            if x_end >= x0:
                frame_arr[y0:y1 + 1, x0:x_end + 1] = arr[y0:y1 + 1, x0:x_end + 1]
        fr_img = Image.fromarray(frame_arr).quantize(palette=pal_ref, dither=Image.Dither.NONE)
        frames.append(fr_img)
        durations.append(DURATION_MS if f < N_SWEEP - 1 else FINAL_HOLD_MS)

    out_path = png_path.with_suffix(".gif")
    frames[0].save(
        out_path, save_all=True, append_images=frames[1:],
        duration=durations, optimize=True,
    )
    sz = out_path.stat().st_size / (1024 * 1024)
    print(f"wrote {out_path.name:40s} | panels={len(boxes)} | frames={len(frames)} | size={sz:.2f} MB")


def main():
    pngs = []
    for d in FIG_DIRS:
        for p in sorted(d.glob("*.png")):
            if not p.stem.endswith("_3d"):
                pngs.append(p)
    print(f"Animating {len(pngs)} 2D figures...")
    for p in pngs:
        make_2d_sweep_gif(p)


if __name__ == "__main__":
    main()
