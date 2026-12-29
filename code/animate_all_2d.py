"""
Unified play-once left-to-right progressive sweep GIF generator for 2D figures
in exact HD 16:9 widescreen (1280x720) for PowerPoint:
  - 100 frames, 83 ms/frame (~8.3 s progressive reveal), 2500 ms final hold
  - 256-color shared adaptive palette (crisp, tiny file size, play-once)

Automatically detects the exact inner axis rectangle(s) inside the dark spines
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

TARGET_WIDTH = 1280
TARGET_HEIGHT = 720
N_SWEEP = 60
DURATION_MS = 60
FINAL_HOLD_MS = 2500
GIF_COLORS = 256


def detect_plot_boxes(arr_rgb):
    """Find inner (x0, y0, x1, y1) rectangles inside solid dark axis spines."""
    h, w, _ = arr_rgb.shape
    dark = (arr_rgb[:, :, 0] < 110) & (arr_rgb[:, :, 1] < 110) & (arr_rgb[:, :, 2] < 110)

    col_frac = dark.mean(axis=0)
    v_cols = np.where(col_frac > 0.55)[0]
    if len(v_cols) < 2:
        raise RuntimeError(f"Could not detect vertical spines (found {len(v_cols)} cols)")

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


def _fit_to_size(im, orig_boxes, target_w, target_h):
    """Fit input PNG into exact target_w x target_h centered on white; map plot boxes."""
    w0, h0 = im.size
    scale = min(target_w / float(w0), target_h / float(h0))
    rw = int(round(w0 * scale))
    rh = int(round(h0 * scale))
    im_r = im.resize((rw, rh), Image.Resampling.LANCZOS)

    ox = (target_w - rw) // 2
    oy = (target_h - rh) // 2
    canvas = Image.new("RGB", (target_w, target_h), (255, 255, 255))
    canvas.paste(im_r, (ox, oy))

    boxes = [
        (
            ox + int(np.ceil(x0 * scale)) + 1,
            oy + int(np.ceil(y0 * scale)) + 1,
            ox + int(np.floor(x1 * scale)) - 1,
            oy + int(np.floor(y1 * scale)) - 1,
        )
        for (x0, y0, x1, y1) in orig_boxes
    ]
    return canvas, boxes


def make_2d_sweep_gif(png_path, target_size=(TARGET_WIDTH, TARGET_HEIGHT)):
    target_w, target_h = target_size
    png_path = Path(png_path)
    im = Image.open(png_path).convert("RGB")
    orig_boxes = detect_plot_boxes(np.asarray(im))
    full_img, boxes = _fit_to_size(im, orig_boxes, target_w, target_h)
    arr = np.asarray(full_img)

    blank = arr.copy()
    for (x0, y0, x1, y1) in boxes:
        blank[y0:y1 + 1, x0:x1 + 1] = 255

    pal_ref = full_img.quantize(colors=GIF_COLORS, method=Image.Quantize.MEDIANCUT)

    frames, durations = [], []
    for i in range(N_SWEEP):
        t = i / float(N_SWEEP - 1)
        if i == N_SWEEP - 1:
            sw_img = full_img
        else:
            frame_arr = blank.copy()
            for (x0, y0, x1, y1) in boxes:
                x_end = int(round(x0 + (x1 - x0) * t))
                if x_end >= x0:
                    frame_arr[y0:y1 + 1, x0:x_end + 1] = arr[y0:y1 + 1, x0:x_end + 1]
            sw_img = Image.fromarray(frame_arr)
        frames.append(sw_img.quantize(palette=pal_ref, dither=Image.Dither.NONE))
        durations.append(DURATION_MS if i < N_SWEEP - 1 else FINAL_HOLD_MS)

    out_path = png_path.with_suffix(".gif")
    frames[0].save(
        out_path, save_all=True, append_images=frames[1:],
        duration=durations, optimize=True,
    )
    sz = out_path.stat().st_size / (1024 * 1024)
    print(f"wrote {out_path.name:40s} | {target_w}x{target_h} | panels={len(boxes)} | frames={len(frames)} | dur={sum(durations)/1000:.2f} s | size={sz:.2f} MB")


def main():
    pngs = []
    for d in FIG_DIRS:
        for p in sorted(d.glob("*.png")):
            if not p.stem.endswith("_3d"):
                pngs.append(p)
    print(f"Animating {len(pngs)} 2D figures (sweep-only; FR 1280x720, SW 960x720)...")
    for p in pngs:
        size = (960, 720) if p.parent.name == "standing_waves" else (TARGET_WIDTH, TARGET_HEIGHT)
        make_2d_sweep_gif(p, target_size=size)


if __name__ == "__main__":
    main()
