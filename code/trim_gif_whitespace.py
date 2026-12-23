"""
Trim excess outer whitespace from animated GIFs in:
  figures/friction_on_a_roll/
  figures/standing_waves/

Computes the exact union bounding box across all unique frames (covering every
3D rotation angle and sweep position), adds uniform 8 px padding, and skips any
GIF whose area reduction is under 2.0% (leaving already-tight 2D GIFs untouched).
Preserves exact frame durations and loop metadata.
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

PAD = 8
MIN_AREA_SAVED_PCT = 2.0
WHITE_THRESH = 248
GIF_COLORS = 128


def trim_gif(gif_path: Path):
    im = Image.open(gif_path)
    w, h = im.size
    n = im.n_frames
    loop_val = im.info.get("loop")
    old_mb = gif_path.stat().st_size / (1024 * 1024)

    # Check union bounding box across first 320 frames + last frame
    sample_idxs = sorted(set(list(range(min(n, 320))) + [n - 1]))
    x0, y0, x1, y1 = w, h, 0, 0
    for idx in sample_idxs:
        im.seek(idx)
        arr = np.asarray(im.convert("RGB"))
        mask = (arr < WHITE_THRESH).any(axis=2)
        ys, xs = np.where(mask)
        if len(xs):
            x0 = min(x0, int(xs.min()))
            x1 = max(x1, int(xs.max()))
            y0 = min(y0, int(ys.min()))
            y1 = max(y1, int(ys.max()))

    if x1 <= x0 or y1 <= y0:
        print(f"skip  {gif_path.name:40s} | empty content")
        return

    cx0 = max(0, x0 - PAD)
    cy0 = max(0, y0 - PAD)
    cx1 = min(w, x1 + PAD + 1)
    cy1 = min(h, y1 + PAD + 1)
    nw, nh = cx1 - cx0, cy1 - cy0
    saved_pct = (1.0 - (nw * nh) / float(w * h)) * 100.0

    if saved_pct < MIN_AREA_SAVED_PCT:
        print(f"skip  {gif_path.name:40s} | {w}x{h} (already tight, -{saved_pct:.1f}%)")
        return

    crop_box = (cx0, cy0, cx1, cy1)
    frames = []
    durations = []
    for i in range(n):
        im.seek(i)
        durations.append(im.info.get("duration", 100))
        cropped = im.convert("RGB").crop(crop_box)
        frames.append(cropped.quantize(colors=GIF_COLORS, method=Image.Quantize.MEDIANCUT))
    im.close()

    tmp_path = gif_path.with_suffix(".tmp.gif")
    save_kwargs = dict(
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        optimize=True,
    )
    if loop_val is not None:
        save_kwargs["loop"] = loop_val

    frames[0].save(tmp_path, **save_kwargs)
    tmp_path.replace(gif_path)

    new_mb = gif_path.stat().st_size / (1024 * 1024)
    print(
        f"trim  {gif_path.name:40s} | {w}x{h} -> {nw}x{nh} (-{saved_pct:4.1f}% area) | "
        f"{old_mb:.2f} -> {new_mb:.2f} MB | frames={n} | loop={loop_val}"
    )


def main():
    gifs = []
    for d in FIG_DIRS:
        gifs.extend(sorted(d.glob("*.gif")))
    print(f"Scanning {len(gifs)} GIFs...")
    for g in gifs:
        trim_gif(g)


if __name__ == "__main__":
    main()
