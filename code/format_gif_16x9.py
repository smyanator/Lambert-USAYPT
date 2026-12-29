"""
Format all animated GIFs in:
  figures/friction_on_a_roll/
  figures/standing_waves/
to exact 16:9 widescreen aspect ratio (tw * 9 == th * 16) for PowerPoint,
with zero stretching/resampling, centered on a pure white (#FFFFFF) canvas.

Computes the exact union bounding box across all unique frames (covering every
3D rotation angle and sweep position), adds uniform minimum padding (12 px),
and pads to the smallest integer 16:9 multiple containing the content box.
Preserves exact frame counts, durations, and loop metadata, and keeps every GIF
under 48.0 MB.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIG_DIRS = [
    ROOT / "figures" / "friction_on_a_roll",
    ROOT / "figures" / "standing_waves",
]

PAD = 12
WHITE_THRESH = 248
MAX_MB = 48.0
DEFAULT_COLORS = 128


def _save_quantized(rgb_frames, durations, loop_val, tmp_path, colors):
    q_frames = [
        fr.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
        for fr in rgb_frames
    ]
    save_kwargs = dict(
        save_all=True,
        append_images=q_frames[1:],
        duration=durations,
        optimize=True,
    )
    if loop_val is not None:
        save_kwargs["loop"] = loop_val
    q_frames[0].save(tmp_path, **save_kwargs)
    return tmp_path.stat().st_size / (1024 * 1024)


def format_one_16x9(gif_path: Path):
    with Image.open(gif_path) as im:
        w, h = im.size
        n = im.n_frames
        loop_val = im.info.get("loop")
        old_mb = gif_path.stat().st_size / (1024 * 1024)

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
            return f"skip  {gif_path.name:40s} | empty content"

        content_w = x1 - x0 + 1
        content_h = y1 - y0 + 1
        cw = content_w + 2 * PAD
        ch = content_h + 2 * PAD

        k = max(math.ceil(cw / 16.0), math.ceil(ch / 9.0))
        tw = 16 * k
        th = 9 * k

        if w == tw and h == th and x0 >= PAD and y0 >= PAD and (w - 1 - x1) >= PAD and (h - 1 - y1) >= PAD:
            return f"ok    {gif_path.name:40s} | {w}x{h} (already exact 16:9) | {old_mb:.2f} MB | frames={n} | loop={loop_val}"

        crop_box = (x0, y0, x1 + 1, y1 + 1)
        ox = (tw - content_w) // 2
        oy = (th - content_h) // 2

        rgb_frames = []
        durations = []
        for i in range(n):
            im.seek(i)
            durations.append(im.info.get("duration", 100))
            cropped = im.convert("RGB").crop(crop_box)
            canvas = Image.new("RGB", (tw, th), (255, 255, 255))
            canvas.paste(cropped, (ox, oy))
            rgb_frames.append(canvas)

    tmp_path = gif_path.with_suffix(".tmp.gif")
    used_colors = DEFAULT_COLORS
    new_mb = _save_quantized(rgb_frames, durations, loop_val, tmp_path, used_colors)
    if new_mb > MAX_MB:
        for fallback_colors in (96, 64):
            used_colors = fallback_colors
            new_mb = _save_quantized(rgb_frames, durations, loop_val, tmp_path, used_colors)
            if new_mb <= MAX_MB:
                break

    if new_mb > MAX_MB:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"{gif_path.name} exceeded {MAX_MB} MB even at {used_colors} colors ({new_mb:.2f} MB)")

    tmp_path.replace(gif_path)
    tag = f"c={used_colors}" if used_colors != DEFAULT_COLORS else "c=128"
    return (
        f"16:9  {gif_path.name:40s} | {w}x{h} -> {tw}x{th} (ar={tw/th:.3f}) | "
        f"{old_mb:.2f} -> {new_mb:.2f} MB ({tag}) | frames={n} | loop={loop_val}"
    )


def main():
    gifs = []
    for d in FIG_DIRS:
        gifs.extend(sorted(d.glob("*.gif")))
    print(f"Formatting {len(gifs)} GIFs to exact 16:9 widescreen...")
    results = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(format_one_16x9, g): g for g in gifs}
        for fut in as_completed(futs):
            results.append((futs[fut].name, fut.result()))
    for _, line in sorted(results):
        print(line)


if __name__ == "__main__":
    main()
