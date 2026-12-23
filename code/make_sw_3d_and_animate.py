"""
Static 3D PNGs (300 dpi) and slow-paced, play-once progressive-sweep GIFs (12 fps)
for the 3-variable Standing Waves datasets:
  1. figures/standing_waves/sw1_mass_3d.png            + sw1_mass_3d_sweep.gif
  2. figures/standing_waves/sw3_inv_length_3d.png      + sw3_inv_length_3d_sweep.gif
  3. figures/standing_waves/sw4_guitar_pct_dev_3d.png  + sw4_guitar_pct_dev_3d_sweep.gif

Reads cleaned CSVs from data/standing_waves/.
"""
import sys
from pathlib import Path

SKILL_SCRIPTS = Path("/Users/smyan/.gemini/config/skills/pro-figures/scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd
from PIL import Image
import pubstyle as ps

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "standing_waves"
FIGS = HERE.parent / "figures" / "standing_waves"
FIGS.mkdir(parents=True, exist_ok=True)

DURATION_MS = 83
DPI = 140
N_SWEEP = 120
FINAL_HOLD = 30

PAL6 = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#000000"]
MARK6 = ["o", "s", "^", "D", "v", "P"]


def style_3d_axes(ax):
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = True
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 1.0))
        axis.pane.set_edgecolor("#CCCCCC")
        axis._axinfo["grid"]["color"] = (0.85, 0.85, 0.85, 1.0)
        axis._axinfo["grid"]["linewidth"] = 0.7


def capture_frame(fig):
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = fig.canvas.buffer_rgba()
    img = Image.frombuffer("RGBA", (w, h), buf, "raw", "RGBA", 0, 1).convert("RGB")
    return img.quantize(colors=256, method=Image.Quantize.MEDIANCUT)


def save_once_gif(frames, out_path):
    frames[0].save(
        out_path, save_all=True, append_images=frames[1:],
        duration=DURATION_MS, optimize=True,
    )
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"wrote {out_path.name} | frames={len(frames)}, dur={len(frames) * DURATION_MS / 1000:.2f} s, size={size_mb:.2f} MB")


def draw_ribbons(ax, series, x_cutoff=None):
    artists = []
    for sr in series:
        xg, zg, yv, col = sr["xg"], sr["zg"], sr["y"], sr["color"]
        if x_cutoff is not None:
            m_c = xg <= x_cutoff
            if np.count_nonzero(m_c) < 2:
                continue
            xg_d, zg_d = xg[m_c], zg[m_c]
            m_p = sr["x_p"] <= x_cutoff + 1e-9
            xp_d, zp_d = sr["x_p"][m_p], sr["z_p"][m_p]
        else:
            xg_d, zg_d = xg, zg
            xp_d, zp_d = sr["x_p"], sr["z_p"]

        yg_d = np.full_like(xg_d, yv)
        verts = [(xg_d[0], yv, 0.0)] + list(zip(xg_d, yg_d, zg_d)) + [(xg_d[-1], yv, 0.0)]
        poly = Poly3DCollection([verts], facecolors=col, edgecolors="none", alpha=0.14)
        ax.add_collection3d(poly)
        artists.append(poly)

        ln, = ax.plot(xg_d, yg_d, zg_d, color=col, lw=2.3, zorder=4)
        artists.append(ln)

        if len(xp_d) > 0:
            pt, = ax.plot(
                xp_d, np.full_like(xp_d, yv), zp_d,
                linestyle="none", marker=sr["marker"],
                mfc="white", mec=col, ms=4.5, mew=1.2, zorder=5,
            )
            artists.append(pt)
    return artists


def build_static_and_sweep(
    stem, title, series,
    xlim, xticks, xlabel,
    ylim, yticks, yticklabels, ylabel,
    zlim, zticks, zlabel,
    x_start, x_end,
    ylabelpad=10, ytick_size=10.0, ytick_ha="left", elev=22.0, azim=-52.0,
):
    # --- Static 300 dpi PNG ---
    ps.apply_style("poster")
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig = plt.figure(figsize=(195 / 25.4, 150 / 25.4))
    ax = fig.add_subplot(111, projection="3d")
    style_3d_axes(ax)

    draw_ribbons(ax, series, x_cutoff=None)
    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels, fontsize=ytick_size, ha=ytick_ha, va="center")
    ax.set_zlim(*zlim)
    ax.set_zticks(zticks)

    ax.set_xlabel(xlabel, labelpad=8)
    ax.set_ylabel(ylabel, labelpad=ylabelpad)
    ax.set_zlabel(zlabel, labelpad=8)
    ax.set_title(title, pad=10)
    ax.view_init(elev=elev, azim=azim)

    png_out = FIGS / f"{stem}.png"
    fig.savefig(png_out, dpi=300, bbox_inches="tight", pad_inches=0.22, facecolor="white")
    plt.close(fig)
    print(f"wrote {png_out.name}")

    # --- Play-once progressive sweep GIF ---
    ps.apply_style("poster")
    matplotlib.rcParams["figure.constrained_layout.use"] = False
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    matplotlib.rcParams["mathtext.default"] = "it"

    fig = plt.figure(figsize=(185 / 25.4, 145 / 25.4), dpi=DPI, facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(left=0.04, right=0.92, bottom=0.05, top=0.90)
    style_3d_axes(ax)

    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels, fontsize=ytick_size, ha=ytick_ha, va="center")
    ax.set_zlim(*zlim)
    ax.set_zticks(zticks)

    ax.set_xlabel(xlabel, labelpad=8)
    ax.set_ylabel(ylabel, labelpad=ylabelpad)
    ax.set_zlabel(zlabel, labelpad=8)
    fig.suptitle(title, y=0.955, fontsize=12.8)
    ax.view_init(elev=elev, azim=azim)

    frames = []
    for xc in np.linspace(x_start, x_end, N_SWEEP):
        arts = draw_ribbons(ax, series, x_cutoff=xc)
        frames.append(capture_frame(fig))
        for a in arts:
            a.remove()

    draw_ribbons(ax, series, x_cutoff=None)
    final_img = capture_frame(fig)
    for _ in range(FINAL_HOLD):
        frames.append(final_img)
    plt.close(fig)
    save_once_gif(frames, FIGS / f"{stem}_sweep.gif")


def make_sw1_mass():
    df = pd.read_csv(DATA / "mass_vs_base_freq.csv")
    sets = ["Set 1", "Set 2", "Set 3"]
    series = []
    print("\n=== SW1: Mass vs. Base Frequency (f = k * sqrt(m)) ===")
    for i, sname in enumerate(sets):
        d = df[df["set"] == sname].sort_values("mass_g")
        m = d["mass_g"].to_numpy(dtype=float)
        f = d["base_freq_Hz"].to_numpy(dtype=float)
        # Least-squares fit through origin: f = k * sqrt(m)
        k = float(np.sum(np.sqrt(m) * f) / np.sum(m))
        f_hat = k * np.sqrt(m)
        r2 = 1.0 - float(np.sum((f - f_hat) ** 2) / np.sum((f - f.mean()) ** 2))
        print(f"  {sname}: k={k:.4f}, R^2={r2:.4f}, n={len(m)}")
        xg = np.linspace(float(m.min()), float(m.max()), 150)
        series.append(dict(
            y=float(i), color=PAL6[i], marker=MARK6[i],
            x_p=m, z_p=f, xg=xg, zg=k * np.sqrt(xg),
        ))

    build_static_and_sweep(
        stem="sw1_mass_3d",
        title="Standing Waves: Base Frequency vs. Mass and Trial Set",
        series=series,
        xlim=(16, 105), xticks=[20, 40, 60, 80, 100], xlabel=r"Mass ($g$)",
        ylim=(-0.4, 2.4), yticks=[0, 1, 2], yticklabels=sets, ylabel="Trial set",
        zlim=(0, 18.5), zticks=[0, 5, 10, 15], zlabel="Base frequency (Hz)",
        x_start=20.0, x_end=102.0,
        ylabelpad=12, ytick_size=10.0, ytick_ha="left", elev=22.0, azim=-52.0,
    )


def make_sw3_inv_length():
    df = pd.read_csv(DATA / "inv_length_vs_freq.csv")
    harms = [2, 3, 4]
    series = []
    print("\n=== SW3: Inverse Length vs. Frequency (f = a*(1/L) + b) ===")
    for i, h in enumerate(harms):
        d = df[df["harmonic"] == h].sort_values("inv_length_m")
        x = d["inv_length_m"].to_numpy(dtype=float)
        f = d["freq_Hz"].to_numpy(dtype=float)
        a, b = np.polyfit(x, f, 1)
        f_hat = a * x + b
        r2 = 1.0 - float(np.sum((f - f_hat) ** 2) / np.sum((f - f.mean()) ** 2))
        print(f"  n={h}: f = {a:.3f}*(1/L) + {b:.3f}, R^2={r2:.4f}, n={len(x)}")
        xg = np.linspace(float(x.min()), float(x.max()), 150)
        series.append(dict(
            y=float(i), color=PAL6[i], marker=MARK6[i],
            x_p=x, z_p=f, xg=xg, zg=a * xg + b,
        ))

    build_static_and_sweep(
        stem="sw3_inv_length_3d",
        title="Standing Waves: Frequency vs. Inverse Length and Harmonic",
        series=series,
        xlim=(0.54, 0.85), xticks=[0.55, 0.65, 0.75, 0.85], xlabel=r"Inverse length ($m^{-1}$)",
        ylim=(-0.4, 2.4), yticks=[0, 1, 2], yticklabels=[r"$n=2$", r"$n=3$", r"$n=4$"], ylabel="Harmonic",
        zlim=(0, 80), zticks=[0, 20, 40, 60, 80], zlabel="Frequency (Hz)",
        x_start=0.55, x_end=0.84,
        ylabelpad=12, ytick_size=10.5, ytick_ha="left", elev=22.0, azim=-52.0,
    )


def make_sw4_guitar():
    df = pd.read_csv(DATA / "guitar_pct_dev.csv")
    labels = ["1st (E4)", "2nd (B3)", "3rd (G3)", "4th (D3)", "5th (A2)", "6th (E2)"]
    series = []
    print("\n=== SW4: Guitar % Deviation vs. Fret and String ===")
    for i, lab in enumerate(labels):
        d = df[df["string_label"] == lab].sort_values("fret")
        x = d["fret"].to_numpy(dtype=float)
        z = d["pct_dev"].to_numpy(dtype=float)
        xg = np.linspace(float(x.min()), float(x.max()), 150)
        zg = np.interp(xg, x, z)
        series.append(dict(
            y=float(i), color=PAL6[i], marker=MARK6[i],
            x_p=x, z_p=z, xg=xg, zg=zg,
        ))
        print(f"  {lab}: range=[{z.min():.2f}%, {z.max():.2f}%], n={len(x)}")

    build_static_and_sweep(
        stem="sw4_guitar_pct_dev_3d",
        title="Standing Waves: Pitch Deviation vs. Fret Number and String",
        series=series,
        xlim=(0.6, 12.4), xticks=[1, 3, 5, 7, 9, 12], xlabel="Fret number",
        ylim=(-0.4, 5.4), yticks=list(range(6)), yticklabels=labels, ylabel="Guitar string",
        zlim=(-4.2, 4.2), zticks=[-4, -2, 0, 2, 4], zlabel=r"Deviation ($\%$)",
        x_start=1.0, x_end=12.0,
        ylabelpad=18, ytick_size=9.2, ytick_ha="left", elev=24.0, azim=-52.0,
    )


def main():
    make_sw1_mass()
    make_sw3_inv_length()
    make_sw4_guitar()


if __name__ == "__main__":
    main()
