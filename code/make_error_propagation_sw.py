"""
Standing Waves: Error Propagation and Uncertainty Band GIF
  figures/standing_waves/sw7_error_propagation.gif (960x720 exact 4:3)

Evaluates analytical Mersenne error propagation:
  f0 = (1 / 2L) * sqrt(T / mu),  T = m * g
  sigma_f0 / f0 = sqrt((sigma_L / L)^2 + (0.5 * sigma_T / T)^2 + (0.5 * sigma_mu / mu)^2)

Standard instrument estimates:
  - String length:        L = 1.20 +/- 0.002 m  (sigma_L / L = 0.17%)
  - Hanging mass:         sigma_m = 0.5 g       (m in 20..100 g, T = 0.196..0.981 N)
  - Linear mass density:  sigma_mu / mu = 1.5%  (0.5 * sigma_mu / mu = 0.75%)

Compares the propagated uncertainty band (+/- sigma_f0 in Hz) against all 34
measured sw1 residuals from data/standing_waves/mass_vs_base_freq.csv.

Standardized 2D animation: 60 frames, 60 ms/frame, 2500 ms hold = 6.04 s, play-once.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "standing_waves"
FIGS = HERE.parent / "figures" / "standing_waves"
PREVIEW_DIR = Path("/Users/smyan/.gemini/antigravity/brain/9ca8046d-a043-4e4c-987a-606b19be2e7a/scratch")
OUT_GIF = FIGS / "sw7_error_propagation.gif"
OUT_PNG = PREVIEW_DIR / "preview_sw7_error_propagation.png"

G_ACCEL = 9.81
L_M = 1.20
SIGMA_L = 0.002
SIGMA_M_G = 0.5
REL_MU = 0.015

# Standardized 2D animation settings (960x720 exact 4:3, 6.04 s play-once)
WIDTH_PX, HEIGHT_PX = 960, 720
GIF_DPI = 80
PNG_DPI = 150
N_SWEEP = 60
DURATION_MS = 60
FINAL_HOLD_MS = 2500
GIF_COLORS = 128

C_TOT = "#111827"
C_T = "#0072B2"
C_MU = "#009E73"
C_L = "#E69F00"
C_RES = "#D55E00"


def load_sw1_residuals():
    df = pd.read_csv(DATA / "mass_vs_base_freq.csv")
    m_g = df["mass_g"].to_numpy(dtype=float)
    T = (m_g / 1000.0) * G_ACCEL
    sqrt_T = np.sqrt(T)
    f0 = df["base_freq_Hz"].to_numpy(dtype=float)

    slope, intercept = np.polyfit(sqrt_T, f0, 1)
    f_fit = slope * sqrt_T + intercept
    resid = f0 - f_fit
    rmse = float(np.sqrt(np.mean(resid ** 2)))

    # Propagated relative and absolute uncertainty at each measured point
    rel_L = SIGMA_L / L_M
    rel_T_half = 0.5 * (SIGMA_M_G / m_g)
    rel_mu_half = 0.5 * REL_MU
    rel_tot = np.sqrt(rel_L ** 2 + rel_T_half ** 2 + rel_mu_half ** 2)
    sigma_f_hz = rel_tot * f_fit
    within_band = int(np.count_nonzero(np.abs(resid) <= sigma_f_hz))
    print("=== Standing Waves Error Propagation ===")
    print(f"  sw1 linear fit: f0 = {slope:.4f}*sqrt(T) + {intercept:.4f} Hz, RMSE = {rmse:.4f} Hz")
    print(f"  Propagated rel uncertainty: {rel_tot.min()*100:.2f}% (at 100 g) to {rel_tot.max()*100:.2f}% (at 20 g)")
    print(f"  Propagated sigma_f0 (Hz)  : {sigma_f_hz.min():.3f} to {sigma_f_hz.max():.3f} Hz")
    print(f"  Points within +/-1 sigma  : {within_band}/{len(resid)} ({within_band/len(resid)*100:.1f}%)")

    return dict(
        sqrt_T=sqrt_T, T=T, f0=f0, f_fit=f_fit, resid=resid,
        slope=slope, intercept=intercept, rmse=rmse,
        sigma_f_hz=sigma_f_hz, within_band=within_band, n=len(resid),
    )


def build_figure(data, dpi):
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["mathtext.fontset"] = "cm"

    fig = plt.figure(figsize=(WIDTH_PX / GIF_DPI, HEIGHT_PX / GIF_DPI), dpi=dpi, facecolor="white")
    ax1 = fig.add_axes([0.115, 0.545, 0.835, 0.305], facecolor="white")
    ax2 = fig.add_axes([0.115, 0.145, 0.835, 0.295], facecolor="white")

    fig.text(0.50, 0.955, "Standing Waves: Error Propagation Analysis",
             ha="center", va="top", fontsize=22.0, fontweight="bold", color="#111111")

    # Panel A static setup
    ax1.set_xlim(0.18, 1.02)
    ax1.set_ylim(0.0, 1.85)
    ax1.set_xlabel("String Tension, T (N)", fontsize=10.8, fontweight="bold", labelpad=5)
    ax1.set_ylabel("Relative Uncertainty (%)", fontsize=10.8, fontweight="bold", labelpad=6)
    ax1.set_title("A. Propagated Relative Uncertainty Components", fontsize=12.0, fontweight="bold", pad=7)
    ax1.grid(color="#E5E7EB", lw=0.8, zorder=0)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)
    ax1.spines["left"].set_color("#333333")
    ax1.spines["bottom"].set_color("#333333")
    ax1.tick_params(labelsize=9.6)

    # Panel B static setup
    ax2.set_xlim(0.42, 1.02)
    ax2.set_ylim(-0.55, 0.55)
    ax2.axhline(0.0, color="#6B7280", ls="--", lw=1.0, zorder=1)
    ax2.set_xlabel(r"Square Root of Tension, $\sqrt{T}$ ($\mathrm{N}^{1/2}$)", fontsize=10.8, fontweight="bold", labelpad=5)
    ax2.set_ylabel(r"Residual, $f_0 - f_{\mathrm{fit}}$ (Hz)", fontsize=10.8, fontweight="bold", labelpad=6)
    ax2.set_title(r"B. Measured $f_0$ Residuals vs. Propagated $\pm 1\sigma$ Band (RMSE = %.3f Hz)" % data["rmse"],
                  fontsize=12.0, fontweight="bold", pad=7)
    ax2.grid(color="#E5E7EB", lw=0.8, zorder=0)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    ax2.spines["left"].set_color("#333333")
    ax2.spines["bottom"].set_color("#333333")
    ax2.tick_params(labelsize=9.6)

    # Footnote + credit
    fig.text(
        0.50, 0.048,
        r"Standard estimates: $L = 1.20 \pm 0.002$ m (0.17%), $\sigma_m = 0.5$ g, "
        r"$\sigma_\mu / \mu = 1.5\%$  |  "
        rf"{data['within_band']}/{data['n']} points inside propagated $\pm 1\sigma$ band",
        ha="center", va="bottom", fontsize=8.8, color="#4B5563",
    )
    fig.text(0.018, 0.014, "Code and Graphs by Smyan Reddy",
             fontsize=9.0, color="#666666", ha="left", va="bottom")

    return fig, ax1, ax2


def draw_frame(ax1, ax2, data, frac):
    arts = []

    # Panel A curves vs Tension T
    T_full = np.linspace(0.18, 1.02, 220)
    T_cut = 0.18 + (1.02 - 0.18) * frac
    mA = T_full <= T_cut + 1e-9
    Tg = T_full[mA]
    if len(Tg) >= 2:
        rel_L = np.full_like(Tg, (SIGMA_L / L_M) * 100.0)
        rel_mu = np.full_like(Tg, 0.5 * REL_MU * 100.0)
        rel_T = 0.5 * ((SIGMA_M_G / 1000.0 * G_ACCEL) / Tg) * 100.0
        rel_tot = np.sqrt(rel_L ** 2 + rel_mu ** 2 + rel_T ** 2)

        l1, = ax1.plot(Tg, rel_tot, color=C_TOT, lw=2.5, label=r"Total $\sigma_{f_0}/f_0$", zorder=5)
        l2, = ax1.plot(Tg, rel_T, color=C_T, lw=2.1, ls="--", label=r"Tension $\frac{1}{2}\sigma_T/T$", zorder=4)
        l3, = ax1.plot(Tg, rel_mu, color=C_MU, lw=2.0, ls="-.", label=r"Mass density $\frac{1}{2}\sigma_\mu/\mu$", zorder=3)
        l4, = ax1.plot(Tg, rel_L, color=C_L, lw=2.0, ls=":", label=r"Length $\sigma_L/L$", zorder=3)
        arts.extend([l1, l2, l3, l4])
    if frac >= 0.999:
        leg1 = ax1.legend(loc="upper right", ncol=2, frameon=True, facecolor="white",
                          edgecolor="#E5E7EB", fontsize=8.8, columnspacing=1.2)
        arts.append(leg1)

    # Panel B propagated band + measured residuals vs sqrt(T)
    x_full = np.linspace(0.42, 1.02, 220)
    x_cut = 0.42 + (1.02 - 0.42) * frac
    mB = x_full <= x_cut + 1e-9
    xg = x_full[mB]
    if len(xg) >= 2:
        Tg_b = xg ** 2
        f_fit_b = data["slope"] * xg + data["intercept"]
        rel_L_b = SIGMA_L / L_M
        rel_mu_b = 0.5 * REL_MU
        rel_T_b = 0.5 * ((SIGMA_M_G / 1000.0 * G_ACCEL) / Tg_b)
        sig_b = np.sqrt(rel_L_b ** 2 + rel_mu_b ** 2 + rel_T_b ** 2) * f_fit_b
        band = ax2.fill_between(xg, -sig_b, sig_b, color=C_T, alpha=0.18,
                                label=r"Propagated $\pm 1\sigma_{f_0}$ band", zorder=2)
        u_ln, = ax2.plot(xg, sig_b, color=C_T, lw=1.2, alpha=0.75, zorder=2)
        l_ln, = ax2.plot(xg, -sig_b, color=C_T, lw=1.2, alpha=0.75, zorder=2)
        arts.extend([band, u_ln, l_ln])

    pm = data["sqrt_T"] <= x_cut + 1e-9
    if np.any(pm):
        pts, = ax2.plot(data["sqrt_T"][pm], data["resid"][pm], linestyle="none",
                        marker="o", mfc="white", mec=C_RES, ms=5.8, mew=1.5,
                        label="Measured residuals (n=34)", zorder=4)
        arts.append(pts)
    if frac >= 0.999:
        leg2 = ax2.legend(loc="upper right", ncol=2, frameon=True, facecolor="white",
                          edgecolor="#E5E7EB", fontsize=8.8, columnspacing=1.2)
        arts.append(leg2)
    return arts


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    data = load_sw1_residuals()

    # Static crisp PNG preview in scratch/
    fig_png, ax1_p, ax2_p = build_figure(data, PNG_DPI)
    draw_frame(ax1_p, ax2_p, data, 1.0)
    fig_png.savefig(OUT_PNG, dpi=PNG_DPI, facecolor="white")
    plt.close(fig_png)
    print(f"Wrote preview {OUT_PNG}")

    # Standardized 2D sweep GIF in repo (0 PNGs in repo)
    fig_gif, ax1_g, ax2_g = build_figure(data, GIF_DPI)
    frames, durations = [], []
    for k in range(N_SWEEP):
        t = k / float(N_SWEEP - 1)
        ease = 0.5 * (1.0 - np.cos(np.pi * t))
        temps = draw_frame(ax1_g, ax2_g, data, ease if k < N_SWEEP - 1 else 1.0)
        fig_gif.canvas.draw()
        buf = fig_gif.canvas.buffer_rgba()
        img = Image.frombuffer("RGBA", (WIDTH_PX, HEIGHT_PX), buf, "raw", "RGBA", 0, 1).convert("RGB")
        frames.append(img.quantize(colors=GIF_COLORS, method=Image.Quantize.MEDIANCUT))
        durations.append(DURATION_MS if k < N_SWEEP - 1 else FINAL_HOLD_MS)
        for a in temps:
            a.remove()
    plt.close(fig_gif)

    frames[0].save(OUT_GIF, save_all=True, append_images=frames[1:], duration=durations, optimize=True)
    sz = OUT_GIF.stat().st_size / (1024 * 1024)
    print(f"Wrote {OUT_GIF.name} | size=({WIDTH_PX}, {HEIGHT_PX}), frames={len(frames)}, dur={sum(durations)/1000:.2f} s, size={sz:.2f} MB")


if __name__ == "__main__":
    main()
