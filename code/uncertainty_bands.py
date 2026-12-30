"""
Shared uncertainty tube (3D) and uncertainty band (2D) builders plus
standardized legend handles for Friction On a Roll figures.

Legend titles strictly follow: "Uncertainty", "Main fit", "Mean data".
"""
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import numpy as np


def build_tube_mesh_planar(sg, zg, y0, sig_s, sig_y, sig_a, n_phi=18, z_min=0.0):
    """Build a 3D elliptical tube around a planar curve (s, y0, a(s))."""
    sg = np.asarray(sg, dtype=float)
    zg = np.asarray(zg, dtype=float)
    sig_s_arr = np.broadcast_to(np.asarray(sig_s, dtype=float), sg.shape)
    sig_a_arr = np.broadcast_to(np.asarray(sig_a, dtype=float), zg.shape)

    ds = np.gradient(sg)
    da = np.gradient(zg)
    ux = ds / np.maximum(sig_s_arr, 1e-12)
    uz = da / np.maximum(sig_a_arr, 1e-12)
    L = np.hypot(ux, uz)
    L = np.where(L > 1e-12, L, 1.0)
    nx = -uz / L
    nz = ux / L

    phi = np.linspace(0.0, 2.0 * np.pi, n_phi)[None, :]
    X = sg[:, None] + (sig_s_arr * nx)[:, None] * np.cos(phi)
    Y = np.full((len(sg), 1), float(y0), dtype=float) + float(sig_y) * np.sin(phi)
    Z = zg[:, None] + (sig_a_arr * nz)[:, None] * np.cos(phi)
    if z_min is not None:
        Z = np.clip(Z, z_min, None)
    return X, Y, Z


def build_tube_mesh_3d(xg, yg, zg, sig_x, sig_y, sig_z, n_phi=18, z_min=0.0):
    """Build a twist-free 3D elliptical tube around a space curve (x, y, z)."""
    xg = np.asarray(xg, dtype=float)
    yg = np.asarray(yg, dtype=float)
    zg = np.asarray(zg, dtype=float)
    n = len(xg)

    sx = np.maximum(np.broadcast_to(np.asarray(sig_x, dtype=float), xg.shape), 1e-12)
    sy = np.maximum(np.broadcast_to(np.asarray(sig_y, dtype=float), yg.shape), 1e-12)
    sz = np.maximum(np.broadcast_to(np.asarray(sig_z, dtype=float), zg.shape), 1e-12)

    T = np.column_stack([np.gradient(xg) / sx, np.gradient(yg) / sy, np.gradient(zg) / sz])
    norms = np.linalg.norm(T, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    T = T / norms

    N1 = np.zeros_like(T)
    N2 = np.zeros_like(T)
    ref = np.array([0.0, 0.0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    v = ref - np.dot(ref, T[0]) * T[0]
    v_norm = np.linalg.norm(v)
    N1[0] = v / (v_norm if v_norm > 1e-12 else 1.0)
    N2[0] = np.cross(T[0], N1[0])

    for k in range(1, n):
        v = N1[k - 1] - np.dot(N1[k - 1], T[k]) * T[k]
        v_norm = np.linalg.norm(v)
        if v_norm < 1e-9:
            fallback = np.array([0.0, 0.0, 1.0]) if abs(T[k, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            v = fallback - np.dot(fallback, T[k]) * T[k]
            v_norm = np.linalg.norm(v)
        N1[k] = v / v_norm
        N2[k] = np.cross(T[k], N1[k])

    phi = np.linspace(0.0, 2.0 * np.pi, n_phi)[None, :]
    c = np.cos(phi)
    s = np.sin(phi)
    X = xg[:, None] + sx[:, None] * (N1[:, 0:1] * c + N2[:, 0:1] * s)
    Y = yg[:, None] + sy[:, None] * (N1[:, 1:2] * c + N2[:, 1:2] * s)
    Z = zg[:, None] + sz[:, None] * (N1[:, 2:3] * c + N2[:, 2:3] * s)
    if z_min is not None:
        Z = np.clip(Z, z_min, None)
    return X, Y, Z


def draw_2d_uncertainty_band(ax, xg, yg, sig_x, sig_y, color, alpha=0.11, y_min=0.0, zorder=1.5):
    """Draw a closed 2D elliptical uncertainty band normal to the curve."""
    xg = np.asarray(xg, dtype=float)
    yg = np.asarray(yg, dtype=float)
    if len(xg) < 2:
        return None
    sx = np.maximum(np.broadcast_to(np.asarray(sig_x, dtype=float), xg.shape), 1e-12)
    sy = np.maximum(np.broadcast_to(np.asarray(sig_y, dtype=float), yg.shape), 1e-12)

    dx = np.gradient(xg)
    dy = np.gradient(yg)
    ux = dx / sx
    uy = dy / sy
    L = np.hypot(ux, uy)
    L = np.where(L > 1e-12, L, 1.0)
    nx = -uy / L
    ny = ux / L

    x_hi = xg + sx * nx
    y_hi = yg + sy * ny
    x_lo = xg - sx * nx
    y_lo = yg - sy * ny
    if y_min is not None:
        y_hi = np.clip(y_hi, y_min, None)
        y_lo = np.clip(y_lo, y_min, None)

    verts = np.vstack([
        np.column_stack([x_hi, y_hi]),
        np.column_stack([x_lo[::-1], y_lo[::-1]]),
    ])
    poly = mpatches.Polygon(verts, closed=True, facecolor=color, edgecolor="none", alpha=alpha, zorder=zorder)
    ax.add_patch(poly)
    return poly


def standard_legend_handles(patch_color="#555555", line_color="#333333", marker_color="#333333", ls="-"):
    """Return standardized 3-item legend handles: Uncertainty, Main fit, Mean data."""
    return [
        mpatches.Patch(facecolor=patch_color, edgecolor=patch_color, alpha=0.16, label="Uncertainty"),
        mlines.Line2D([], [], color=line_color, lw=2.2, ls=ls, label="Main fit"),
        mlines.Line2D(
            [], [], color=marker_color, marker="o", mfc="white", mec=marker_color,
            ms=5.2, mew=1.3, ls="none", label="Mean data",
        ),
    ]
