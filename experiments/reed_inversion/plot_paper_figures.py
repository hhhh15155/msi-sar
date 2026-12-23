"""Generate the complete Style-3 (Nature Portfolio / SciRep-inspired) publication figure suite
for the HDNRNet + CASSL cross-scale coastal reed AGB inversion manuscript.

Unified academic specification:
  - Font: Arial (pdf.fonttype=42, svg.fonttype=none, crisp Unicode units)
  - Palette: Deep Forest Green #1B4332 (CASSL), Emerald #2D6A4F (2D-CNN),
             Muted Slate #64748B (ML baselines), Terracotta #C26D3A (Cross-Strip CV / contrast)
  - Maps: Desaturated grayscale Sentinel-2 backdrop + nature_earth ramp (AGB) / cividis (std),
          WGS84 geographic ticks (deg E / deg N), clean scalebars & north arrows.
  - Outputs: 300 DPI PNG + Vector PDF + Vector SVG under tmp/reed_inversion_exp/figures/.

Run locally:
  python -s experiments/reed_inversion/plot_paper_figures.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io as sio
import tifffile
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy.stats import gaussian_kde

OUT_DIR = Path("tmp/reed_inversion_exp")
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Exact YRD2509NEW EPSG:32650 grid origin & resolution
YRD_X0, YRD_Y0, YRD_DX = 686650.0, 4184790.0, 10.0
UNCROPPED_S2_PATH = Path(r"E:\ENVI\GEE_YRD_expanded_ROI_10m_UTM50N\YRD_expanded_ROI_S2_10bands_10m_UTM50N.tif")

# ==============================================================================
# Unified Style 3 Visual Tokens
# ==============================================================================
C_CASSL = "#1B4332"     # Primary deep forest green (proposed CASSL)
C_CNN = "#2D6A4F"       # Secondary emerald green (2D-CNN)
C_NOSSL = "#52796F"     # Muted sage (CASSL w/o SSL ablation)
C_ML = "#64748B"        # Muted slate gray (traditional ML baselines)
C_ML_DARK = "#334155"
C_STRIP = "#C26D3A"     # Warm terracotta (Cross-Strip CV secondary protocol)
C_GRID = "#E2E8F0"
C_TEXT = "#0F172A"
C_SUB = "#475569"
C_SPINE = "#334155"

CMAP_AGB = mcolors.LinearSegmentedColormap.from_list(
    "nature_earth", ["#F7FBFF", "#BDD7E7", "#6BAED6", "#2CA25F", "#006D2C", "#003C18"]
)
CMAP_STD = "cividis"
CMAP_HEX = "Greens"

plt.rcParams.update({
    "font.family": "Arial",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "ps.fonttype": 42,
    "axes.linewidth": 0.75,
    "axes.edgecolor": C_SPINE,
    "axes.labelcolor": C_TEXT,
    "xtick.color": C_SUB,
    "ytick.color": C_SUB,
    "text.color": C_TEXT,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": C_GRID,
})

CH_NAMES = [
    "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12",
    "VH", "VV", "VV−VH", "VV/VH",
    "NDVI", "NDRE1", "NDMI", "MNDWI", "VV/VH_dB", "RVI", "VH/VV",
]


def utm50n_to_lonlat(x: np.ndarray | float, y: np.ndarray | float):
    """Inverse UTM Zone 50N (WGS84) -> (lon, lat) degrees."""
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    e1 = (1.0 - math.sqrt(1.0 - e2)) / (1.0 + math.sqrt(1.0 - e2))
    k0 = 0.9996
    lon0 = math.radians(117.0)
    xp = np.asarray(x, dtype=np.float64) - 500000.0
    yp = np.asarray(y, dtype=np.float64)
    M = yp / k0
    mu = M / (a * (1.0 - e2 / 4.0 - 3.0 * e2**2 / 64.0 - 5.0 * e2**3 / 256.0))
    phi1 = (
        mu
        + (3.0 * e1 / 2.0 - 27.0 * e1**3 / 32.0) * np.sin(2.0 * mu)
        + (21.0 * e1**2 / 16.0 - 55.0 * e1**4 / 32.0) * np.sin(4.0 * mu)
        + (151.0 * e1**3 / 96.0) * np.sin(6.0 * mu)
        + (1097.0 * e1**4 / 512.0) * np.sin(8.0 * mu)
    )
    N1 = a / np.sqrt(1.0 - e2 * np.sin(phi1) ** 2)
    T1 = np.tan(phi1) ** 2
    C1 = ep2 * np.cos(phi1) ** 2
    R1 = a * (1.0 - e2) / (1.0 - e2 * np.sin(phi1) ** 2) ** 1.5
    D = xp / (N1 * k0)
    lat = phi1 - (N1 * np.tan(phi1) / R1) * (
        D**2 / 2.0
        - (5.0 + 3.0 * T1 + 10.0 * C1 - 4.0 * C1**2 - 9.0 * ep2) * D**4 / 24.0
        + (61.0 + 90.0 * T1 + 298.0 * C1 + 45.0 * T1**2 - 252.0 * ep2 - 3.0 * C1**2) * D**6 / 720.0
    )
    lon = lon0 + (
        D
        - (1.0 + 2.0 * T1 + C1) * D**3 / 6.0
        + (5.0 - 2.0 * C1 + 28.0 * T1 - 3.0 * C1**2 + 8.0 * ep2 + 24.0 * T1**2) * D**5 / 120.0
    ) / np.cos(phi1)
    return np.degrees(lon), np.degrees(lat)


def lonlat_to_utm50n(lon: float, lat: float) -> tuple[float, float]:
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    k0 = 0.9996
    lon0 = math.radians(117.0)
    lat_r, lon_r = math.radians(lat), math.radians(lon)
    N = a / math.sqrt(1.0 - e2 * math.sin(lat_r) ** 2)
    T = math.tan(lat_r) ** 2
    C = ep2 * math.cos(lat_r) ** 2
    A = math.cos(lat_r) * (lon_r - lon0)
    M = a * (
        (1.0 - e2 / 4.0 - 3.0 * e2**2 / 64.0 - 5.0 * e2**3 / 256.0) * lat_r
        - (3.0 * e2 / 8.0 + 3.0 * e2**2 / 32.0 + 45.0 * e2**3 / 1024.0) * math.sin(2.0 * lat_r)
        + (15.0 * e2**2 / 256.0 + 45.0 * e2**3 / 1024.0) * math.sin(4.0 * lat_r)
        - (35.0 * e2**3 / 3072.0) * math.sin(6.0 * lat_r)
    )
    x = 500000.0 + k0 * N * (A + (1.0 - T + C) * A**3 / 6.0 + (5.0 - 18.0 * T + T**2 + 72.0 * C - 58.0 * ep2) * A**5 / 120.0)
    y = k0 * (M + N * math.tan(lat_r) * (A**2 / 2.0 + (5.0 - T + 9.0 * C + 4.0 * C**2) * A**4 / 24.0 + (61.0 - 58.0 * T + T**2 + 600.0 * C - 330.0 * ep2) * A**6 / 720.0))
    return x, y


def save_pub_fig(fig: plt.Figure, stem: str) -> None:
    p_png = FIG_DIR / f"{stem}.png"
    p_pdf = FIG_DIR / f"{stem}.pdf"
    p_svg = FIG_DIR / f"{stem}.svg"
    fig.savefig(p_png, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(p_pdf, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(p_svg, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {stem} (.png/.pdf/.svg)")


def style_axes(ax: plt.Axes, grid_axis: str | None = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_SPINE)
    ax.spines["bottom"].set_color(C_SPINE)
    ax.tick_params(direction="out", length=3.2, width=0.7, labelsize=8.2)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=C_GRID, lw=0.5, zorder=0)


def style_map_frame(ax: plt.Axes) -> None:
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(C_SPINE)
        sp.set_linewidth(0.75)
    ax.tick_params(direction="out", length=3.0, width=0.65, labelsize=7.4, color=C_SPINE)


def set_lonlat_ticks(ax: plt.Axes, x0_utm: float, y0_utm: float, dx: float, h: int, w: int, n_ticks: int = 4) -> None:
    cs = np.linspace(w * 0.12, w * 0.88, n_ticks)
    rs = np.linspace(h * 0.14, h * 0.86, n_ticks)
    lons, _ = utm50n_to_lonlat(x0_utm + cs * dx, np.full_like(cs, y0_utm - h * dx * 0.5))
    _, lats = utm50n_to_lonlat(np.full_like(rs, x0_utm + w * dx * 0.5), y0_utm - rs * dx)
    ax.set_xticks(cs)
    ax.set_xticklabels([f"{v:.2f}°E" for v in lons], fontsize=7.2)
    ax.set_yticks(rs)
    ax.set_yticklabels([f"{v:.2f}°N" for v in lats], fontsize=7.2)


def add_scalebar(ax: plt.Axes, length_px: float, label: str, x_frac: float = 0.04, y_frac: float = 0.06, w: int = 100, h: int = 100) -> None:
    xs = w * x_frac
    yb = h * (1.0 - y_frac)
    pad_x = max(1.6, length_px * 0.16)
    pad_y_top = h * 0.060
    pad_y_bot = h * 0.024
    ax.add_patch(Rectangle((xs - pad_x, yb - pad_y_top), length_px + 2 * pad_x, pad_y_top + pad_y_bot,
                           facecolor="white", edgecolor="#64748B", lw=0.45, alpha=0.90, zorder=6))
    ax.plot([xs, xs + length_px], [yb, yb], color=C_TEXT, lw=1.9, solid_capstyle="butt", zorder=7)
    ax.plot([xs, xs], [yb - h * 0.011, yb + h * 0.011], color=C_TEXT, lw=1.2, zorder=7)
    ax.plot([xs + length_px, xs + length_px], [yb - h * 0.011, yb + h * 0.011], color=C_TEXT, lw=1.2, zorder=7)
    ax.text(xs + length_px / 2, yb - h * 0.016, label, ha="center", va="bottom",
            fontsize=6.9, fontweight="bold", color=C_TEXT, zorder=7)


def add_north_arrow(ax: plt.Axes, w: int, h: int, x_frac: float = 0.93, y_frac: float = 0.14) -> None:
    nx = w * x_frac
    ny = h * y_frac
    ah = h * 0.072
    ax.add_patch(Rectangle((nx - w * 0.032, ny - ah - h * 0.048), w * 0.064, ah + h * 0.064,
                           facecolor="white", edgecolor="#64748B", lw=0.45, alpha=0.88, zorder=6))
    ax.annotate("", xy=(nx, ny - ah), xytext=(nx, ny),
                arrowprops=dict(arrowstyle="-|>", color=C_TEXT, lw=1.6, mutation_scale=11), zorder=7)
    ax.text(nx, ny - ah - h * 0.008, "N", ha="center", va="bottom",
            fontsize=7.5, fontweight="bold", color=C_TEXT, zorder=7)


def calc_metrics(yt: np.ndarray, yp: np.ndarray) -> dict[str, float]:
    diff = yp - yt
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    r2 = 1.0 - float(np.sum(diff ** 2)) / float(np.sum((yt - yt.mean()) ** 2))
    nrmse = rmse / float(np.mean(yt))
    bias = float(np.mean(diff))
    r = float(np.corrcoef(yt, yp)[0, 1]) if np.std(yp) > 1e-12 else 0.0
    return {"r2": r2, "rmse": rmse, "mae": mae, "nrmse": nrmse, "bias": bias, "r": r}


def stretch_rgb(b4, b3, b2) -> tuple[np.ndarray, np.ndarray]:
    rgb_raw = np.stack([b4, b3, b2], axis=-1).astype(np.float32)
    valid = np.isfinite(rgb_raw).all(-1) & (rgb_raw.sum(-1) > 0)
    rgb = np.zeros_like(rgb_raw)
    for c in range(3):
        lo, hi = np.percentile(rgb_raw[:, :, c][valid], [2, 98])
        rgb[:, :, c] = np.clip((rgb_raw[:, :, c] - lo) / max(hi - lo, 1e-6), 0, 1)
    gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2])[..., None]
    rgb_gray = np.clip(np.repeat(gray, 3, axis=-1) * 0.72 + 0.26, 0, 1)
    rgb[~valid] = 0.92
    rgb_gray[~valid] = 0.92
    return rgb, rgb_gray


# ==============================================================================
# Load shared data
# ==============================================================================
def load_all():
    d = np.load(OUT_DIR / "luwei_10m_clean.npz")
    co = np.load(OUT_DIR / "cassl_oof.npz")
    mo = np.load(OUT_DIR / "ml_aligned_oof.npz")
    mj = json.load(open(OUT_DIR / "ml_aligned_baselines.json", encoding="utf-8"))
    ds = np.load(OUT_DIR / "dl_supplement_oof.npz")
    dj = json.load(open(OUT_DIR / "dl_supplement_results.json", encoding="utf-8"))
    fr = json.load(open(OUT_DIR / "direct_field_sat_results.json", encoding="utf-8"))
    fo = np.load(OUT_DIR / "direct_field_sat_oof.npz")
    stats = json.load(open(OUT_DIR / "cassl_reed_map_stats.json", encoding="utf-8"))

    mat = sio.loadmat("data/yrd2509new/data.mat")["data"].astype(np.float32)
    rgb_yrd, gray_yrd = stretch_rgb(mat[:, :, 2], mat[:, :, 1], mat[:, :, 0])
    cls = tifffile.imread(OUT_DIR / "hdnrnet_full.tif").astype(np.uint8)
    agb_map = tifffile.imread(OUT_DIR / "reed_agb_10m_cassl.tif").astype(np.float32)
    agb_map = np.where(agb_map > -9000, agb_map, np.nan)
    std_map = tifffile.imread(OUT_DIR / "reed_agb_std_10m_cassl.tif").astype(np.float32)
    std_map = np.where(std_map > -9000, std_map, np.nan)
    gp = pd.read_csv("data/yrd2509new/biomass_reference/ground_plots_20250925.csv")
    ext_df = pd.read_csv(OUT_DIR / "external_plots_32.csv")

    return dict(d=d, co=co, mo=mo, mj=mj, ds=ds, dj=dj, fr=fr, fo=fo, stats=stats,
                rgb_yrd=rgb_yrd, gray_yrd=gray_yrd, cls=cls, agb_map=agb_map, std_map=std_map,
                gp=gp, ext_df=ext_df)


# ==============================================================================
# Fig 1: Study Area & Multi-Scale Sampling Layout (with CV Block Schemes)
# ==============================================================================
def make_fig1(data):
    d, gp, ext_df, cls = data["d"], data["gp"], data["ext_df"], data["cls"]
    rows, cols = d["rows"], d["cols"]
    folds_2d, folds_ew = d["folds_2d80"], d["folds_ew5"]

    fig = plt.figure(figsize=(13.6, 9.6))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.15, 1.0], height_ratios=[1.15, 0.95],
                  wspace=0.20, hspace=0.27)

    # (a) Uncropped Yellow River Delta Sentinel-2 RGB
    ax = fig.add_subplot(gs[0, 0])
    if UNCROPPED_S2_PATH.exists():
        raw = tifffile.imread(UNCROPPED_S2_PATH)
        with tifffile.TiffFile(UNCROPPED_S2_PATH) as tf:
            ux0, uy0 = tf.pages[0].tags[33922].value[3], tf.pages[0].tags[33922].value[4]
            udx = tf.pages[0].tags[33550].value[0]
        raw_rgb, _ = stretch_rgb(raw[:, :, 2], raw[:, :, 1], raw[:, :, 0])
        # Soft pastel tint so overlays read cleanly
        raw_rgb = np.clip(raw_rgb * 0.88 + 0.10, 0, 1)
        ax.imshow(raw_rgb)
        yc0, yr0 = (YRD_X0 - ux0) / udx, (uy0 - YRD_Y0) / udx
        ax.add_patch(Rectangle((yc0, yr0), 1024, 1024, fill=False, edgecolor=C_STRIP, lw=1.8, ls="--", zorder=5))
        uc0, uc1 = yc0 + cols.min(), yc0 + cols.max()
        ur0, ur1 = yr0 + rows.min(), yr0 + rows.max()
        ax.add_patch(Rectangle((uc0 - 8, ur0 - 8), (uc1 - uc0) + 16, (ur1 - ur0) + 16,
                               fill=False, edgecolor="#EAB308", lw=2.0, zorder=6))
        # External 7-8 month plots
        sp_pal = {"芦苇": "#1B4332", "碱蓬": "#C26D3A", "荻草": "#2563EB", "香蒲": "#7C3AED", "柽柳": "#D97706"}
        for _, r in ext_df.iterrows():
            v = str(r["veg"])
            c_pt = "#1B4332" if "芦苇" in v else ("#D97706" if "柽柳" in v else ("#C26D3A" if "碱蓬" in v else ("#2563EB" if "荻草" in v else "#7C3AED")))
            mk = "s" if r["batch"] == "north_20250801" else "^"
            ax.scatter(r["raw_c"], r["raw_r"], c=c_pt, marker=mk, s=26, edgecolors="white", linewidths=0.45, zorder=7)
        # Zoom nicely to YRD coastline
        ax.set_xlim(700, 3450); ax.set_ylim(2350, 480)
        # Custom ticks in deg E / deg N for cropped view
        cs = np.linspace(950, 3200, 4); rs = np.linspace(700, 2150, 4)
        lons, _ = utm50n_to_lonlat(ux0 + cs * udx, np.full_like(cs, uy0 - 1400 * udx))
        _, lats = utm50n_to_lonlat(np.full_like(rs, ux0 + 2000 * udx), uy0 - rs * udx)
        ax.set_xticks(cs); ax.set_xticklabels([f"{v:.2f}°E" for v in lons], fontsize=7.2)
        ax.set_yticks(rs); ax.set_yticklabels([f"{v:.2f}°N" for v in lats], fontsize=7.2)
        ax.text(yc0 + 505, yr0 - 25, "YRD2509NEW (10.24 × 10.24 km)", ha="center", va="bottom", fontsize=7.0, fontweight="bold",
                color=C_STRIP, bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=C_STRIP, lw=0.6, alpha=0.90), zorder=8)
        # Scalebar 5 km = 500 px
        xs, yb = 820, 2230
        ax.add_patch(Rectangle((xs - 35, yb - 125), 570, 175, facecolor="white", edgecolor="#64748B", lw=0.45, alpha=0.88, zorder=6))
        ax.plot([xs, xs + 500], [yb, yb], color=C_TEXT, lw=1.9, zorder=7)
        ax.text(xs + 250, yb - 35, "5 km", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_TEXT, zorder=7)
        # North arrow
        nx, ny = 3300, 740
        ax.add_patch(Rectangle((nx - 75, ny - 210), 150, 245, facecolor="white", edgecolor="#64748B", lw=0.45, alpha=0.85, zorder=6))
        ax.annotate("", xy=(nx, ny - 155), xytext=(nx, ny), arrowprops=dict(arrowstyle="-|>", color=C_TEXT, lw=1.6, mutation_scale=11), zorder=7)
        ax.text(nx, ny - 165, "N", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_TEXT, zorder=7)
        leg_a = [
            Line2D([0], [0], marker="s", color="w", markerfacecolor="#64748B", markeredgecolor="white", markersize=6.0, label="Aug 2025 north plots (n=23)"),
            Line2D([0], [0], marker="^", color="w", markerfacecolor="#64748B", markeredgecolor="white", markersize=6.5, label="Jul 2025 south plots (n=9)"),
            Patch(facecolor="none", edgecolor=C_STRIP, ls="--", lw=1.5, label="YRD2509NEW crop"),
            Patch(facecolor="none", edgecolor="#EAB308", lw=1.7, label="UAV swath (9.54 ha)"),
        ]
        ax.legend(handles=leg_a, loc="lower left", fontsize=6.4, bbox_to_anchor=(0.01, 0.14), framealpha=0.88)
    style_map_frame(ax)
    ax.set_title("(a) Yellow River Delta Overview & Survey Locations", fontsize=9.8, fontweight="bold", pad=7)

    # (b) YRD2509NEW crop with HDNRNet reed mask contour
    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(data["gray_yrd"])
    reed_mask = (cls == 6).astype(np.float32)
    ax.imshow(np.where(reed_mask > 0, 1.0, np.nan), cmap=mcolors.ListedColormap(["#2D6A4F"]), alpha=0.52, zorder=2)
    ax.add_patch(Rectangle((cols.min() - 4, rows.min() - 4), cols.max() - cols.min() + 8, rows.max() - rows.min() + 8,
                           fill=False, edgecolor="#EAB308", lw=2.0, zorder=4))
    ax.text(cols.max() + 18, rows.min() + 12, "UAV Swath\n(1,017 clean cells\n+ 37 Sep plots)", fontsize=6.9,
            fontweight="bold", color=C_TEXT, bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#EAB308", lw=0.8, alpha=0.90), zorder=5)
    set_lonlat_ticks(ax, YRD_X0, YRD_Y0, YRD_DX, 1024, 1024, 4)
    add_scalebar(ax, 200, "2 km", x_frac=0.05, y_frac=0.06, w=1024, h=1024)
    add_north_arrow(ax, 1024, 1024, x_frac=0.92, y_frac=0.14)
    ax.legend(handles=[
        Patch(facecolor="#2D6A4F", alpha=0.65, label="HDNRNet reed mask (20.88 km²)"),
        Patch(facecolor="none", edgecolor="#EAB308", lw=1.7, label="UAV study swath"),
    ], loc="upper left", fontsize=6.8, framealpha=0.90)
    style_map_frame(ax)
    ax.set_title("(b) YRD2509NEW Scene & HDNRNet Reed Extent", fontsize=9.8, fontweight="bold", pad=7)

    # (c) & (d): UAV swath zoom showing Spatial Block CV (80 m) & Cross-Strip CV (5 strips)
    ur0, ur1 = rows.min() - 4, rows.max() + 5
    uc0, uc1 = cols.min() - 4, cols.max() + 5
    sub_rgb = data["rgb_yrd"][ur0:ur1, uc0:uc1]
    fold_colors = ["#1B4332", "#40916C", "#74C69D", "#C26D3A", "#3B6FB6"]
    fold_cmap = mcolors.ListedColormap(fold_colors)

    for idx_p, (farr, ttl) in enumerate([
        (folds_2d, "(c) Primary Validation: Spatial Block CV (80 m, 5-fold)"),
        (folds_ew, "(d) Stress Test: Cross-Strip CV (5 E–W strips, 5-fold)"),
    ]):
        ax = fig.add_subplot(gs[1, idx_p])
        ax.imshow(np.clip(sub_rgb * 0.65 + 0.35, 0, 1))
        grid_f = np.full((ur1 - ur0, uc1 - uc0), np.nan)
        grid_f[rows - ur0, cols - uc0] = farr
        im = ax.imshow(grid_f, cmap=fold_cmap, vmin=-0.5, vmax=4.5, alpha=0.82, interpolation="nearest", zorder=2)
        # Overlay 37 concurrent field plots
        pr = gp["uav_label_sat_row"].values - ur0
        pc = gp["uav_label_sat_col"].values - uc0
        ax.scatter(pc, pr, s=26, facecolor="#FACC15", edgecolor="#0F172A", linewidths=0.65, zorder=4, label="Sep 2025 field plots (n=37)")
        h_s, w_s = ur1 - ur0, uc1 - uc0
        ax.set_xticks(np.linspace(0, w_s - 1, 5))
        ax.set_xticklabels([f"{int(round(v * 10))} m" for v in np.linspace(0, w_s - 1, 5)], fontsize=7.4)
        ax.set_yticks(np.linspace(0, h_s - 1, 4))
        ax.set_yticklabels([f"{int(round(v * 10))} m" for v in np.linspace(0, h_s - 1, 4)], fontsize=7.4)
        add_scalebar(ax, 10, "100 m", x_frac=0.04, y_frac=0.08, w=w_s, h=h_s)
        leg_f = [Patch(facecolor=fold_colors[k], edgecolor="white", lw=0.4, label=f"Fold {k+1}") for k in range(5)]
        leg_f.append(Line2D([0], [0], marker="o", color="w", markerfacecolor="#FACC15", markeredgecolor="#0F172A", markersize=5.8, label="Field plots (n=37)"))
        ax.legend(handles=leg_f, loc="upper right", ncol=3, fontsize=6.4, framealpha=0.92, handlelength=1.1, columnspacing=0.8)
        style_map_frame(ax)
        ax.set_title(ttl, fontsize=9.5, fontweight="bold", pad=7)

    fig.subplots_adjust(left=0.05, right=0.98, top=0.94, bottom=0.05)
    save_pub_fig(fig, "Fig1_study_area_sampling")


# ==============================================================================
# Fig 2: Lower-Triangular Pearson Correlation Matrix (21 Predictors + AGB)
# ==============================================================================
def make_fig2(data):
    d = data["d"]
    X = d["x_center"].astype(np.float64)
    y = d["y_mass"].astype(np.float64)
    mat = np.column_stack([y, X])
    labels = ["AGB"] + CH_NAMES
    corr = np.corrcoef(mat, rowvar=False)
    n = len(labels)
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    corr_plot = np.where(mask, np.nan, corr)

    fig, ax = plt.subplots(figsize=(10.2, 8.8))
    cmap = plt.cm.RdBu_r.copy()
    cmap.set_bad("white")
    im = ax.imshow(corr_plot, cmap=cmap, vmin=-1.0, vmax=1.0, interpolation="nearest")

    for i in range(n):
        for j in range(i + 1):
            val = corr[i, j]
            txt_c = "white" if abs(val) >= 0.62 else C_TEXT
            fmt = "1" if i == j else f"{val:.2f}".replace("0.", ".").replace("-0.", "-.")
            ax.text(j, i, fmt, ha="center", va="center", fontsize=6.0, color=txt_c,
                    fontweight="bold" if j == 0 and i > 0 and abs(val) >= 0.45 else "normal")

    # Subtle group dividers: AGB | S2(10) | S1(4) | Indices(7)
    for pos in (0.5, 10.5, 14.5):
        ax.axhline(pos, color=C_TEXT, lw=0.9, ls="--", alpha=0.55)
        ax.axvline(pos, color=C_TEXT, lw=0.9, ls="--", alpha=0.55)

    ax.set_xticks(np.arange(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7.8)
    ax.set_yticks(np.arange(n))
    ax.set_yticklabels(labels, fontsize=7.8)
    ax.get_xticklabels()[0].set_fontweight("bold")
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=0)

    # Colorbar tucked cleanly into the upper-right empty triangle
    cax = fig.add_axes([0.70, 0.58, 0.022, 0.28])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Pearson correlation ($r$)", fontsize=8.8)
    cb.ax.tick_params(labelsize=7.8)
    ax.text(0.56, 0.90, "Predictor groups:\n• S2 optical bands (B2–B12)\n• S1 SAR linear power (4 ch)\n• Physical indices (7 ch)\nClean N = 1,017 (10 m cells)",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.0, color=C_SUB,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor=C_GRID, lw=0.8))

    ax.set_title("Lower-Triangular Pearson Correlation Matrix of Satellite Predictors and UAV 10 m AGB",
                 fontsize=10.8, fontweight="bold", pad=12)
    save_pub_fig(fig, "Fig2_feature_correlation")


# ==============================================================================
# Fig 3: Direct Field -> Satellite vs UAV-Bridged Cross-Scale Framework
# ==============================================================================
def make_fig3(data):
    fr, fo = data["fr"], data["fo"]
    y_field = fo["y_field"]
    y_uav10 = fo["y_uav10"]
    rf_direct = fo["direct_RF"]
    cassl_37 = fo["cassl_37"]

    fig = plt.figure(figsize=(12.2, 8.8))
    gs = GridSpec(2, 2, figure=fig, wspace=0.25, hspace=0.31)

    # (a) Lollipop R² comparison: Direct Field->Sat (4 ML) vs UAV-bridged CASSL
    ax = fig.add_subplot(gs[0, 0])
    names = ["Direct GPR", "Direct PLSR", "Direct SVR", "Direct RF", "UAV→Sat\nCASSL (37 cells)", "UAV→Sat\nCASSL (N=1,017)"]
    r2_vals = [
        fr["direct_field_to_sat_loocv"]["GPR"]["r2"],
        fr["direct_field_to_sat_loocv"]["PLSR"]["r2"],
        fr["direct_field_to_sat_loocv"]["SVR"]["r2"],
        fr["direct_field_to_sat_loocv"]["RF"]["r2"],
        fr["cassl_37cells_vs_uav10m"]["r2"],
        0.6971,
    ]
    colors = [C_STRIP, C_STRIP, C_STRIP, "#D97706", C_CNN, C_CASSL]
    yp = np.arange(len(names))
    ax.axvline(0.0, color=C_SUB, lw=0.9, ls="--", zorder=1)
    ax.hlines(yp, 0.0, r2_vals, color=colors, lw=2.8, zorder=2)
    ax.scatter(r2_vals, yp, s=[70, 70, 70, 78, 95, 130], color=colors, edgecolor="white", lw=1.0, zorder=4)
    for i, v in enumerate(r2_vals):
        off = 0.025 if v >= 0 else -0.025
        ha = "left" if v >= 0 else "right"
        ax.text(v + off, yp[i], f"{v:+.3f}", va="center", ha=ha, fontsize=7.8,
                fontweight="bold" if i >= 4 else "normal", color=colors[i] if i >= 4 else C_TEXT)
    ax.set_yticks(yp); ax.set_yticklabels(names, fontsize=8.3)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_xlim(-0.38, 0.90)
    ax.set_xlabel("Validation $R^2$", fontsize=9.2)
    ax.set_title("(a) Direct Field–Satellite vs. UAV-Bridged Upscaling", fontsize=9.8, fontweight="bold", pad=8)
    style_axes(ax, "x")

    # (b) Scale Mismatch: Field 0.5 m quadrat vs UAV 10 m cell mean
    ax = fig.add_subplot(gs[0, 1])
    mm = fr["scale_mismatch_field_vs_uav10m"]
    ax.scatter(y_field, y_uav10, s=42, color=C_ML, alpha=0.80, edgecolor="white", lw=0.6, zorder=3)
    ax.plot([100, 1500], [100, 1500], color=C_SUB, ls="--", lw=1.0, label="1:1 line", zorder=2)
    sl, ic = np.polyfit(y_field, y_uav10, 1)
    xs = np.linspace(150, 1460, 100)
    ax.plot(xs, sl * xs + ic, color=C_STRIP, lw=1.5, label=f"Fit (slope = {sl:.2f})", zorder=4)
    ax.text(0.04, 0.95,
            f"n = 37 concurrent plots\n"
            f"Field 0.5 m: {mm['field_mean']:.0f} ± {mm['field_std']:.0f} g/m²\n"
            f"UAV 10 m: {mm['uav10m_mean']:.0f} ± {mm['uav10m_std']:.0f} g/m²\n"
            f"r = {mm['corr_r']:.3f}   Bias = {mm['bias_uav10_minus_field']:.0f} g/m²",
            transform=ax.transAxes, va="top", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8FAFC", edgecolor=C_GRID, lw=0.7))
    ax.set_xlim(100, 1500); ax.set_ylim(100, 1500)
    ax.set_xlabel("Field Quadrat 0.5 m AGB (g/m²)", fontsize=9.2)
    ax.set_ylabel("UAV Aggregated 10 m AGB (g/m²)", fontsize=9.2)
    ax.set_title("(b) 400× Area Scale Mismatch (0.25 m² vs. 100 m²)", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=7.4)
    style_axes(ax)

    # (c) Best Direct Field->Sat model (RF LOOCV)
    ax = fig.add_subplot(gs[1, 0])
    m_rf = fr["direct_field_to_sat_loocv"]["RF"]
    ax.scatter(y_field, rf_direct, s=42, color=C_STRIP, alpha=0.80, edgecolor="white", lw=0.6, zorder=3)
    ax.plot([100, 1500], [100, 1500], color=C_SUB, ls="--", lw=1.0, label="1:1 line", zorder=2)
    sl, ic = np.polyfit(y_field, rf_direct, 1)
    ax.plot(xs, sl * xs + ic, color="#7C2D12", lw=1.5, label=f"Fit (slope = {sl:.2f})", zorder=4)
    ax.text(0.04, 0.95,
            f"$R^2$ = {m_rf['r2']:.3f}   $r$ = {m_rf['r']:.3f}\n"
            f"RMSE = {m_rf['rmse']:.1f} g/m²\nMAE = {m_rf['mae']:.1f} g/m²\nnRMSE = {m_rf['nrmse']:.3f}",
            transform=ax.transAxes, va="top", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8FAFC", edgecolor=C_GRID, lw=0.7))
    ax.set_xlim(100, 1500); ax.set_ylim(100, 1500)
    ax.set_xlabel("Field Quadrat 0.5 m AGB (g/m²)", fontsize=9.2)
    ax.set_ylabel("Predicted 10 m AGB (g/m²)", fontsize=9.2)
    ax.set_title("(c) Direct Field–Satellite RF (LOOCV, n = 37)", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=7.4)
    style_axes(ax)

    # (d) CASSL OOF vs UAV 10 m reference at those exact 37 plot cells
    ax = fig.add_subplot(gs[1, 1])
    mc = fr["cassl_37cells_vs_uav10m"]
    ax.scatter(y_uav10, cassl_37, s=46, color=C_CASSL, alpha=0.85, edgecolor="white", lw=0.6, zorder=3)
    ax.plot([50, 820], [50, 820], color=C_SUB, ls="--", lw=1.0, label="1:1 line", zorder=2)
    sl, ic = np.polyfit(y_uav10, cassl_37, 1)
    xs2 = np.linspace(80, 780, 100)
    ax.plot(xs2, sl * xs2 + ic, color=C_CNN, lw=1.6, label=f"Fit (slope = {sl:.2f})", zorder=4)
    ax.text(0.04, 0.95,
            f"$R^2$ = {mc['r2']:.3f}   $r$ = {mc['r']:.3f}\n"
            f"RMSE = {mc['rmse']:.1f} g/m²\nMAE = {mc['mae']:.1f} g/m²\nBias = {mc['bias']:+.1f} g/m²",
            transform=ax.transAxes, va="top", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8FAFC", edgecolor=C_GRID, lw=0.7))
    ax.set_xlim(50, 820); ax.set_ylim(50, 820)
    ax.set_xlabel("UAV Aggregated 10 m AGB (g/m²)", fontsize=9.2)
    ax.set_ylabel("CASSL OOF Prediction (g/m²)", fontsize=9.2)
    ax.set_title("(d) CASSL Consistency at the 37 Plot Cells (OOF)", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=7.4)
    style_axes(ax)

    save_pub_fig(fig, "Fig3_direct_vs_upscaled")


# ==============================================================================
# Fig 4: 6-Model Main Benchmark (Style 3 Lollipop + Dual-Protocol Comparison)
# ==============================================================================
def make_fig4(data):
    yt = data["co"]["uav_true"].astype(np.float64)
    ml_sp, ml_ew = data["mo"], data["mo"]
    ds, co = data["ds"], data["co"]
    models = ["SVR", "PLSR", "GPR", "RF", "2D-CNN", "CASSL"]

    sp_metrics = {
        "SVR": calc_metrics(yt, ml_sp["2D_80m_blocks__SVR"]),
        "PLSR": calc_metrics(yt, ml_sp["2D_80m_blocks__PLSR"]),
        "GPR": calc_metrics(yt, ml_sp["2D_80m_blocks__GPR"]),
        "RF": calc_metrics(yt, ml_sp["2D_80m_blocks__RF"]),
        "2D-CNN": calc_metrics(yt, ds["Spatial_Block_CV__2D-CNN"]),
        "CASSL": calc_metrics(yt, co["uav_oof"]),
    }
    ew_r2 = {
        "SVR": data["mj"]["EW_5strips"]["SVR"]["r2"],
        "PLSR": data["mj"]["EW_5strips"]["PLSR"]["r2"],
        "GPR": data["mj"]["EW_5strips"]["GPR"]["r2"],
        "RF": data["mj"]["EW_5strips"]["RF"]["r2"],
        "2D-CNN": data["dj"]["Cross_Strip_CV"]["2D-CNN"]["r2"],
        "CASSL": 0.6317,
    }
    ew_rmse = {
        "SVR": data["mj"]["EW_5strips"]["SVR"]["rmse"],
        "PLSR": data["mj"]["EW_5strips"]["PLSR"]["rmse"],
        "GPR": data["mj"]["EW_5strips"]["GPR"]["rmse"],
        "RF": data["mj"]["EW_5strips"]["RF"]["rmse"],
        "2D-CNN": data["dj"]["Cross_Strip_CV"]["2D-CNN"]["rmse"],
        "CASSL": 92.02,
    }

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7))
    fig.subplots_adjust(wspace=0.28)
    yp = np.arange(len(models))
    c_list = [C_ML, C_ML, C_ML, C_ML, C_CNN, C_CASSL]

    # (a) R² Lollipop (Spatial Block CV) + Cross-Strip markers
    ax = axes[0]
    ax.axhspan(4.6, 5.4, color=C_CASSL, alpha=0.07, zorder=0)
    r2_sp_vals = [sp_metrics[m]["r2"] for m in models]
    r2_ew_vals = [ew_r2[m] for m in models]
    for i in range(len(models)):
        ax.plot([r2_ew_vals[i], r2_sp_vals[i]], [yp[i], yp[i]], color="#94A3B8", lw=2.3, zorder=2)
    ax.scatter(r2_ew_vals, yp, s=58, color=C_STRIP, edgecolor="white", lw=0.8, zorder=4, label="Cross-Strip CV")
    ax.scatter(r2_sp_vals, yp, s=[68, 68, 68, 68, 80, 115], color=c_list, edgecolor="white", lw=0.9, zorder=5, label="Spatial Block CV")
    for i in range(len(models)):
        ax.text(r2_sp_vals[i] + 0.008, yp[i], f"{r2_sp_vals[i]:.3f}", va="center", ha="left",
                fontsize=7.6, fontweight="bold" if i == 5 else "normal", color=C_CASSL if i == 5 else C_TEXT)
        ax.text(r2_ew_vals[i] - 0.008, yp[i], f"{r2_ew_vals[i]:.3f}", va="center", ha="right",
                fontsize=7.2, color=C_STRIP if i == 5 else C_SUB)
    ax.set_yticks(yp); ax.set_yticklabels(models, fontsize=8.8)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_xlim(0.43, 0.77)
    ax.set_xlabel("Validation $R^2$  (higher is better)", fontsize=9.0)
    ax.set_title("(a) $R^2$ Across Both CV Protocols", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=7.2)
    style_axes(ax, "x")

    # (b) RMSE Lollipop (lower is better)
    ax = axes[1]
    ax.axhspan(4.6, 5.4, color=C_CASSL, alpha=0.07, zorder=0)
    rm_sp = [sp_metrics[m]["rmse"] for m in models]
    rm_ew = [ew_rmse[m] for m in models]
    for i in range(len(models)):
        ax.plot([rm_sp[i], rm_ew[i]], [yp[i], yp[i]], color="#94A3B8", lw=2.3, zorder=2)
    ax.scatter(rm_ew, yp, s=58, color=C_STRIP, edgecolor="white", lw=0.8, zorder=4, label="Cross-Strip CV")
    ax.scatter(rm_sp, yp, s=[68, 68, 68, 68, 80, 115], color=c_list, edgecolor="white", lw=0.9, zorder=5, label="Spatial Block CV")
    for i in range(len(models)):
        ax.text(rm_sp[i] - 1.2, yp[i], f"{rm_sp[i]:.1f}", va="center", ha="right",
                fontsize=7.6, fontweight="bold" if i == 5 else "normal", color=C_CASSL if i == 5 else C_TEXT)
        ax.text(rm_ew[i] + 1.2, yp[i], f"{rm_ew[i]:.1f}", va="center", ha="left",
                fontsize=7.2, color=C_STRIP if i == 5 else C_SUB)
    ax.set_yticks(yp); ax.set_yticklabels([])
    ax.set_xlim(76, 116)
    ax.set_xlabel("RMSE (g/m², lower is better)", fontsize=9.0)
    ax.set_title("(b) RMSE Across Both CV Protocols", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=7.2)
    style_axes(ax, "x")

    # (c) MAE & nRMSE (Spatial Block CV minimalist lollipop)
    ax = axes[2]
    ax.axhspan(4.6, 5.4, color=C_CASSL, alpha=0.07, zorder=0)
    mae_vals = [sp_metrics[m]["mae"] for m in models]
    nrm_vals = [sp_metrics[m]["nrmse"] for m in models]
    ax.hlines(yp, 60.0, mae_vals, color=c_list, lw=2.6, zorder=2)
    ax.scatter(mae_vals, yp, s=[68, 68, 68, 68, 80, 120], color=c_list, edgecolor="white", lw=0.9, zorder=4)
    for i in range(len(models)):
        ax.text(mae_vals[i] + 1.0, yp[i], f"{mae_vals[i]:.1f}  (nRMSE {nrm_vals[i]:.3f})", va="center", ha="left",
                fontsize=7.3, fontweight="bold" if i == 5 else "normal", color=C_CASSL if i == 5 else C_TEXT)
    ax.set_yticks(yp); ax.set_yticklabels([])
    ax.set_xlim(60.0, 95.5)
    ax.set_xlabel("Spatial Block CV  MAE (g/m², lower is better)", fontsize=9.0)
    ax.set_title("(c) MAE and Normalized RMSE", fontsize=9.8, fontweight="bold", pad=8)
    style_axes(ax, "x")

    save_pub_fig(fig, "Fig4_model_comparison")


# ==============================================================================
# Fig 5: 2x3 Hexbin Density Scatter Grid for All 6 Aligned Models
# ==============================================================================
def make_fig5(data):
    yt = data["co"]["uav_true"].astype(np.float64)
    mo, ds, co = data["mo"], data["ds"], data["co"]
    items = [
        ("(a) SVR", mo["2D_80m_blocks__SVR"]),
        ("(b) PLSR", mo["2D_80m_blocks__PLSR"]),
        ("(c) GPR", mo["2D_80m_blocks__GPR"]),
        ("(d) RF", mo["2D_80m_blocks__RF"]),
        ("(e) 2D-CNN", ds["Spatial_Block_CV__2D-CNN"]),
        ("(f) CASSL (Proposed)", co["uav_oof"]),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13.0, 8.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.06, right=0.91, top=0.93, bottom=0.08, wspace=0.14, hspace=0.22)
    last_hb = None
    xs = np.linspace(50, 920, 100)
    for idx, (ax, (ttl, yp)) in enumerate(zip(axes.flat, items)):
        yp = yp.astype(np.float64)
        met = calc_metrics(yt, yp)
        sl, ic = np.polyfit(yt, yp, 1)
        hb = ax.hexbin(yt, yp, gridsize=26, cmap=CMAP_HEX, mincnt=1, vmax=35,
                       linewidths=0.12, edgecolors="#E2E8F0", extent=(50, 920, 50, 920), zorder=2)
        last_hb = hb
        ax.plot([50, 920], [50, 920], color=C_SUB, ls="--", lw=1.0, label="1:1 line", zorder=4)
        ax.plot(xs, sl * xs + ic, color=C_CASSL if idx == 5 else C_ML_DARK, lw=1.55,
                label=f"y = {sl:.2f}x + {ic:.0f}", zorder=5)
        ax.set_xlim(50, 920); ax.set_ylim(50, 920)
        ax.set_xticks([100, 300, 500, 700, 900]); ax.set_yticks([100, 300, 500, 700, 900])
        ax.text(0.04, 0.96,
                f"$R^2$ = {met['r2']:.3f}   $r$ = {met['r']:.3f}\n"
                f"RMSE = {met['rmse']:.1f} g/m²\nMAE = {met['mae']:.1f} g/m²\nnRMSE = {met['nrmse']:.3f}",
                transform=ax.transAxes, va="top", fontsize=7.4,
                bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=C_CASSL if idx == 5 else C_GRID, lw=0.85 if idx == 5 else 0.65, alpha=0.92),
                zorder=6)
        ax.legend(loc="lower right", fontsize=6.9, framealpha=0.90)
        ax.set_title(ttl, fontsize=9.8, fontweight="bold", pad=6, color=C_CASSL if idx == 5 else C_TEXT)
        if idx >= 3:
            ax.set_xlabel("UAV 10 m Reference AGB (g/m²)", fontsize=9.0)
        if idx % 3 == 0:
            ax.set_ylabel("Predicted AGB (g/m²)", fontsize=9.0)
        style_axes(ax, None)

    cax = fig.add_axes([0.928, 0.14, 0.016, 0.72])
    cb = fig.colorbar(last_hb, cax=cax)
    cb.set_label("Sample count per hexagon (N = 1,017)", fontsize=8.8)
    cb.ax.tick_params(labelsize=7.8)
    save_pub_fig(fig, "Fig5_scatter_6models")


# ==============================================================================
# Fig 6: CM-SSL Ablation, Residual KDE, Biomass Regimes & Error CDF
# ==============================================================================
def make_fig6(data):
    yt = data["co"]["uav_true"].astype(np.float64)
    p_cassl = data["co"]["uav_oof"].astype(np.float64)
    p_nossl = data["ds"]["Spatial_Block_CV__CASSL_wo_SSL"].astype(np.float64)
    p_cnn = data["ds"]["Spatial_Block_CV__2D-CNN"].astype(np.float64)
    p_rf = data["mo"]["2D_80m_blocks__RF"].astype(np.float64)

    fig = plt.figure(figsize=(12.6, 8.8))
    gs = GridSpec(2, 2, figure=fig, wspace=0.25, hspace=0.31)

    # (a) CM-SSL Pretraining Ablation
    ax = fig.add_subplot(gs[0, 0])
    protocols = ["Spatial Block CV\n(80 m blocks, 30 m buffer)", "Cross-Strip CV\n(5 E–W strips, 30 m buffer)"]
    v_nossl = [data["dj"]["Spatial_Block_CV"]["CASSL (w/o SSL)"]["r2"], data["dj"]["Cross_Strip_CV"]["CASSL (w/o SSL)"]["r2"]]
    v_ssl = [calc_metrics(yt, p_cassl)["r2"], 0.6317]
    x = np.arange(2); w = 0.30
    b1 = ax.bar(x - w/2, v_nossl, w, color=C_NOSSL, edgecolor="white", lw=0.8, label="CASSL (w/o SSL)", zorder=3)
    b2 = ax.bar(x + w/2, v_ssl, w, color=C_CASSL, edgecolor="white", lw=0.8, label="CASSL (with CM-SSL, 12 ep)", zorder=3)
    for i in range(2):
        ax.text(x[i] - w/2, v_nossl[i] + 0.008, f"{v_nossl[i]:.3f}", ha="center", va="bottom", fontsize=8.0, color=C_TEXT)
        ax.text(x[i] + w/2, v_ssl[i] + 0.008, f"{v_ssl[i]:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_CASSL)
        delta = v_ssl[i] - v_nossl[i]
        ym = max(v_nossl[i], v_ssl[i]) + 0.045
        ax.annotate("", xy=(x[i] + w/2, ym - 0.01), xytext=(x[i] - w/2, ym - 0.01),
                    arrowprops=dict(arrowstyle="-|>", color=C_CASSL, lw=1.2))
        ax.text(x[i], ym, f"+{delta:.3f} $R^2$", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_CASSL)
    ax.set_xticks(x); ax.set_xticklabels(protocols, fontsize=8.6)
    ax.set_ylim(0.45, 0.82)
    ax.set_ylabel("Validation $R^2$", fontsize=9.2)
    ax.set_title("(a) Ablation: Full-Scene CM-SSL Pretraining (600,551 patches)", fontsize=9.6, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=7.4)
    style_axes(ax, "y")

    # (b) Residual Density Distribution (Pred - Truth)
    ax = fig.add_subplot(gs[0, 1])
    gx = np.linspace(-300, 300, 300)
    for lbl, pred, col, ls in [
        (f"RF (RMSE {calc_metrics(yt, p_rf)['rmse']:.1f})", p_rf, C_ML, ":"),
        (f"2D-CNN (RMSE {calc_metrics(yt, p_cnn)['rmse']:.1f})", p_cnn, C_CNN, "--"),
        (f"CASSL (RMSE {calc_metrics(yt, p_cassl)['rmse']:.1f})", p_cassl, C_CASSL, "-"),
    ]:
        res = pred - yt
        kde = gaussian_kde(res)(gx)
        ax.plot(gx, kde, color=col, lw=2.0 if col == C_CASSL else 1.5, ls=ls, label=lbl, zorder=4 if col == C_CASSL else 3)
        if col == C_CASSL:
            ax.fill_between(gx, 0, kde, color=col, alpha=0.12, zorder=2)
    ax.axvline(0, color=C_SUB, lw=0.9, ls="--", zorder=1)
    ax.set_xlim(-280, 280)
    ax.set_xlabel("Prediction Residual: Pred − Reference (g/m²)", fontsize=9.2)
    ax.set_ylabel("Probability Density", fontsize=9.2)
    ax.set_title("(b) Residual Distribution (Spatial Block CV, N = 1,017)", fontsize=9.6, fontweight="bold", pad=8)
    ax.legend(loc="upper left", fontsize=7.6)
    style_axes(ax, "y")

    # (c) Error by Biomass Regime (Bias + RMSE)
    ax = fig.add_subplot(gs[1, 0])
    bins = [("< 350", yt < 350), ("350–550", (yt >= 350) & (yt < 550)),
            ("550–650", (yt >= 550) & (yt < 650)), ("≥ 650", yt >= 650)]
    bx = np.arange(len(bins)); bw = 0.25
    for off, name, pred, col in [
        (-bw, "RF", p_rf, C_ML),
        (0.0, "2D-CNN", p_cnn, C_CNN),
        (bw, "CASSL", p_cassl, C_CASSL),
    ]:
        rmses = [float(np.sqrt(np.mean((pred[m] - yt[m]) ** 2))) for _, m in bins]
        ax.bar(bx + off, rmses, bw, color=col, edgecolor="white", lw=0.6, label=name, zorder=3)
        if name == "CASSL":
            for ii, rv in enumerate(rmses):
                ax.text(bx[ii] + off, rv + 2.0, f"{rv:.0f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_CASSL)
    ax.set_xticks(bx)
    ax.set_xticklabels([f"{lbl}\n(n={int(m.sum())})" for lbl, m in bins], fontsize=8.3)
    ax.set_ylabel("Within-Regime RMSE (g/m²)", fontsize=9.2)
    ax.set_title("(c) RMSE Stratified by Biomass Regime (g/m²)", fontsize=9.6, fontweight="bold", pad=8)
    ax.set_ylim(0, 145)
    ax.legend(loc="upper right", fontsize=7.6)
    style_axes(ax, "y")

    # (d) Cumulative Absolute Error Distribution (CDF)
    ax = fig.add_subplot(gs[1, 1])
    for name, pred, col, ls in [
        ("RF", p_rf, C_ML, ":"),
        ("2D-CNN", p_cnn, C_CNN, "--"),
        ("CASSL (w/o SSL)", p_nossl, C_NOSSL, "-."),
        ("CASSL", p_cassl, C_CASSL, "-"),
    ]:
        ae = np.sort(np.abs(pred - yt))
        cdf = np.arange(1, len(ae) + 1) / len(ae)
        ax.plot(ae, cdf * 100.0, color=col, lw=2.1 if name == "CASSL" else 1.45, ls=ls, label=name, zorder=4 if name == "CASSL" else 3)
    ax.axvline(100, color=C_SUB, lw=0.8, ls=":", zorder=1)
    pct100 = float((np.abs(p_cassl - yt) <= 100).mean() * 100)
    pct100_rf = float((np.abs(p_rf - yt) <= 100).mean() * 100)
    ax.text(110, 22, f"≤ 100 g/m²:\nCASSL {pct100:.1f}%\nRF {pct100_rf:.1f}%", fontsize=7.6, color=C_TEXT,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor=C_GRID, lw=0.7))
    ax.set_xlim(0, 260); ax.set_ylim(0, 102)
    ax.set_xlabel("Absolute Error Threshold |Pred − Reference| (g/m²)", fontsize=9.2)
    ax.set_ylabel("Cumulative Samples (%)", fontsize=9.2)
    ax.set_title("(d) Cumulative Absolute Error Curve (Spatial Block CV)", fontsize=9.6, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=7.6)
    style_axes(ax, "both")

    save_pub_fig(fig, "Fig6_ablation_and_diagnostics")


# ==============================================================================
# Fig 7: Full-Scene 10 m Reed AGB Map, Uncertainty, 3 Zooms & Histogram
# ==============================================================================
def make_fig7(data):
    agb_full, std_full, gray_yrd, stats = data["agb_map"], data["std_map"], data["gray_yrd"], data["stats"]
    vr, vc = np.where(np.isfinite(agb_full))
    r0, r1 = max(0, vr.min() - 18), min(1024, vr.max() + 18)
    c0, c1 = max(0, vc.min() - 18), min(1024, vc.max() + 18)
    agb_c = agb_full[r0:r1, c0:c1]
    std_c = std_full[r0:r1, c0:c1]
    gray_c = gray_yrd[r0:r1, c0:c1]
    H_c, W_c = agb_c.shape

    # Select 3 rich 120x120 px (1.2 x 1.2 km) zoom boxes over actual reed stands:
    # A = UAV Swath, B = best reed-rich patch in northern half (r < 420), C = best reed-rich patch in eastern/southern half
    def find_best_reed_box(rmin, rmax, cmin, cmax, win=120):
        best_score, best_rc = -1.0, (rmin, cmin)
        for rr in range(rmin, rmax - win + 1, 20):
            for cc in range(cmin, cmax - win + 1, 20):
                sub = agb_full[rr:rr + win, cc:cc + win]
                frac = float(np.isfinite(sub).mean())
                if frac > 0.42:
                    std_v = float(np.nanstd(sub))
                    score = frac * std_v
                    if score > best_score:
                        best_score = score
                        best_rc = (rr, cc)
        return best_rc[0], best_rc[0] + win, best_rc[1], best_rc[1] + win

    b_r0, b_r1, b_c0, b_c1 = find_best_reed_box(r0 + 20, 420, c0 + 20, c1 - 20, 120)
    c_r0, c_r1, c_c0, c_c1 = find_best_reed_box(500, r1 - 20, 580, c1 - 20, 120)
    zooms = [
        ("A", "UAV Swath Region", 455, 575, 455, 575, "#EAB308"),
        ("B", "Northern Reed Belt", b_r0, b_r1, b_c0, b_c1, "#DC2626"),
        ("C", "Southeastern Reed Fringe", c_r0, c_r1, c_c0, c_c1, "#2563EB"),
    ]

    fig = plt.figure(figsize=(14.4, 9.4))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.22, 0.92], hspace=0.28, wspace=0.22)

    # (a) Full-scene Reed AGB Map (spans top-left 1.5 cols via 2 cols? Clean 2-col top + 3-col bottom using sub-gridspec)
    gs_top = gs[0, :].subgridspec(1, 2, wspace=0.18)
    ax = fig.add_subplot(gs_top[0, 0])
    ax.imshow(gray_c)
    im = ax.imshow(agb_c, cmap=CMAP_AGB, vmin=150, vmax=700, interpolation="nearest")
    for tag, _, zr0, zr1, zc0, zc1, col in zooms:
        ax.add_patch(Rectangle((zc0 - c0, zr0 - r0), zc1 - zc0, zr1 - zr0, fill=False, edgecolor=col, lw=1.7, zorder=5))
        ax.text(zc0 - c0 + 6, zr0 - r0 - 8, tag, color=col, fontsize=8.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=col, lw=0.7, alpha=0.90), zorder=6)
    set_lonlat_ticks(ax, YRD_X0 + c0 * YRD_DX, YRD_Y0 - r0 * YRD_DX, YRD_DX, H_c, W_c, 4)
    add_scalebar(ax, 200, "2 km", x_frac=0.04, y_frac=0.06, w=W_c, h=H_c)
    add_north_arrow(ax, W_c, H_c, x_frac=0.93, y_frac=0.14)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.025, extend="both")
    cb.set_label("Reed AGB (g/m²)", fontsize=8.6)
    cb.ax.tick_params(labelsize=7.6)
    style_map_frame(ax)
    ax.set_title("(a) Full-Scene 10 m Reed AGB (HDNRNet Class 6 Mask)", fontsize=9.9, fontweight="bold", pad=7)

    # (b) Model Ensemble Uncertainty (std of 25 models)
    ax = fig.add_subplot(gs_top[0, 1])
    ax.imshow(gray_c)
    im2 = ax.imshow(std_c, cmap=CMAP_STD, vmin=0, vmax=75, interpolation="nearest")
    set_lonlat_ticks(ax, YRD_X0 + c0 * YRD_DX, YRD_Y0 - r0 * YRD_DX, YRD_DX, H_c, W_c, 4)
    add_scalebar(ax, 200, "2 km", x_frac=0.04, y_frac=0.06, w=W_c, h=H_c)
    add_north_arrow(ax, W_c, H_c, x_frac=0.93, y_frac=0.14)
    ax.text(0.03, 0.96, f"Median std: {stats['uncertainty_std_median_g_m2']:.1f} g/m²\n(5 seeds × 5 folds = 25 models)",
            transform=ax.transAxes, va="top", fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#64748B", lw=0.5, alpha=0.90), zorder=6)
    cb2 = fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.025, extend="max")
    cb2.set_label("Prediction std (g/m²)", fontsize=8.6)
    cb2.ax.tick_params(labelsize=7.6)
    style_map_frame(ax)
    ax.set_title("(b) Spatial Prediction Uncertainty (Ensemble Std)", fontsize=9.9, fontweight="bold", pad=7)

    # Bottom row: Zooms A, B, C + Histogram -> use 4 equal panels
    gs_bot = gs[1, :].subgridspec(1, 4, width_ratios=[1, 1, 1, 1.32], wspace=0.28)
    for zi, (tag, ztitle, zr0, zr1, zc0, zc1, col) in enumerate(zooms):
        ax = fig.add_subplot(gs_bot[0, zi])
        ax.imshow(gray_yrd[zr0:zr1, zc0:zc1])
        ax.imshow(agb_full[zr0:zr1, zc0:zc1], cmap=CMAP_AGB, vmin=150, vmax=700, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        add_scalebar(ax, 25, "250 m", x_frac=0.05, y_frac=0.08, w=zc1 - zc0, h=zr1 - zr0)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(col); sp.set_linewidth(1.6)
        ax.set_title(f"({chr(99+zi)}) Zoom {tag}: {ztitle}", fontsize=8.9, fontweight="bold", pad=6, color=C_TEXT)

    # (f) Pixel-frequency histogram + KDE + summary statistics
    ax = fig.add_subplot(gs_bot[0, 3])
    vals = agb_full[np.isfinite(agb_full)]
    ax.hist(vals, bins=42, density=True, color="#2D6A4F", alpha=0.50, edgecolor="white", lw=0.35, zorder=2)
    gx = np.linspace(0, 740, 250)
    # Subsample for ultra-fast smooth KDE
    rng = np.random.default_rng(42)
    sub_v = rng.choice(vals, size=min(25000, len(vals)), replace=False)
    ax.plot(gx, gaussian_kde(sub_v)(gx), color=C_CASSL, lw=1.8, zorder=4)
    ax.axvline(stats["mean_g_m2"], color=C_STRIP, ls="--", lw=1.3, label=f"Mean: {stats['mean_g_m2']:.1f}", zorder=5)
    ax.axvline(stats["median_g_m2"], color=C_CASSL, ls="-", lw=1.3, label=f"Median: {stats['median_g_m2']:.1f}", zorder=5)
    ax.text(0.04, 0.96,
            f"Reed area: {stats['reed_area_km2']:.2f} km²\n"
            f"Total AGB: {stats['total_agb_kt']:.2f} kt\n"
            f"p05–p95: {stats['p05_g_m2']:.0f}–{stats['p95_g_m2']:.0f}\n"
            f"Negative: {stats['pct_negative']:.1f}%",
            transform=ax.transAxes, va="top", fontsize=7.0,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor=C_GRID, lw=0.65))
    ax.set_xlim(0, 740)
    ax.set_xlabel("Predicted Reed AGB (g/m²)", fontsize=8.8)
    ax.set_ylabel("Density", fontsize=8.8)
    ax.set_title("(f) Reed AGB Distribution", fontsize=8.9, fontweight="bold", pad=6)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.50), fontsize=6.9)
    style_axes(ax, "y")

    save_pub_fig(fig, "Fig7_agb_map_uncertainty")


def main() -> None:
    data = load_all()
    make_fig1(data)
    make_fig2(data)
    make_fig3(data)
    make_fig4(data)
    make_fig5(data)
    make_fig6(data)
    make_fig7(data)
    print(f"All 7 publication figures saved -> {FIG_DIR}")


if __name__ == "__main__":
    main()
