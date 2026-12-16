"""
build_figures.py — IGS dissertation analysis pipeline.

Reads the GEE export CSVs and the World Bank / FAO CSVs from
`igs/data/` and produces all figures + summary tables for the
dissertation. Designed to be re-runnable as data lands.

Expected inputs (drop these in `igs/data/`):
    marsh_water_yearly.csv       (from GEE)
    marsh_climate_yearly.csv     (from GEE)
    marsh_extent_1984.tif        (from GEE)
    marsh_extent_1994.tif        (from GEE)
    marsh_extent_2002.tif        (from GEE)
    marsh_occurrence_baseline.tif (from GEE)
    wb_*.csv                     (12 files, see checklist)
    fao_aquastat_basin.csv  OR   fao_iraq.csv / turkey / syria / iran
    faostat_landuse.csv          (optional)
    faostat_crops.csv            (optional)
    ckp_precip_*.csv / ckp_temp_*.csv  (optional, country climate)
    dams_timeline.csv            (provided)

Outputs go to `igs/figures/` and `igs/tables/`.

Usage:
    python build_figures.py /path/to/igs

If no path is provided, defaults to the current directory (run from the repo root).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# --- Configuration ----------------------------------------------------

COUNTRIES = {
    "IRQ": "Iraq",
    "TUR": "Turkey",
    "SYR": "Syria",
    "IRN": "Iran",
}
COUNTRY_COLOURS = {
    "Iraq":   "#c0392b",
    "Turkey": "#2980b9",
    "Syria":  "#27ae60",
    "Iran":   "#8e44ad",
}
SUBREGION_COLOURS = {
    "Full_AOI": "#222222",
    "Hawizeh":  "#c0392b",
    "Central":  "#e67e22",
    "Hammar":   "#8e44ad",
}
START_YEAR = 1984
END_YEAR   = 2003

# Each indicator can be matched either by the friendly filename (if you
# renamed it) or by the World Bank indicator code in the original
# filename (e.g. API_SP.POP.TOTL_DS2_en_csv_v2_3401680.csv contains
# "SP.POP.TOTL" so the loader will pick it up automatically).
WB_FILES = {
    "population":        ("wb_population.csv",            "SP.POP.TOTL"),
    "rural_pop":         ("wb_rural_pop.csv",             "SP.RUR.TOTL"),
    "ag_land_pct":       ("wb_ag_land_pct.csv",           "AG.LND.AGRI.ZS"),
    "arable_ha":         ("wb_arable_ha.csv",             "AG.LND.ARBL.HA"),
    "irrigated_pct":     ("wb_irrigated_pct.csv",         "AG.LND.IRIG.AG.ZS"),
    "ag_value_added":    ("wb_ag_value_added.csv",        "NV.AGR.TOTL.ZS"),
    "crop_index":        ("wb_crop_index.csv",            "AG.PRD.CROP.XD"),
    "fw_withdraw_pct":   ("wb_fw_withdrawal_pct.csv",     "ER.H2O.FWTL.ZS"),
    "fw_withdraw_total": ("wb_fw_withdrawal_total.csv",   "ER.H2O.FWTL.K3"),
    "fw_withdraw_ag_pct":("wb_fw_withdrawal_ag_pct.csv",  "ER.H2O.FWAG.ZS"),
    "gdp_pc":            ("wb_gdp_pc.csv",                "NY.GDP.PCAP.KD"),
    "poverty":           ("wb_poverty.csv",               "SI.POV.DDAY"),
}

# --- Helpers ----------------------------------------------------------

def _read_wb_csv(path: Path) -> Optional[pd.DataFrame]:
    """World Bank CSVs have 4 header rows of metadata. Skip them."""
    if not path.exists():
        return None
    # Try common WB layouts
    for skip in (4, 0):
        try:
            df = pd.read_csv(path, skiprows=skip)
            if "Country Code" in df.columns:
                break
        except Exception:
            continue
    else:
        return None
    df = df[df["Country Code"].isin(COUNTRIES.keys())].copy()
    year_cols = [c for c in df.columns if c.isdigit()]
    long = df.melt(
        id_vars=["Country Code", "Country Name"],
        value_vars=year_cols,
        var_name="year",
        value_name="value",
    )
    long["year"] = long["year"].astype(int)
    long = long[(long["year"] >= START_YEAR) & (long["year"] <= END_YEAR)]
    # Use friendly short country names from the COUNTRIES code map
    long["country"] = long["Country Code"].map(COUNTRIES)
    return long[["country", "year", "value"]].dropna(subset=["value"])


def _mann_kendall(x: np.ndarray) -> tuple[float, float]:
    """Return (S, p-value approx) for a Mann-Kendall test on 1D series."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 4:
        return (np.nan, np.nan)
    s = 0
    for i in range(n - 1):
        s += np.sum(np.sign(x[i + 1:] - x[i]))
    var_s = n * (n - 1) * (2 * n + 5) / 18.0
    if s > 0:
        z = (s - 1) / np.sqrt(var_s)
    elif s < 0:
        z = (s + 1) / np.sqrt(var_s)
    else:
        z = 0.0
    # two-tailed p
    from math import erf, sqrt
    p = 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))
    return (s, p)


def _sens_slope(years: np.ndarray, values: np.ndarray) -> float:
    """Sen's slope estimator: median of pairwise slopes (Sen 1968).
    Companion to Mann-Kendall — gives the magnitude of the monotonic
    trend (per-year units). Robust to outliers."""
    x = np.asarray(years, dtype=float)
    y = np.asarray(values, dtype=float)
    mask = ~np.isnan(y)
    x, y = x[mask], y[mask]
    n = len(x)
    if n < 4:
        return float('nan')
    slopes = []
    for i in range(n - 1):
        dx = x[i + 1:] - x[i]
        dy = y[i + 1:] - y[i]
        valid = dx != 0
        if valid.any():
            slopes.extend((dy[valid] / dx[valid]).tolist())
    return float(np.median(slopes)) if slopes else float('nan')


# --- Loaders ----------------------------------------------------------

def _find_first(data_dir: Path, name: str) -> Optional[Path]:
    """Find a file by exact name anywhere under data_dir (recursive)."""
    direct = data_dir / name
    if direct.exists():
        return direct
    for path in data_dir.rglob(name):
        return path
    return None


def load_marsh_water(data_dir: Path) -> Optional[pd.DataFrame]:
    p = _find_first(data_dir, "marsh_water_yearly.csv")
    if p is None:
        return None
    df = pd.read_csv(p)
    # GEE sometimes adds a system:index column
    keep = ["year", "region", "perm_km2", "seas_km2", "total_km2"]
    df = df[[c for c in keep if c in df.columns]]
    df["year"] = df["year"].astype(int)
    return df


def load_marsh_climate(data_dir: Path) -> Optional[pd.DataFrame]:
    p = _find_first(data_dir, "marsh_climate_yearly.csv")
    if p is None:
        return None
    df = pd.read_csv(p)
    df["year"] = df["year"].astype(int)
    return df


def _find_wb_csv(data_dir: Path, friendly: str, code: str) -> Optional[Path]:
    """Look for a WB CSV by friendly name first, then by indicator code
    embedded in the original World Bank filename (API_<code>_DS2_*.csv)."""
    direct = data_dir / friendly
    if direct.exists():
        return direct
    # Search recursively for any CSV containing the indicator code.
    # Skip metadata files (Metadata_Country, Metadata_Indicator).
    for path in data_dir.rglob("*.csv"):
        name = path.name
        if "Metadata" in name:
            continue
        if code in name:
            return path
    return None


def load_wb(data_dir: Path) -> dict[str, pd.DataFrame]:
    out = {}
    for key, (friendly, code) in WB_FILES.items():
        path = _find_wb_csv(data_dir, friendly, code)
        if path is None:
            continue
        df = _read_wb_csv(path)
        if df is not None:
            out[key] = df
            print(f"[wb] {key:<22} <- {path.name}")
    return out


def load_dams(data_dir: Path) -> Optional[pd.DataFrame]:
    p = data_dir / "dams_timeline.csv"
    if not p.exists():
        return None
    return pd.read_csv(p)


# Map AQUASTAT country names to the friendly short forms used elsewhere
AQ_COUNTRY_MAP = {
    "Iraq":                       "Iraq",
    "Türkiye":                    "Turkey",
    "Turkey":                     "Turkey",
    "Syrian Arab Republic":       "Syria",
    "Iran (Islamic Republic of)": "Iran",
}


def load_aquastat(data_dir: Path) -> Optional[pd.DataFrame]:
    """Long-format AQUASTAT CSV → tidy DataFrame with columns
    [country, year, variable, value, unit]. Returns None if no file found."""
    candidates = [data_dir / "AQUASTAT Dissemination System.csv",
                  data_dir / "fao_aquastat_basin.csv"]
    path = None
    for c in candidates:
        if c.exists():
            path = c
            break
    if path is None:
        # Recursive fallback: any file with aquastat in the name
        for p in data_dir.rglob("*.csv"):
            if "aquastat" in p.name.lower():
                path = p
                break
    if path is None:
        return None
    df = pd.read_csv(path)
    # Strip aggregates if the column exists
    if "IsAggregate" in df.columns:
        df = df[~df["IsAggregate"].astype(str).str.lower().isin(["true", "1"])]
    df["country"] = df["Area"].map(AQ_COUNTRY_MAP).fillna(df["Area"])
    df = df[df["country"].isin(COUNTRIES.values())].copy()
    df["year"] = df["Year"].astype(int)
    df["variable"] = df["Variable"].astype(str)
    df["value"] = pd.to_numeric(df["Value"], errors="coerce")
    df["unit"]  = df["Unit"].astype(str)
    out = df[["country", "year", "variable", "unit", "value"]].dropna(subset=["value"])
    print(f"[aq] {len(out)} rows across {out['variable'].nunique()} variables, "
          f"{out['country'].nunique()} countries")
    return out


# CKP CRU TS xlsx files — one per country, 3 sheets (pr, tas, tasmax)
CKP_FILES = {
    "Iraq":   "iraq.xlsx",
    "Turkey": "turkey.xlsx",
    "Syria":  "syria.xlsx",
    "Iran":   "iran.xlsx",
}


def load_ckp(data_dir: Path) -> Optional[pd.DataFrame]:
    """Country-level CRU TS climate from the CKP. Returns long-format
    DataFrame [country, year, variable, value]."""
    rows = []
    for country, fname in CKP_FILES.items():
        path = _find_first(data_dir, fname)
        # Tolerate stray spaces in filenames
        if path is None:
            stem = Path(fname).stem
            for p in data_dir.rglob("*.xlsx"):
                if p.stem.strip().lower() == stem.lower():
                    path = p; break
        if path is None:
            continue
        try:
            xl = pd.ExcelFile(path)
        except Exception as e:
            print(f"[ckp] failed to read {path}: {e}")
            continue
        for sheet in ("pr", "tas", "tasmax"):
            if sheet not in xl.sheet_names:
                continue
            df = pd.read_excel(xl, sheet_name=sheet, header=None)
            # row 0: ['code','name', '1901-07', ...]
            # row 1: ['IRQ', 'Iraq', 204.77, ...]
            year_cols = df.iloc[0, 2:].tolist()
            values    = df.iloc[1, 2:].tolist()
            for ycol, v in zip(year_cols, values):
                try:
                    yr = int(str(ycol).split("-")[0])
                except Exception:
                    continue
                if pd.isna(v):
                    continue
                rows.append({
                    "country":  country,
                    "year":     yr,
                    "variable": sheet,
                    "value":    float(v),
                })
    if not rows:
        return None
    out = pd.DataFrame(rows)
    out = out[(out["year"] >= START_YEAR) & (out["year"] <= END_YEAR)]
    print(f"[ckp] {len(out)} rows: {sorted(out['country'].unique())} × "
          f"{sorted(out['variable'].unique())}")
    return out


# --- Figures ----------------------------------------------------------

def _annotate_dams(ax, dams: pd.DataFrame, ymin_year: int, ymax_year: int) -> None:
    """Draw dam-completion vlines + staggered labels so dams in close
    years don't collide. Dams within 2 years of each other get vertically
    offset labels (alternating high / mid / low)."""
    in_window = dams[(dams["year_operational"] >= ymin_year) &
                     (dams["year_operational"] <= ymax_year)].copy()
    if in_window.empty:
        return
    in_window = in_window.sort_values("year_operational").reset_index(drop=True)
    y_lo, y_hi = ax.get_ylim()
    y_span = y_hi - y_lo
    # Tier each dam: assign one of 3 vertical positions, cycling among
    # neighbours so close-together labels don't overlap.
    tier_levels = [0.95, 0.78, 0.61]
    tiers = []
    last_year = None
    cycle = 0
    for _, row in in_window.iterrows():
        yr = int(row["year_operational"])
        if last_year is not None and yr - last_year <= 2:
            cycle = (cycle + 1) % len(tier_levels)
        else:
            cycle = 0
        tiers.append(tier_levels[cycle])
        last_year = yr
    for (_, row), tier in zip(in_window.iterrows(), tiers):
        yr = int(row["year_operational"])
        ax.axvline(yr, color="black", lw=0.5, ls=":", alpha=0.5)
        ax.text(yr + 0.15, y_lo + tier * y_span, str(row["dam"]),
                rotation=90, fontsize=7, va="top", ha="left",
                alpha=0.7,
                bbox=dict(facecolor="white", edgecolor="none",
                          alpha=0.7, pad=0.5))

def fig_water_timeseries(water: pd.DataFrame, dams: Optional[pd.DataFrame],
                          out: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    for region, sub in water.groupby("region"):
        sub = sub.sort_values("year")
        ax.plot(sub["year"], sub["total_km2"],
                label=region.replace("_", " "),
                color=SUBREGION_COLOURS.get(region, "grey"),
                lw=2 if region == "Full_AOI" else 1.5,
                marker="o", markersize=3)

    # Snapshot windows
    for window in [(1984, 1986), (1993, 1995), (2000, 2003)]:
        ax.axvspan(window[0], window[1], color="#dddddd", alpha=0.5, zorder=0)

    # Dam markers
    if dams is not None:
        _annotate_dams(ax, dams, START_YEAR, END_YEAR)

    ax.set_xlabel("Year")
    ax.set_ylabel("Water area (km², permanent + seasonal)")
    ax.set_title("Mesopotamian Marshes — annual water extent, 1984–2003 (JRC GSW)")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def _add_north_arrow(ax, x=0.94, y=0.96):
    """Draw a simple north arrow in upper-right of the axes."""
    ax.annotate(
        "N", xy=(x, y - 0.06), xycoords="axes fraction",
        ha="center", va="center", fontsize=11, fontweight="bold",
        color="black",
    )
    ax.annotate(
        "", xy=(x, y), xytext=(x, y - 0.05),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.4),
    )
    # White backing for readability
    ax.add_patch(plt.matplotlib.patches.Rectangle(
        (x - 0.025, y - 0.10), 0.05, 0.12,
        transform=ax.transAxes, facecolor="white",
        edgecolor="black", lw=0.6, alpha=0.85, zorder=4))
    ax.annotate(
        "N", xy=(x, y - 0.06), xycoords="axes fraction",
        ha="center", va="center", fontsize=11, fontweight="bold",
        color="black", zorder=5,
    )
    ax.annotate(
        "", xy=(x, y - 0.005), xytext=(x, y - 0.045),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.4),
        zorder=5,
    )


def _add_scale_bar(ax, length_km=50, lat_deg=31.4):
    """Draw a horizontal scale bar at the bottom-left of a map axes
    whose extent is in lon/lat decimal degrees."""
    km_per_deg_lon = 111.32 * np.cos(np.deg2rad(lat_deg))
    bar_len_deg = length_km / km_per_deg_lon
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    span_x = xlim[1] - xlim[0]
    span_y = ylim[1] - ylim[0]
    x0 = xlim[0] + span_x * 0.04
    y0 = ylim[0] + span_y * 0.07
    bar_h = span_y * 0.012
    label_pad = span_y * 0.030          # gap between bar and labels
    bg_top   = y0 + bar_h * 1.8
    bg_bot   = y0 - label_pad - span_y * 0.060   # extra room downward so
                                                  # "0 / 25 / 50 km" labels
                                                  # are fully enclosed
    # White backing with enough room for labels below the bar.
    # Extra right-side padding so the trailing "50 km" label fits inside.
    ax.add_patch(plt.matplotlib.patches.Rectangle(
        (x0 - bar_len_deg * 0.10, bg_bot),
        bar_len_deg * 1.32, (bg_top - bg_bot),
        facecolor="white", edgecolor="black", lw=0.6,
        alpha=0.9, zorder=4))
    # Two-segment black/white bar
    ax.add_patch(plt.matplotlib.patches.Rectangle(
        (x0,                    y0), bar_len_deg / 2, bar_h,
        facecolor="black", edgecolor="black", zorder=5))
    ax.add_patch(plt.matplotlib.patches.Rectangle(
        (x0 + bar_len_deg / 2,  y0), bar_len_deg / 2, bar_h,
        facecolor="white", edgecolor="black", zorder=5))
    label_y = y0 - label_pad
    ax.text(x0,                    label_y,
            "0",            fontsize=10, ha="center", va="top",
            zorder=6, fontweight="bold")
    ax.text(x0 + bar_len_deg / 2,  label_y,
            f"{length_km // 2}", fontsize=10, ha="center", va="top",
            zorder=6, fontweight="bold")
    ax.text(x0 + bar_len_deg,      label_y,
            f"{length_km} km", fontsize=10, ha="center", va="top",
            zorder=6, fontweight="bold")


SUBREGION_BBOXES_LL = {
    # (lon_min, lat_min, lon_max, lat_max)
    "Full AOI":  (46.0,  30.4,  48.5, 32.5),
    "Hawizeh":   (47.30, 31.20, 47.95, 31.85),
    "Central":   (46.65, 30.90, 47.40, 31.40),
    "Hammar":    (46.55, 30.55, 47.65, 31.00),
}

# Approximate label-anchor points for each marsh subregion. These are
# *not* boundary boxes — the marshes do not have rectangular limits.
# They are the published centroids of the three named subregions
# (Albarakat, Lakshmi & Tucker 2018; Partow 2001).
SUBREGION_LABELS_LL = {
    "Hawizeh":   (47.62, 31.55),
    "Central":   (47.00, 31.15),
    "Hammar":    (47.10, 30.78),
}


def _annotate_subregions(ax) -> None:
    """Place subregion name labels at their centroids, with a small
    leader marker. No bounding boxes — those are misleading because
    the marshes extend beyond rectangular limits."""
    for name, (lon, lat) in SUBREGION_LABELS_LL.items():
        ax.plot(lon, lat, marker="o", markersize=5,
                markerfacecolor="white", markeredgecolor="black",
                markeredgewidth=1.2, zorder=4)
        ax.text(lon + 0.04, lat + 0.04, name,
                fontsize=10, color="black", fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="black",
                          alpha=0.85, pad=2.0, lw=0.5),
                zorder=5)


def fig_loss_stable_gain(data_dir: Path, out_fig: Path,
                          out_table: Path) -> None:
    """Loss / Stable / Gain map between 1984–86 and 2000–03 snapshots.
    Reclassifies each snapshot to binary water (class ≥ 2 = water),
    compares the two, classifies each pixel into one of four states,
    and writes both a map figure and a per-subregion stats CSV."""
    try:
        import rasterio
        from rasterio.windows import from_bounds
    except ImportError:
        print("[warn] rasterio not installed — skip loss/stable/gain")
        return

    p_early = _find_first(data_dir, "marsh_extent_1984.tif")
    p_late  = _find_first(data_dir, "marsh_extent_2002.tif")
    if p_early is None or p_late is None:
        print("[skip] loss/stable/gain — missing snapshot rasters")
        return

    # Read both at downsampled resolution to avoid OOM, but at the
    # SAME shape so we can compare pixel-by-pixel.
    TARGET_WIDTH = 1500
    with rasterio.open(p_early) as src_e, rasterio.open(p_late) as src_l:
        if (src_e.bounds != src_l.bounds) or (src_e.shape != src_l.shape):
            # The two rasters should be identical extent/grid; if not, skip
            print("[warn] snapshot rasters differ in grid — skipping")
            return
        scale = min(1.0, TARGET_WIDTH / src_e.width)
        out_w = max(1, int(src_e.width  * scale))
        out_h = max(1, int(src_e.height * scale))
        a_e = src_e.read(1, out_shape=(out_h, out_w),
                         resampling=rasterio.enums.Resampling.nearest)
        a_l = src_l.read(1, out_shape=(out_h, out_w),
                         resampling=rasterio.enums.Resampling.nearest)
        bounds = src_e.bounds

    # Binary water masks: class 2 (seasonal) or 3 (permanent)
    water_e = (a_e >= 2)
    water_l = (a_l >= 2)

    # Classification: 0=never, 1=lost, 2=gained, 3=stable
    cls = np.zeros_like(a_e, dtype=np.uint8)
    cls[ water_e & ~water_l] = 1   # lost
    cls[~water_e &  water_l] = 2   # gained
    cls[ water_e &  water_l] = 3   # stable

    # ---- Figure ----
    fig, ax = plt.subplots(figsize=(10, 8))
    cmap = plt.matplotlib.colors.ListedColormap(
        ["#f4eccd",  # 0 never water
         "#c0392b",  # 1 lost
         "#27ae60",  # 2 gained
         "#2980b9"]) # 3 stable
    ax.imshow(cls, cmap=cmap, vmin=0, vmax=3,
              extent=[bounds.left, bounds.right,
                      bounds.bottom, bounds.top])
    ax.set_title("Surface-water change between 1984–86 and 2000–03 snapshots\n"
                 "(JRC GSW yearly classification, water = seasonal or permanent)")
    ax.set_xticks([]); ax.set_yticks([])

    _annotate_subregions(ax)

    legend = [
        Patch(color="#f4eccd", label="Never water"),
        Patch(color="#c0392b", label="Lost (water → not water)"),
        Patch(color="#27ae60", label="Gained (not water → water)"),
        Patch(color="#2980b9", label="Stable (water in both)"),
    ]
    ax.legend(handles=legend, loc="lower right",
              framealpha=0.9, fontsize=9)
    _add_scale_bar(ax)
    _add_north_arrow(ax)
    fig.tight_layout()
    fig.savefig(out_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- Per-subregion table ----
    pixel_lon = (bounds.right - bounds.left) / cls.shape[1]
    pixel_lat = (bounds.top   - bounds.bottom) / cls.shape[0]
    # Approximate area per pixel in km² at the AOI mid-latitude
    mid_lat = (bounds.top + bounds.bottom) / 2.0
    km_per_deg_lon = 111.32 * np.cos(np.deg2rad(mid_lat))
    km_per_deg_lat = 110.57
    pixel_km2 = (pixel_lon * km_per_deg_lon) * (pixel_lat * km_per_deg_lat)

    rows = []
    for name, (lon0, lat0, lon1, lat1) in SUBREGION_BBOXES_LL.items():
        # Convert lon/lat bbox to row/col window in the array
        col0 = int((lon0 - bounds.left) / pixel_lon)
        col1 = int((lon1 - bounds.left) / pixel_lon)
        # Image y goes top->bottom; lat goes bottom->top
        row0 = int((bounds.top - lat1) / pixel_lat)
        row1 = int((bounds.top - lat0) / pixel_lat)
        col0 = max(0, col0); col1 = min(cls.shape[1], col1)
        row0 = max(0, row0); row1 = min(cls.shape[0], row1)
        sub = cls[row0:row1, col0:col1]
        n_total  = sub.size
        n_never  = int(np.sum(sub == 0))
        n_lost   = int(np.sum(sub == 1))
        n_gained = int(np.sum(sub == 2))
        n_stable = int(np.sum(sub == 3))
        n_water_e = n_lost + n_stable
        n_water_l = n_gained + n_stable
        rows.append({
            "subregion":         name,
            "area_km2_total":    round(n_total  * pixel_km2, 0),
            "lost_km2":          round(n_lost   * pixel_km2, 1),
            "gained_km2":        round(n_gained * pixel_km2, 1),
            "stable_km2":        round(n_stable * pixel_km2, 1),
            "water_1984_km2":    round(n_water_e * pixel_km2, 1),
            "water_2003_km2":    round(n_water_l * pixel_km2, 1),
            "pct_of_1984_lost":  round(100 * n_lost / max(1, n_water_e), 1),
            "pct_of_aoi_lost":   round(100 * n_lost / n_total, 2),
        })
    pd.DataFrame(rows).to_csv(out_table, index=False)
    print(f"[ok] loss/stable/gain -> {out_fig}")
    print(f"[ok] subregion stats -> {out_table}")


def fig_jrc_transition(data_dir: Path, out: Path) -> None:
    """Visualise the JRC GSW pre-computed transition layer (1984–2021).
    Requires `marsh_transition.tif` to have been exported from GEE
    (see the addendum in the GEE script)."""
    try:
        import rasterio
    except ImportError:
        return
    p = _find_first(data_dir, "marsh_transition.tif")
    if p is None:
        print("[skip] JRC transition raster not found "
              "(export from GEE then drop in data/)")
        return
    TARGET_WIDTH = 1500
    with rasterio.open(p) as src:
        scale = min(1.0, TARGET_WIDTH / src.width)
        out_w = max(1, int(src.width  * scale))
        out_h = max(1, int(src.height * scale))
        arr = src.read(1, out_shape=(out_h, out_w),
                       resampling=rasterio.enums.Resampling.nearest)
        bounds = src.bounds
    # JRC transition class palette (Pekel et al. 2016, Table S2)
    # 0 no obs, 1 permanent, 2 new permanent, 3 lost permanent,
    # 4 seasonal, 5 new seasonal, 6 lost seasonal,
    # 7 seasonal->permanent, 8 permanent->seasonal,
    # 9 ephemeral permanent, 10 ephemeral seasonal
    palette = ["#000000", "#0033aa", "#7eaadc", "#cb181d", "#9ecae1",
               "#74c476", "#fb6a4a", "#225ea8", "#fdae6b",
               "#dadaeb", "#fee5d9"]
    cmap = plt.matplotlib.colors.ListedColormap(palette)
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.imshow(arr, cmap=cmap, vmin=0, vmax=10,
              extent=[bounds.left, bounds.right,
                      bounds.bottom, bounds.top])
    ax.set_title("JRC Global Surface Water — transition class, 1984–2021\n"
                 "(Pekel et al. 2016)")
    ax.set_xticks([]); ax.set_yticks([])
    legend = [
        Patch(color="#0033aa", label="Permanent water"),
        Patch(color="#cb181d", label="Lost permanent"),
        Patch(color="#fb6a4a", label="Lost seasonal"),
        Patch(color="#74c476", label="New seasonal"),
        Patch(color="#7eaadc", label="New permanent"),
        Patch(color="#fdae6b", label="Permanent → seasonal"),
        Patch(color="#225ea8", label="Seasonal → permanent"),
        Patch(color="#9ecae1", label="Seasonal water"),
    ]
    ax.legend(handles=legend, loc="lower right",
              framealpha=0.9, fontsize=8)
    _add_scale_bar(ax)
    _add_north_arrow(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] JRC transition -> {out}")


def fig_study_area(data_dir: Path, out: Path) -> None:
    """Single-panel study area figure for Section 3.1.

    Detail map of the Mesopotamian Marshes using the JRC long-term
    water occurrence layer (Pekel et al., 2016) as background, with
    subregion labels, principal inflowing rivers, major cities, the
    Iran-Iraq border, scale bar and north arrow. Basin-scale context
    is referenced to a published source rather than reproduced.
    """
    try:
        import rasterio
    except ImportError:
        print("[warn] rasterio not installed - skip study area figure")
        return
    occ_path = _find_first(data_dir, "marsh_occurrence_baseline.tif")
    if occ_path is None:
        print("[skip] marsh_occurrence_baseline.tif missing - skip study area")
        return

    fig, ax = plt.subplots(figsize=(12, 9), constrained_layout=True)

    TARGET_WIDTH = 1500
    with rasterio.open(occ_path) as src:
        scale = min(1.0, TARGET_WIDTH / src.width)
        out_w = max(1, int(src.width  * scale))
        out_h = max(1, int(src.height * scale))
        arr = src.read(1, out_shape=(out_h, out_w),
                       resampling=rasterio.enums.Resampling.nearest)
        bounds = src.bounds
    occ_cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list(
        "occ", ["#f4eccd", "#cfe5f5", "#7eb6e0", "#2e6db8", "#0033aa"])
    ax.imshow(arr, cmap=occ_cmap, vmin=0, vmax=100,
              extent=[bounds.left, bounds.right,
                      bounds.bottom, bounds.top])

    # Subregion labels
    for name, (lon, lat) in SUBREGION_LABELS_LL.items():
        ax.plot(lon, lat, marker="o", markersize=7,
                markerfacecolor="white", markeredgecolor="black",
                markeredgewidth=1.4, zorder=5)
        ax.text(lon + 0.06, lat + 0.05, name,
                fontsize=12, fontweight="bold", color="black",
                bbox=dict(facecolor="white", edgecolor="black",
                          alpha=0.9, pad=3.0, lw=0.6),
                zorder=6)

    # River entry annotations as arrows from the AOI edge inward
    river_arrows = [
        ("Tigris",   (47.05, 32.45), (47.20, 31.95)),
        ("Euphrates",(46.10, 31.35), (46.55, 31.05)),
        ("Karkheh",  (48.45, 31.65), (47.95, 31.55)),
    ]
    for name, start, end in river_arrows:
        ax.annotate(
            "", xy=end, xytext=start,
            arrowprops=dict(arrowstyle="->", color="#1a4080",
                            lw=2.0, alpha=0.9), zorder=4)
        mx = (start[0] + end[0]) / 2
        my = (start[1] + end[1]) / 2
        ax.text(mx, my + 0.04, name, fontsize=10, color="#1a4080",
                style="italic", ha="center", zorder=5,
                bbox=dict(facecolor="white", edgecolor="none",
                          alpha=0.7, pad=1.0))

    # Major cities
    cities = [
        ("Basra",      47.78, 30.50),
        ("Nasiriyah",  46.27, 31.04),
        ("Amarah",     47.15, 31.84),
    ]
    for name, lon, lat in cities:
        if not (bounds.left <= lon <= bounds.right and
                bounds.bottom <= lat <= bounds.top):
            continue
        ax.plot(lon, lat, marker="s", markersize=8,
                markerfacecolor="#444", markeredgecolor="black",
                markeredgewidth=0.8, zorder=5)
        ax.text(lon + 0.04, lat - 0.08, name,
                fontsize=9, color="#222", zorder=6,
                bbox=dict(facecolor="white", edgecolor="none",
                          alpha=0.85, pad=1.2))

    # Iran-Iraq border (approximate, runs roughly N-S along eastern Hawizeh).
    # Iraq lies WEST of this line; Iran lies EAST.
    border = [(47.85, 32.5), (47.83, 32.0), (47.92, 31.4), (47.95, 30.4)]
    bx, by = zip(*border)
    ax.plot(bx, by, color="#aa1f1f", lw=1.8, ls=(0, (5, 3)), zorder=4)
    # Country labels: Iraq on the western side, Iran on the eastern side
    # Position Iraq label clear of the upper-left north arrow (which sits
    # near 46.0–46.18 °E, 32.4–32.5 °N in axes-fraction space).
    ax.text(46.55, 32.40, "IRAQ", fontsize=12, fontweight="bold",
            color="#444", ha="left",
            bbox=dict(facecolor="white", edgecolor="none",
                      alpha=0.85, pad=2.0), zorder=6)
    ax.text(48.30, 32.05, "IRAN", fontsize=12, fontweight="bold",
            color="#444", ha="left",
            bbox=dict(facecolor="white", edgecolor="none",
                      alpha=0.85, pad=2.0), zorder=6)

    ax.set_xlim(bounds.left, bounds.right)
    ax.set_ylim(bounds.bottom, bounds.top)
    ax.set_xlabel("Longitude (°E)", fontsize=10)
    ax.set_ylabel("Latitude (°N)",  fontsize=10)
    ax.set_aspect("equal", adjustable="box")
    _add_scale_bar(ax)
    # Move north arrow to upper-LEFT to avoid overlapping the IRAN label
    _add_north_arrow(ax, x=0.06, y=0.96)

    cax = fig.colorbar(plt.matplotlib.cm.ScalarMappable(
        norm=plt.matplotlib.colors.Normalize(0, 100), cmap=occ_cmap),
        ax=ax, fraction=0.035, pad=0.02)
    cax.set_label("Water occurrence (% of months 1984-2021)",
                  fontsize=9)
    cax.ax.tick_params(labelsize=8)

    fig.suptitle("Figure 3.1: Mesopotamian Marshes study area",
                 fontsize=14, fontweight="bold")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] study area -> {out}")



def fig_three_snapshots(data_dir: Path, out: Path) -> None:
    try:
        import rasterio
        from rasterio.plot import show
    except ImportError:
        print("[warn] rasterio not installed — skipping snapshot map figure")
        return
    files = [
        ("~1984",     "marsh_extent_1984.tif"),
        ("~1993–95",  "marsh_extent_1994.tif"),
        ("~2000–03",  "marsh_extent_2002.tif"),
    ]
    paths = [(label, _find_first(data_dir, fname)) for label, fname in files]
    if any(p is None for _, p in paths):
        print("[info] snapshot rasters missing — skip fig_three_snapshots")
        return
    # Downsample on read — full rasters are ~73 Mpx each; 1500 px wide is
    # plenty for a printed snapshot panel and avoids OOM.
    TARGET_WIDTH = 1500
    fig, axes = plt.subplots(1, 3, figsize=(15, 7), constrained_layout=True)
    cmap = plt.matplotlib.colors.ListedColormap(
        ["#000000", "#f4eccd", "#88c4ff", "#0033aa"])
    for ax, (label, path) in zip(axes, paths):
        with rasterio.open(path) as src:
            scale = min(1.0, TARGET_WIDTH / src.width)
            out_w = max(1, int(src.width * scale))
            out_h = max(1, int(src.height * scale))
            arr = src.read(
                1,
                out_shape=(out_h, out_w),
                resampling=rasterio.enums.Resampling.nearest,
            )
            ax.imshow(arr, cmap=cmap, vmin=0, vmax=3,
                      extent=[src.bounds.left, src.bounds.right,
                              src.bounds.bottom, src.bounds.top])
        # Subregion labels at centroids (no bounding boxes — those
        # would mislead the reader since marsh extent is not rectangular).
        _annotate_subregions(ax)
        ax.set_title(label, fontsize=13)
        ax.set_xticks([]); ax.set_yticks([])
        _add_scale_bar(ax)
        _add_north_arrow(ax)
        del arr  # free memory between panels
    legend = [
        Patch(color="#f4eccd", label="Not water"),
        Patch(color="#88c4ff", label="Seasonal water"),
        Patch(color="#0033aa", label="Permanent water"),
    ]
    axes[-1].legend(handles=legend, loc="lower right", framealpha=0.9, fontsize=9)
    # Title placed close to the panels (y just above 1.0) rather than far
    # above; constrained_layout will manage spacing.
    fig.suptitle("JRC GSW yearly classification — three snapshots",
                 fontsize=14, y=0.99)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_country_comparison(wb: dict[str, pd.DataFrame],
                             aq: Optional[pd.DataFrame],
                             out: Path) -> None:
    """Two-panel basin-state comparison: population (left) and total
    freshwater withdrawal (right). The irrigation panel is intentionally
    omitted because Figure 5.2 covers it specifically; agric. % GDP is
    omitted as it is not discussed in the prose."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)

    # Left: Population
    ax = axes[0]
    df = wb.get("population")
    if df is not None:
        for country, sub in df.groupby("country"):
            sub = sub.sort_values("year")
            ax.plot(sub["year"], sub["value"] * 1e-6,
                    label=country, color=COUNTRY_COLOURS.get(country, None), lw=2)
        ax.set_ylabel("Population (millions)")
        ax.set_xlabel("Year")
        ax.grid(alpha=0.3); ax.legend(loc="upper left", fontsize=10)
        ax.set_title("Population, 1984–2003", fontsize=11)
    else:
        ax.set_axis_off()

    # Right: Freshwater withdrawal
    ax = axes[1]
    df = wb.get("fw_withdraw_total")
    if df is not None:
        for country, sub in df.groupby("country"):
            sub = sub.sort_values("year")
            ax.plot(sub["year"], sub["value"],
                    label=country, color=COUNTRY_COLOURS.get(country, None), lw=2)
        ax.set_ylabel("Total freshwater withdrawal (bn m³ yr⁻¹)")
        ax.set_xlabel("Year"); ax.grid(alpha=0.3)
        ax.set_title("Total freshwater withdrawal, 1984–2003", fontsize=11)
    else:
        ax.set_axis_off()

    fig.suptitle("Tigris–Euphrates basin states: demographic and water-demand trajectories",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_country_climate(ckp: pd.DataFrame, out: Path) -> None:
    """Two-panel: per-country annual rainfall and mean temperature."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
    pr  = ckp[ckp["variable"] == "pr"]
    tas = ckp[ckp["variable"] == "tas"]
    for country, sub in pr.groupby("country"):
        sub = sub.sort_values("year")
        ax1.plot(sub["year"], sub["value"],
                 label=country, color=COUNTRY_COLOURS.get(country, None), lw=2)
    for country, sub in tas.groupby("country"):
        sub = sub.sort_values("year")
        ax2.plot(sub["year"], sub["value"],
                 label=country, color=COUNTRY_COLOURS.get(country, None), lw=2)
    ax1.set_xlabel("Year"); ax1.set_ylabel("Annual precipitation (mm)")
    ax2.set_xlabel("Year"); ax2.set_ylabel("Mean annual temperature (°C)")
    ax1.set_title("Country-aggregated annual rainfall (CRU TS via CKP)")
    ax2.set_title("Country-aggregated mean temperature (CRU TS via CKP)")
    ax1.grid(alpha=0.3); ax2.grid(alpha=0.3)
    # Place legend BELOW the figure (centred, horizontal) so it cannot
    # overlap Turkey's high-rainfall trace.
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               ncol=4, fontsize=10, framealpha=0.95,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Basin-state climate, 1984–2003", fontsize=14)
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_aquastat_irrigation(aq: pd.DataFrame, out: Path) -> None:
    """Two-panel AQUASTAT irrigation: equipped area + actually irrigated."""

    # Pick a single canonical variable: total equipped area (NOT
    # "actually irrigated", which is plotted in panel 2).
    eq_candidates = [
        "Area equipped for irrigation",
        "Area equipped for full control irrigation: total",
    ]
    eq_df = aq.iloc[0:0]; eq_label = None
    for cand in eq_candidates:
        sub = aq[aq["variable"] == cand]
        if not sub.empty:
            eq_df, eq_label = sub, cand; break

    ir_candidates = [
        "Area equipped for full control irrigation: actually irrigated",
        "Area equipped for irrigation: actually irrigated",
    ]
    ir_df = aq.iloc[0:0]; ir_label = None
    for cand in ir_candidates:
        sub = aq[aq["variable"] == cand]
        if not sub.empty:
            ir_df, ir_label = sub, cand; break

    # Restrict to study window and drop interpolated symbols (Symbol == 'I')
    # if a non-interpolated variant is plentiful enough; otherwise keep all
    for df_var in (eq_df, ir_df):
        if "Symbol" in aq.columns and not df_var.empty:
            actual = df_var[df_var["Symbol"] == "A"] if "Symbol" in df_var.columns else df_var
            # Note: don't drop interpolated points unconditionally — would
            # collapse most series to 4 datapoints across 20 years
    eq_df = eq_df[(eq_df["year"] >= 1980) & (eq_df["year"] <= 2010)]
    ir_df = ir_df[(ir_df["year"] >= 1980) & (ir_df["year"] <= 2010)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
    for ax, df, label in [(ax1, eq_df, "Area equipped for irrigation"),
                          (ax2, ir_df, "Area actually irrigated")]:
        if df.empty:
            ax.set_title(f"{label}\n(no AQUASTAT data found)",
                         fontsize=10, color="grey")
            ax.set_axis_off(); continue
        for country, sub in df.groupby("country"):
            sub = sub.sort_values("year")
            ax.plot(sub["year"], sub["value"],
                    label=country, color=COUNTRY_COLOURS.get(country, None),
                    lw=2, marker="o", markersize=3)
        ax.set_xlabel("Year")
        ax.set_ylabel("Area (1000 ha)")
        ax.set_title(label)
        ax.grid(alpha=0.3)
    ax1.legend(loc="upper left", fontsize=9)
    fig.suptitle("Basin-state irrigation, 1984–2003 (FAO AQUASTAT)",
                 fontsize=14)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_aquastat_dam_capacity(aq: pd.DataFrame, dams: Optional[pd.DataFrame],
                               out: Path) -> None:
    """Per-country dam capacity over time. Dam-completion markers are
    placed in a dedicated annotation strip ABOVE the data axes so labels
    do not overlap the country trajectories. Each dam labelled with the
    country in brackets and positioned consistently (all off the lines)."""
    sub = aq[aq["variable"] == "Total dam capacity"]
    if sub.empty:
        return
    sub = sub[(sub["year"] >= START_YEAR) & (sub["year"] <= END_YEAR)]
    fig, ax = plt.subplots(figsize=(12, 5.8))
    for country, g in sub.groupby("country"):
        g = g.sort_values("year")
        ax.plot(g["year"], g["value"], label=country,
                color=COUNTRY_COLOURS.get(country, None),
                lw=2, marker="o", markersize=3)

    # Reserve headroom above the data for the dam-label strip
    ymax_data = sub["value"].max()
    ymax_axis = ymax_data * 1.20
    ax.set_ylim(0, ymax_axis)

    if dams is not None:
        in_window = dams[(dams["year_operational"] >= START_YEAR) &
                         (dams["year_operational"] <= END_YEAR)
                        ].sort_values("year_operational").reset_index(drop=True)
        # Three-tier stagger; track tier-of-previous-N labels to ensure
        # no two close-together labels share a tier.
        tier_levels = [0.97, 0.90, 0.83]
        used_tiers = []     # list of (year, tier_index) for collision check
        for _, row in in_window.iterrows():
            yr = int(row["year_operational"])
            country = str(row["country"])
            # Pick the lowest-index tier that is not occupied within ±3 yr
            chosen = 0
            while chosen < len(tier_levels):
                conflict = any((abs(uy - yr) <= 3 and ut == chosen)
                               for uy, ut in used_tiers)
                if not conflict:
                    break
                chosen += 1
            chosen = min(chosen, len(tier_levels) - 1)
            used_tiers.append((yr, chosen))
            tier = tier_levels[chosen]
            ax.axvline(yr, color="black", lw=0.5, ls=":", alpha=0.4,
                       ymin=0, ymax=tier - 0.025)
            ax.text(yr, ymax_axis * tier, f'{row["dam"]} ({country})',
                    fontsize=7.5, va="center", ha="center", color="black",
                    bbox=dict(facecolor="white", edgecolor="black",
                              alpha=0.95, pad=1.6, lw=0.5),
                    zorder=10)

    ax.set_xlabel("Year")
    ax.set_ylabel("Total dam capacity (km³)")
    ax.set_title("Basin-state cumulative dam capacity, 1984–2003 (FAO AQUASTAT)")
    ax.grid(alpha=0.3)
    ax.legend(loc="center right", fontsize=10, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_aquastat_withdrawal(aq: pd.DataFrame, out: Path) -> None:
    """Two-panel: total withdrawal (km³/yr) and agricultural withdrawal (km³/yr)."""
    tot_terms = ["Total water withdrawal"]
    ag_terms  = ["Agricultural water withdrawal"]

    def filter_first(terms):
        for t in terms:
            sub = aq[aq["variable"] == t]
            if sub.empty:
                sub = aq[aq["variable"].str.contains(t, case=False, na=False, regex=False)]
            # Prefer the absolute (km³/yr) variants
            if not sub.empty:
                # Drop per-capita / percent variants if they snuck in
                sub = sub[~sub["variable"].str.contains("per capita|per inhabitant|%|percent",
                                                          case=False, regex=True, na=False)]
                # Pick the variable with the most coverage
                best = sub.groupby("variable").size().sort_values(ascending=False).index
                if len(best):
                    return sub[sub["variable"] == best[0]], best[0]
        return aq.iloc[0:0], None

    tot_df, tot_label = filter_first(tot_terms)
    ag_df,  ag_label  = filter_first(ag_terms)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
    for ax, df, default_label in [(ax1, tot_df, tot_label or "Total water withdrawal"),
                                   (ax2, ag_df, ag_label or "Agricultural water withdrawal")]:
        if df.empty:
            ax.set_title(f"{default_label}\n(no AQUASTAT data found)",
                         fontsize=10, color="grey"); ax.set_axis_off(); continue
        for country, sub in df.groupby("country"):
            sub = sub.sort_values("year")
            ax.plot(sub["year"], sub["value"],
                    label=country, color=COUNTRY_COLOURS.get(country, None),
                    lw=2, marker="o", markersize=3)
        unit = df["unit"].iloc[0] if "unit" in df.columns else ""
        ax.set_xlabel("Year"); ax.set_ylabel(f"Volume ({unit})")
        ax.set_title(default_label); ax.grid(alpha=0.3)
    ax1.legend(loc="upper left", fontsize=9)
    fig.suptitle("Basin-state freshwater withdrawal, 1984–2003 (FAO AQUASTAT)",
                 fontsize=14)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_marsh_climate(climate: pd.DataFrame, dams: Optional[pd.DataFrame],
                      out: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax2 = ax1.twinx()
    cs = climate.sort_values("year")
    ax1.bar(cs["year"], cs["annual_precip_mm"], color="#2980b9",
            alpha=0.55, label="Annual rainfall (mm)")
    ax1.plot(cs["year"], cs["annual_precip_mm"].rolling(3, center=True).mean(),
             color="#1b4f72", lw=2, label="3-yr rolling mean")
    ax2.plot(cs["year"], cs["mean_temp_C"], color="#c0392b",
             lw=2, marker="o", markersize=3, label="Mean temp (°C)")
    if dams is not None:
        for _, row in dams.iterrows():
            yr = int(row["year_operational"])
            if START_YEAR <= yr <= END_YEAR:
                ax1.axvline(yr, color="black", lw=0.5, ls=":", alpha=0.6)
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Rainfall (mm)", color="#2980b9")
    ax2.set_ylabel("Temperature (°C)", color="#c0392b")
    ax1.set_title("Marsh-region climate, 1984–2003 (CHIRPS + ERA5)")
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def table_summary_stats(water: pd.DataFrame,
                         climate: Optional[pd.DataFrame],
                         wb: dict[str, pd.DataFrame],
                         aq: Optional[pd.DataFrame],
                         ckp: Optional[pd.DataFrame],
                         out: Path) -> None:
    rows = []

    def add_row(name, unit, years, values):
        years  = np.asarray(years, dtype=float)
        values = np.asarray(values, dtype=float)
        s, p   = _mann_kendall(values)
        sen    = _sens_slope(years, values)
        sub = pd.DataFrame({"year": years, "v": values})
        rows.append({
            "indicator":      name,
            "unit":           unit,
            "n":              int(np.sum(~np.isnan(values))),
            "mean_1984_88":   sub.loc[sub["year"].between(1984, 1988), "v"].mean(),
            "mean_1994_98":   sub.loc[sub["year"].between(1994, 1998), "v"].mean(),
            "mean_1999_2003": sub.loc[sub["year"].between(1999, 2003), "v"].mean(),
            "MK_S":           s,
            "MK_p":           p,
            "sens_slope_per_yr": sen,
        })

    # Marsh water — by subregion.
    # Exclude JRC "no observations" artefact years: years where every
    # pixel in every subregion returns 0 km² (1988 and 1997), which is
    # physically impossible and reflects sparse Landsat coverage.
    zero_years = (water.groupby("year")["total_km2"].sum()
                  .loc[lambda s: s == 0].index.tolist())
    if zero_years:
        print(f"[stats] excluding no-observation years: {zero_years}")
    water = water[~water["year"].isin(zero_years)]
    for region, sub in water.groupby("region"):
        sub = sub.sort_values("year")
        add_row(f"Water area — {region}", "km²",
                sub["year"].values, sub["total_km2"].values)

    if climate is not None:
        for col, unit in [("annual_precip_mm", "mm"), ("mean_temp_C", "°C")]:
            cs = climate.sort_values("year")
            add_row(f"Marsh climate — {col}", unit,
                    cs["year"].values, cs[col].values)

    # WB — per country
    for key, label, unit in [
        ("population",         "Population",            "people"),
        ("irrigated_pct",      "Irrigated %",           "%"),
        ("fw_withdraw_total",  "Freshwater withdrawal", "bn m³"),
        ("ag_value_added",     "Agric. % GDP",          "%"),
    ]:
        df = wb.get(key)
        if df is None:
            continue
        for country, sub in df.groupby("country"):
            sub = sub.sort_values("year")
            add_row(f"{label} — {country}", unit,
                    sub["year"].values, sub["value"].values)

    # AQUASTAT key indicators per country
    if aq is not None:
        aq_targets = [
            ("Total water withdrawal",        "Total withdrawal",       "10⁹ m³/yr"),
            ("Agricultural water withdrawal", "Agric. withdrawal",      "10⁹ m³/yr"),
            ("Area equipped for irrigation",  "Equipped irrig. area",   "1000 ha"),
        ]
        for term, label, unit in aq_targets:
            sub = aq[aq["variable"].str.contains(term, case=False, na=False)]
            if sub.empty:
                continue
            # Pick the exact variable with the most coverage
            sub = sub[~sub["variable"].str.contains("per capita|per inhabitant|%|percent",
                                                    case=False, regex=True, na=False)]
            if sub.empty:
                continue
            best_var = sub.groupby("variable").size().idxmax()
            sub = sub[sub["variable"] == best_var]
            for country, csub in sub.groupby("country"):
                csub = csub.sort_values("year")
                csub = csub[(csub["year"] >= START_YEAR) & (csub["year"] <= END_YEAR)]
                if csub.empty:
                    continue
                add_row(f"{label} — {country}", unit,
                        csub["year"].values, csub["value"].values)

    # CKP per-country climate
    if ckp is not None:
        for var, label, unit in [("pr", "Country rainfall", "mm/yr"),
                                  ("tas", "Country temperature", "°C")]:
            sub = ckp[ckp["variable"] == var]
            for country, csub in sub.groupby("country"):
                csub = csub.sort_values("year")
                add_row(f"{label} — {country}", unit,
                        csub["year"].values, csub["value"].values)

    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.3f")


# --- Driver -----------------------------------------------------------

def main(igs_dir: Path) -> None:
    data_dir    = igs_dir / "data"
    fig_dir     = igs_dir / "figures"
    table_dir   = igs_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    print(f"[info] data dir: {data_dir}")
    water    = load_marsh_water(data_dir)
    climate  = load_marsh_climate(data_dir)
    wb       = load_wb(data_dir)
    aq       = load_aquastat(data_dir)
    ckp      = load_ckp(data_dir)
    dams     = load_dams(data_dir)

    if water is not None:
        print(f"[ok] water: {len(water)} rows ({water['region'].nunique()} regions)")
        fig_water_timeseries(water, dams, fig_dir / "fig_water_timeseries.png")
    else:
        print("[skip] marsh_water_yearly.csv not found")

    fig_study_area(data_dir, fig_dir / "fig_study_area.png")
    fig_three_snapshots(data_dir, fig_dir / "fig_three_snapshots.png")

    fig_loss_stable_gain(
        data_dir,
        fig_dir   / "fig_loss_stable_gain.png",
        table_dir / "table_loss_stable_gain_subregions.csv",
    )
    fig_jrc_transition(data_dir, fig_dir / "fig_jrc_transition.png")

    if climate is not None:
        print(f"[ok] climate: {len(climate)} years")
        fig_marsh_climate(climate, dams, fig_dir / "fig_climate_marsh.png")
    else:
        print("[skip] marsh_climate_yearly.csv not found")

    if wb:
        print(f"[ok] WB: {len(wb)} indicators loaded")
        fig_country_comparison(wb, aq, fig_dir / "fig_country_comparison.png")
    else:
        print("[skip] no WB CSVs found in data/")

    if ckp is not None:
        fig_country_climate(ckp, fig_dir / "fig_country_climate.png")
        print(f"[ok] CKP -> {fig_dir / 'fig_country_climate.png'}")

    if aq is not None:
        fig_aquastat_irrigation(aq, fig_dir / "fig_aquastat_irrigation.png")
        fig_aquastat_withdrawal(aq, fig_dir / "fig_aquastat_withdrawal.png")
        fig_aquastat_dam_capacity(aq, dams,
                                   fig_dir / "fig_aquastat_dam_capacity.png")
        print(f"[ok] AQUASTAT figures written")

    if water is not None:
        table_summary_stats(water, climate, wb, aq, ckp,
                            table_dir / "table_summary_stats.csv")
        print(f"[ok] summary table -> {table_dir / 'table_summary_stats.csv'}")

    # ---- Chapter-numbered copies for the dissertation ----
    chapter_dir = igs_dir / "figures_for_dissertation"
    chapter_dir.mkdir(exist_ok=True)
    # Sequential numbering 1..N plus a parallel
    # set named by chapter section in case the dissertation reverts to
    # section-based numbering.
    chapter_map = [
        ("fig_study_area.png",             "figure_1_study_area.png"),
        ("fig_country_comparison.png",     "figure_2_country_comparison.png"),
        ("fig_aquastat_irrigation.png",    "figure_3_irrigation.png"),
        ("fig_country_climate.png",        "figure_4_country_climate.png"),
        ("fig_aquastat_dam_capacity.png",  "figure_5_dam_capacity.png"),
        ("fig_three_snapshots.png",        "figure_6_three_snapshots.png"),
        ("fig_water_timeseries.png",       "figure_7_water_timeseries.png"),
        ("fig_loss_stable_gain.png",       "figure_8_loss_stable_gain.png"),
        ("fig_jrc_transition.png",         "figure_9_jrc_transition.png"),
        ("fig_climate_marsh.png",          "figure_10_marsh_climate.png"),
    ]
    import shutil
    rows = []
    for src, dst in chapter_map:
        src_path = fig_dir / src
        if src_path.exists():
            shutil.copy(src_path, chapter_dir / dst)
            rows.append((dst, src))
    if rows:
        readme = chapter_dir / "README.md"
        with open(readme, "w") as f:
            f.write("# Figure mapping\n\n")
            f.write("This folder contains the figures named to match the chapter\n")
            f.write("and figure number where they appear in the dissertation. The\n")
            f.write("originals (with the pipeline names) live in `figures/`.\n\n")
            f.write("| Dissertation figure | Source filename |\n")
            f.write("| --- | --- |\n")
            for dst, src in rows:
                f.write(f"| `{dst}` | `figures/{src}` |\n")
        print(f"[ok] dissertation-named copies -> {chapter_dir}")
    print("[done]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("igs_dir", nargs="?",
                        default=".")
    args = parser.parse_args()
    main(Path(args.igs_dir))
