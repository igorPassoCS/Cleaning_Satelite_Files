#!/usr/bin/env python3
# %% [markdown]
# # ASTER AST_07 Chip Pipeline (Download -> Extraction -> CV Processing -> Storage)
#
# This script implements a reproducible, cloud-friendly pipeline that:
# 1) Logs into Earthdata via `earthaccess` and searches AST_07 (v004).
# 2) Downloads granules per sample (to avoid request mixing).
# 3) Crops 200m x 200m chips using a **local AEQD CRS** to keep meter-true footprints,
#    then resamples to 10m/pixel (20x20).
# 4) Normalizes per-band (p2-p98) for stable AI training inputs.
# 5) Applies classic CV processing (OpenCV + PIL) and saves artifacts.
#
# The pipeline is structured for DevOps alignment:
# - All inputs/outputs are explicit and versioned via `meta.json`.
# - Each step is deterministic with a fixed random seed.
# - Output paths are OS-agnostic and safe for Linux environments.

# %% [markdown]
# ## Why AEQD CRS + Meter-Based Cropping?
# Satellite tiles use different CRSs (UTM, sinusoidal, etc.) and pixel sizes.
# A local **Azimuthal Equidistant (AEQD)** projection centered at each sample point
# gives a **meter-accurate square** in local space, which is then transformed into
# the raster CRS to build a stable `rasterio` window. This ensures every chip represents
# the **same physical footprint on the ground**, independent of tile resolution.
#
# In cloud pipelines, this avoids subtle data drift caused by naive degree-based crops
# (which vary with latitude) and supports distributed processing with consistent geometry.

# %% [markdown]
# ## Why Histograms?
# Histogram comparison (raw vs processed) makes preprocessing **auditable**:
# it shows how filtering/augmentation changes pixel distributions. This is critical in
# MLOps for detecting unintended preprocessing bias and for standardizing datasets across
# runs and compute environments.
#
# ## Dependencies (Linux-friendly)
# Install these packages in your environment:
# - earthaccess, rasterio, pyproj, numpy, pandas, openpyxl
# - opencv-python, pillow, matplotlib
#
# Earthdata credentials can be provided via `.netrc`, environment variables, or
# interactive login when `earthaccess.login()` is called.
#
# ## Why `meta.json`?
# Per-sample metadata is essential for traceability in cloud pipelines. It captures:
# - Search criteria, download paths, and band ordering
# - CRS/resampling and normalization parameters
# - CV processing parameters (brightness, contrast, rotation, filters)
# This makes training datasets reproducible across machines and time.

from __future__ import annotations

import json
import logging
import random
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import rasterio
from PIL import Image, ImageEnhance
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

import cv2
import earthaccess
import matplotlib.pyplot as plt

# -------------------------
# CONFIG
# -------------------------


@dataclass(frozen=True)
class Config:
    # Inputs
    excel_path: Path = Path("Banco de Dados Positivo-Negativo.xlsx")
    class_column: str = "classe_balanceamento"
    id_column: str = "numero_amostra"
    lat_column: str = "latitude_wgs84_decimal"
    lon_column: str = "longitude_wgs84_decimal"

    # Sampling (set to None to use all rows)
    sample_size_per_class: int | None = 50
    random_seed: int = 42

    # Product
    product_short: str = "AST_07"
    product_version: str = "004"
    temporal: tuple[str, str] = ("2000-01-01", "2007-12-31")
    count: int = 1
    day_night_flag: str = "day"
    cloud_cover: tuple[int, int] = (0, 20)
    delta_deg: float = 0.002

    # Chip geometry
    chip_size_m: int = 200
    target_res_m: int = 10
    fill_value: int = 0

    # CV processing
    rgb_band_preferences: tuple[str, str, str] = ("B01", "B02", "B3N")
    resize_scale: int = 2
    gaussian_blur_ksize: int = 3
    median_blur_ksize: int = 3
    brightness_factor: float = 1.15
    contrast_factor: float = 1.20
    rotation_choices: tuple[int, ...] = (0, 90, 180, 270)
    hist_bins: int = 256

    # Output roots
    output_root: Path = Path("outputs")
    download_root: Path = Path("outputs/earthaccess_downloads")
    raw_root: Path = Path("outputs/raw")
    processed_root: Path = Path("outputs/processed")


CFG = Config()

# -------------------------
# LOGGING
# -------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
LOGGER = logging.getLogger("aster-pipeline")

# -------------------------
# BAND FILTERING
# -------------------------

EXCLUDE_TIF_SUBSTRINGS = (
    "dataplane",
    "browse",
    "preview",
    "render",
    "rgb",
    "truecolor",
    "falsecolor",
    "quicklook",
    "thumbnail",
    "mosaic",
)

BAND_REGEX = re.compile(r"_B([0-9]{1,2}N?)\b", flags=re.IGNORECASE)


def is_valid_band_tif(tif: Path) -> bool:
    name = tif.name.lower()
    if any(s in name for s in EXCLUDE_TIF_SUBSTRINGS):
        return False
    if not BAND_REGEX.search(tif.name):
        return False
    try:
        with rasterio.open(tif) as src:
            return src.count == 1
    except Exception:
        return False


def band_token_from_filename(p: Path) -> str:
    m = BAND_REGEX.search(p.name)
    if not m:
        raise ValueError(f"File does not match band pattern: {p.name}")
    return "B" + m.group(1).upper()


def sort_tokens(tokens: Iterable[str]) -> list[str]:
    def numericish_key(t: str):
        m = re.match(r"^B([0-9]{1,2})(N?)$", t)
        if m:
            return (0, int(m.group(1)), 1 if m.group(2) else 0)
        return (1, t)

    return sorted(tokens, key=numericish_key)


# -------------------------
# CRS + WINDOW LOGIC
# -------------------------


def local_aeqd_crs(lat: float, lon: float) -> CRS:
    return CRS.from_proj4(
        f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m +no_defs"
    )


def make_chip_window_meters(
    src: rasterio.io.DatasetReader,
    lat: float,
    lon: float,
    chip_size_m: float,
) -> rasterio.windows.Window:
    half = chip_size_m / 2.0

    crs_wgs = CRS.from_epsg(4326)
    crs_local = local_aeqd_crs(lat, lon)
    crs_raster = src.crs

    to_local = Transformer.from_crs(crs_wgs, crs_local, always_xy=True)
    local_to_raster = Transformer.from_crs(crs_local, crs_raster, always_xy=True)

    cx, cy = to_local.transform(lon, lat)

    left_l, right_l = cx - half, cx + half
    bottom_l, top_l = cy - half, cy + half

    left_r, bottom_r = local_to_raster.transform(left_l, bottom_l)
    right_r, top_r = local_to_raster.transform(right_l, top_l)

    xmin, xmax = min(left_r, right_r), max(left_r, right_r)
    ymin, ymax = min(bottom_r, top_r), max(bottom_r, top_r)

    return from_bounds(xmin, ymin, xmax, ymax, transform=src.transform)


def read_resampled_chip(
    tif: Path,
    lat: float,
    lon: float,
    chip_size_m: float,
    target_res_m: float,
    fill_value: float,
) -> np.ndarray:
    out_size = int(chip_size_m / target_res_m)
    if out_size <= 0:
        raise ValueError("chip_size_m/target_res_m must be >= 1")

    with rasterio.open(tif) as src:
        win = make_chip_window_meters(src, lat, lon, chip_size_m)
        data = src.read(
            1,
            window=win,
            out_shape=(out_size, out_size),
            resampling=Resampling.bilinear,
            boundless=True,
            fill_value=fill_value,
        )
    return data


def normalize_01(arr: np.ndarray) -> np.ndarray:
    a = arr.astype(np.float32)
    lo, hi = np.nanpercentile(a, 2), np.nanpercentile(a, 98)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(a, dtype=np.float32)
    a = np.clip(a, lo, hi)
    return (a - lo) / (hi - lo)


# -------------------------
# EARTHACCESS HELPERS
# -------------------------


def download_granules_to(granules, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        earthaccess.download(granules, local_path=str(out_dir))
        return
    except TypeError:
        paths = earthaccess.download(granules)
        for p in paths:
            p = Path(p)
            if p.exists():
                tgt = out_dir / p.name
                p.replace(tgt)


def collect_band_tifs(download_dir: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for tif in download_dir.rglob("*.tif"):
        if not is_valid_band_tif(tif):
            continue
        token = band_token_from_filename(tif)
        out.setdefault(token, tif)
    return out


# -------------------------
# CV PROCESSING
# -------------------------


def select_rgb_indices(tokens: list[str], preferred: tuple[str, str, str]) -> list[int] | None:
    idx = [tokens.index(t) for t in preferred if t in tokens]
    if len(idx) >= 3:
        return idx[:3]
    if len(tokens) >= 3:
        return [0, 1, 2]
    return None


def to_uint8_rgb(arr_0_1: np.ndarray) -> np.ndarray:
    arr = np.clip(arr_0_1, 0.0, 1.0)
    return (arr * 255.0).round().astype(np.uint8)


def opencv_preprocess(rgb_uint8: np.ndarray, resize_scale: int) -> dict[str, np.ndarray]:
    h, w, _ = rgb_uint8.shape
    target_size = (w * resize_scale, h * resize_scale)

    resized_nearest = cv2.resize(rgb_uint8, target_size, interpolation=cv2.INTER_NEAREST)
    resized_cubic = cv2.resize(rgb_uint8, target_size, interpolation=cv2.INTER_CUBIC)

    gaussian = cv2.GaussianBlur(rgb_uint8, (CFG.gaussian_blur_ksize, CFG.gaussian_blur_ksize), 0)
    median = cv2.medianBlur(rgb_uint8, CFG.median_blur_ksize)

    return {
        "resized_nearest": resized_nearest,
        "resized_cubic": resized_cubic,
        "gaussian": gaussian,
        "median": median,
    }


def pil_enhance_and_rotate(
    rgb_uint8: np.ndarray,
    brightness: float,
    contrast: float,
    rotation_choices: tuple[int, ...],
    rng: random.Random,
) -> tuple[np.ndarray, int]:
    pil_img = Image.fromarray(rgb_uint8, mode="RGB")
    pil_img = ImageEnhance.Brightness(pil_img).enhance(brightness)
    pil_img = ImageEnhance.Contrast(pil_img).enhance(contrast)

    angle = rng.choice(rotation_choices)
    pil_img = pil_img.rotate(angle, expand=False)

    return np.array(pil_img), angle


def save_histogram(
    raw_rgb: np.ndarray,
    processed_rgb: np.ndarray,
    out_path: Path,
    bins: int,
) -> None:
    colors = ("r", "g", "b")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=120)

    for i, c in enumerate(colors):
        hist_raw = cv2.calcHist([raw_rgb], [i], None, [bins], [0, 256])
        axes[0].plot(hist_raw, color=c)
    axes[0].set_title("Raw RGB")
    axes[0].set_xlim([0, 256])

    for i, c in enumerate(colors):
        hist_proc = cv2.calcHist([processed_rgb], [i], None, [bins], [0, 256])
        axes[1].plot(hist_proc, color=c)
    axes[1].set_title("Processed RGB")
    axes[1].set_xlim([0, 256])

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


# -------------------------
# PIPELINE
# -------------------------


def load_samples(cfg: Config) -> pd.DataFrame:
    df = pd.read_excel(cfg.excel_path)
    needed = {cfg.id_column, cfg.lat_column, cfg.lon_column, cfg.class_column}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in Excel: {sorted(missing)}")

    if cfg.sample_size_per_class and cfg.sample_size_per_class > 0:
        def sample_group(g: pd.DataFrame) -> pd.DataFrame:
            n = min(len(g), cfg.sample_size_per_class)
            return g.sample(n, random_state=cfg.random_seed)

        df = df.groupby(cfg.class_column, group_keys=False).apply(sample_group).reset_index(drop=True)

    return df


def process_sample(
    sample_id: str,
    lat: float,
    lon: float,
    classe: str,
    cfg: Config,
    rng: random.Random,
) -> None:
    run_tag = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")
    sample_download_dir = cfg.download_root / f"{run_tag}_id-{sample_id}"

    search_kwargs = dict(
        short_name=cfg.product_short,
        version=cfg.product_version,
        bounding_box=(lon - cfg.delta_deg, lat - cfg.delta_deg, lon + cfg.delta_deg, lat + cfg.delta_deg),
        temporal=cfg.temporal,
        count=cfg.count,
        day_night_flag=cfg.day_night_flag,
        cloud_cover=cfg.cloud_cover,
    )

    granules = earthaccess.search_data(**search_kwargs)
    if not granules:
        LOGGER.warning("No granules for id=%s", sample_id)
        return

    download_granules_to(granules, sample_download_dir)
    band_map = collect_band_tifs(sample_download_dir)
    if not band_map:
        LOGGER.warning("No valid band GeoTIFFs for id=%s in %s", sample_id, sample_download_dir)
        return

    tokens = sort_tokens(list(band_map.keys()))

    chips_raw = []
    chips_norm = []
    channel_keys = []

    for token in tokens:
        tif = band_map[token]
        chip_raw = read_resampled_chip(
            tif=tif,
            lat=float(lat),
            lon=float(lon),
            chip_size_m=cfg.chip_size_m,
            target_res_m=cfg.target_res_m,
            fill_value=cfg.fill_value,
        )
        chip_norm = normalize_01(chip_raw)
        chips_raw.append(chip_raw.astype(np.float32))
        chips_norm.append(chip_norm.astype(np.float32))
        channel_keys.append(f"{cfg.product_short}.{cfg.product_version}:{token}")

    stack_raw = np.stack(chips_raw, axis=-1)
    stack_norm = np.stack(chips_norm, axis=-1)

    # ---- Storage: RAW ----
    raw_out_dir = cfg.raw_root / str(classe) / str(sample_id)
    raw_out_dir.mkdir(parents=True, exist_ok=True)
    np.save(raw_out_dir / "chip_raw.npy", stack_raw)
    np.save(raw_out_dir / "chip_norm.npy", stack_norm)

    raw_meta = {
        "sample_id": str(sample_id),
        "classe": str(classe),
        "lat": float(lat),
        "lon": float(lon),
        "chip_size_m": float(cfg.chip_size_m),
        "target_res_m": float(cfg.target_res_m),
        "shape_raw": list(stack_raw.shape),
        "shape_norm": list(stack_norm.shape),
        "channels": channel_keys,
        "product": {"short_name": cfg.product_short, "version": cfg.product_version},
        "normalization": {"type": "p2p98_per_chip_per_band", "range": [0, 1]},
        "search_kwargs": {
            "short_name": cfg.product_short,
            "version": cfg.product_version,
            "temporal": list(cfg.temporal),
            "count": cfg.count,
            "day_night_flag": cfg.day_night_flag,
            "cloud_cover": list(cfg.cloud_cover),
            "delta_deg": float(cfg.delta_deg),
        },
        "download_dir": str(sample_download_dir),
        "excluded_substrings": list(EXCLUDE_TIF_SUBSTRINGS),
        "resampling": "bilinear",
        "timestamp_utc": datetime.utcnow().isoformat(),
    }
    (raw_out_dir / "meta.json").write_text(json.dumps(raw_meta, indent=2), encoding="utf-8")

    # ---- CV Processing ----
    rgb_idx = select_rgb_indices(tokens, cfg.rgb_band_preferences)
    if rgb_idx is None:
        LOGGER.warning("Not enough bands to build RGB for id=%s", sample_id)
        return

    rgb_norm = stack_norm[:, :, rgb_idx]  # (H, W, 3) in 0..1
    rgb_uint8 = to_uint8_rgb(rgb_norm)

    cv_outputs = opencv_preprocess(rgb_uint8, cfg.resize_scale)
    rgb_gaussian = cv_outputs["gaussian"]

    rgb_enhanced, angle = pil_enhance_and_rotate(
        rgb_gaussian,
        brightness=cfg.brightness_factor,
        contrast=cfg.contrast_factor,
        rotation_choices=cfg.rotation_choices,
        rng=rng,
    )

    # ---- Storage: CV ----
    cv_out_dir = cfg.processed_root / str(classe) / str(sample_id)
    cv_out_dir.mkdir(parents=True, exist_ok=True)

    Image.fromarray(rgb_uint8, mode="RGB").save(cv_out_dir / "rgb_raw.png")
    Image.fromarray(cv_outputs["resized_nearest"], mode="RGB").save(cv_out_dir / "rgb_resized_nearest.png")
    Image.fromarray(cv_outputs["resized_cubic"], mode="RGB").save(cv_out_dir / "rgb_resized_cubic.png")
    Image.fromarray(rgb_gaussian, mode="RGB").save(cv_out_dir / "rgb_blur_gaussian.png")
    Image.fromarray(cv_outputs["median"], mode="RGB").save(cv_out_dir / "rgb_blur_median.png")
    Image.fromarray(rgb_enhanced, mode="RGB").save(cv_out_dir / "rgb_enhanced_rot.png")

    np.save(cv_out_dir / "rgb_raw_uint8.npy", rgb_uint8)
    np.save(cv_out_dir / "rgb_processed_uint8.npy", rgb_enhanced)

    save_histogram(rgb_uint8, rgb_enhanced, cv_out_dir / "hist_raw_vs_processed.png", cfg.hist_bins)

    cv_meta = {
        "sample_id": str(sample_id),
        "classe": str(classe),
        "rgb_tokens": [tokens[i] for i in rgb_idx],
        "resize_scale": cfg.resize_scale,
        "interpolations": ["nearest", "cubic"],
        "gaussian_blur_ksize": cfg.gaussian_blur_ksize,
        "median_blur_ksize": cfg.median_blur_ksize,
        "brightness_factor": cfg.brightness_factor,
        "contrast_factor": cfg.contrast_factor,
        "rotation_angle": angle,
        "hist_bins": cfg.hist_bins,
        "outputs": {
            "rgb_raw_png": "rgb_raw.png",
            "rgb_resized_nearest_png": "rgb_resized_nearest.png",
            "rgb_resized_cubic_png": "rgb_resized_cubic.png",
            "rgb_blur_gaussian_png": "rgb_blur_gaussian.png",
            "rgb_blur_median_png": "rgb_blur_median.png",
            "rgb_enhanced_rot_png": "rgb_enhanced_rot.png",
            "hist_png": "hist_raw_vs_processed.png",
            "rgb_raw_npy": "rgb_raw_uint8.npy",
            "rgb_processed_npy": "rgb_processed_uint8.npy",
        },
        "timestamp_utc": datetime.utcnow().isoformat(),
    }
    (cv_out_dir / "meta.json").write_text(json.dumps(cv_meta, indent=2), encoding="utf-8")


def main() -> None:
    # Ensure output dirs exist
    CFG.output_root.mkdir(parents=True, exist_ok=True)
    CFG.download_root.mkdir(parents=True, exist_ok=True)
    CFG.raw_root.mkdir(parents=True, exist_ok=True)
    CFG.processed_root.mkdir(parents=True, exist_ok=True)

    # Earthaccess login (uses .netrc or env)
    earthaccess.login()

    df = load_samples(CFG)
    rng = random.Random(CFG.random_seed)

    for row in df[[CFG.id_column, CFG.lat_column, CFG.lon_column, CFG.class_column]].itertuples(
        index=False, name=None
    ):
        sample_id, lat, lon, classe = row
        LOGGER.info("Processing sample_id=%s", sample_id)
        process_sample(str(sample_id), float(lat), float(lon), str(classe), CFG, rng)

    LOGGER.info("Pipeline finished.")


if __name__ == "__main__":
    main()
