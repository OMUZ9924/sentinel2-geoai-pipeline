"""Sentinel-2 preprocessing module.

Handles cloud masking, spectral index computation, and image tiling.
"""

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def apply_cloud_mask(image: np.ndarray, scl: np.ndarray) -> np.ndarray:
    """Mask cloudy pixels using Scene Classification Layer.

    Args:
        image: Multi-band image array (H, W, C).
        scl: SCL band array (H, W).

    Returns:
        Masked image with clouds set to NaN.
    """
    cloud_classes = {8, 9, 10, 3}  # medium/high cloud, cirrus, shadow
    mask = np.isin(scl, list(cloud_classes))
    masked = image.astype(np.float32).copy()
    masked[mask] = np.nan
    logger.info(f"Masked {mask.sum()} cloudy pixels ({mask.mean()*100:.1f}%)")
    return masked


def compute_indices(bands: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Compute spectral vegetation and urban indices.

    Supported: NDVI, NDWI, NDBI, EVI, SAVI.
    """
    eps = 1e-8
    nir = bands["B08"].astype(np.float32)
    red = bands["B04"].astype(np.float32)
    green = bands["B03"].astype(np.float32)
    blue = bands["B02"].astype(np.float32)
    swir = bands["B11"].astype(np.float32)

    indices = {
        "NDVI": (nir - red) / (nir + red + eps),
        "NDWI": (green - nir) / (green + nir + eps),
        "NDBI": (swir - nir) / (swir + nir + eps),
        "EVI": 2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1 + eps),
        "SAVI": 1.5 * (nir - red) / (nir + red + 0.5 + eps),
    }
    return indices


def tile_raster(image: np.ndarray, tile_size: int = 256, stride: int = 256) -> list[tuple[np.ndarray, int, int]]:
    """Split a raster into tiles with configurable stride."""
    h, w = image.shape[:2]
    tiles = []
    for y in range(0, h - tile_size + 1, stride):
        for x in range(0, w - tile_size + 1, stride):
            tile = image[y:y + tile_size, x:x + tile_size]
            tiles.append((tile, y, x))
    return tiles


def normalize_bands(image: np.ndarray, method: str = "minmax") -> np.ndarray:
    """Normalize image bands.

    Args:
        image: Array of shape (H, W, C).
        method: "minmax" or "standardize".
    """
    result = np.zeros_like(image, dtype=np.float32)
    for c in range(image.shape[2]):
        band = image[:, :, c].astype(np.float32)
        if method == "minmax":
            bmin, bmax = np.nanmin(band), np.nanmax(band)
            if bmax - bmin > 0:
                result[:, :, c] = (band - bmin) / (bmax - bmin)
        elif method == "standardize":
            mean, std = np.nanmean(band), np.nanstd(band)
            if std > 0:
                result[:, :, c] = (band - mean) / std
    return result
