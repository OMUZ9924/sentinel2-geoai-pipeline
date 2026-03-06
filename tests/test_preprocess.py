"""Tests for preprocessing functions."""

import numpy as np
import pytest
from src.preprocess import compute_indices, tile_raster, normalize_bands, apply_cloud_mask


class TestPreprocessing:
    def test_compute_indices(self):
        bands = {
            "B02": np.random.rand(64, 64).astype(np.float32) * 3000,
            "B03": np.random.rand(64, 64).astype(np.float32) * 3000,
            "B04": np.random.rand(64, 64).astype(np.float32) * 3000,
            "B08": np.random.rand(64, 64).astype(np.float32) * 5000,
            "B11": np.random.rand(64, 64).astype(np.float32) * 3000,
        }
        indices = compute_indices(bands)
        assert set(indices.keys()) == {"NDVI", "NDWI", "NDBI", "EVI", "SAVI"}
        for name, arr in indices.items():
            assert arr.shape == (64, 64)

    def test_tile_raster(self):
        image = np.random.rand(512, 512, 4)
        tiles = tile_raster(image, tile_size=128, stride=128)
        assert len(tiles) == 16
        assert tiles[0][0].shape == (128, 128, 4)

    def test_normalize_minmax(self):
        image = np.random.rand(32, 32, 3).astype(np.float32) * 10000
        normed = normalize_bands(image, method="minmax")
        assert normed.min() >= 0.0
        assert normed.max() <= 1.0

    def test_cloud_mask(self):
        image = np.ones((32, 32, 4), dtype=np.float32)
        scl = np.zeros((32, 32), dtype=np.int32)
        scl[10:20, 10:20] = 9  # cloud
        masked = apply_cloud_mask(image, scl)
        assert np.isnan(masked[15, 15, 0])
        assert not np.isnan(masked[0, 0, 0])
