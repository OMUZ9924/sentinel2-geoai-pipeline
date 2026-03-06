"""PyTorch dataset for Sentinel-2 image tiles."""

import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path


class Sentinel2Dataset(Dataset):
    """Dataset for loading preprocessed Sentinel-2 tiles and labels.

    Expects directories with .npy files for images and labels.
    """

    def __init__(self, image_dir: str, label_dir: str, transform=None):
        self.image_dir = Path(image_dir)
        self.label_dir = Path(label_dir)
        self.transform = transform

        self.image_files = sorted(self.image_dir.glob("*.npy"))
        self.label_files = sorted(self.label_dir.glob("*.npy"))

        assert len(self.image_files) == len(self.label_files), (
            f"Mismatch: {len(self.image_files)} images, {len(self.label_files)} labels"
        )

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = np.load(self.image_files[idx]).astype(np.float32)  # (H, W, C)
        label = np.load(self.label_files[idx]).astype(np.int64)    # (H, W)

        if self.transform:
            image, label = self.transform(image, label)

        # Convert HWC → CHW for PyTorch
        image = torch.from_numpy(image).permute(2, 0, 1)
        label = torch.from_numpy(label)

        return image, label
