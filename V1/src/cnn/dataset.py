"""Image datasets and transforms for OOF ResNet-34."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def train_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def eval_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class LabeledImageDataset(Dataset):
    def __init__(
        self,
        image_dir: Path,
        image_ids: np.ndarray,
        labels: np.ndarray | None,
        transform,
    ):
        self.image_dir = Path(image_dir)
        self.image_ids = np.asarray(image_ids).astype(str)
        self.labels = None if labels is None else np.asarray(labels, dtype=np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_ids)

    def _path(self, image_id: str) -> Path:
        p = self.image_dir / f"{image_id}.jpg"
        if not p.exists():
            p = self.image_dir / f"{image_id}.png"
        return p

    def __getitem__(self, idx: int):
        image_id = self.image_ids[idx]
        img = Image.open(self._path(image_id)).convert("RGB")
        x = self.transform(img)
        if self.labels is None:
            return x, idx
        return x, int(self.labels[idx]), idx
