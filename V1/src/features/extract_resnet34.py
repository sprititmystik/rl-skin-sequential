"""ResNet-34 feature + probability extraction (Tschandl weights).

Follows third_party/dermatoscopy_resnet34_nmed_2020/images_predict_extract.py.

Upstream quirk: after summing TTA features it does
`feature_tensor /= len(feature_tensor)` (divide by N images), while logits are
divided by n_augs. Skin_RL's HAM train vectors were built that way with N=10015.
For ISIC test states that feed the same DQN, we keep that divisor so feature
scale matches the train cache (`feature_divisor=10015`).
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from src.rewards import CLASS_NAMES


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _resnet_extraction_forward(self, x):
    x = self.conv1(x)
    x = self.bn1(x)
    x = self.relu(x)
    x = self.maxpool(x)
    x = self.layer1(x)
    x = self.layer2(x)
    x = self.layer3(x)
    x = self.layer4(x)
    x = self.avgpool(x)
    feature_vector = torch.flatten(x, 1)
    logits = self.fc(feature_vector)
    return logits, feature_vector


def load_resnet34(weights_path: Path, device: torch.device | None = None) -> torch.nn.Module:
    device = device or pick_device()
    # Monkeypatch like the upstream script so forward returns (logits, features)
    torchvision.models.ResNet.forward = _resnet_extraction_forward  # type: ignore[method-assign]
    model = torchvision.models.resnet34()
    model.fc = torch.nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    model.to(device)
    return model


class ImagePathDataset(Dataset):
    def __init__(self, paths: list[Path], transform):
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), idx


@torch.no_grad()
def extract_folder(
    image_dir: Path,
    weights_path: Path,
    params_path: Path | None = None,
    batch_size: int = 32,
    device: torch.device | None = None,
    feature_divisor: float = 10015.0,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return features (N,512), probs (N,7), image_ids (basename without .jpg).

    feature_divisor: divide summed TTA features by this (Skin_RL HAM used 10015).
    """
    device = device or pick_device()
    image_dir = Path(image_dir)
    weights_path = Path(weights_path)
    params_path = Path(params_path or weights_path.parent / "params.json")
    params = json.loads(params_path.read_text())
    assert params["CLASSES"] == CLASS_NAMES
    crop = int(params["IMGSIZE_CROP"])

    paths = sorted(image_dir.glob("*.jpg")) + sorted(image_dir.glob("*.jpeg"))
    if not paths:
        raise FileNotFoundError(f"No jpg/jpeg in {image_dir}")

    model = load_resnet34(weights_path, device=device)
    n = len(paths)
    logit_sum = torch.zeros(n, len(CLASS_NAMES), device=device)
    feat_sum = torch.zeros(n, 512, device=device)

    # Same TTA grid as upstream (hflip in {0,1}, rotation in {0,90}, crop 0.8)
    aug_combos = list(itertools.product([crop], [0, 1], [0, 90], [0.8]))
    for target_size, hflip, rotation, crop_frac in tqdm(aug_combos, desc="TTA"):
        tfm = transforms.Compose(
            [
                transforms.Resize(int(target_size // crop_frac)),
                transforms.CenterCrop(target_size),
                transforms.RandomHorizontalFlip(hflip),
                transforms.RandomRotation([rotation, rotation]),
                transforms.ToTensor(),
            ]
        )
        loader = DataLoader(
            ImagePathDataset(paths, tfm),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        )
        for batch, idxs in loader:
            batch = batch.to(device)
            logits, feats = model(batch)
            logit_sum[idxs] += logits
            feat_sum[idxs] += feats

    n_augs = len(aug_combos)
    logits = logit_sum / n_augs
    features = feat_sum / float(feature_divisor)
    probs = F.softmax(logits, dim=1)

    image_ids = [p.stem for p in paths]
    return (
        features.cpu().numpy().astype(np.float32),
        probs.cpu().numpy().astype(np.float32),
        image_ids,
    )
