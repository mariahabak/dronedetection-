"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

Scene clusters: an estimate of the source videos when the file names cannot give them.

In the Bird vs Drone dataset the frame numbers are shuffled ('DTR (511)' and 'DTR (512)'
come from different videos), so a video cannot be rebuilt from the names. Frames of one
video share the sky, the light and the camera, so they look alike as a whole. We

  1. describe every FULL frame by a feature vector (ImageNet ResNet-18, or the colour
     thumbnail as a light fallback for the tests),
  2. cluster the frames of each class with k-means into `scenes_per_class` scenes,
     fewer than the number of videos: merging two similar videos is harmless,
     cutting one video in two would leak it into two splits,
  3. split whole scenes between train / val / test (splitting.py).

`nearest_train_similarity` then measures how close each test frame is to its most
similar training frame, so the report can show the split is clean instead of assuming it.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class FrameFeatures:
    """Unit-length feature vector per full frame from a pretrained ResNet-18 (512 values)."""

    def __init__(self, device: torch.device | str = "cpu", size: int = 160, batch_size: int = 128) -> None:
        from torchvision.models import ResNet18_Weights, resnet18

        network = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        network.fc = torch.nn.Identity()
        self._network = network.eval().to(device)
        self._device = torch.device(device)
        self._size = size
        self._batch_size = batch_size

    def _load(self, path: Path) -> torch.Tensor:
        with Image.open(path) as image:
            image.draft("RGB", (self._size, self._size))  # fast JPEG decoding at low resolution
            image = image.convert("RGB").resize((self._size, self._size), Image.BILINEAR)
            data = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        return data.reshape(self._size, self._size, 3).permute(2, 0, 1)

    @torch.no_grad()
    def __call__(self, paths: list[Path]) -> torch.Tensor:
        features = []
        for start in range(0, len(paths), self._batch_size):
            batch = torch.stack([self._load(p) for p in paths[start:start + self._batch_size]]).float() / 255.0
            batch = ((batch - _IMAGENET_MEAN) / _IMAGENET_STD).to(self._device)
            features.append(F.normalize(self._network(batch), dim=1).cpu())
            if (start // self._batch_size) % 20 == 19:
                print(f"    frame features {start + len(batch)}/{len(paths)}")
        return torch.cat(features)


def thumbnail_features(thumbnails: torch.Tensor) -> torch.Tensor:
    """Light fallback: the flattened colour thumbnail, centred and made unit length."""
    flat = thumbnails.reshape(thumbnails.shape[0], -1)
    return F.normalize(flat - flat.mean(dim=1, keepdim=True), dim=1)


def spherical_kmeans(features: torch.Tensor, k: int, seed: int, iterations: int = 50, restarts: int = 5) -> torch.Tensor:
    """k-means on unit vectors with cosine similarity; k-means++ start, best of `restarts`.

    Returns the cluster index of every row. Deterministic for a given seed.
    """
    count = features.shape[0]
    k = max(1, min(k, count))
    generator = torch.Generator().manual_seed(seed)
    best_labels, best_score = torch.zeros(count, dtype=torch.long), -float("inf")
    for _ in range(restarts):
        # k-means++: each new centre is drawn far from the centres already chosen
        centres = [features[torch.randint(count, (1,), generator=generator)].squeeze(0)]
        for _ in range(1, k):
            closest = (features @ torch.stack(centres).T).max(dim=1).values
            weights = (1.0 - closest).clamp(min=0) ** 2
            if weights.sum() <= 0:
                weights = torch.ones(count)
            centres.append(features[torch.multinomial(weights, 1, generator=generator)].squeeze(0))
        centre_matrix = torch.stack(centres)
        for _ in range(iterations):
            labels = (features @ centre_matrix.T).argmax(dim=1)
            new_centres = torch.zeros_like(centre_matrix).index_add_(0, labels, features)
            empty = new_centres.norm(dim=1) == 0
            new_centres[empty] = centre_matrix[empty]  # an empty cluster keeps its centre
            new_centres = F.normalize(new_centres, dim=1)
            if torch.allclose(new_centres, centre_matrix, atol=1e-6):
                break
            centre_matrix = new_centres
        labels = (features @ centre_matrix.T).argmax(dim=1)
        score = (features * centre_matrix[labels]).sum().item()  # total similarity to own centre
        if score > best_score:
            best_labels, best_score = labels, score
    return best_labels


class SceneClusterer:
    """Clusters the frames of each class separately (a video shows one class only)."""

    def __init__(self, scenes_per_class: int, seed: int) -> None:
        self._scenes_per_class = scenes_per_class
        self._seed = seed

    def group(self, image_ids: list[str], image_labels: list[int], features: torch.Tensor) -> dict[str, list[str]]:
        """Return scene_id -> image_ids. Scene ids look like 'c1-s07' (class 1, scene 7)."""
        scenes: dict[str, list[str]] = {}
        for label in sorted(set(image_labels)):
            rows = [i for i, l in enumerate(image_labels) if l == label]
            labels = spherical_kmeans(features[rows], self._scenes_per_class, self._seed + label)
            for row, scene in zip(rows, labels.tolist()):
                scenes.setdefault(f"c{label}-s{scene:02d}", []).append(image_ids[row])
        return scenes


def nearest_train_similarity(features: torch.Tensor, is_train: torch.Tensor, is_test: torch.Tensor,
                             chunk_size: int = 1024) -> torch.Tensor:
    """For every test frame, the cosine similarity to its most similar training frame."""
    train = features[is_train]
    test = features[is_test]
    best = []
    for start in range(0, test.shape[0], chunk_size):
        best.append((test[start:start + chunk_size] @ train.T).max(dim=1).values)
    return torch.cat(best) if best else torch.zeros(0)
