"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

Near-duplicate frame detection.

Frames of the same video (and the augmented copies made by the dataset authors)
look almost identical. Where the source video cannot be traced from the file name,
we compare small downscaled versions of the images ("thumbnails"): two images whose
thumbnails differ by less than a threshold are put in the same group, and a group is
never split between train / validation / test.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image


class UnionFind:
    """Disjoint sets: 'union' links two items, 'groups' returns the connected groups."""

    def __init__(self, items: list[str]) -> None:
        self._parent: dict[str, str] = {item: item for item in items}

    def find(self, item: str) -> str:
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[item] != root:  # path compression
            self._parent[item], item = root, self._parent[item]
        return root

    def union(self, a: str, b: str) -> None:
        root_a, root_b = self.find(a), self.find(b)
        if root_a != root_b:
            self._parent[root_b] = root_a

    def groups(self) -> dict[str, list[str]]:
        result: dict[str, list[str]] = {}
        for item in self._parent:
            result.setdefault(self.find(item), []).append(item)
        return result


class ThumbnailMaker:
    """Turns an image file into a small colour thumbnail tensor of shape (3, size, size)."""

    def __init__(self, size: int = 16) -> None:
        self._size = size

    def __call__(self, path: str | Path) -> torch.Tensor:
        with Image.open(path) as image:
            image.draft("RGB", (self._size * 8, self._size * 8))  # fast JPEG decoding at low resolution
            image = image.convert("RGB")
            data = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
            tensor = data.reshape(image.height, image.width, 3).permute(2, 0, 1).float() / 255.0
        return F.interpolate(tensor.unsqueeze(0), size=(self._size, self._size), mode="area").squeeze(0)


class NearDuplicateFinder:
    """Finds near-duplicate images with distances between downscaled images.

    distance(a, b) = mean absolute difference between the two thumbnails (values in [0, 1]).
    A horizontally flipped copy also counts as a duplicate (the dataset contains flipped
    augmentations).
    """

    def __init__(self, max_distance: float = 0.03, chunk_size: int = 512) -> None:
        self._max_distance = max_distance
        self._chunk_size = chunk_size

    def find_pairs(self, image_ids: list[str], thumbnails: torch.Tensor) -> list[tuple[str, str]]:
        """thumbnails: (N, 3, s, s). Returns every pair (a, b) with distance <= max_distance."""
        count = thumbnails.shape[0]
        flat = thumbnails.reshape(count, -1)
        flat_flipped = thumbnails.flip(-1).reshape(count, -1)
        dims = flat.shape[1]
        pairs: list[tuple[str, str]] = []
        for start in range(0, count, self._chunk_size):
            block = flat[start:start + self._chunk_size]
            # L1 distance / number of values = mean absolute difference
            distance = torch.cdist(block, flat, p=1) / dims
            distance_flipped = torch.cdist(block, flat_flipped, p=1) / dims
            close = torch.minimum(distance, distance_flipped) <= self._max_distance
            rows, cols = torch.nonzero(close, as_tuple=True)
            for row, col in zip((rows + start).tolist(), cols.tolist()):
                if row < col:
                    pairs.append((image_ids[row], image_ids[col]))
        return pairs

    def group(self, image_ids: list[str], thumbnails: torch.Tensor) -> dict[str, list[str]]:
        finder = UnionFind(image_ids)
        for a, b in self.find_pairs(image_ids, thumbnails):
            finder.union(a, b)
        return finder.groups()

