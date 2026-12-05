"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

Data stored as tensors, and the PyTorch Dataset of the project.

CropStore         one .pt file per split: a list of uint8 crops (3, s, s), a label tensor (N,)
                  and one metadata dictionary per crop (source image, box size, group ...)
FlyingObjectCrops torch.utils.data.Dataset that feeds crops through the shared InputPipeline,
                  with an optional augmentation (training) or test degradation (evaluation)
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from .augment import Augmentation
from .seeding import make_generator
from .transforms import InputPipeline


class CropStore:
    """In-memory crops of one split, saved and loaded with torch.save / torch.load."""

    def __init__(self, crops: list[torch.Tensor], labels: list[int] | torch.Tensor,
                 records: list[dict[str, Any]], class_names: tuple[str, ...]) -> None:
        if not (len(crops) == len(labels) == len(records)):
            raise ValueError("crops, labels and records must have the same length")
        self._crops = list(crops)
        self._labels = torch.as_tensor(labels, dtype=torch.long)
        self._records = copy.deepcopy(records)
        self._class_names = tuple(class_names)

    def __len__(self) -> int:
        return len(self._crops)

    def crop(self, index: int) -> torch.Tensor:
        return self._crops[index]  # tensors are not modified in place by the pipeline

    def label(self, index: int) -> int:
        return int(self._labels[index])

    def labels(self) -> torch.Tensor:
        return self._labels.clone()

    def record(self, index: int) -> dict[str, Any]:
        return dict(self._records[index])

    def records(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._records)

    @property
    def class_names(self) -> tuple[str, ...]:
        return self._class_names

    def subset(self, indices: list[int]) -> "CropStore":
        return CropStore([self._crops[i] for i in indices], self._labels[indices].tolist(),
                         [self._records[i] for i in indices], self._class_names)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"crops": self._crops, "labels": self._labels, "records": self._records,
                    "class_names": list(self._class_names)}, path)

    @classmethod
    def load(cls, path: str | Path) -> "CropStore":
        payload = torch.load(path, weights_only=True)
        return cls(payload["crops"], payload["labels"], payload["records"], tuple(payload["class_names"]))


class FlyingObjectCrops(Dataset):
    """Crops of birds and drones, ready for a network.

    augmentation : random (training), e.g. DistanceAugment - uses the global seeded RNG
    deterministic: True for test sets - each sample gets its own seeded generator, so a
                   test degradation gives the same image for every model and every run
    """

    def __init__(self, store: CropStore, pipeline: InputPipeline, augmentation: Augmentation | None = None,
                 deterministic: bool = False, seed: int = 0) -> None:
        self._store = store
        self._pipeline = pipeline
        self._augmentation = augmentation
        self._deterministic = deterministic
        self._seed = seed

    def __len__(self) -> int:
        return len(self._store)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        generator = make_generator(self._seed * 1_000_003 + index) if self._deterministic else None
        image = self._pipeline(self._store.crop(index), self._augmentation, generator)
        return image, self._store.label(index)

    def record(self, index: int) -> dict[str, Any]:
        return self._store.record(index)

    def labels(self) -> torch.Tensor:
        return self._store.labels()

    @property
    def class_names(self) -> tuple[str, ...]:
        return self._store.class_names


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, seed: int, num_workers: int = 0) -> DataLoader:
    """A DataLoader whose shuffling order is fixed by the seed."""
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      generator=make_generator(seed), drop_last=False,
                      persistent_workers=num_workers > 0)
