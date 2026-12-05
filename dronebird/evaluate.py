"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

SizeCurveEvaluator: accuracy and F1 at every target size.

Two kinds of test sets (as asked in the feedback):
  * synthetic : the test crops shrunk so the object is 48 / 32 / 24 / 16 px, with TEST
                degradations that differ from the training augmentation
  * real_small: objects that are naturally small in the original frames (< 48 px),
                taken from the test groups only - the real test of the hypothesis

Each result row is a dictionary:
  {"model", "seed", "test_set", "size", "n", "accuracy", "f1"}
"""
from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader

from .augment import SizeDegradation
from .data import CropStore, FlyingObjectCrops
from .metrics import accuracy, macro_f1
from .models import TargetClassifier
from .transforms import InputPipeline

FULL = "full"


def size_label(size: int | None) -> str:
    return FULL if size is None else str(size)


class SizeCurveEvaluator:
    def __init__(self, test_store: CropStore, pipeline: InputPipeline, degradations: dict[str, SizeDegradation],
                 sizes: list[int | None], real_small_store: CropStore | None = None,
                 real_small_bins: list[tuple[int, int]] | None = None, batch_size: int = 128,
                 test_seed: int = 1234, num_workers: int = 0) -> None:
        self._test_store = test_store
        self._pipeline = pipeline
        self._degradations = dict(degradations)
        self._sizes = list(sizes)
        self._real_small_store = real_small_store
        self._real_small_bins = list(real_small_bins or [])
        self._batch_size = batch_size
        self._test_seed = test_seed
        self._num_workers = num_workers

    def _predict(self, classifier: TargetClassifier, dataset: FlyingObjectCrops) -> tuple[torch.Tensor, torch.Tensor]:
        loader = DataLoader(dataset, batch_size=self._batch_size, shuffle=False, num_workers=self._num_workers)
        probabilities, labels = [], []
        for images, batch_labels in loader:
            probabilities.append(classifier.predict_proba(images))
            labels.append(batch_labels)
        return torch.cat(probabilities), torch.cat(labels)

    @staticmethod
    def _row(model: str, seed: int, test_set: str, size: str, probabilities: torch.Tensor,
             labels: torch.Tensor) -> dict[str, Any]:
        predictions = probabilities.argmax(dim=1)
        return {"model": model, "seed": seed, "test_set": test_set, "size": size, "n": int(labels.numel()),
                "accuracy": accuracy(labels, predictions), "f1": macro_f1(labels, predictions)}

    def evaluate(self, classifier: TargetClassifier, model_name: str, seed: int
                 ) -> tuple[list[dict[str, Any]], dict[str, dict[str, torch.Tensor]]]:
        """Return (result rows, predictions) - predictions[key] = {"probabilities", "labels"}."""
        rows: list[dict[str, Any]] = []
        predictions: dict[str, dict[str, torch.Tensor]] = {}

        full_result = None
        for test_name, degradation in self._degradations.items():
            for size in self._sizes:
                if size is None and full_result is not None:
                    probabilities, labels = full_result  # full size is the same for every degradation
                else:
                    dataset = FlyingObjectCrops(self._test_store, self._pipeline, degradation.at_size(size),
                                                deterministic=True, seed=self._test_seed)
                    probabilities, labels = self._predict(classifier, dataset)
                    if size is None:
                        full_result = (probabilities, labels)
                rows.append(self._row(model_name, seed, test_name, size_label(size), probabilities, labels))
                predictions[f"{test_name}/{size_label(size)}"] = {"probabilities": probabilities, "labels": labels}

        if self._real_small_store is not None and len(self._real_small_store) > 0:
            dataset = FlyingObjectCrops(self._real_small_store, self._pipeline, None, deterministic=True,
                                        seed=self._test_seed)
            probabilities, labels = self._predict(classifier, dataset)
            rows.append(self._row(model_name, seed, "real_small", "all", probabilities, labels))
            predictions["real_small/all"] = {"probabilities": probabilities, "labels": labels}
            object_px = torch.tensor([r["object_px"] for r in self._real_small_store.records()])
            for low, high in self._real_small_bins:
                mask = (object_px >= low) & (object_px < high)
                if mask.any():
                    rows.append(self._row(model_name, seed, "real_small", f"{low}-{high}",
                                          probabilities[mask], labels[mask]))
        return rows, predictions
