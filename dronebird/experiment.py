"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

Experiment: everything one JSON configuration asks for.
For every model and every seed: build the classifier, train it (validation every epoch),
save it, evaluate the size curve on the synthetic and the real small-target test sets.
The model is only used through the TargetClassifier interface.

Runs are saved one by one in results/<name>/runs/, so an interrupted experiment
(e.g. a Colab disconnection) continues where it stopped when "resume" is true.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import torch

from .augment import build_augmentation, build_test_degradations
from .config import ExperimentConfig
from .data import CropStore, FlyingObjectCrops, make_loader
from .evaluate import SizeCurveEvaluator
from .models import build_classifier
from .results import ResultTable, plot_history
from .seeding import seed_everything
from .transforms import InputPipeline


class Experiment:
    def __init__(self, config: ExperimentConfig) -> None:
        self._config = config
        self._name = config.get("name")
        self._data_dir = Path(config.get("data_dir"))
        self._results_dir = Path(config.get("results_dir")) / self._name
        self._seeds: list[int] = config.get("seeds")
        self._batch_size: int = config.get("batch_size", 64)
        self._num_workers: int = config.get("num_workers", 0)
        self._resume: bool = config.get("resume", True)
        self._pipeline = InputPipeline(config.get("input_size", 128))
        device = config.get("device", "auto")
        self._device = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                                    else "cpu" if device == "auto" else device)

    # ------------------------------------------------------------------ data
    def _load_store(self, split: str) -> CropStore:
        store = CropStore.load(self._data_dir / f"{split}.pt")
        limit = self._config.get("max_crops_per_split", None)  # small subset for a quick run
        if limit is not None and len(store) > limit:
            indices = sorted(random.Random(0).sample(range(len(store)), limit))
            store = store.subset(indices)
        return store

    def _build_evaluator(self, test_store: CropStore, real_small: CropStore | None) -> SizeCurveEvaluator:
        degradations = build_test_degradations(self._config.get("test_degradations"))
        sizes = [None if s == "full" else int(s) for s in self._config.get("sizes")]
        bins = [tuple(b) for b in self._config.get("real_small_bins", [])]
        return SizeCurveEvaluator(test_store, self._pipeline, degradations, sizes, real_small, bins,
                                  batch_size=self._config.get("eval_batch_size", 128),
                                  test_seed=self._config.get("test_seed", 1234), num_workers=self._num_workers)

    # ------------------------------------------------------------------ main loop
    def run(self) -> ResultTable:
        print(f"Experiment '{self._name}' on {self._device}; results in {self._results_dir}")
        train_store, val_store, test_store = (self._load_store(s) for s in ("train", "val", "test"))
        real_small_path = self._data_dir / "test_real_small.pt"
        real_small = CropStore.load(real_small_path) if real_small_path.exists() else None
        print(f"  crops: train {len(train_store)}, val {len(val_store)}, test {len(test_store)}, "
              f"real small {len(real_small) if real_small else 0}")
        evaluator = self._build_evaluator(test_store, real_small)
        class_names = train_store.class_names
        table = ResultTable()
        runs_dir = self._results_dir / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        ResultTable.save_json(self._config.to_dict(), self._results_dir / "config_used.json")

        for spec in self._config.get("models"):
            for seed in self._seeds:
                run_name = f"{spec['name']}_seed{seed}"
                run_file = runs_dir / f"{run_name}.json"
                if self._resume and run_file.exists():
                    print(f"- {run_name}: already done, loading saved results")
                    table.add_rows(json.loads(run_file.read_text(encoding="utf-8"))["rows"])
                    continue
                print(f"- {run_name}")
                rows = self._run_one(spec, seed, train_store, val_store, evaluator, class_names)
                table.add_rows(rows)
                table.save(self._results_dir)

        self._write_outputs(table)
        return table

    def _run_one(self, spec: dict[str, Any], seed: int, train_store: CropStore, val_store: CropStore,
                 evaluator: SizeCurveEvaluator, class_names: tuple[str, ...]) -> list[dict[str, Any]]:
        seed_everything(seed)
        run_name = f"{spec['name']}_seed{seed}"
        augmentation = build_augmentation(spec.get("augmentation"))
        train_set = FlyingObjectCrops(train_store, self._pipeline, augmentation)
        val_set = FlyingObjectCrops(val_store, self._pipeline)  # clean validation images
        train_loader = make_loader(train_set, self._batch_size, True, seed, self._num_workers)
        val_loader = make_loader(val_set, self._batch_size, False, seed, self._num_workers)

        classifier = build_classifier(spec, class_names, self._device,
                                      self._results_dir / "checkpoints" / f"{run_name}.pt",
                                      self._pipeline.input_size)
        history = classifier.fit(train_loader, val_loader)
        classifier.save(self._results_dir / "models" / f"{run_name}.pt")
        if history:
            ResultTable.save_json(history, self._results_dir / "histories" / f"{run_name}.json")
            plot_history(history, self._results_dir / "figures" / f"loss_{run_name}.png", run_name)

        rows, predictions = evaluator.evaluate(classifier, spec["name"], seed)
        torch.save(predictions, self._results_dir / "runs" / f"{run_name}_predictions.pt")
        ResultTable.save_json({"rows": rows, "augmentation": augmentation.describe() if augmentation else None},
                              self._results_dir / "runs" / f"{run_name}.json")
        for row in rows:
            if row["test_set"] != "real_small" or row["size"] == "all":
                print(f"    {row['test_set']:>20s} {row['size']:>5s}: acc {row['accuracy']:.3f}  f1 {row['f1']:.3f}")
        return rows

    def _write_outputs(self, table: ResultTable) -> None:
        table.save(self._results_dir)
        figures = self._results_dir / "figures"
        table.plot_size_curves(figures / "size_curve_accuracy.png", "accuracy")
        table.plot_size_curves(figures / "size_curve_f1.png", "f1")
        goal = self._config.get("goal", None)
        if goal:
            report = table.goal_check(**goal)
            ResultTable.save_json(report, self._results_dir / "goal_check.json")
            print("Goal check:", json.dumps(report["test_sets"], indent=2))
        recipes = {"training_augmentations": {s["name"]: s.get("augmentation") for s in self._config.get("models")},
                   "test_degradations": self._config.get("test_degradations"),
                   "input_pipeline": f"crop -> degradation -> F.interpolate bilinear antialias to "
                                     f"{self._pipeline.input_size}x{self._pipeline.input_size} -> ImageNet normalisation"}
        ResultTable.save_json(recipes, self._results_dir / "recipes.json")
        print((self._results_dir / "summary.md").read_text(encoding="utf-8"))
