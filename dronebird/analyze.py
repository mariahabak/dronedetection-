"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

C7 - a closer look: wrong predictions with Grad-CAM heat maps.
    python -m dronebird.analyze --config configs/main.json

For each model and each test case listed under "analysis" in the configuration:
  * finds the wrong predictions on the test set (most confident mistakes first)
  * saves a figure with the 10 first: the image the network sees + its Grad-CAM heat map
  * writes errors_<model>_<case>.csv with a column 'group' to fill in by hand
    (e.g. "tiny object", "drone looks like bird shape", "cluttered background", "label error")
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from .augment import build_test_degradations  # noqa: E402
from .config import ExperimentConfig  # noqa: E402
from .data import CropStore, FlyingObjectCrops  # noqa: E402
from .models import NeuralTargetClassifier  # noqa: E402
from .plots import to_image  # noqa: E402
from .transforms import InputPipeline  # noqa: E402


class ErrorAnalysis:
    def __init__(self, config: ExperimentConfig) -> None:
        self._config = config
        self._results_dir = Path(config.get("results_dir")) / config.get("name")
        self._data_dir = Path(config.get("data_dir"))
        self._pipeline = InputPipeline(config.get("input_size", 128))
        self._degradations = build_test_degradations(config.get("test_degradations"))
        self._settings = config.get("analysis")
        self._out = self._results_dir / "error_analysis"
        self._out.mkdir(parents=True, exist_ok=True)

    def _dataset(self, test_set: str, size: str) -> FlyingObjectCrops:
        seed = self._config.get("test_seed", 1234)
        if test_set == "real_small":
            return FlyingObjectCrops(CropStore.load(self._data_dir / "test_real_small.pt"), self._pipeline,
                                     None, deterministic=True, seed=seed)
        degradation = self._degradations[test_set].at_size(None if size == "full" else int(size))
        return FlyingObjectCrops(CropStore.load(self._data_dir / "test.pt"), self._pipeline, degradation,
                                 deterministic=True, seed=seed)

    @staticmethod
    def _predict(classifier: NeuralTargetClassifier, dataset: FlyingObjectCrops) -> torch.Tensor:
        loader = DataLoader(dataset, batch_size=128, shuffle=False)
        return torch.cat([classifier.predict_proba(images) for images, _ in loader])

    def analyse(self, model_name: str, seed: int, test_set: str, size: str, n_wrong: int) -> list[dict[str, Any]]:
        classifier = NeuralTargetClassifier.load(self._results_dir / "models" / f"{model_name}_seed{seed}.pt")
        dataset = self._dataset(test_set, size)
        probabilities = self._predict(classifier, dataset)
        labels = dataset.labels()
        predicted = probabilities.argmax(dim=1)
        confidence = probabilities.max(dim=1).values
        wrong = torch.nonzero(predicted != labels).flatten()
        wrong = wrong[confidence[wrong].argsort(descending=True)]  # most confident mistakes first
        chosen = wrong[:n_wrong].tolist()
        case = f"{model_name}_seed{seed}_{test_set}_{size}"
        print(f"{case}: {len(wrong)} wrong out of {len(labels)}")
        if not chosen:
            return []

        images = torch.stack([dataset[i][0] for i in chosen])
        heat_maps = classifier.explain(images)
        names = dataset.class_names
        fig, axes = plt.subplots(2, len(chosen), figsize=(len(chosen) * 1.7, 3.8), squeeze=False)
        rows = []
        for k, index in enumerate(chosen):
            record = dataset.record(index)
            seen = to_image(self._pipeline.denormalize(images[k]))
            axes[0][k].imshow(seen)
            axes[0][k].set_title(f"true {names[labels[index]]}\npred {names[predicted[index]]} "
                                 f"{confidence[index]:.2f}", fontsize=7)
            axes[1][k].imshow(seen)
            axes[1][k].imshow(heat_maps[k].numpy(), cmap="jet", alpha=0.45)
            axes[1][k].set_title(f"{record['object_px']:.0f}px", fontsize=7)
            for ax in (axes[0][k], axes[1][k]):
                ax.axis("off")
            rows.append({"case": case, "index": index, "image_id": record["image_id"],
                         "true": names[labels[index]], "predicted": names[predicted[index]],
                         "confidence": round(confidence[index].item(), 3), "object_px": record["object_px"],
                         "brightness": round(images[k].mean().item(), 3), "group": ""})
        fig.suptitle(f"Most confident mistakes - {case}", fontsize=9)
        fig.tight_layout()
        fig.savefig(self._out / f"errors_{case}.png", dpi=150)
        plt.close(fig)
        with (self._out / f"errors_{case}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return rows

    def run(self) -> None:
        for model_name in self._settings["models"]:
            for test_set, size in self._settings["cases"]:
                self.analyse(model_name, self._settings.get("seed", self._config.get("seeds")[0]),
                             test_set, size, self._settings.get("n_wrong", 10))
        print(f"Figures and CSV files in {self._out}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Error analysis with Grad-CAM (C7)")
    parser.add_argument("--config", default="configs/main.json")
    args = parser.parse_args(argv)
    ErrorAnalysis(ExperimentConfig.from_json(args.config)).run()


if __name__ == "__main__":
    main()
