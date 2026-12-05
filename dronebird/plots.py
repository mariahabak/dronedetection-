"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

Data plots for C2 (run after prepare_data):
    python -m dronebird.plots --config configs/data.json

  class_balance.png      crops per class in each split (and the real small-target set)
  object_sizes.png       histogram of object sizes in the whole dataset (log scale)
  samples.png            random training crops of each class
  real_small_samples.png naturally small objects from the test groups
  size_ladder.png        one crop at full / 48 / 32 / 24 / 16 px: training augmentation
                         against the two test degradations, as the network sees them
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from .augment import BicubicJpegDegradation, DistanceAugment, LanczosShotNoiseDegradation  # noqa: E402
from .config import ExperimentConfig  # noqa: E402
from .data import CropStore  # noqa: E402
from .seeding import make_generator  # noqa: E402
from .transforms import InputPipeline  # noqa: E402


def to_image(tensor: torch.Tensor) -> np.ndarray:
    """(3, h, w) float [0, 1] or uint8 -> (h, w, 3) array for matplotlib."""
    if tensor.dtype == torch.uint8:
        tensor = tensor.float() / 255.0
    return tensor.clamp(0, 1).permute(1, 2, 0).cpu().numpy()


class DataPlotter:
    def __init__(self, processed_dir: str | Path, out_dir: str | Path, input_size: int = 128, seed: int = 0) -> None:
        self._processed = Path(processed_dir)
        self._out = Path(out_dir)
        self._out.mkdir(parents=True, exist_ok=True)
        self._pipeline = InputPipeline(input_size)
        self._rng = random.Random(seed)
        self._summary = json.loads((self._processed / "summary.json").read_text(encoding="utf-8"))
        self._stores = {name: CropStore.load(self._processed / f"{name}.pt")
                        for name in ("train", "val", "test", "test_real_small")
                        if (self._processed / f"{name}.pt").exists()}

    def class_balance(self) -> None:
        names = list(self._stores)
        class_names = self._summary["class_names"]
        counts = {c: [int((self._stores[n].labels() == i).sum()) for n in names] for i, c in enumerate(class_names)}
        fig, ax = plt.subplots(figsize=(6, 3.5))
        x = np.arange(len(names))
        for k, (class_name, values) in enumerate(counts.items()):
            bars = ax.bar(x + (k - 0.5) * 0.38, values, width=0.38, label=class_name)
            ax.bar_label(bars, fontsize=8)
        ax.set_xticks(x, names)
        ax.set_ylabel("crops")
        ax.set_title("Crops per split and class")
        ax.legend()
        fig.tight_layout()
        fig.savefig(self._out / "class_balance.png", dpi=150)
        plt.close(fig)

    def object_sizes(self) -> None:
        sizes = json.loads((self._processed / "all_object_sizes.json").read_text(encoding="utf-8"))
        threshold = self._summary["small_below_px"]
        bins = np.logspace(np.log10(4), np.log10(700), 40)
        fig, ax = plt.subplots(figsize=(6.5, 3.5))
        for class_name, values in sizes.items():
            ax.hist(values, bins=bins, alpha=0.6, label=f"{class_name} (n={len(values)})")
        ax.axvline(threshold, color="black", linestyle="--", linewidth=1)
        ax.text(threshold * 1.05, ax.get_ylim()[1] * 0.9, f"{threshold} px", fontsize=8)
        ax.set_xscale("log")
        ax.set_xlabel("object size: longest side of the box (px, in a 640x640 frame)")
        ax.set_ylabel("boxes")
        ax.set_title("Most objects are large and close-up")
        ax.legend()
        fig.tight_layout()
        fig.savefig(self._out / "object_sizes.png", dpi=150)
        plt.close(fig)

    def sample_grid(self, store_name: str, file_name: str, per_class: int = 8) -> None:
        store = self._stores.get(store_name)
        if store is None or len(store) == 0:
            return
        class_names = store.class_names
        labels = store.labels()
        fig, axes = plt.subplots(len(class_names), per_class, figsize=(per_class * 1.3, len(class_names) * 1.5))
        for row, class_name in enumerate(class_names):
            indices = torch.nonzero(labels == row).flatten().tolist()
            chosen = self._rng.sample(indices, min(per_class, len(indices)))
            for col in range(per_class):
                ax = axes[row][col]
                ax.axis("off")
                if col < len(chosen):
                    record = store.record(chosen[col])
                    ax.imshow(to_image(store.crop(chosen[col])), interpolation="nearest")
                    ax.set_title(f"{class_name}\n{record['object_px']:.0f}px", fontsize=7)
        fig.tight_layout()
        fig.savefig(self._out / file_name, dpi=150)
        plt.close(fig)

    def size_ladder(self, sizes: tuple[int | None, ...] = (None, 48, 32, 24, 16)) -> None:
        store = self._stores["test"]
        index = self._rng.randrange(len(store))
        crop = InputPipeline.to_float(store.crop(index))
        recipes = {
            "training: DistanceAugment": None,
            "test 1: bicubic + JPEG": BicubicJpegDegradation(),
            "test 2: Lanczos + shot noise": LanczosShotNoiseDegradation(),
        }
        fig, axes = plt.subplots(len(recipes), len(sizes), figsize=(len(sizes) * 1.8, len(recipes) * 1.9))
        for row, (title, degradation) in enumerate(recipes.items()):
            for col, size in enumerate(sizes):
                if size is None:
                    small = crop
                elif degradation is None:  # the training augmentation, forced to this size
                    small = DistanceAugment(probability=1.0, min_object_px=size, max_object_px=size)(
                        crop, make_generator(col))
                else:
                    small = degradation.at_size(size)(crop, make_generator(col))
                seen = self._pipeline.resize(small)  # what the network receives (before normalisation)
                ax = axes[row][col]
                ax.imshow(to_image(seen), interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0:
                    ax.set_title("full" if size is None else f"{size} px", fontsize=9)
                if col == 0:
                    ax.set_ylabel(title, fontsize=7)
        fig.suptitle(f"One test crop ({store.class_names[store.label(index)]}) shrunk, then resized to the network input",
                     fontsize=9)
        fig.tight_layout()
        fig.savefig(self._out / "size_ladder.png", dpi=150)
        plt.close(fig)

    def run(self) -> None:
        self.class_balance()
        self.object_sizes()
        self.sample_grid("train", "samples.png")
        self.sample_grid("test_real_small", "real_small_samples.png")
        self.size_ladder()
        print(f"Plots written to {self._out}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Draw the data plots (C2)")
    parser.add_argument("--config", default="configs/data.json")
    args = parser.parse_args(argv)
    config = ExperimentConfig.from_json(args.config)
    DataPlotter(config.get("processed_dir"), config.get("plots_dir"), seed=config.get("seed")).run()


if __name__ == "__main__":
    main()
