"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

Shared test helpers: a tiny synthetic dataset in the same YOLO layout as the real one,
so the tests run in seconds without downloading anything.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw


def make_fake_yolo_dataset(root: Path, videos_per_class: int = 6, frames_per_video: int = 5,
                           image_size: int = 160, seed: int = 0) -> Path:
    """Sky-coloured frames with a dark 'bird' (ellipse) or a 'drone' (cross); several frames per video."""
    rng = random.Random(seed)
    (root / "data.yaml").parent.mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text("train: ../train/images\nnc: 2\nnames: ['bird', 'drone']\n", encoding="utf-8")
    for label, class_name in enumerate(("bird", "drone")):
        for video in range(videos_per_class):
            # every video has its own, clearly different sky (videos must not look like duplicates)
            sky = np.array([40 + 30 * video, 120 + 15 * video, 250 - 25 * video - 10 * label], dtype=np.uint8)
            folder = rng.choice(["train", "valid", "test"])
            for frame in range(frames_per_video):
                image = Image.fromarray(np.tile(sky, (image_size, image_size, 1)))
                draw = ImageDraw.Draw(image)
                size = rng.choice([10, 20, 40, 60, 80]) if video % 2 else rng.choice([50, 60, 80])
                x = rng.randint(5, image_size - size - 5)
                y = rng.randint(5, image_size - size - 5)
                if class_name == "bird":
                    draw.ellipse([x, y + size // 3, x + size, y + 2 * size // 3], fill=(30, 30, 30))
                else:
                    draw.rectangle([x, y + size // 2 - 2, x + size, y + size // 2 + 2], fill=(60, 60, 60))
                    draw.rectangle([x + size // 2 - 2, y, x + size // 2 + 2, y + size], fill=(60, 60, 60))
                stem = f"{class_name}clip{video}_{frame:03d}_jpg.rf.{rng.getrandbits(32):08x}"
                (root / folder / "images").mkdir(parents=True, exist_ok=True)
                (root / folder / "labels").mkdir(parents=True, exist_ok=True)
                image.save(root / folder / "images" / f"{stem}.jpg", quality=92)
                cx, cy = (x + size / 2) / image_size, (y + size / 2) / image_size
                (root / folder / "labels" / f"{stem}.txt").write_text(
                    f"{label} {cx:.6f} {cy:.6f} {size / image_size:.6f} {size / image_size:.6f}\n", encoding="utf-8")
    return root


@pytest.fixture
def fake_dataset(tmp_path: Path) -> Path:
    return make_fake_yolo_dataset(tmp_path / "raw")
