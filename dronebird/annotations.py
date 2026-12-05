"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

Reading the YOLO annotations of the "Bird vs Drone" dataset.

Python data structures used here (as asked in the feedback):
  * boxes are stored in a dictionary  image_id -> list[Box]
  * frames are grouped by source video in a dictionary  video_key -> list[image_id]
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass(frozen=True)
class Box:
    """One labelled object, in pixel coordinates of its image (x2, y2 excluded)."""

    label: int
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def longest_side(self) -> float:
        """The 'target size' of the project: the object's longest side in pixels."""
        return max(self.width, self.height)

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0


def parse_class_names(data_yaml: Path) -> list[str]:
    """Read 'names' from a YOLO data.yaml without needing PyYAML.

    Handles both  names: ['bird', 'drone']  and the block form
      names:
        0: bird
        1: drone
    """
    text = data_yaml.read_text(encoding="utf-8")
    inline = re.search(r"^names:\s*\[(.*?)\]", text, flags=re.MULTILINE | re.DOTALL)
    if inline:
        return [name.strip().strip("'\"") for name in inline.group(1).split(",") if name.strip()]
    block = re.search(r"^names:\s*\n((?:[ \t]+.*\n?)+)", text, flags=re.MULTILINE)
    if block:
        names = []
        for line in block.group(1).splitlines():
            line = line.strip().lstrip("-").strip()
            if ":" in line:
                line = line.split(":", 1)[1]
            if line:
                names.append(line.strip().strip("'\""))
        return names
    raise ValueError(f"No 'names' entry found in {data_yaml}")


class FileNameLabeler:
    """Class of an image from the first letter of its file name.

    In the Bird vs Drone dataset the file names say the class: 'DTR (12).jpg' is a drone
    (D) from the train folder (TR), 'BV (5).jpg' a bird (B) from the valid folder (V).
    The label FILES of train/ and valid/ give id 0 ('Drone') to every box, birds too,
    so the file name is the reliable source. Returns None when no class matches.
    """

    def __init__(self, class_names: list[str] | tuple[str, ...]) -> None:
        initials = [name.strip()[:1].lower() for name in class_names]
        if len(set(initials)) != len(initials):
            raise ValueError(f"Class names must start with different letters: {class_names}")
        self._label_of_initial = {initial: index for index, initial in enumerate(initials)}

    def __call__(self, image_id: str) -> int | None:
        return self._label_of_initial.get(Path(image_id).stem.strip()[:1].lower())


class YoloAnnotationReader:
    """Reads every image and its label file under a YOLO dataset root.

    The original train/valid/test folders are pooled: we make our own split later,
    because the original one can put frames of the same video on both sides.

    With `labeler`, every box of an image gets the class the labeler gives for the image
    (see FileNameLabeler); `label_check` then counts (folder, label-file id, new label).
    """

    def __init__(self, root: str | Path, min_box_px: float = 1.0,
                 labeler: Callable[[str], int | None] | None = None) -> None:
        self._root = Path(root)
        self._min_box_px = min_box_px
        self._labeler = labeler
        self.label_check: Counter[tuple[str, int, int]] = Counter()

    def read(self) -> tuple[dict[str, Path], dict[str, list[Box]]]:
        """Return (image_id -> image path, image_id -> list of boxes)."""
        image_paths: dict[str, Path] = {}
        boxes: dict[str, list[Box]] = {}
        for image_path in sorted(self._root.rglob("*")):
            if image_path.suffix.lower() not in IMAGE_SUFFIXES or "images" not in image_path.parts:
                continue
            label_path = self._label_path_for(image_path)
            if not label_path.exists():
                continue
            image_id = image_path.relative_to(self._root).as_posix()
            with Image.open(image_path) as image:  # reads the header only
                width, height = image.size
            image_boxes = self._read_label_file(label_path, width, height)
            if image_boxes and self._labeler is not None:
                label = self._labeler(image_id)
                if label is not None:
                    folder = image_path.parent.parent.name
                    for box in image_boxes:
                        self.label_check[(folder, box.label, label)] += 1
                    image_boxes = [replace(box, label=label) for box in image_boxes]
            if image_boxes:
                image_paths[image_id] = image_path
                boxes[image_id] = image_boxes
        return image_paths, boxes

    @staticmethod
    def _label_path_for(image_path: Path) -> Path:
        parts = list(image_path.parts)
        index = len(parts) - 1 - parts[::-1].index("images")
        parts[index] = "labels"
        return Path(*parts).with_suffix(".txt")

    def _read_label_file(self, label_path: Path, width: int, height: int) -> list[Box]:
        result: list[Box] = []
        for line in label_path.read_text(encoding="utf-8").splitlines():
            values = line.split()
            if len(values) < 5:
                continue
            label = int(float(values[0]))
            numbers = [float(v) for v in values[1:]]
            if len(numbers) == 4:  # YOLO box: cx cy w h (normalised)
                cx, cy, w, h = numbers
                x1, x2 = (cx - w / 2) * width, (cx + w / 2) * width
                y1, y2 = (cy - h / 2) * height, (cy + h / 2) * height
            else:  # YOLO polygon: x1 y1 x2 y2 ... (normalised) -> bounding box
                xs, ys = numbers[0::2], numbers[1::2]
                x1, x2 = min(xs) * width, max(xs) * width
                y1, y2 = min(ys) * height, max(ys) * height
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(width), x2), min(float(height), y2)
            box = Box(label, x1, y1, x2, y2)
            if box.width >= self._min_box_px and box.height >= self._min_box_px:
                result.append(box)
        return result


class SourceVideoGrouper:
    """Splits a file name into a name key and a frame number.

    Roboflow exports name files like  '<original>_jpg.rf.<hash>.jpg'.  We remove the
    Roboflow suffix, then a trailing frame number, and what is left is the key:
    'droneclip3_017_jpg.rf.ab12.jpg' -> ('droneclip3', 17),  'DTR (4068).jpg' -> ('DTR', 4068).
    In the Bird vs Drone dataset the key is only class + original folder ('DTR') and the
    frame numbers are shuffled, so the videos are estimated from the pictures (scenes.py).
    """

    _ROBOFLOW_SUFFIX = re.compile(r"(_(jpg|jpeg|png))?\.rf\.[0-9a-f]+$", flags=re.IGNORECASE)
    _KEY_AND_FRAME = re.compile(r"^(.*?)[_\-\s.()]*(\d+)\)?$")

    def parse(self, image_id: str) -> tuple[str | None, int | None]:
        """Return (key, frame number); key is None when nothing is left of the name."""
        stem = self._ROBOFLOW_SUFFIX.sub("", Path(image_id).stem).strip()
        match = self._KEY_AND_FRAME.match(stem)
        if match is None:
            return (stem or None), None
        return (match.group(1) or None), int(match.group(2))

    def video_key(self, image_id: str) -> str | None:
        return self.parse(image_id)[0]

    def group(self, image_ids: list[str]) -> dict[str, list[str]]:
        """Return video_key -> list of image_ids (untraceable frames get a key of their own)."""
        groups: dict[str, list[str]] = {}
        for image_id in image_ids:
            key = self.video_key(image_id)
            key = f"video:{key}" if key else f"single:{image_id}"
            groups.setdefault(key, []).append(image_id)
        return groups
