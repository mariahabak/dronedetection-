"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

The crop pipeline (fixed for every model, as asked in the feedback).

  1. Take the labelled box and its longest side L (the "target size").
  2. Make a SQUARE window of side  ceil(L * (1 + 2 * margin))  centred on the box.
     A square keeps the aspect ratio: the object is never stretched.
  3. Cut it from the image tensor with slicing:  image[:, y0:y1, x0:x1].
     When the window leaves the image, the missing border is filled by repeating
     the edge pixels (replicate padding) - usually sky.
  4. Crops larger than `max_side` are downscaled (antialiased) to `max_side`
     before storage. Smaller crops are stored at their native size, so a naturally
     small object keeps its few pixels.

Shapes: image (3, H, W) uint8  ->  crop (3, s, s) uint8 with s <= max_side.
Resizing to the network input size happens later in transforms.InputPipeline.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .annotations import Box


def read_image_tensor(path: str | Path) -> torch.Tensor:
    """Image file -> (3, H, W) uint8 RGB tensor."""
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB")).copy()
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def crop_side_for(object_px: float, margin: float) -> int:
    """Side of the square crop that holds an object of `object_px` pixels plus the margin."""
    return max(1, math.ceil(object_px * (1.0 + 2.0 * margin)))


class CropMaker:
    def __init__(self, margin: float = 0.15, max_side: int = 128, min_side: int = 4) -> None:
        self._margin = margin
        self._max_side = max_side
        self._min_side = min_side

    @property
    def margin(self) -> float:
        return self._margin

    @property
    def max_side(self) -> int:
        return self._max_side

    def window(self, box: Box) -> tuple[int, int, int, int]:
        """Square window (x0, y0, x1, y1) in image coordinates; it may leave the image."""
        side = max(self._min_side, crop_side_for(box.longest_side, self._margin))
        cx, cy = box.center
        x0 = int(round(cx - side / 2.0))
        y0 = int(round(cy - side / 2.0))
        return x0, y0, x0 + side, y0 + side

    def cut(self, image: torch.Tensor, box: Box) -> torch.Tensor:
        """image: (3, H, W) uint8 -> square crop (3, s, s) uint8."""
        _, height, width = image.shape
        x0, y0, x1, y1 = self.window(box)
        # Slice the part of the window that lies inside the image ...
        inside = image[:, max(y0, 0):min(y1, height), max(x0, 0):min(x1, width)]
        # ... and pad what lies outside with the edge pixels.
        pad_left, pad_top = max(0, -x0), max(0, -y0)
        pad_right, pad_bottom = max(0, x1 - width), max(0, y1 - height)
        crop = inside.float()
        if pad_left or pad_right or pad_top or pad_bottom:
            crop = F.pad(crop.unsqueeze(0), (pad_left, pad_right, pad_top, pad_bottom), mode="replicate").squeeze(0)
        if crop.shape[-1] > self._max_side:
            crop = F.interpolate(crop.unsqueeze(0), size=(self._max_side, self._max_side),
                                 mode="bilinear", antialias=True, align_corners=False).squeeze(0)
        return crop.round().clamp(0, 255).to(torch.uint8)
