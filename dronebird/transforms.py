"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

The shared input pipeline: the SAME steps for every model and every test set.

  crop (3, s, s) uint8
    -> float in [0, 1]
    -> [optional degradation: augmentation at training time, or a test degradation]
    -> resize to (3, S, S) with F.interpolate (bilinear, antialiased)   S = input_size
    -> normalise with the ImageNet mean / std (broadcasting (3, 1, 1) over (3, S, S))

A "16 px" crop is therefore made small by the degradation, and resized back to the
network input size by this pipeline, exactly as any other crop.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class InputPipeline:
    def __init__(self, input_size: int = 128, mean: tuple[float, ...] = IMAGENET_MEAN,
                 std: tuple[float, ...] = IMAGENET_STD) -> None:
        self._input_size = input_size
        self._mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self._std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    @property
    def input_size(self) -> int:
        return self._input_size

    @staticmethod
    def to_float(crop: torch.Tensor) -> torch.Tensor:
        return crop.float() / 255.0

    def resize(self, image: torch.Tensor) -> torch.Tensor:
        """(3, h, w) float -> (3, S, S) float."""
        if image.shape[-2:] == (self._input_size, self._input_size):
            return image
        resized = F.interpolate(image.unsqueeze(0), size=(self._input_size, self._input_size),
                                mode="bilinear", antialias=True, align_corners=False)
        return resized.squeeze(0).clamp(0.0, 1.0)

    def normalize(self, image: torch.Tensor) -> torch.Tensor:
        """Works on (3, S, S) and on a batch (N, 3, S, S) thanks to broadcasting."""
        return (image - self._mean.to(image.device)) / self._std.to(image.device)

    def denormalize(self, image: torch.Tensor) -> torch.Tensor:
        return (image * self._std.to(image.device) + self._mean.to(image.device)).clamp(0.0, 1.0)

    def __call__(self, crop: torch.Tensor, degradation=None, generator: torch.Generator | None = None) -> torch.Tensor:
        image = self.to_float(crop)
        if degradation is not None:
            image = degradation(image, generator)
        return self.normalize(self.resize(image))
