"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

Augmentations and test degradations.

The feedback asked that we do NOT test with the degradation we train with.
So there are two different recipes:

TRAINING - DistanceAugment (the twist of the project)
    downscale  : F.interpolate(mode="area")
    blur       : 5x5 Gaussian convolution (conv2d), sigma ~ U(0.3, 1.0)
    noise      : additive Gaussian, torch.randn_like, std ~ U(0, 0.04)
    size       : random object size ~ U{12 .. 64} px, applied with probability p

TEST - one class per degradation, deterministic per sample
    BicubicJpegDegradation      : F.interpolate(mode="bicubic", antialias) + JPEG compression
    LanczosShotNoiseDegradation : PIL Lanczos resampling + Poisson (shot) noise

Every degradation returns a SMALL image; the shared InputPipeline resizes it back
to the network input size (same upscaling for all models and all test sets).
"""
from __future__ import annotations

import copy
import io
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .crops import crop_side_for


def gaussian_kernel(sigma: float, size: int = 5) -> torch.Tensor:
    """2-D Gaussian kernel (size, size) that sums to 1 (outer product of a 1-D Gaussian)."""
    coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    return g[:, None] * g[None, :]


def gaussian_blur(image: torch.Tensor, sigma: float, size: int = 5) -> torch.Tensor:
    """Blur a (3, h, w) image with a depthwise convolution (one kernel per colour channel)."""
    channels = image.shape[0]
    kernel = gaussian_kernel(sigma, size).to(image.device).expand(channels, 1, size, size)
    padded = F.pad(image.unsqueeze(0), (size // 2,) * 4, mode="replicate")
    return F.conv2d(padded, kernel, groups=channels).squeeze(0)


class Augmentation(ABC):
    """An image -> image operation on float tensors (3, h, w) in [0, 1].

    The output may be smaller than the input (a far-away view); the InputPipeline
    resizes it afterwards.
    """

    @abstractmethod
    def __call__(self, image: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        ...

    @abstractmethod
    def describe(self) -> dict[str, Any]:
        """The recipe, written in the report and in the results folder."""


class DistanceAugment(Augmentation):
    """Training augmentation that imitates a far-away target: downscale, blur, noise."""

    def __init__(self, probability: float = 0.5, min_object_px: int = 12, max_object_px: int = 64,
                 margin: float = 0.15, blur_sigma: tuple[float, float] = (0.3, 1.0),
                 noise_std: tuple[float, float] = (0.0, 0.04)) -> None:
        self._probability = probability
        self._min_object_px = min_object_px
        self._max_object_px = max_object_px
        self._margin = margin
        self._blur_sigma = tuple(blur_sigma)
        self._noise_std = tuple(noise_std)

    @staticmethod
    def _uniform(low: float, high: float, generator: torch.Generator | None) -> float:
        return low + (high - low) * torch.rand(1, generator=generator).item()

    def __call__(self, image: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        if torch.rand(1, generator=generator).item() >= self._probability:
            return image
        object_px = int(torch.randint(self._min_object_px, self._max_object_px + 1, (1,), generator=generator).item())
        side = crop_side_for(object_px, self._margin)
        if side >= image.shape[-1]:
            return image  # already this small: never upscale here
        small = F.interpolate(image.unsqueeze(0), size=(side, side), mode="area").squeeze(0)
        small = gaussian_blur(small, self._uniform(*self._blur_sigma, generator))
        noise_std = self._uniform(*self._noise_std, generator)
        small = small + torch.randn_like(small) * noise_std
        return small.clamp(0.0, 1.0)

    def describe(self) -> dict[str, Any]:
        return {"name": "DistanceAugment", "probability": self._probability,
                "object_px": [self._min_object_px, self._max_object_px], "margin": self._margin,
                "downscale": "F.interpolate area", "blur": f"Gaussian 5x5, sigma in {list(self._blur_sigma)}",
                "noise": f"Gaussian randn_like, std in {list(self._noise_std)}"}


class SizeDegradation(Augmentation):
    """A test degradation that shrinks the crop so the OBJECT is `object_px` pixels.

    Deterministic: the evaluation passes one seeded generator per sample, so the
    test set is the same for every model and every run.
    """

    def __init__(self, object_px: int | None = None, margin: float = 0.15) -> None:
        self._object_px = object_px
        self._margin = margin

    @property
    def object_px(self) -> int | None:
        return self._object_px

    def at_size(self, object_px: int | None) -> "SizeDegradation":
        """A copy of this degradation for another target size (None = full size, no change)."""
        other = copy.copy(self)
        other._object_px = object_px
        return other

    def __call__(self, image: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        if self._object_px is None:
            return image
        side = crop_side_for(self._object_px, self._margin)
        if side >= image.shape[-1]:
            return image  # the object is already this small (or smaller)
        return self._degrade(image, side, generator)

    @abstractmethod
    def _degrade(self, image: torch.Tensor, side: int, generator: torch.Generator | None) -> torch.Tensor:
        ...


class BicubicJpegDegradation(SizeDegradation):
    """Test recipe 1: bicubic antialiased downscale, then JPEG compression."""

    def __init__(self, object_px: int | None = None, margin: float = 0.15, jpeg_quality: int = 50) -> None:
        super().__init__(object_px, margin)
        self._jpeg_quality = jpeg_quality

    def _degrade(self, image: torch.Tensor, side: int, generator: torch.Generator | None) -> torch.Tensor:
        small = F.interpolate(image.unsqueeze(0), size=(side, side), mode="bicubic",
                              antialias=True, align_corners=False).squeeze(0).clamp(0.0, 1.0)
        array = (small * 255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        buffer = io.BytesIO()
        Image.fromarray(array).save(buffer, format="JPEG", quality=self._jpeg_quality)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            decoded_array = np.asarray(decoded.convert("RGB")).copy()
        return torch.from_numpy(decoded_array).permute(2, 0, 1).float() / 255.0

    def describe(self) -> dict[str, Any]:
        return {"name": "BicubicJpegDegradation", "downscale": "F.interpolate bicubic, antialias",
                "corruption": f"JPEG quality {self._jpeg_quality}", "margin": self._margin}


class LanczosShotNoiseDegradation(SizeDegradation):
    """Test recipe 2: PIL Lanczos downscale, then Poisson (photon / shot) noise."""

    def __init__(self, object_px: int | None = None, margin: float = 0.15, photons: float = 60.0) -> None:
        super().__init__(object_px, margin)
        self._photons = photons

    def _degrade(self, image: torch.Tensor, side: int, generator: torch.Generator | None) -> torch.Tensor:
        array = (image * 255.0).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        small = Image.fromarray(array).resize((side, side), resample=Image.Resampling.LANCZOS)
        small_tensor = torch.from_numpy(np.asarray(small).copy()).permute(2, 0, 1).float() / 255.0
        noisy = torch.poisson(small_tensor * self._photons, generator=generator) / self._photons
        return noisy.clamp(0.0, 1.0)

    def describe(self) -> dict[str, Any]:
        return {"name": "LanczosShotNoiseDegradation", "downscale": "PIL Lanczos",
                "corruption": f"Poisson shot noise, {self._photons} photons at white", "margin": self._margin}


_AUGMENTATIONS = {
    "distance": DistanceAugment,
    "bicubic_jpeg": BicubicJpegDegradation,
    "lanczos_shot_noise": LanczosShotNoiseDegradation,
}


def build_augmentation(spec: dict[str, Any] | None) -> Augmentation | None:
    """Build an augmentation from its JSON spec, e.g. {"type": "distance", "probability": 0.5}."""
    if spec is None:
        return None
    spec = dict(spec)
    kind = spec.pop("type")
    if kind not in _AUGMENTATIONS:
        raise ValueError(f"Unknown augmentation '{kind}', choose from {sorted(_AUGMENTATIONS)}")
    return _AUGMENTATIONS[kind](**spec)


def build_test_degradations(specs: list[dict[str, Any]]) -> dict[str, SizeDegradation]:
    """[{"name": "bicubic_jpeg", "type": "bicubic_jpeg", ...}, ...] -> {name: SizeDegradation}."""
    degradations: dict[str, SizeDegradation] = {}
    for spec in specs:
        spec = dict(spec)
        name = spec.pop("name")
        degradation = build_augmentation(spec)
        if not isinstance(degradation, SizeDegradation):
            raise ValueError(f"Test degradation '{name}' must be a SizeDegradation")
        degradations[name] = degradation
    return degradations
