"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

Grad-CAM written with tensor operations (no library).
Reference: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via
Gradient-based Localization", ICCV 2017.

  A   = activations of the chosen layer            (N, K, h, w)
  dY  = gradient of the class score with respect to A   (N, K, h, w)
  w_k = mean of dY over the spatial positions       (N, K, 1, 1)   "importance of channel k"
  cam = ReLU( sum_k w_k * A_k )                     (N, 1, h, w)
  cam is upscaled to the input size and scaled to [0, 1] per image.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class GradCAM:
    def __init__(self, network: nn.Module, layer: nn.Module) -> None:
        self._network = network
        self._layer = layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None

    def _save_activations(self, module: nn.Module, inputs, output: torch.Tensor) -> None:
        self._activations = output
        output.register_hook(self._save_gradients)

    def _save_gradients(self, gradient: torch.Tensor) -> None:
        self._gradients = gradient

    def __call__(self, images: torch.Tensor, class_index: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """images: (N, 3, S, S) normalised. Returns (heat maps (N, S, S) in [0, 1], logits (N, C)).

        class_index: the class to explain for each image (default: the predicted class).
        """
        was_training = self._network.training
        self._network.eval()
        handle = self._layer.register_forward_hook(self._save_activations)
        try:
            images = images.detach().requires_grad_(True)
            logits = self._network(images)
            if class_index is None:
                class_index = logits.argmax(dim=1)
            score = logits.gather(1, class_index.view(-1, 1).to(logits.device)).sum()
            self._network.zero_grad(set_to_none=True)
            score.backward()
            weights = self._gradients.mean(dim=(2, 3), keepdim=True)            # (N, K, 1, 1)
            cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))  # (N, 1, h, w)
            cam = F.interpolate(cam, size=images.shape[-2:], mode="bilinear", align_corners=False)
            cam = cam.squeeze(1)
            low = cam.flatten(1).min(dim=1).values.view(-1, 1, 1)
            high = cam.flatten(1).max(dim=1).values.view(-1, 1, 1)
            cam = (cam - low) / (high - low).clamp(min=1e-8)
        finally:
            handle.remove()
            self._network.zero_grad(set_to_none=True)
            self._network.train(was_training)
        return cam.detach(), logits.detach()
