"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

Models.

TargetClassifier (abstract)          the one interface used by the experiment code
  |- MajorityClassBaseline           baseline 1: always answers the most common class
  |- NeuralTargetClassifier          any nn.Module trained by the Trainer
         network = SmallDroneBirdCNN    baseline 2: small CNN from scratch (my own, from the labs)
         network = ResNet18DroneBird    ResNet-18 pretrained on ImageNet (torchvision, declared)
                                        with a new final layer for 2 classes

The experiment code never asks which class it holds: it only calls fit, predict_proba,
predict, explain and save.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18

from .gradcam import GradCAM
from .train import Trainer


# --------------------------------------------------------------------------- networks
class SmallDroneBirdCNN(nn.Module):
    """Four conv blocks (conv-BN-ReLU-maxpool), global average pooling, linear layer."""

    def __init__(self, num_classes: int = 2, widths: tuple[int, ...] = (32, 64, 128, 256), dropout: float = 0.3) -> None:
        super().__init__()
        blocks = []
        in_channels = 3
        for width in widths:
            blocks.append(nn.Sequential(
                nn.Conv2d(in_channels, width, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(),
                nn.Conv2d(width, width, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ))
            in_channels = width
        self._features = nn.Sequential(*blocks)
        self._pool = nn.AdaptiveAvgPool2d(1)
        self._head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(in_channels, num_classes))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self._head(self._pool(self._features(images)))

    def cam_layer(self) -> nn.Module:
        return self._features[-1]


class ResNet18DroneBird(nn.Module):
    """torchvision ResNet-18 (ImageNet weights) with our own final layer for 2 classes."""

    def __init__(self, num_classes: int = 2, pretrained: bool = True, dropout: float = 0.2) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self._backbone = resnet18(weights=weights)
        in_features = self._backbone.fc.in_features
        self._backbone.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self._backbone(images)

    def cam_layer(self) -> nn.Module:
        return self._backbone.layer4


_NETWORKS = {"small_cnn": SmallDroneBirdCNN, "resnet18": ResNet18DroneBird}


def build_network(architecture: dict[str, Any]) -> nn.Module:
    spec = dict(architecture)
    kind = spec.pop("type")
    if kind not in _NETWORKS:
        raise ValueError(f"Unknown network '{kind}', choose from {sorted(_NETWORKS)}")
    return _NETWORKS[kind](**spec)


# --------------------------------------------------------------------------- classifiers
class TargetClassifier(ABC):
    """Common interface of every drone-or-bird classifier."""

    def __init__(self, name: str, class_names: tuple[str, ...]) -> None:
        self._name = name
        self._class_names = tuple(class_names)

    @property
    def name(self) -> str:
        return self._name

    @property
    def class_names(self) -> tuple[str, ...]:
        return self._class_names

    @abstractmethod
    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> dict[str, list[float]]:
        """Train; return the training history (empty for models without epochs)."""

    @abstractmethod
    def predict_proba(self, images: torch.Tensor) -> torch.Tensor:
        """(N, 3, S, S) normalised images -> (N, C) probabilities."""

    def predict(self, images: torch.Tensor) -> torch.Tensor:
        return self.predict_proba(images).argmax(dim=1)

    @abstractmethod
    def explain(self, images: torch.Tensor) -> torch.Tensor | None:
        """(N, S, S) heat maps of what the model looks at, or None if it cannot say."""

    @abstractmethod
    def save(self, path: str | Path) -> None:
        ...


class MajorityClassBaseline(TargetClassifier):
    """Baseline 1: always predicts the most common class of the training set."""

    def __init__(self, name: str, class_names: tuple[str, ...]) -> None:
        super().__init__(name, class_names)
        self._majority_class: int | None = None

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> dict[str, list[float]]:
        labels = train_loader.dataset.labels()
        counts = torch.bincount(labels, minlength=len(self._class_names))
        self._majority_class = int(counts.argmax())
        return {}

    def predict_proba(self, images: torch.Tensor) -> torch.Tensor:
        if self._majority_class is None:
            raise RuntimeError("Call fit() first")
        probabilities = torch.zeros(images.shape[0], len(self._class_names))
        probabilities[:, self._majority_class] = 1.0
        return probabilities

    def explain(self, images: torch.Tensor) -> torch.Tensor | None:
        return None

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"kind": "majority", "name": self._name, "class_names": list(self._class_names),
                    "majority_class": self._majority_class}, path)


class NeuralTargetClassifier(TargetClassifier):
    """A neural network (nn.Module) behind the TargetClassifier interface."""

    def __init__(self, name: str, class_names: tuple[str, ...], architecture: dict[str, Any],
                 training: dict[str, Any] | None = None, device: torch.device | str = "cpu",
                 checkpoint_path: str | Path = "checkpoint.pt", network: nn.Module | None = None,
                 input_size: int = 128) -> None:
        super().__init__(name, class_names)
        self._architecture = dict(architecture)
        self._training = dict(training or {})
        self._device = torch.device(device)
        self._checkpoint_path = Path(checkpoint_path)
        self._network = network if network is not None else build_network(self._architecture)
        self._network.to(self._device)
        self._input_size = input_size

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> dict[str, list[float]]:
        trainer = Trainer(self._network, device=self._device, checkpoint_path=self._checkpoint_path,
                          **self._training)
        return trainer.fit(train_loader, val_loader)

    @torch.no_grad()
    def predict_proba(self, images: torch.Tensor) -> torch.Tensor:
        self._network.eval()
        return torch.softmax(self._network(images.to(self._device)), dim=1).cpu()

    def explain(self, images: torch.Tensor) -> torch.Tensor | None:
        cam = GradCAM(self._network, self._network.cam_layer())
        heat_maps, _ = cam(images.to(self._device))
        return heat_maps.cpu()

    def save(self, path: str | Path) -> None:
        """Save with torch.save: weights + everything needed to rebuild the model (demo)."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        architecture = dict(self._architecture)
        torch.save({"kind": "neural", "name": self._name, "class_names": list(self._class_names),
                    "architecture": architecture, "input_size": self._input_size,
                    "state_dict": self._network.state_dict()}, path)

    @classmethod
    def load(cls, path: str | Path, device: torch.device | str = "cpu") -> "NeuralTargetClassifier":
        payload = torch.load(path, map_location=device, weights_only=True)
        architecture = dict(payload["architecture"])
        if architecture.get("type") == "resnet18":
            architecture["pretrained"] = False  # the weights come from our checkpoint
        network = build_network(architecture)
        network.load_state_dict(payload["state_dict"])
        return cls(payload["name"], tuple(payload["class_names"]), payload["architecture"], device=device,
                   network=network, input_size=payload["input_size"])

    @property
    def input_size(self) -> int:
        return self._input_size


def build_classifier(spec: dict[str, Any], class_names: tuple[str, ...], device: torch.device,
                     checkpoint_path: Path, input_size: int) -> TargetClassifier:
    """Build a classifier from its JSON spec (see configs/)."""
    if spec["kind"] == "majority":
        return MajorityClassBaseline(spec["name"], class_names)
    if spec["kind"] == "neural":
        architecture = dict(spec["architecture"])
        architecture.setdefault("num_classes", len(class_names))
        return NeuralTargetClassifier(spec["name"], class_names, architecture, spec.get("training"),
                                      device=device, checkpoint_path=checkpoint_path, input_size=input_size)
    raise ValueError(f"Unknown classifier kind '{spec['kind']}'")
