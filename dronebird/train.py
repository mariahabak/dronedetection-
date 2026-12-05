"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

Trainer: our own training loop.
  * every batch: zero_grad -> forward -> cross-entropy -> backward -> step
  * every epoch: validation accuracy / loss / F1
  * the best epoch (validation accuracy, then lowest validation loss) is saved with
    torch.save and reloaded at the end
"""
from __future__ import annotations

import copy
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .metrics import accuracy, macro_f1


class Trainer:
    def __init__(self, network: nn.Module, epochs: int, learning_rate: float, weight_decay: float,
                 device: torch.device, checkpoint_path: str | Path, label_smoothing: float = 0.0,
                 patience: int | None = None, verbose: bool = True) -> None:
        self._network = network
        self._epochs = epochs
        self._learning_rate = learning_rate
        self._weight_decay = weight_decay
        self._device = device
        self._checkpoint_path = Path(checkpoint_path)
        self._loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self._patience = patience
        self._verbose = verbose

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> dict[str, list[float]]:
        self._network.to(self._device)
        optimizer = torch.optim.AdamW(self._network.parameters(), lr=self._learning_rate,
                                      weight_decay=self._weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self._epochs)
        history: dict[str, list[float]] = {"train_loss": [], "train_accuracy": [], "val_loss": [],
                                           "val_accuracy": [], "val_f1": []}
        best_key = (-1.0, float("-inf"))
        best_epoch = -1
        self._checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        for epoch in range(1, self._epochs + 1):
            start = time.time()
            train_loss, train_acc = self._train_one_epoch(train_loader, optimizer)
            val_loss, val_acc, val_f1 = self._validate(val_loader)
            scheduler.step()
            for key, value in zip(history, (train_loss, train_acc, val_loss, val_acc, val_f1)):
                history[key].append(value)
            key = (val_acc, -val_loss)
            improved = key > best_key
            if improved:
                best_key, best_epoch = key, epoch
                torch.save(copy.deepcopy(self._network.state_dict()), self._checkpoint_path)
            if self._verbose:
                mark = " *best*" if improved else ""
                print(f"  epoch {epoch:2d}/{self._epochs}  train loss {train_loss:.4f} acc {train_acc:.3f}  "
                      f"val loss {val_loss:.4f} acc {val_acc:.3f} f1 {val_f1:.3f}  ({time.time() - start:.0f}s){mark}")
            if self._patience is not None and epoch - best_epoch >= self._patience:
                if self._verbose:
                    print(f"  early stop: no improvement for {self._patience} epochs")
                break
        self._network.load_state_dict(torch.load(self._checkpoint_path, map_location=self._device, weights_only=True))
        history["best_epoch"] = [float(best_epoch)]
        return history

    def _train_one_epoch(self, loader: DataLoader, optimizer: torch.optim.Optimizer) -> tuple[float, float]:
        self._network.train()
        total_loss, correct, seen = 0.0, 0, 0
        for images, labels in loader:
            images, labels = images.to(self._device), labels.to(self._device)
            optimizer.zero_grad()
            logits = self._network(images)
            loss = self._loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.shape[0]
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += labels.shape[0]
        return total_loss / seen, correct / seen

    @torch.no_grad()
    def _validate(self, loader: DataLoader) -> tuple[float, float, float]:
        self._network.eval()
        total_loss, all_labels, all_predictions = 0.0, [], []
        for images, labels in loader:
            images, labels = images.to(self._device), labels.to(self._device)
            logits = self._network(images)
            total_loss += self._loss_fn(logits, labels).item() * labels.shape[0]
            all_labels.append(labels.cpu())
            all_predictions.append(logits.argmax(dim=1).cpu())
        y_true, y_pred = torch.cat(all_labels), torch.cat(all_predictions)
        return total_loss / y_true.numel(), accuracy(y_true, y_pred), macro_f1(y_true, y_pred)
