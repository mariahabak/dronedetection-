"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

Metrics computed with tensor operations.
F1 is the macro F1: the mean of the F1 of each class (bird and drone), so that a model
that always answers one class gets a low F1 even when its accuracy looks fine.
"""
from __future__ import annotations

import torch


def confusion_matrix(y_true: torch.Tensor, y_pred: torch.Tensor, num_classes: int = 2) -> torch.Tensor:
    """(C, C) matrix: rows = true class, columns = predicted class."""
    index = y_true.long() * num_classes + y_pred.long()
    return torch.bincount(index, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def accuracy(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    if y_true.numel() == 0:
        return float("nan")
    return (y_true == y_pred).float().mean().item()


def per_class_f1(y_true: torch.Tensor, y_pred: torch.Tensor, num_classes: int = 2) -> torch.Tensor:
    matrix = confusion_matrix(y_true, y_pred, num_classes).float()
    true_positive = matrix.diagonal()
    predicted = matrix.sum(dim=0)  # column sums
    actual = matrix.sum(dim=1)     # row sums
    denominator = predicted + actual
    # F1 = 2 TP / (2 TP + FP + FN) = 2 TP / (predicted + actual); 0 when the class never appears
    return torch.where(denominator > 0, 2 * true_positive / denominator.clamp(min=1), torch.zeros_like(denominator))


def macro_f1(y_true: torch.Tensor, y_pred: torch.Tensor, num_classes: int = 2) -> float:
    """Mean F1 over the classes that appear in the labels or the predictions (as in scikit-learn)."""
    if y_true.numel() == 0:
        return float("nan")
    present = torch.bincount(torch.cat([y_true, y_pred]).long(), minlength=num_classes) > 0
    return per_class_f1(y_true, y_pred, num_classes)[present].mean().item()
