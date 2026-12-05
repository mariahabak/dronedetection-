"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

ResultTable: collects the result dictionaries of every run, computes mean +- std over
seeds, writes CSV / Markdown tables, draws the size curves and checks the goal written
in the proposal BEFORE the experiments:

  "on test crops shrunk to 16-24 px, the augmented network beats the same network without
   the augmentation by at least 5 accuracy points (mean of 3 seeds), while losing no more
   than 1 point on full-size crops."
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _size_order(size: str) -> float:
    """'full' first, then from big to small; real-small bins by their lower bound."""
    if size == "full":
        return -1e9
    if size == "all":
        return -1e8
    if "-" in size:
        return -float(size.split("-")[0])
    return -float(size)


class ResultTable:
    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self._rows: list[dict[str, Any]] = [dict(r) for r in rows or []]

    def add_rows(self, rows: list[dict[str, Any]]) -> None:
        self._rows.extend(dict(r) for r in rows)

    def rows(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._rows]

    def summary(self) -> list[dict[str, Any]]:
        """One row per (model, test_set, size): mean and standard deviation over the seeds."""
        groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for row in self._rows:
            groups.setdefault((row["model"], row["test_set"], row["size"]), []).append(row)
        summary = []
        for (model, test_set, size), runs in groups.items():
            entry: dict[str, Any] = {"model": model, "test_set": test_set, "size": size,
                                     "n": runs[0]["n"], "seeds": len(runs)}
            for metric in ("accuracy", "f1"):
                values = [r[metric] for r in runs]
                entry[f"{metric}_mean"] = statistics.fmean(values)
                entry[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
            summary.append(entry)
        summary.sort(key=lambda e: (e["test_set"], e["model"], _size_order(e["size"])))
        return summary

    def _lookup(self) -> dict[tuple[str, str, str], dict[str, Any]]:
        return {(e["model"], e["test_set"], e["size"]): e for e in self.summary()}

    # ------------------------------------------------------------------ output files
    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self._write_csv(directory / "runs.csv", self._rows)
        summary = self.summary()
        self._write_csv(directory / "summary.csv", summary)
        (directory / "summary.md").write_text(self.to_markdown(summary), encoding="utf-8")

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def to_markdown(summary: list[dict[str, Any]]) -> str:
        """Tables: one per test set; rows = models, columns = sizes; 'acc / F1' in %."""
        lines = []
        test_sets = sorted({e["test_set"] for e in summary})
        for test_set in test_sets:
            entries = [e for e in summary if e["test_set"] == test_set]
            sizes = sorted({e["size"] for e in entries}, key=_size_order)
            models = list(dict.fromkeys(e["model"] for e in entries))
            cell = {(e["model"], e["size"]): e for e in entries}
            lines.append(f"### {test_set}  (accuracy / macro-F1 in %, mean ± std over seeds)\n")
            header = "| model | " + " | ".join(f"{s} (n={cell[(models[0], s)]['n'] if (models[0], s) in cell else '?'})"
                                             for s in sizes) + " |"
            lines += [header, "|---" * (len(sizes) + 1) + "|"]
            for model in models:
                values = []
                for size in sizes:
                    e = cell.get((model, size))
                    values.append("-" if e is None else
                                  f"{100 * e['accuracy_mean']:.1f}±{100 * e['accuracy_std']:.1f} / "
                                  f"{100 * e['f1_mean']:.1f}±{100 * e['f1_std']:.1f}")
                lines.append(f"| {model} | " + " | ".join(values) + " |")
            lines.append("")
        return "\n".join(lines)

    # ------------------------------------------------------------------ figures
    def plot_size_curves(self, path: str | Path, metric: str = "accuracy") -> None:
        summary = self.summary()
        test_sets = sorted({e["test_set"] for e in summary})
        if not test_sets:
            return
        fig, axes = plt.subplots(1, len(test_sets), figsize=(5 * len(test_sets), 4), squeeze=False)
        for ax, test_set in zip(axes[0], test_sets):
            entries = [e for e in summary if e["test_set"] == test_set]
            sizes = sorted({e["size"] for e in entries}, key=_size_order)
            for model in dict.fromkeys(e["model"] for e in entries):
                cell = {e["size"]: e for e in entries if e["model"] == model}
                xs = [i for i, s in enumerate(sizes) if s in cell]
                ys = [100 * cell[sizes[i]][f"{metric}_mean"] for i in xs]
                errs = [100 * cell[sizes[i]][f"{metric}_std"] for i in xs]
                ax.errorbar(xs, ys, yerr=errs, marker="o", capsize=3, label=model)
            ax.set_xticks(range(len(sizes)), [s if s in ("full", "all") else f"{s} px" for s in sizes])
            ax.set_title(test_set)
            ax.set_xlabel("object size (longest side)")
            ax.set_ylabel(f"{metric} (%)")
            ax.set_ylim(0, 102)
            ax.grid(alpha=0.3)
        axes[0][0].legend(loc="lower left", fontsize=8)
        fig.tight_layout()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
        plt.close(fig)

    # ------------------------------------------------------------------ goal check
    def goal_check(self, augmented: str, plain: str, small_sizes: list[str], full_size: str = "full",
                   min_gain_points: float = 5.0, max_full_loss_points: float = 1.0,
                   min_crops: int = 30) -> dict[str, Any]:
        """Compare the augmented and the plain network on every test set.

        A size with fewer than `min_crops` test crops is left out: with 2 crops one mistake
        moves the accuracy by 50 points, which says nothing about the method.
        """
        table = self._lookup()
        report: dict[str, Any] = {"augmented": augmented, "plain": plain, "rule":
                                  f"gain >= {min_gain_points} points on sizes {small_sizes}, "
                                  f"loss <= {max_full_loss_points} point at {full_size}, "
                                  f"sizes with < {min_crops} crops not used", "test_sets": {}}
        for test_set in sorted({key[1] for key in table}):
            present = [s for s in small_sizes if (augmented, test_set, s) in table and (plain, test_set, s) in table]
            too_small = {s: table[(augmented, test_set, s)]["n"] for s in present
                         if table[(augmented, test_set, s)]["n"] < min_crops}
            gains = [100 * (table[(augmented, test_set, s)]["accuracy_mean"] - table[(plain, test_set, s)]["accuracy_mean"])
                     for s in present if s not in too_small]
            entry: dict[str, Any] = {}
            if too_small:
                entry["sizes_left_out (crops)"] = too_small
                if not gains:
                    entry["hypothesis_supported"] = f"not tested: fewer than {min_crops} crops at sizes {small_sizes}"
            if gains:
                entry["small_gain_points"] = round(statistics.fmean(gains), 2)
            if (augmented, test_set, full_size) in table and (plain, test_set, full_size) in table:
                entry["full_change_points"] = round(100 * (table[(augmented, test_set, full_size)]["accuracy_mean"]
                                                           - table[(plain, test_set, full_size)]["accuracy_mean"]), 2)
            if "small_gain_points" in entry:
                ok_small = entry["small_gain_points"] >= min_gain_points
                ok_full = entry.get("full_change_points", 0.0) >= -max_full_loss_points
                entry["hypothesis_supported"] = bool(ok_small and ok_full)
            if entry:
                report["test_sets"][test_set] = entry
        return report

    @staticmethod
    def save_json(data: Any, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def plot_history(history: dict[str, list[float]], path: str | Path, title: str) -> None:
    """Loss and accuracy curves of one training run."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 3.5))
    ax_loss.plot(epochs, history["train_loss"], label="train")
    ax_loss.plot(epochs, history["val_loss"], label="validation")
    ax_loss.set_title("loss")
    ax_acc.plot(epochs, history["train_accuracy"], label="train")
    ax_acc.plot(epochs, history["val_accuracy"], label="validation")
    ax_acc.set_title("accuracy")
    for ax in (ax_loss, ax_acc):
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    if "best_epoch" in history:
        for ax in (ax_loss, ax_acc):
            ax.axvline(history["best_epoch"][0], color="grey", linestyle="--", linewidth=1)
    fig.suptitle(title)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
