"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

Manual label check of 200 crops (promised in the proposal).

Step 1 - make the sheets:
    python -m dronebird.label_audit make --config configs/data.json
  -> results/label_check/sheet_1.png ... (50 numbered crops each, with their dataset label)
  -> results/label_check/label_check.csv  (one line per crop, column 'correct' left empty)

Step 2 - look at each sheet, write y (label right), n (label wrong) or ? (cannot tell) in the
         'correct' column of the CSV.

Step 3 - compute the error rate:
    python -m dronebird.label_audit summary --config configs/data.json
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import ExperimentConfig  # noqa: E402
from .data import CropStore  # noqa: E402
from .plots import to_image  # noqa: E402


class LabelAudit:
    def __init__(self, processed_dir: str | Path, out_dir: str | Path, sample_size: int = 200, seed: int = 0) -> None:
        self._processed = Path(processed_dir)
        self._out = Path(out_dir)
        self._sample_size = sample_size
        self._seed = seed

    @property
    def csv_path(self) -> Path:
        return self._out / "label_check.csv"

    def make_sheets(self, per_sheet: int = 50, columns: int = 10) -> None:
        if self.csv_path.exists():
            raise FileExistsError(f"{self.csv_path} exists already - delete it to start again")
        self._out.mkdir(parents=True, exist_ok=True)
        items = []
        for split in ("train", "val", "test", "test_real_small"):
            path = self._processed / f"{split}.pt"
            if path.exists():
                store = CropStore.load(path)
                items += [(split, store, i) for i in range(len(store))]
        chosen = random.Random(self._seed).sample(items, min(self._sample_size, len(items)))
        rows = []
        for sheet_start in range(0, len(chosen), per_sheet):
            sheet = chosen[sheet_start:sheet_start + per_sheet]
            rows_count = (len(sheet) + columns - 1) // columns
            fig, axes = plt.subplots(rows_count, columns, figsize=(columns * 1.6, rows_count * 1.9), squeeze=False)
            for ax in axes.flat:
                ax.axis("off")
            for k, (split, store, index) in enumerate(sheet):
                number = sheet_start + k + 1
                record = store.record(index)
                label = store.class_names[store.label(index)]
                ax = axes.flat[k]
                ax.imshow(to_image(store.crop(index)), interpolation="nearest")
                ax.set_title(f"#{number} {label}", fontsize=8)
                rows.append({"number": number, "split": split, "label": label, "image_id": record["image_id"],
                             "object_px": record["object_px"], "correct": ""})
            fig.tight_layout()
            fig.savefig(self._out / f"sheet_{sheet_start // per_sheet + 1}.png", dpi=110)
            plt.close(fig)
        with self.csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"{len(rows)} crops on {(len(rows) + per_sheet - 1) // per_sheet} sheets in {self._out}")

    def summary(self) -> dict[str, float]:
        with self.csv_path.open("r", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        answers = [r["correct"].strip().lower() for r in rows]
        checked = [a for a in answers if a in ("y", "n")]
        result = {"crops": len(rows), "checked": len(checked), "wrong": checked.count("n"),
                  "unclear": answers.count("?"), "not_filled": answers.count("")}
        result["error_rate"] = result["wrong"] / len(checked) if checked else float("nan")
        (self._out / "label_check_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
        return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Manual check of 200 labels")
    parser.add_argument("action", choices=["make", "summary"])
    parser.add_argument("--config", default="configs/data.json")
    args = parser.parse_args(argv)
    config = ExperimentConfig.from_json(args.config)
    audit = LabelAudit(config.get("processed_dir"), config.get("label_check_dir"), seed=config.get("seed"))
    audit.make_sheets() if args.action == "make" else audit.summary()


if __name__ == "__main__":
    main()
