"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

Week-2 data preparation, run once before any training:
    python -m dronebird.prepare_data --config configs/data.json

 1. read every YOLO box into a dictionary  image_id -> [Box, ...]; the class comes from the
    file name ('D...' drone, 'B...' bird), because the label files of train/ and valid/
    call every object a drone
 2. estimate the source videos: the frame numbers are shuffled, so the frames of each class
    are clustered by how the whole frame looks (scenes.py)    scene_id -> [image_id, ...]
 3. find near-duplicate frames (distances between 16x16 thumbnails, also flipped)
 4. merge both into groups; a group is never split
 5. split the GROUPS 70 / 15 / 15 with a fixed seed, check with sets that no scene and no
    near-duplicate cluster is in two splits, and measure how close each test frame is to
    its most similar training frame (leak report)
 6. choose the crops: a balanced subset of "large" objects (>= 48 px) for train / val / test,
    and every naturally small object (< 48 px) of the test groups for the real small-target set
 7. cut the crops by slicing and store them as tensors (.pt), with a summary for DATASHEET.md
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from .annotations import Box, FileNameLabeler, YoloAnnotationReader, parse_class_names
from .config import ExperimentConfig
from .crops import CropMaker, read_image_tensor
from .data import CropStore
from .duplicates import NearDuplicateFinder, ThumbnailMaker, UnionFind
from .scenes import FrameFeatures, SceneClusterer, nearest_train_similarity, thumbnail_features
from .splitting import GroupSplitter


class DatasetPreparer:
    def __init__(self, config: ExperimentConfig) -> None:
        self._raw_dir = Path(config.get("raw_dir"))
        self._out_dir = Path(config.get("processed_dir"))
        self._seed: int = config.get("seed")
        self._fractions: dict[str, float] = config.get("split_fractions")
        self._min_object_px: float = config.get("min_object_px", 8)
        self._small_below_px: float = config.get("small_below_px", 48)
        self._crops_per_class: dict[str, int] = config.get("crops_per_class")
        self._max_crops_per_group: int = config.get("max_crops_per_group", 40)
        self._max_real_small_per_class: int = config.get("max_real_small_per_class", 1500)
        self._duplicate_distance: float = config.get("duplicate_distance", 0.03)
        self._thumbnail_size: int = config.get("thumbnail_size", 16)
        self._label_source: str = config.get("label_source", "label_file")  # or "file_name"
        self._scene_features: str = config.get("scene_features", "thumbnail")  # or "resnet18"
        self._scenes_per_class: int = config.get("scenes_per_class", 12)
        self._crop_maker = CropMaker(margin=config.get("crop_margin", 0.15), max_side=config.get("max_crop_side", 128))
        self._summary: dict[str, Any] = {}

    # ------------------------------------------------------------------ steps
    def _class_names(self) -> tuple[str, ...]:
        yaml_files = sorted(self._raw_dir.rglob("data.yaml"))
        if not yaml_files:
            raise FileNotFoundError(f"No data.yaml under {self._raw_dir}")
        return tuple(name.lower() for name in parse_class_names(yaml_files[0]))

    def _thumbnails(self, image_ids: list[str], image_paths: dict[str, Path]) -> torch.Tensor:
        maker = ThumbnailMaker(self._thumbnail_size)
        thumbnails = []
        for i, image_id in enumerate(image_ids):
            thumbnails.append(maker(image_paths[image_id]))
            if (i + 1) % 2000 == 0:
                print(f"    thumbnails {i + 1}/{len(image_ids)}")
        return torch.stack(thumbnails)

    def _frame_features(self, image_ids: list[str], image_paths: dict[str, Path],
                        thumbnails: torch.Tensor) -> torch.Tensor:
        if self._scene_features == "resnet18":
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"  frame features with ResNet-18 on {device}")
            return FrameFeatures(device)([image_paths[i] for i in image_ids])
        return thumbnail_features(thumbnails)

    def _groups(self, image_ids: list[str], image_paths: dict[str, Path],
                boxes: dict[str, list[Box]]) -> tuple[dict[str, str], dict[str, Any]]:
        """Return image_id -> group_id, and statistics about scenes and near-duplicates."""
        start = time.time()
        thumbnails = self._thumbnails(image_ids, image_paths)
        self._features = self._frame_features(image_ids, image_paths, thumbnails)
        image_labels = [boxes[i][0].label for i in image_ids]  # one class per frame (from the file name)
        video_groups = SceneClusterer(self._scenes_per_class, self._seed).group(image_ids, image_labels, self._features)
        scene_sizes = {k: len(v) for k, v in sorted(video_groups.items())}
        print(f"  {len(video_groups)} scenes: {scene_sizes}")
        # near-duplicates within one class only: a video shows one class, so two plain-sky
        # frames of a bird video and a drone video are a coincidence, not the same video
        duplicate_groups: dict[str, list[str]] = {}
        finder = NearDuplicateFinder(self._duplicate_distance)
        for label in sorted(set(image_labels)):
            rows = [i for i, l in enumerate(image_labels) if l == label]
            found = finder.group([image_ids[i] for i in rows], thumbnails[rows])
            duplicate_groups.update({f"c{label}-{key}": members for key, members in found.items()})
        print(f"  near-duplicate search done in {time.time() - start:.0f}s")

        merged = UnionFind(image_ids)
        for members in list(video_groups.values()) + list(duplicate_groups.values()):
            for other in members[1:]:
                merged.union(members[0], other)
        groups = merged.groups()
        image_to_group = {image_id: f"g{index:05d}" for index, members in enumerate(groups.values())
                          for image_id in members}
        image_to_video = {image_id: key for key, members in video_groups.items() for image_id in members}
        image_to_dup = {image_id: f"d{index:05d}" for index, members in enumerate(duplicate_groups.values())
                        for image_id in members}

        dup_sizes = [len(m) for m in duplicate_groups.values()]
        group_sizes = sorted((len(m) for m in groups.values()), reverse=True)
        stats = {
            "images": len(image_ids),
            "scene_features": self._scene_features,
            "scenes": len(video_groups),
            "scene_sizes": scene_sizes,
            "near_duplicate_clusters_with_several_images": sum(1 for s in dup_sizes if s > 1),
            "images_in_near_duplicate_clusters": sum(s for s in dup_sizes if s > 1),
            "near_duplicate_pairs_threshold": self._duplicate_distance,
            "final_groups": len(groups),
            "largest_groups": group_sizes[:10],
        }
        self._image_to_video = image_to_video
        self._image_to_dup = image_to_dup
        return image_to_group, stats

    def _candidates(self, boxes: dict[str, list[Box]], image_to_group: dict[str, str]) -> list[dict[str, Any]]:
        candidates = []
        for image_id, image_boxes in boxes.items():
            for index, box in enumerate(image_boxes):
                if box.longest_side < self._min_object_px:
                    continue
                candidates.append({"image_id": image_id, "box_index": index, "label": box.label,
                                   "object_px": round(box.longest_side, 1), "box": [box.x1, box.y1, box.x2, box.y2],
                                   "group": image_to_group[image_id], "video": self._image_to_video[image_id],
                                   "duplicate_cluster": self._image_to_dup[image_id]})
        return candidates

    def _check_no_leak(self, split_of_image: dict[str, str]) -> dict[str, int]:
        """Sets: no video key and no near-duplicate cluster may appear in two splits."""
        checks = {}
        for field, mapping in (("video", self._image_to_video), ("duplicate_cluster", self._image_to_dup)):
            per_split: dict[str, set[str]] = {}
            for image_id, split in split_of_image.items():
                per_split.setdefault(split, set()).add(mapping[image_id])
            GroupSplitter.check_disjoint(per_split)  # raises if a set intersection is not empty
            checks[f"{field}_overlap"] = 0
        return checks

    def _sample(self, candidates: list[dict[str, Any]], per_class: int, rng: random.Random) -> list[dict[str, Any]]:
        """Balanced sample with at most `max_crops_per_group` crops from one group (more variety)."""
        chosen = []
        for label in sorted({c["label"] for c in candidates}):
            pool = [c for c in candidates if c["label"] == label]
            rng.shuffle(pool)
            taken, taken_ids, per_group = [], set(), Counter()
            for cap in (self._max_crops_per_group, None):  # relax the cap if there is not enough data
                for c in pool:
                    if len(taken) >= per_class:
                        break
                    if id(c) in taken_ids or (cap is not None and per_group[c["group"]] >= cap):
                        continue
                    taken.append(c)
                    taken_ids.add(id(c))
                    per_group[c["group"]] += 1
                if len(taken) >= per_class:
                    break
            chosen.extend(taken)
        return chosen

    def _leak_report(self, image_ids: list[str], split_of_image: dict[str, str]) -> dict[str, Any]:
        """How similar is each test frame to its closest training frame (cosine of frame features)?

        Reference: the same measure from a training frame to the closest OTHER training frame,
        which is what a frame of the same video looks like. A clean split gives test values
        clearly below the reference.
        """
        split = [split_of_image.get(i) for i in image_ids]
        is_train = torch.tensor([s == "train" for s in split])
        is_test = torch.tensor([s == "test" for s in split])
        test_best = nearest_train_similarity(self._features, is_train, is_test)
        train_rows = torch.nonzero(is_train).flatten()
        sample = train_rows[torch.randperm(len(train_rows), generator=torch.Generator().manual_seed(0))[:2000]]
        train_features = self._features[is_train]
        similarity = self._features[sample] @ train_features.T
        similarity[torch.arange(len(sample)), torch.searchsorted(train_rows, sample)] = -1.0  # not itself
        reference = similarity.max(dim=1).values

        def quantiles(values: torch.Tensor) -> dict[str, float]:
            if values.numel() == 0:
                return {}
            return {f"q{int(q * 100)}": round(torch.quantile(values, q).item(), 3) for q in (0.1, 0.5, 0.9)}

        return {"test_to_nearest_train": quantiles(test_best),
                "train_to_nearest_other_train (same-video reference)": quantiles(reference),
                "test_frames_above_train_median": round(
                    (test_best > reference.median()).float().mean().item(), 3) if test_best.numel() else None}

    @staticmethod
    def _check_every_class(split: str, candidates: list[dict[str, Any]], class_names: tuple[str, ...]) -> None:
        """Stop when a split has no large object of some class: a one-class split cannot be balanced."""
        present = {c["label"] for c in candidates}
        missing = [name for i, name in enumerate(class_names) if i not in present]
        if missing:
            raise ValueError(f"Split '{split}' has no large crops of {missing}: check the labels and the "
                             f"grouping in summary.json (one huge group?) before training")

    def _balance_target(self, candidates: list[dict[str, Any]], wanted: int) -> int:
        counts = Counter(c["label"] for c in candidates)
        return min([wanted] + list(counts.values()))

    def _cut(self, records: list[dict[str, Any]], image_paths: dict[str, Path], boxes: dict[str, list[Box]],
             class_names: tuple[str, ...]) -> CropStore:
        by_image: dict[str, list[int]] = {}
        for position, record in enumerate(records):
            by_image.setdefault(record["image_id"], []).append(position)
        crops: list[torch.Tensor | None] = [None] * len(records)
        for image_id, positions in by_image.items():
            image = read_image_tensor(image_paths[image_id])  # (3, H, W) uint8
            for position in positions:
                record = records[position]
                crops[position] = self._crop_maker.cut(image, boxes[image_id][record["box_index"]]).clone()
        stored = [dict(r, crop_side=int(c.shape[-1])) for r, c in zip(records, crops)]
        return CropStore(crops, [r["label"] for r in records], stored, class_names)

    # ------------------------------------------------------------------ main
    def run(self) -> dict[str, Any]:
        start = time.time()
        class_names = self._class_names()
        print(f"Classes: {class_names}")
        labeler = FileNameLabeler(class_names) if self._label_source == "file_name" else None
        reader = YoloAnnotationReader(self._raw_dir, labeler=labeler)
        image_paths, boxes = reader.read()
        image_ids = sorted(boxes)
        print(f"  {len(image_ids)} images, {sum(len(b) for b in boxes.values())} boxes")
        # how the label files compare with the file names: (folder, id in label file -> class from name)
        label_check = {f"{folder}: {class_names[old] if old < len(class_names) else old} -> {class_names[new]}": n
                       for (folder, old, new), n in sorted(reader.label_check.items())}
        if label_check:
            print(f"  label file vs file name: {label_check}")

        image_to_group, group_stats = self._groups(image_ids, image_paths, boxes)
        candidates = self._candidates(boxes, image_to_group)

        group_counts: dict[str, dict[int, int]] = {}
        for c in candidates:
            counts = group_counts.setdefault(c["group"], {})
            counts[c["label"]] = counts.get(c["label"], 0) + 1
        split_groups = GroupSplitter(self._fractions, self._seed).split(group_counts)
        group_to_split = {g: split for split, groups in split_groups.items() for g in groups}
        split_of_image = {i: group_to_split[image_to_group[i]] for i in image_ids if image_to_group[i] in group_to_split}
        leak_checks = self._check_no_leak(split_of_image)
        leak_report = self._leak_report(image_ids, split_of_image)
        print(f"  leak report: {leak_report}")

        rng = random.Random(self._seed)
        stores: dict[str, CropStore] = {}
        selection_stats: dict[str, Any] = {}
        for split in self._fractions:
            in_split = [c for c in candidates if group_to_split[c["group"]] == split]
            large = [c for c in in_split if c["object_px"] >= self._small_below_px]
            self._check_every_class(split, large, class_names)
            per_class = self._balance_target(large, self._crops_per_class[split])
            chosen = self._sample(large, per_class, rng)
            stores[split] = self._cut(chosen, image_paths, boxes, class_names)
            selection_stats[split] = {
                "groups": len(split_groups[split]),
                "all_crops": dict(Counter(class_names[c["label"]] for c in in_split)),
                "large_crops_available": dict(Counter(class_names[c["label"]] for c in large)),
                "chosen": dict(Counter(class_names[c["label"]] for c in chosen)),
            }
            print(f"  {split}: {selection_stats[split]}")
            if split == "test":
                small = [c for c in in_split if c["object_px"] < self._small_below_px]
                small_chosen = []
                for label in sorted({c["label"] for c in small}):
                    pool = [c for c in small if c["label"] == label]
                    rng.shuffle(pool)
                    small_chosen.extend(pool[:self._max_real_small_per_class])
                stores["test_real_small"] = self._cut(small_chosen, image_paths, boxes, class_names)
                selection_stats["test_real_small"] = {
                    "available": dict(Counter(class_names[c["label"]] for c in small)),
                    "chosen": dict(Counter(class_names[c["label"]] for c in small_chosen))}
                print(f"  test_real_small: {selection_stats['test_real_small']}")

        self._out_dir.mkdir(parents=True, exist_ok=True)
        for name, store in stores.items():
            store.save(self._out_dir / f"{name}.pt")

        all_sizes = {name: [c["object_px"] for c in candidates if c["label"] == i] for i, name in enumerate(class_names)}
        self._summary = {
            "class_names": class_names, "seed": self._seed, "split_fractions": self._fractions,
            "crop_pipeline": {"margin": self._crop_maker.margin, "square": True, "padding": "replicate",
                              "max_stored_side": self._crop_maker.max_side},
            "small_below_px": self._small_below_px, "min_object_px": self._min_object_px,
            "label_source": self._label_source, "label_file_vs_file_name": label_check,
            "grouping": group_stats, "leak_checks": leak_checks, "leak_report": leak_report, "selection": selection_stats,
            "boxes_per_class": {k: len(v) for k, v in all_sizes.items()},
            "boxes_below_small_threshold": {k: sum(1 for s in v if s < self._small_below_px) for k, v in all_sizes.items()},
            "seconds": round(time.time() - start),
        }
        (self._out_dir / "summary.json").write_text(json.dumps(self._summary, indent=2), encoding="utf-8")
        (self._out_dir / "all_object_sizes.json").write_text(json.dumps(all_sizes), encoding="utf-8")
        (self._out_dir / "group_to_split.json").write_text(json.dumps(group_to_split, indent=0), encoding="utf-8")
        print(f"Done in {self._summary['seconds']}s -> {self._out_dir}")
        return self._summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare the Drone-vs-Bird crops (run once)")
    parser.add_argument("--config", default="configs/data.json")
    args = parser.parse_args(argv)
    DatasetPreparer(ExperimentConfig.from_json(args.config)).run()


if __name__ == "__main__":
    main()
