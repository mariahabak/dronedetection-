"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

Group-aware train / validation / test split with a fixed seed, made before any training.
A group (one source video and / or one cluster of near-duplicate frames) always goes
to exactly one split. Sets are used to check that no group appears in two splits.
"""
from __future__ import annotations

import random


class GroupSplitter:
    """Assigns whole groups to splits so that each split gets about its target share
    of every class."""

    def __init__(self, fractions: dict[str, float], seed: int) -> None:
        total = sum(fractions.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split fractions must sum to 1, got {total}")
        self._fractions = dict(fractions)
        self._seed = seed

    def split(self, group_class_counts: dict[str, dict[int, int]]) -> dict[str, set[str]]:
        """group_class_counts: group_id -> {class_label: number_of_crops}.

        Returns split_name -> set of group ids.
        """
        rng = random.Random(self._seed)
        group_ids = sorted(group_class_counts)
        rng.shuffle(group_ids)
        # Big groups first (stable sort keeps the random order among equal sizes),
        # so the small groups can fill the remaining gaps.
        group_ids.sort(key=lambda g: -sum(group_class_counts[g].values()))

        class_totals: dict[int, int] = {}
        for counts in group_class_counts.values():
            for label, n in counts.items():
                class_totals[label] = class_totals.get(label, 0) + n

        assigned: dict[str, dict[int, int]] = {name: {} for name in self._fractions}
        result: dict[str, set[str]] = {name: set() for name in self._fractions}
        for group_id in group_ids:
            counts = group_class_counts[group_id]
            best_split = max(self._fractions, key=lambda name: self._need(name, counts, assigned, class_totals))
            result[best_split].add(group_id)
            for label, n in counts.items():
                assigned[best_split][label] = assigned[best_split].get(label, 0) + n
        self._give_every_split_every_class(result, group_class_counts)
        self.check_disjoint(result)
        return result

    @staticmethod
    def _give_every_split_every_class(result: dict[str, set[str]],
                                      group_class_counts: dict[str, dict[int, int]]) -> None:
        """When a split has no group of some class, move the smallest group of that class
        from the split that has the most groups of it (if it can spare one)."""
        labels = sorted({label for counts in group_class_counts.values() for label in counts})
        for label in labels:
            def groups_with(split: str) -> list[str]:
                return sorted((g for g in result[split] if group_class_counts[g].get(label, 0) > 0),
                              key=lambda g: (sum(group_class_counts[g].values()), g))
            for split in result:
                if groups_with(split):
                    continue
                donor = max(result, key=lambda s: len(groups_with(s)))
                if len(groups_with(donor)) > 1:
                    moved = groups_with(donor)[0]
                    result[donor].remove(moved)
                    result[split].add(moved)

    def _need(self, split_name: str, counts: dict[int, int], assigned: dict[str, dict[int, int]],
              class_totals: dict[int, int]) -> float:
        """How much this split still needs the classes in this group (relative deficit)."""
        need = 0.0
        for label, n in counts.items():
            target = self._fractions[split_name] * class_totals[label]
            if target <= 0:
                continue
            deficit = (target - assigned[split_name].get(label, 0)) / target
            need += deficit * n
        return need

    @staticmethod
    def check_disjoint(split_to_items: dict[str, set[str]]) -> None:
        """Raise ValueError when any item appears in two splits (set intersection)."""
        names = list(split_to_items)
        for i, first in enumerate(names):
            for second in names[i + 1:]:
                overlap = split_to_items[first] & split_to_items[second]
                if overlap:
                    example = sorted(overlap)[:3]
                    raise ValueError(f"{len(overlap)} items in both '{first}' and '{second}', e.g. {example}")
