"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

Tests of the split (no leak between splits) and of the near-duplicate finder.
"""
import pytest
import torch

from dronebird.annotations import FileNameLabeler, SourceVideoGrouper
from dronebird.duplicates import NearDuplicateFinder
from dronebird.scenes import SceneClusterer, nearest_train_similarity
from dronebird.splitting import GroupSplitter


def test_every_group_goes_to_exactly_one_split():
    groups = {f"g{i}": {i % 2: 1 + i % 7} for i in range(200)}
    result = GroupSplitter({"train": 0.7, "val": 0.15, "test": 0.15}, seed=3).split(groups)
    all_assigned = set().union(*result.values())
    assert all_assigned == set(groups)
    assert sum(len(s) for s in result.values()) == len(groups)  # no group twice
    total = sum(sum(c.values()) for c in groups.values())
    train = sum(sum(groups[g].values()) for g in result["train"])
    assert 0.6 < train / total < 0.8


def test_split_is_repeatable_with_the_same_seed():
    groups = {f"g{i}": {0: i % 5 + 1} for i in range(50)}
    first = GroupSplitter({"train": 0.7, "val": 0.15, "test": 0.15}, seed=1).split(groups)
    second = GroupSplitter({"train": 0.7, "val": 0.15, "test": 0.15}, seed=1).split(groups)
    assert first == second


def test_check_disjoint_finds_a_leak():
    with pytest.raises(ValueError):
        GroupSplitter.check_disjoint({"train": {"a", "b"}, "test": {"b"}})


def test_near_duplicates_and_flipped_copies_are_grouped():
    generator = torch.Generator().manual_seed(0)
    a = torch.rand(3, 16, 16, generator=generator)
    near_a = (a + 0.005).clamp(0, 1)
    flipped_a = a.flip(-1)
    other = torch.rand(3, 16, 16, generator=generator)
    groups = NearDuplicateFinder(max_distance=0.03).group(["a", "near", "flip", "other"],
                                                          torch.stack([a, near_a, flipped_a, other]))
    as_sets = [set(m) for m in groups.values()]
    assert {"a", "near", "flip"} in as_sets and {"other"} in as_sets


def test_key_and_frame_number_from_dataset_file_names():
    parser = SourceVideoGrouper()
    assert parser.parse("Dataset/train/images/DTR (4068).jpg") == ("DTR", 4068)
    assert parser.parse("Dataset/valid/images/BV (56).jpg") == ("BV", 56)


def test_class_comes_from_the_file_name():
    labeler = FileNameLabeler(["drone", "bird"])
    assert labeler("Dataset/train/images/DTR (1).jpg") == 0
    assert labeler("Dataset/train/images/BTR (1).jpg") == 1
    assert labeler("Dataset/train/images/xyz.jpg") is None


def test_scene_clusters_follow_the_look_of_the_frames_and_stay_within_a_class():
    import torch.nn.functional as F
    generator = torch.Generator().manual_seed(0)
    looks = F.normalize(torch.randn(4, 32, generator=generator), dim=1)
    features = F.normalize(looks.repeat_interleave(10, 0) + 0.05 * torch.randn(40, 32, generator=generator), dim=1)
    ids = [f"img{i}" for i in range(40)]
    labels = [0] * 20 + [1] * 20  # looks 0 and 1 are class 0, looks 2 and 3 are class 1
    scenes = SceneClusterer(scenes_per_class=2, seed=0).group(ids, labels, features)
    as_sets = sorted(sorted(m) for m in scenes.values())
    assert as_sets == sorted(sorted(ids[i:i + 10]) for i in range(0, 40, 10))


def test_nearest_train_similarity():
    features = torch.eye(3)
    best = nearest_train_similarity(features, torch.tensor([True, True, False]), torch.tensor([False, False, True]))
    assert best.tolist() == [0.0]


def test_video_key_from_roboflow_file_names():
    grouper = SourceVideoGrouper()
    assert grouper.video_key("train/images/droneclip3_017_jpg.rf.0a1b2c3d.jpg") == "droneclip3"
    groups = grouper.group(["x/droneclip3_001_jpg.rf.aa.jpg", "x/droneclip3_002_jpg.rf.bb.jpg", "x/birdclip1_001.jpg"])
    assert sorted(len(v) for v in groups.values()) == [1, 2]


def test_a_split_without_one_class_is_refused():
    from dronebird.prepare_data import DatasetPreparer
    with pytest.raises(ValueError, match="bird"):
        DatasetPreparer._check_every_class("train", [{"label": 0}], ("drone", "bird"))


def test_every_split_gets_every_class_even_with_few_groups():
    groups = {"b_big": {0: 50}, "b_mid": {0: 20}, "b_small": {0: 5},
              "d_big": {1: 50}, "d_mid": {1: 20}, "d_small": {1: 5}}
    result = GroupSplitter({"train": 0.7, "val": 0.15, "test": 0.15}, seed=0).split(groups)
    for split, members in result.items():
        assert {label for g in members for label in groups[g]} == {0, 1}, split
