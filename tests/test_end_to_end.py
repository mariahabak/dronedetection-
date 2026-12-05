"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

End-to-end test on a tiny synthetic dataset: preparation -> experiment -> results.
"""
import json

from dronebird.config import ExperimentConfig
from dronebird.data import CropStore
from dronebird.experiment import Experiment
from dronebird.prepare_data import DatasetPreparer


def test_prepare_then_run_a_tiny_experiment(fake_dataset, tmp_path):
    processed = tmp_path / "processed"
    summary = DatasetPreparer(ExperimentConfig({
        "raw_dir": str(fake_dataset), "processed_dir": str(processed), "seed": 0,
        "split_fractions": {"train": 0.6, "val": 0.2, "test": 0.2}, "min_object_px": 8, "small_below_px": 48,
        "crops_per_class": {"train": 50, "val": 20, "test": 20}, "max_crops_per_group": 40,
        "label_source": "file_name", "scenes_per_class": 6,
    })).run()
    assert summary["leak_checks"] == {"video_overlap": 0, "duplicate_cluster_overlap": 0}
    test_store = CropStore.load(processed / "test.pt")
    assert all(r["object_px"] >= 48 for r in test_store.records())
    train_videos = {r["video"] for r in CropStore.load(processed / "train.pt").records()}
    assert train_videos.isdisjoint({r["video"] for r in test_store.records()})

    config = json.loads(open("configs/smoke.json", encoding="utf-8").read())
    config.update({"data_dir": str(processed), "results_dir": str(tmp_path / "results"), "input_size": 32,
                   "device": "cpu"})
    table = Experiment(ExperimentConfig(config)).run()
    models = {row["model"] for row in table.rows()}
    assert models == {"majority", "small_cnn", "resnet18_distance"}
    assert (tmp_path / "results" / "smoke" / "summary.md").exists()
    assert (tmp_path / "results" / "smoke" / "figures" / "size_curve_accuracy.png").exists()
