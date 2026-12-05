"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

Tests of the metrics, the common classifier interface and Grad-CAM.
"""
import torch

from dronebird.data import CropStore, FlyingObjectCrops, make_loader
from dronebird.metrics import accuracy, confusion_matrix, macro_f1
from dronebird.models import (MajorityClassBaseline, NeuralTargetClassifier, ResNet18DroneBird, SmallDroneBirdCNN,
                              TargetClassifier)
from dronebird.transforms import InputPipeline

CLASSES = ("bird", "drone")


def test_metrics_on_a_known_example():
    y_true = torch.tensor([0, 0, 0, 1, 1, 1])
    y_pred = torch.tensor([0, 0, 1, 1, 1, 0])
    assert confusion_matrix(y_true, y_pred).tolist() == [[2, 1], [1, 2]]
    assert abs(accuracy(y_true, y_pred) - 4 / 6) < 1e-6
    assert abs(macro_f1(y_true, y_pred) - 2 / 3) < 1e-6
    # always answering one class: accuracy 0.5 but macro F1 only 1/3
    assert abs(macro_f1(y_true, torch.zeros(6, dtype=torch.long)) - (2 * 3 / 9) / 2) < 1e-6


def _tiny_loader():
    crops = [torch.randint(0, 255, (3, 20, 20), dtype=torch.uint8) for _ in range(10)]
    labels = [0, 1, 1, 1, 0, 1, 1, 0, 1, 1]
    store = CropStore(crops, labels, [{"object_px": 15} for _ in crops], CLASSES)
    return make_loader(FlyingObjectCrops(store, InputPipeline(32)), batch_size=4, shuffle=True, seed=0)


def test_baseline_and_network_share_one_interface(tmp_path):
    loader = _tiny_loader()
    images, _ = next(iter(loader))
    models: list[TargetClassifier] = [
        MajorityClassBaseline("majority", CLASSES),
        NeuralTargetClassifier("cnn", CLASSES, {"type": "small_cnn"}, {"epochs": 1, "learning_rate": 1e-3,
                               "weight_decay": 0.0, "verbose": False}, checkpoint_path=tmp_path / "c.pt",
                               input_size=32),
    ]
    for model in models:  # the same calls, whatever the class
        model.fit(loader, loader)
        probabilities = model.predict_proba(images)
        assert probabilities.shape == (images.shape[0], 2)
        assert torch.allclose(probabilities.sum(dim=1), torch.ones(images.shape[0]))
        assert model.predict(images).shape == (images.shape[0],)
        model.save(tmp_path / f"{model.name}.pt")
    assert models[0].predict(images).eq(1).all()  # 'drone' is the majority class


def test_saved_network_gives_the_same_predictions(tmp_path):
    network = SmallDroneBirdCNN()
    model = NeuralTargetClassifier("cnn", CLASSES, {"type": "small_cnn"}, network=network, input_size=32)
    images = torch.randn(3, 3, 32, 32)
    model.save(tmp_path / "m.pt")
    loaded = NeuralTargetClassifier.load(tmp_path / "m.pt")
    assert torch.allclose(model.predict_proba(images), loaded.predict_proba(images), atol=1e-6)


def test_gradcam_heat_maps_have_input_size_and_range():
    model = NeuralTargetClassifier("resnet", CLASSES, {"type": "resnet18", "pretrained": False},
                                   network=ResNet18DroneBird(pretrained=False), input_size=64)
    heat_maps = model.explain(torch.randn(2, 3, 64, 64))
    assert heat_maps.shape == (2, 64, 64)
    assert heat_maps.min() >= 0 and heat_maps.max() <= 1 + 1e-6


def test_goal_check_leaves_out_sizes_with_too_few_crops():
    from dronebird.results import ResultTable
    rows = []
    for model, acc_small, acc_tiny in (("aug", 0.9, 0.5), ("plain", 0.7, 1.0)):
        for seed in (0, 1):
            rows += [{"model": model, "seed": seed, "test_set": "synthetic", "size": "16", "n": 600,
                      "accuracy": acc_small, "f1": acc_small},
                     {"model": model, "seed": seed, "test_set": "synthetic", "size": "full", "n": 600,
                      "accuracy": 0.98, "f1": 0.98},
                     {"model": model, "seed": seed, "test_set": "real", "size": "16-24", "n": 2,
                      "accuracy": acc_tiny, "f1": acc_tiny}]
    report = ResultTable(rows).goal_check("aug", "plain", ["16", "16-24"])["test_sets"]
    assert report["synthetic"]["small_gain_points"] == 20.0
    assert report["synthetic"]["hypothesis_supported"] is True
    assert report["real"]["sizes_left_out (crops)"] == {"16-24": 2}
    assert report["real"]["hypothesis_supported"].startswith("not tested")
