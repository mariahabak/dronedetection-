# Drone or Bird? A size-aware classifier for small flying targets

Mariah Habak (273074) · Master in AI, ESIB-USJ · Programming for AI and ML, 2026 · 

1. **Task:** an image crop of a flying object goes in, and **drone** or **bird** comes out.
2. **Question:** how far can the target shrink before the model fails? Real drones and birds are tiny in a surveillance frame.
3. **Twist (new method + new test):** a *distance augmentation* (downscale, blur, noise) at training time, and a **size curve** from full size down to 16 px.
4. **Fair test:** the test sets are shrunk with *different* recipes than the augmentation. There is also a set of objects that are **naturally small** in the original frames.
5. **Goal, written before the experiments:** at 16–24 px, the augmented ResNet-18 beats the plain ResNet-18 by **≥ 5 accuracy points** (mean of 3 seeds) and loses **≤ 1 point** at full size.

![Demo: a test drone shrunk to 16 px is still called a drone. At 12 px the plain ResNet-18 drops below 0.5 and the augmented one does not.](results/demo_screenshot.png)

## Install

```bash
python -m venv .venv && .venv\Scripts\activate        # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest -q                                     # 24 tests, ~15 s, no data needed
```

**Compute:** the main experiment ran on **Google Colab's free T4 GPU** (`notebooks/colab_run.ipynb` does every step below). The smoke run and the demo work on a laptop CPU.

## Run

**No dataset needed** for the tests and the demo: the two trained models are in the repository (`results/main/models/`), so after the install above you can go straight to `python -m demo.app --config configs/demo.json`.

**Dataset** (only to rerun the data preparation and the experiments, ~1.1 GB): download the zip in a browser from
[data.mendeley.com, direct link](https://data.mendeley.com/public-files/datasets/6ghdz52pd7/files/20ed32e1-7e9e-4177-a15d-87fae70770cf/file_downloaded)
(dataset page: doi:[10.17632/6ghdz52pd7.5](https://doi.org/10.17632/6ghdz52pd7.5)) and unzip it into `data/raw/extracted/`. The Colab notebook does this automatically.

```bash
# 1. data (once): the dataset unzipped into data/raw/extracted (see above)
python -m dronebird.prepare_data --config configs/data.json   # boxes, groups, near-duplicates, split, crops
python -m dronebird.plots        --config configs/data.json   # C2 plots -> results/data/
python -m dronebird.label_audit make --config configs/data.json   # 200 crops to check by hand

# 2. the main experiment: ONE command (4 models x 3 seeds, size curves, goal check)
python -m dronebird.run --config configs/main.json
python -m dronebird.run --config configs/smoke.json            # same pipeline on a small subset, 1 epoch

# 3. error analysis with Grad-CAM, and the demo
python -m dronebird.analyze --config configs/main.json
python -m demo.app --config configs/demo.json                  # open http://localhost:8000
```

A new experiment is a new JSON file in `configs/`. The code does not change.

## Results

Main experiment (`configs/main.json`): accuracy in %, mean ± std over 3 seeds, 600 balanced test crops per size, test scenes never seen in training. Full tables with macro-F1 are in `results/main/summary.md`.

**`bicubic_jpeg`** (bicubic downscale + JPEG quality 50)

| Model | full | 48 px | 32 px | 24 px | 16 px |
|---|---|---|---|---|---|
| majority | 50.0 | 50.0 | 50.0 | 50.0 | 50.0 |
| small_cnn | 86.7 ± 11.7 | 74.7 ± 14.2 | 62.3 ± 11.8 | 56.4 ± 7.9 | 52.4 ± 1.4 |
| resnet18_plain | 97.2 ± 0.5 | 89.7 ± 1.3 | 83.3 ± 1.9 | 77.8 ± 1.8 | 66.9 ± 1.9 |
| **resnet18_distance** | **98.1 ± 0.7** | **94.9 ± 1.9** | **91.9 ± 2.7** | **88.6 ± 3.8** | **84.2 ± 1.7** |

**`lanczos_shot_noise`** (Lanczos downscale + Poisson noise)

| Model | full | 48 px | 32 px | 24 px | 16 px |
|---|---|---|---|---|---|
| majority | 50.0 | 50.0 | 50.0 | 50.0 | 50.0 |
| small_cnn | 86.7 ± 11.7 | 64.1 ± 6.5 | 64.7 ± 9.0 | 59.8 ± 6.4 | 54.2 ± 3.2 |
| resnet18_plain | 97.2 ± 0.5 | 86.4 ± 1.5 | 80.6 ± 2.8 | 75.1 ± 5.0 | 65.5 ± 7.8 |
| **resnet18_distance** | **98.1 ± 0.7** | **93.7 ± 1.2** | **90.8 ± 2.0** | **88.3 ± 2.8** | **83.9 ± 4.9** |

![Size curves](results/main/figures/size_curve_accuracy.png)

**Goal check** (`results/main/goal_check.json`): the goal is **met on both test recipes**.

| Test recipe | Gain at 16–24 px | Change at full size | Goal met? |
|---|---|---|---|
| `bicubic_jpeg` | +14.0 points | +0.8 | yes |
| `lanczos_shot_noise` | +15.9 points | +0.8 | yes |
| real small objects | not tested (2 crops at 16–24 px) | – | – |

**Naturally small objects** (284 crops < 48 px, 95 % drones): the plain ResNet-18 scores 98.4 % accuracy / 92.0 macro-F1, and the augmented one scores 97.3 % / 87.9. This set is almost entirely 32–48 px and holds only 14 birds, so it cannot test the method. We report it as inconclusive (report, Section 4.2).

## Design

| Course topic | Where |
|---|---|
| Data structures | `annotations.py`: a dict `image_id → [Box]`. `scenes.py`: a dict `scene_id → [image_id]` (frames clustered by look, because the file names do not identify the video). `prepare_data.py` / `splitting.py`: **sets** check that no scene or duplicate cluster is in two splits. `evaluate.py` / `results.py`: one **dict** per result (model, size, seed, accuracy, F1). |
| OOP | `Augmentation` (abstract) → `DistanceAugment`, `SizeDegradation` → `BicubicJpegDegradation`, `LanczosShotNoiseDegradation`. `TargetClassifier` (abstract) → `MajorityClassBaseline`, `NeuralTargetClassifier`. Also `FlyingObjectCrops`, `CropStore`, `Trainer`, `SizeCurveEvaluator`, `ResultTable`, `GradCAM`. Attributes are private, and `main` only reads the JSON and calls `Experiment.run()`. |
| Tensors | Crops are cut by slicing (`crops.py`). `DistanceAugment` uses `F.interpolate`, `conv2d` blur and `randn_like` noise. Normalisation uses broadcasting (`transforms.py`). Grad-CAM is tensor ops (`gradcam.py`), and so are the metrics (`bincount` confusion matrix, `metrics.py`). |
| PyTorch | `SmallDroneBirdCNN` and `ResNet18DroneBird` are `nn.Module`s. The project has its own `Dataset` + `DataLoader`. The training loop (`zero_grad / backward / step`) checks validation every epoch and keeps the best checkpoint. Models are saved with `torch.save` and loaded in the demo. |

**Declared external parts:** `torchvision` provides ResNet-18 with ImageNet weights (`IMAGENET1K_V1`) and nothing else. The final layer, the training loop, the augmentation, the test degradations and Grad-CAM are our own. Grad-CAM follows Selvaraju et al., ICCV 2017. The demo is served with Python's standard `http.server`.

```
configs/      data.json, main.json, smoke.json, demo.json
dronebird/    the package (see the table above)
tests/        pytest: crops, augmentations, split/leaks, duplicates, metrics, interface, Grad-CAM, end-to-end
notebooks/    colab_run.ipynb - every step on a free GPU
demo/         app.py + index.html (upload, box, distance slider, Grad-CAM, size curve)
results/      data plots, tables, figures, error analysis
report/       report.pdf
```

## Licence

Code: MIT (see `LICENSE`). Data: CC BY 4.0, by its authors (see `DATASHEET.md`). The data is not included in this repository.
