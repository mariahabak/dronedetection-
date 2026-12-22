# Drone or Bird? A size-aware classifier for small flying targets

**Mariah Habak (273074)** · Master in AI, ESIB-USJ · Programming for AI and ML, 2026 · Code: [github.com/mariahabak/dronedetection-](https://github.com/mariahabak/dronedetection-)

---

## Abstract

A surveillance camera often sees drones and birds as only a few pixels. We train image classifiers that tell a drone from a bird and measure how their accuracy falls as the object shrinks from full size to 16 px. Our method is a *distance augmentation* that shows the network shrunk, blurred and noisy copies of each object during training. To keep the test fair, the test crops are shrunk with two **different** recipes. With frames grouped into scenes so that no video is in both training and test, the augmented ResNet-18 reaches **84.2 %** accuracy at 16 px, against **66.9 %** for the same network without the augmentation (+17.3 points, mean of 3 seeds). It loses nothing at full size (98.1 % vs 97.2 %). Our pre-registered goal (≥ 5 points gained at 16–24 px, ≤ 1 point lost at full size) is met on both test recipes. On the few objects that are naturally small in the dataset, we see no benefit. That set is too small and unbalanced to test the method, so this part of the question stays open. On the way we found two problems in the public dataset: the label files call almost every bird a drone, and the file names do not identify the source video.

---

## 1. Introduction

**Problem.** Small drones are now cheap and common, and a camera that watches the sky has to tell them apart from birds, which are far more frequent. In a real surveillance frame both are often only a few pixels wide. Public drone-or-bird classifiers, however, are trained and tested on large, close-up objects, so their reported accuracy says little about the far-away targets that matter in practice.

**Subject and twist.** This project takes the course subject *Spot the drone* with its suggested twist, confusion with birds. Our own twist is a **new method** and a **new test**. The method is a training-time *distance augmentation* that shrinks, blurs and adds noise to each crop. The test is a **size curve** that measures accuracy as the object shrinks from full size to 16 px, using test degradations that differ from the augmentation.

**Similar projects.**

| Project | What it does | What we do differently |
|---|---|---|
| Drone vs Bird with Xception (GitHub, *eggstink/transfer-learning*) | Fine-tunes a pretrained Xception in Keras on the Kaggle drone-vs-bird images and reports one overall accuracy. | We measure what happens when targets get small, add our own augmentation for it, split by scene to avoid leaks, and compare with two baselines over 3 seeds. |
| WOSDETC Drone-vs-Bird Challenge (IEEE ICASSP), e.g. WRN-YOLO, 3rd place in 2025 | Research teams detect drones in full surveillance videos with large YOLO-style detectors and synthetic data. | We classify object crops with a laptop-sized model and focus on one question: how far can the target shrink before the classifier fails? |

**Question and goal.**

1. **Task:** an image crop of a flying object goes in; **drone** or **bird** comes out.
2. **Question:** how far can the target shrink before the classifier fails?
3. **Method:** a training-time *distance augmentation* (downscale, blur, noise), compared with the same network trained without it.
4. **Test:** a **size curve** from full size down to 16 px, built with two degradation recipes that differ from the training augmentation, plus the naturally small objects of the test videos.
5. **Goal, written before the experiments:** at 16–24 px the augmented ResNet-18 beats the plain ResNet-18 by **≥ 5 accuracy points** (mean of 3 seeds) and loses **≤ 1 point** at full size.

## 2. Data

**Source.** *Segmented Dataset Based on YOLOv7 for Drone vs. Bird Identification* (Srivastav et al., Mendeley Data, doi:10.17632/6ghdz52pd7.5, CC BY 4.0). We read 20,929 labelled frames of 640 × 640 px, exported with Roboflow, with 61,625 boxes: 36,793 drones and 24,832 birds. Full details are in `DATASHEET.md`. This is the dataset named in our proposal (Kaggle "Bird vs Drone", Shandilya et al.), but taken from the authors' own release on Mendeley Data, which states the licence clearly and gives a citable version.

### 2.1 Two problems in the dataset

**The label files call almost every bird a drone.** In `train/` and `valid/`, every box has class id 0 (*Drone*), including the boxes in bird frames. Only 89 of the 24,832 bird boxes carry the *Bird* id. Our first run used the label files: the training and validation sets then held one class only, and every model, the baseline included, scored exactly 50 % on the balanced test set. The file names do give the class (`DTR (12).jpg` = drone, `BTR (5).jpg` = bird), so we take the class from the file name. `summary.json` keeps the full comparison (`label_file_vs_file_name`).

**The file names do not identify the video.** A name like `DTR (4068).jpg` gives the class, the original folder and a number, but the numbers are shuffled. Two frames with consecutive numbers differ as much as two random frames: the median thumbnail distance is 0.29, against below 0.03 for frames of one video. A split by file name therefore puts frames of the same video in training and test.

**Author augmentations.** The dataset also contains frames edited by the authors: mosaics of four pictures, pasted black squares, colour shifts and noise.

### 2.2 Split without leaks

Frames of one video share the sky, the light and the camera, so we group frames by how they look:

1. Every full frame is described by an ImageNet ResNet-18 feature vector (512 values, cosine similarity).
2. The frames of each class are clustered with k-means into **12 scenes per class** (24 in total, 172 to 1,983 frames each). We use fewer scenes than the 42 videos on purpose: merging two similar videos is harmless, while cutting one video in two would leak it.
3. Near-duplicate frames of the same class (16 × 16 thumbnails within 0.03, flipped copies included) are merged into the same group: 95 clusters with 2,655 frames.
4. The resulting **16 groups** go whole to train / validation / test (70 / 15 / 15 %, fixed seed 42): 9 / 3 / 4 groups. The code checks that every split holds both classes and, with set intersections, that no scene and no duplicate cluster is in two splits.

We **measured** the separation instead of assuming it (Table 1). A training frame usually has a near-copy from its own video (similarity 0.98 in the top 10 %); a test frame never comes that close to the training set. Only 8.7 % of test frames are closer to the training set than a typical training frame is to its neighbours.

*Table 1. Cosine similarity of a frame to its most similar training frame.*

| | 10 % | median | 90 % |
|---|---|---|---|
| test frame → training set | 0.767 | 0.808 | 0.841 |
| training frame → other training frames (same-video reference) | 0.804 | 0.843 | 0.980 |

**Why this mattered.** Before the scene grouping, frames of each video were spread over all three splits. In that leaky run, the plain ResNet-18 scored 99.5 % at full size, against 97.2 % on the clean split, and the small CNN 96.6 % against 86.7 %. The leak inflated the scores, especially for the weaker model.

### 2.3 Crops

- Each object becomes a **square** crop, 1.3 × its longest side, cut by tensor slicing (replicate padding outside the frame) and stored at no more than 128 px.
- **Train / validation / test:** a balanced subset of objects ≥ 48 px: 1,400 / 300 / 300 crops per class.
- **Real small-target test set:** every object < 48 px in the test groups: **284 crops**. Only 2.8 % of all boxes are under 48 px, and this set is 95 % drones (270 drones, 14 birds) and mostly 32–48 px (276 crops).
- **Label check:** a hand check of 200 random crops found an error rate of **0.5 %**: 1 wrong label among the 197 crops that could be judged (3 crops were too unclear to judge; `results/label_check/`).

## 3. Method

### 3.1 Models

| Model | Description |
|---|---|
| `majority` | Baseline 1: always predicts the most frequent training class. |
| `small_cnn` | Baseline 2: our own CNN, trained from scratch: 4 blocks of (conv-BN-ReLU) × 2 + max-pool (32-64-128-256 channels), global average pooling, dropout 0.3, linear layer. |
| `resnet18_plain` | torchvision ResNet-18 with ImageNet weights, new final layer (dropout 0.2 + linear), no augmentation. |
| `resnet18_distance` | The same network and training, **plus the distance augmentation**. |

**Training** is the same for all networks: AdamW, cosine learning-rate schedule, cross-entropy, input 128 × 128 with ImageNet normalisation, batch 64. The small CNN trains for up to 20 epochs (lr 1e-3, early stopping after 6 epochs without improvement); the ResNets for up to 10 epochs (lr 3e-4, patience 4). Weight decay is 1e-4. We keep the epoch with the best validation accuracy, using validation loss to break ties. Every model is trained with **3 seeds** (0, 1, 2).

### 3.2 Distance augmentation (training)

With probability 0.5, each training crop is turned into a far-away view:

1. pick an object size uniformly in 12–64 px and **downscale** the crop to match (`F.interpolate`, area);
2. **blur** with a 5 × 5 Gaussian, σ ~ U(0.3, 1.0) (depthwise `conv2d`);
3. add **Gaussian noise**, std ~ U(0, 0.04) (`randn_like`).

The shared input pipeline then resizes the small image back to 128 × 128, as it does for every model and test set.

### 3.3 Test degradations (evaluation)

The test crops are shrunk so that the object measures 48, 32, 24 or 16 px, using two recipes that are **not** the training augmentation:

| Recipe | Downscale | Corruption |
|---|---|---|
| `bicubic_jpeg` | bicubic, antialiased | JPEG compression, quality 50 |
| `lanczos_shot_noise` | PIL Lanczos | Poisson (shot) noise, 60 photons at white |

Each degradation is seeded per sample, so every model sees exactly the same test images. We report accuracy and macro-F1 as the mean ± standard deviation over the 3 seeds.

### 3.4 Classes and how they work together

The code is the `dronebird` package; `main` only reads a JSON file and calls `Experiment.run()`.

- **Data.** `prepare_data.py` reads the boxes into a dict `image_id → [Box]`, groups frames into scenes (`scenes.py`), merges near-duplicates (`duplicates.py`) and splits whole groups (`splitting.py`). `CropMaker` cuts square crops by tensor slicing, `CropStore` saves them, and `FlyingObjectCrops` is the PyTorch `Dataset`.
- **Models.** The abstract class `TargetClassifier` defines `fit`, `predict_proba`, `explain` (a heat map, or none for the baseline) and `save`. `MajorityClassBaseline` and `NeuralTargetClassifier` implement it, and the second wraps either `SmallDroneBirdCNN` or `ResNet18DroneBird` (both `nn.Module`). The experiment code never asks which class it holds.
- **Augmentations.** The abstract class `Augmentation` has the training transform `DistanceAugment`. The abstract `SizeDegradation` has the two test recipes, `BicubicJpegDegradation` and `LanczosShotNoiseDegradation`, so a new recipe is one new class and one line of JSON.
- **Training and evaluation.** `Trainer` runs the loop (`zero_grad / backward / step`), checks validation after every epoch and keeps the best checkpoint. `SizeCurveEvaluator` runs every model on every size and recipe, `ResultTable` collects one dict per result and writes the tables, and `GradCAM` makes the heat maps for the error analysis and the demo.

Attributes are private, getters return copies, and 24 `pytest` tests cover the crops, augmentations, split checks, duplicates, metrics, the shared interface, Grad-CAM and an end-to-end run.

## 4. Results

*Table 2. Accuracy in % (mean ± std over 3 seeds), `bicubic_jpeg`, 600 test crops per size.*

| Model | full | 48 px | 32 px | 24 px | 16 px |
|---|---|---|---|---|---|
| majority | 50.0 | 50.0 | 50.0 | 50.0 | 50.0 |
| small_cnn | 86.7 ± 11.7 | 74.7 ± 14.2 | 62.3 ± 11.8 | 56.4 ± 7.9 | 52.4 ± 1.4 |
| resnet18_plain | 97.2 ± 0.5 | 89.7 ± 1.3 | 83.3 ± 1.9 | 77.8 ± 1.8 | 66.9 ± 1.9 |
| **resnet18_distance** | **98.1 ± 0.7** | **94.9 ± 1.9** | **91.9 ± 2.7** | **88.6 ± 3.8** | **84.2 ± 1.7** |

*Table 3. Accuracy in % (mean ± std over 3 seeds), `lanczos_shot_noise`, 600 test crops per size.*

| Model | full | 48 px | 32 px | 24 px | 16 px |
|---|---|---|---|---|---|
| majority | 50.0 | 50.0 | 50.0 | 50.0 | 50.0 |
| small_cnn | 86.7 ± 11.7 | 64.1 ± 6.5 | 64.7 ± 9.0 | 59.8 ± 6.4 | 54.2 ± 3.2 |
| resnet18_plain | 97.2 ± 0.5 | 86.4 ± 1.5 | 80.6 ± 2.8 | 75.1 ± 5.0 | 65.5 ± 7.8 |
| **resnet18_distance** | **98.1 ± 0.7** | **93.7 ± 1.2** | **90.8 ± 2.0** | **88.3 ± 2.8** | **83.9 ± 4.9** |

Macro-F1 follows accuracy closely on these balanced sets (full tables in `results/main/summary.md`).

![Size curves](../results/main/figures/size_curve_accuracy.png)

*Figure 1. Accuracy against object size. Left and middle: the two test recipes. The right panel (real small objects) has bins of 1 to 5 crops below 32 px and should not be read point by point (see 4.2).*

### 4.1 Goal check

| Test recipe | Gain at 16–24 px | Change at full size | Goal met? |
|---|---|---|---|
| `bicubic_jpeg` | **+14.0** points (+17.3 at 16 px, +10.8 at 24 px) | +0.8 | **yes** |
| `lanczos_shot_noise` | **+15.9** points (+18.4 at 16 px, +13.2 at 24 px) | +0.8 | **yes** |
| real small objects | not tested: 2 crops at 16–24 px | – | – |

The gain grows steadily as the object shrinks, on both recipes, and the augmentation costs nothing at full size. The augmented network is also the only one that stays far above chance at 16 px. The plain ResNet keeps two thirds of the crops right, and the small CNN is close to chance (52.4 %).

### 4.2 Naturally small objects

*Table 4. Real small objects (284 crops, 95 % drones), mean ± std over 3 seeds.*

| Model | Accuracy | Macro-F1 |
|---|---|---|
| majority | 95.1 | 48.7 |
| small_cnn | 77.2 ± 10.3 | 58.1 ± 8.1 |
| resnet18_plain | **98.4 ± 0.2** | **92.0 ± 0.9** |
| resnet18_distance | 97.3 ± 1.2 | 87.9 ± 4.9 |

On real small objects, the augmentation does **not** help: the plain network is slightly better. Because the set is unbalanced, accuracy says little here (the majority baseline already scores 95.1 %), and macro-F1 is the better measure. The set cannot answer our question for three reasons: almost all its objects are 32–48 px, not 16–24 px; it holds only 14 birds, so a 4-point F1 difference corresponds to about one bird crop; and the bins below 32 px contain 1 to 5 crops. We therefore report this result as **inconclusive**, not as evidence against the method.

## 5. A closer look: error analysis (Grad-CAM)

We looked at the ten most confident mistakes of each ResNet in three cases (full size, 16 px, real small), with Grad-CAM heat maps on the last convolutional block (`results/main/error_analysis/`).

- **At 16 px the models look at the object.** The heat is centred on the object in almost every mistake, so small-size errors come from lost detail, not from the background. One example: a **seagull seen from below** becomes a bright centre with four "arms" at 16 px, which looks like a quadcopter, and the augmented model calls it a drone with high confidence.
- **The authors' augmentations cause many errors.** In several mistakes, the heat falls on a pasted **black square** or on the border between **mosaic** tiles, not on the object. Colour-shifted crops also appear often among the mistakes (we did not count how often).
- **Some crops show no recognisable object** (a grey cloud, an almost black crop), so no classifier could get them right.
- **Large objects at the frame edge** give stretched stripes from the replicate padding of the crop pipeline.
- **Some full-size mistakes rely on the background**, for example a bird on a brown sky where the heat sits on the sky above it, but these are a minority.

## 6. Discussion

**What worked.** The distance augmentation is a small change (three tensor operations at training time), but it removes most of the accuracy lost at small sizes, and it costs nothing at full size. The gain holds on two test recipes it was never trained on, which suggests the network learned to read coarse shape rather than one particular kind of blur. Transfer learning mattered as much as the augmentation: the pretrained ResNet-18 is far stronger and far more stable than our small CNN trained from scratch. The most useful engineering step was to check the data before trusting the numbers: reading the label files against the file names, and measuring the split instead of assuming it.

**What did not work.** The first run used the label files and gave a one-class training set, so every model scored exactly 50 %. The first split by file name leaked videos into the test set and inflated the scores. We could not test the method on naturally small objects, because the dataset holds almost none at 16–24 px and only 14 small birds. The small CNN stayed unstable between seeds.

**Limitations.**

1. **Synthetic small objects.** The size curve shrinks large objects. The test recipes differ from the training augmentation, but real small targets (atmospheric blur, motion, sensor noise) may differ from both, and the real small objects we have cannot test the method (Section 4.2).
2. **Few test scenes.** The test set comes from 4 groups. The results depend partly on which scenes ended up in it, and the 3 training seeds do not measure that.
3. **Possible leak through mosaics.** A mosaic frame can hold tiles of several videos, so some leakage cannot be ruled out, although the leak report shows it is small.
4. **Unstable baseline.** The small CNN varies a lot between seeds (± 11.7 points at full size). One run stopped early at 73 % because its validation accuracy jumped from epoch to epoch.
5. **Labels from file names.** The class comes from the file name because the label files are wrong; the hand check of 200 crops finds 1 wrong label in 197 (0.5 %), so label noise is small but not zero.

**Ethics.** The project follows the course rules for defence and security subjects. It uses one public dataset under CC BY 4.0, with the source cited; we took no photos or videos ourselves; and the images contain no identifiable people. The work is limited to perception: it classifies crops that are already cut out and does not detect, track or act on anything. It is a student project and makes **no safety claim**. At 16 px the best model is still wrong on about one crop in six, and it has only been tested on synthetic small objects, so it must not be used to decide anything about a real aircraft or bird. A system like this could support airspace safety, for example near airports, but drone detection also has surveillance and military uses; such uses would need far stronger evidence and human oversight.

## 7. Conclusion

Training with a distance augmentation makes a drone-or-bird classifier much more robust to small targets: on unseen videos, accuracy at 16 px rises from 66.9 % to 84.2 % (bicubic + JPEG) and from 65.5 % to 83.9 % (Lanczos + shot noise), with no loss at full size. The goal set before the experiments is met on both test recipes. Whether the gain carries over to naturally small objects remains open: the dataset holds too few of them. A next step is a test set of genuinely distant drones and birds, recorded or annotated at 8–24 px.

The project also shows how much the evaluation depends on the data pipeline: wrong label files gave a one-class training set, and a split by file name inflated the scores. Grouping frames by scene and measuring the leak made the final numbers trustworthy.

## 8. Contributions

This is an individual project, approved by the instructor. Mariah Habak is responsible for every part of it: the proposal, the data preparation and leak-free split, the label check, the class design and code, the training and experiments on Google Colab, the error analysis, the demo, this report and the talk.

## Reproducibility

All code, configs, results and the demo are at [https://github.com/mariahabak/dronedetection-](https://github.com/mariahabak/dronedetection-). Everything runs from one JSON config per experiment (`configs/`), with fixed seeds. `notebooks/colab_run.ipynb` runs every step on a free Colab T4 GPU (data preparation about 13 min, main experiment about 15 min). The code has 24 `pytest` tests that run in about 15 s without the dataset.

**Declared external parts:** `torchvision` provides ResNet-18 with ImageNet weights (`IMAGENET1K_V1`), used for the classifier and for the scene features. The final layer, the training loop, the augmentation, the test degradations, the split and Grad-CAM are our own. Grad-CAM follows Selvaraju et al. (2017).

## References

- A. Srivastav, A. Shandilya, R. Datta, K. Yemets et al. *Segmented Dataset Based on YOLOv7 for Drone vs. Bird Identification for Deep and Machine Learning Algorithms*, version 5. Mendeley Data, 2023. doi:10.17632/6ghdz52pd7.5. Article: *Data in Brief* 50 (2023) 109355.
- K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition*. CVPR 2016.
- R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, D. Batra. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV 2017.
- eggstink. *transfer-learning*: drone vs bird classification with a fine-tuned Xception (Keras). GitHub repository.
- Drone-vs-Bird Detection Challenge, International Workshop on Small-Drone Surveillance, Detection and Counteraction Techniques (WOSDETC), IEEE ICASSP 2023; WRN-YOLO, 3rd place at the 8th WOSDETC challenge (2025).
