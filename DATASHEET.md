# DATASHEET — Drone or Bird?

Mariah Habak (273074) · Programming for AI and ML, ESIB-USJ

| | |
|---|---|
| **Source** | *Segmented Dataset Based on YOLOv7 for Drone vs. Bird Identification for Deep and Machine Learning Algorithms* (version 5), A. Srivastav, A. Shandilya, R. Datta, K. Yemets et al., Mendeley Data, doi:[10.17632/6ghdz52pd7.5](https://doi.org/10.17632/6ghdz52pd7.5). Article: *Data in Brief* 50 (2023) 109355. It holds about 20,925 frames of 640×640 px with YOLO labels, extracted from 42 Pexels videos of drones and birds and exported with Roboflow. |
| **Licence** | CC BY 4.0. Free to use and adapt with attribution, given above. There is no personal data, and the project took no photographs. |
| **What we read** | 20,929 labelled frames with 61,625 boxes: **36,793 drone** and **24,832 bird** boxes. |
| **Size (our subset)** | Balanced crops of objects ≥ 48 px: **train 1,400 + 1,400**, **validation 300 + 300**, **test 300 + 300** (drone + bird). **Real small-target test set:** every object < 48 px in the test groups, **284 crops (270 drone, 14 bird)**. |
| **Labelling** | The class of each box comes from the **file name** (`D…` = drone, `B…` = bird), not from the label files, which are wrong (see below). Each crop is cut from its box (see "Crop pipeline"). A hand check of 200 random crops (`python -m dronebird.label_audit`) gave an error rate of **0.5 %** (1 wrong label among the 197 crops that could be judged; 3 were too unclear to judge). |
| **Known limitations** | Most objects are large and close-up: only **2.8 %** of the boxes are under 48 px (1,644 drone, 84 bird), while real surveillance targets are tiny. That is why the project tests on shrunk crops. The naturally small objects are few, mostly 32–48 px, and 95 % drones, so they cannot test the method at 16–24 px. The authors augmented the frames (see below), so the dataset contains edited copies that do not look like camera footage. |

## Two problems in the original dataset, and what we did

**1. The label files call almost every bird a drone.** `data.yaml` declares `names: ['Drone', 'Bird']`, but in `train/` and `valid/` every box has class id 0 (*Drone*), including the boxes in bird frames. Comparing the label files with the file names:

| Folder | Label file → file name | Boxes |
|---|---|---|
| train | drone → drone | 35,227 |
| train | **drone → bird** | **23,710** |
| valid | drone → drone | 1,040 |
| valid | **drone → bird** | **742** |
| test | drone → drone | 526 |
| test | **drone → bird** | **291** |
| test | bird → bird | 89 |

Only 89 of 24,832 bird boxes carry the *Bird* id. Training on the label files gave a training set with a single class (every model then predicted "drone" for everything). We take the class from the file name instead (`label_source: "file_name"` in `configs/data.json`); `summary.json` keeps this table as `label_file_vs_file_name`.

**2. The file names do not identify the video.** A name like `DTR (4068).jpg` only says *drone*, *original train folder*, *number 4068*. The numbers are **shuffled**: two frames with consecutive numbers differ as much as two random frames (median thumbnail distance 0.29, against below 0.03 for frames of one video). So the video cannot be read from the name, and a split by file name puts frames of the same video in train and test.

**Author augmentations.** The frames include copies edited by the authors: **mosaics** of four pictures, pasted **black squares** (cutout), **colour shifts** and **noise**. The Grad-CAM error analysis shows that some model mistakes come from these artefacts.

## Split (made once, fixed seed 42, before any training)

- **Scenes instead of videos.** Every full frame is described by an ImageNet ResNet-18 feature vector (512 values). The frames of each class are clustered with k-means (cosine similarity) into **12 scenes per class, 24 in total** (172 to 1,983 frames each). There are fewer scenes than the 42 videos on purpose: merging two similar videos is harmless, but cutting one video in two would leak it into two splits.
- **Near-duplicates.** Two frames of the same class count as near-duplicates when their 16×16 colour thumbnails differ by a mean absolute value of 0.03 or less; a horizontally flipped copy also counts. We found **95 clusters with 2,655 frames**.
- Scenes and near-duplicate clusters are merged into **16 groups** (largest 7,064 frames). **Whole groups** go to train / validation / test (70 / 15 / 15 %): **9 / 3 / 4 groups**. Every split is checked to contain both classes, and set intersections check that no scene and no duplicate cluster is in two splits.
- **Leak report** (cosine similarity of frame features, `leak_report` in `summary.json`):

  | Distance measured | 10 % | median | 90 % |
  |---|---|---|---|
  | test frame → most similar training frame | 0.767 | 0.808 | 0.841 |
  | training frame → most similar *other* training frame (same-video reference) | 0.804 | 0.843 | 0.980 |

  A training frame usually has a near-copy from its own video (0.98 in the top 10 %); a test frame never gets that close to the training set. Only **8.7 %** of test frames are closer to the training set than a typical training frame is to its neighbours.
- **Remaining risk.** A mosaic frame can hold tiles of several videos, so a small leak through mosaics cannot be ruled out. The test set comes from only 4 groups, so the results depend partly on which scenes ended up there; the 3 training seeds do not measure that.
- The train / val / test crops are a balanced subset of objects **≥ 48 px**. The **real small-target test set** holds every object **< 48 px** from the *test* groups only.

## Crop pipeline (the same for every model)

1. Take the box's longest side L. Make a **square** window of side ⌈1.3·L⌉ (a 15 % margin on each side) centred on the box. A square keeps the aspect ratio.
2. Cut the window from the image tensor by **slicing**, `image[:, y0:y1, x0:x1]`. Any part outside the frame is filled by replicate padding, which shows as stretched stripes for large objects at the frame edge.
3. Store crops at their native size, capped at 128 px (antialiased downscale). Shapes: image `(3, 640, 640)` uint8 → crop `(3, s, s)` uint8 with s ≤ 128.
4. At training and test time: float in [0, 1] → (optional degradation) → `F.interpolate` bilinear, antialiased, to `(3, 128, 128)` → ImageNet normalisation by broadcasting.

## Plots

`results/data/`: `class_balance.png`, `object_sizes.png`, `samples.png`, `real_small_samples.png`, `size_ladder.png`.
