"""
Drone or Bird? A size-aware classifier for small flying targets.
Author: Mariah Habak (273074) - Programming for AI and ML, ESIB-USJ, 2026.

Package layout
--------------
annotations   YOLO boxes -> dictionary {image_id: [Box, ...]}, frames grouped by source video
duplicates    near-duplicate frame finder (distances between downscaled images)
splitting     group-aware train / validation / test split (sets check for leaks)
crops         the fixed crop pipeline (square crop with margin, cut by slicing)
transforms    the shared input pipeline (resize to the network size + normalisation)
augment       Augmentation (abstract), DistanceAugment (training) and the test degradations
data          CropStore (crops stored as tensors) and the FlyingObjectCrops Dataset
models        TargetClassifier (abstract) and its implementations, the nn.Module networks
train         Trainer: own training loop with validation and best checkpoint
metrics       accuracy / F1 / confusion matrix with tensor operations
evaluate      SizeCurveEvaluator: accuracy and F1 at every target size
results       ResultTable: mean +- std over seeds, size curves, goal check
gradcam       Grad-CAM written with tensor operations
"""

CLASS_NAMES = ("bird", "drone")
