"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

Tests of the crop pipeline, the augmentation and the test degradations.
"""
import torch

from dronebird.annotations import Box
from dronebird.augment import BicubicJpegDegradation, DistanceAugment, LanczosShotNoiseDegradation, gaussian_kernel
from dronebird.crops import CropMaker, crop_side_for
from dronebird.seeding import make_generator
from dronebird.transforms import InputPipeline


def test_crop_is_square_with_margin_and_cut_by_slicing():
    image = torch.arange(3 * 100 * 200, dtype=torch.int64).remainder(256).to(torch.uint8).reshape(3, 100, 200)
    box = Box(label=1, x1=50, y1=30, x2=90, y2=50)  # 40 x 20 -> longest side 40
    crop = CropMaker(margin=0.15, max_side=128).cut(image, box)
    side = crop_side_for(40, 0.15)
    assert crop.shape == (3, side, side) and crop.dtype == torch.uint8
    x0, y0, _, _ = CropMaker(margin=0.15).window(box)
    assert torch.equal(crop, image[:, y0:y0 + side, x0:x0 + side])  # same pixels as plain slicing


def test_crop_outside_the_image_is_padded_with_edge_pixels():
    image = torch.full((3, 50, 50), 7, dtype=torch.uint8)
    crop = CropMaker(margin=0.15).cut(image, Box(0, 0, 0, 20, 20))  # box in the corner
    assert crop.shape[-1] == crop.shape[-2] == crop_side_for(20, 0.15)
    assert torch.all(crop == 7)


def test_large_crops_are_capped():
    image = torch.zeros((3, 640, 640), dtype=torch.uint8)
    crop = CropMaker(margin=0.15, max_side=128).cut(image, Box(0, 100, 100, 500, 400))
    assert crop.shape == (3, 128, 128)


def test_distance_augment_makes_a_small_image_in_range():
    torch.manual_seed(0)
    image = torch.rand(3, 128, 128)
    out = DistanceAugment(probability=1.0, min_object_px=16, max_object_px=16)(image)
    assert out.shape == (3, crop_side_for(16, 0.15), crop_side_for(16, 0.15))
    assert out.min() >= 0 and out.max() <= 1
    assert torch.equal(DistanceAugment(probability=0.0)(image), image)


def test_test_degradations_are_deterministic_and_differ_from_training():
    image = torch.rand(3, 128, 128, generator=make_generator(1))
    for degradation in (BicubicJpegDegradation(16), LanczosShotNoiseDegradation(16)):
        a = degradation(image, make_generator(5))
        b = degradation(image, make_generator(5))
        assert torch.equal(a, b)
        assert a.shape == (3, crop_side_for(16, 0.15), crop_side_for(16, 0.15))
        assert torch.equal(degradation.at_size(None)(image), image)  # full size = unchanged
    train = DistanceAugment(probability=1.0, min_object_px=16, max_object_px=16)(image, make_generator(5))
    test = BicubicJpegDegradation(16)(image, make_generator(5))
    assert not torch.allclose(train, test, atol=1e-3)


def test_pipeline_resizes_back_and_normalises_with_broadcasting():
    pipeline = InputPipeline(input_size=64)
    crop = torch.full((3, 20, 20), 255, dtype=torch.uint8)
    out = pipeline(crop)
    assert out.shape == (3, 64, 64)
    expected = (1.0 - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
    assert torch.allclose(out[:, 0, 0], expected, atol=1e-5)


def test_gaussian_kernel_sums_to_one():
    assert torch.isclose(gaussian_kernel(0.8).sum(), torch.tensor(1.0))
