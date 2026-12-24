import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from skimage import io
from skimage.draw import disk

import pipeline


def nuclei_image(centers, radius=12, shape=(120, 120)):
    image = np.full(shape, 0.1)
    for center in centers:
        image[disk(center, radius, shape=shape)] = 0.9
    return image


def test_touching_nuclei_are_split():
    # Two overlapping discs: plain thresholding would see a single blob.
    _, labels = pipeline.segment(nuclei_image([(60, 45), (60, 65)]))
    assert labels.max() == 2


@pytest.mark.parametrize("invert, expected", [(False, "bright"), (True, "dark")])
def test_polarity_is_chosen_from_the_image(invert, expected):
    image = nuclei_image([(30, 30), (85, 85)])
    _, labels, polarity = pipeline.segment_auto_polarity(1 - image if invert else image)
    assert polarity == expected
    assert labels.max() == 2


def test_unknown_foreground_is_rejected():
    with pytest.raises(ValueError):
        pipeline.segment(nuclei_image([(60, 60)]), foreground="blue")


def test_round_nucleus_measures_as_round():
    image = nuclei_image([(60, 60)])
    _, labels = pipeline.segment(image)
    cell = pipeline.measure_cells(labels, image).iloc[0]
    assert cell["area"] == pytest.approx(np.pi * 12**2, rel=0.05)
    assert cell["aspect_ratio"] == pytest.approx(1, abs=0.05)
    assert cell["circularity"] > 0.85


def test_metrics_for_a_perfect_match():
    truth = np.zeros((20, 20), int)
    truth[2:8, 2:8], truth[12:18, 12:18] = 1, 2
    result = pipeline.instance_metrics(truth, truth)
    assert (result["true_positives"], result["f1_iou_50"]) == (2, 1.0)


def test_metrics_count_missed_and_extra_nuclei():
    truth = np.zeros((20, 20), int)
    truth[2:8, 2:8], truth[12:18, 12:18] = 1, 2
    predicted = np.zeros((20, 20), int)
    predicted[2:8, 2:8], predicted[0:2, 15:18] = 1, 2
    result = pipeline.instance_metrics(predicted, truth)
    assert (result["true_positives"], result["false_positives"], result["false_negatives"]) == (1, 1, 1)
    assert result["f1_iou_50"] == 0.5


def test_metrics_with_nothing_predicted():
    truth = np.zeros((10, 10), int)
    truth[2:8, 2:8] = 1
    assert pipeline.instance_metrics(np.zeros_like(truth), truth)["f1_iou_50"] == 0


def test_instance_masks_are_combined_and_overlaps_rejected(tmp_path):
    a, b = np.zeros((2, 10, 10), np.uint8)
    a[1:4, 1:4], b[6:9, 6:9] = 255, 255
    io.imsave(tmp_path / "a.png", a, check_contrast=False)
    io.imsave(tmp_path / "b.png", b, check_contrast=False)
    assert pipeline.labels_from_instance_masks(tmp_path).max() == 2

    io.imsave(tmp_path / "c.png", a, check_contrast=False)
    with pytest.raises(ValueError, match="Overlapping"):
        pipeline.labels_from_instance_masks(tmp_path)


def test_bundled_example_runs_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "OUT_DIR", str(tmp_path))
    pipeline.run_sample_pipeline()
    rows = (tmp_path / "cell_measurements.csv").read_text().splitlines()
    assert 300 < len(rows) - 1 < 340  # 321 nuclei with scikit-image 0.26
    assert (tmp_path / "pipeline_overview.png").exists()
