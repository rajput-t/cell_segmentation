# Cell Segmentation & Morphological Analysis

[![tests](https://github.com/rajput-t/cell_segmentation/actions/workflows/tests.yml/badge.svg)](https://github.com/rajput-t/cell_segmentation/actions/workflows/tests.yml)

Finds cell nuclei in microscopy images, separates the ones that touch, measures
each one, and scores the result against 670 hand-annotated images. It uses
classical image processing only: no training and no GPU.

**Mean F1 of 0.746 on all 670 images** of the public
[BBBC038 / 2018 Data Science Bowl](https://bbbc.broadinstitute.org/BBBC038)
training set, where a nucleus counts as found if it overlaps the annotation by
at least half (IoU ≥ 0.5).

![Original tissue, nuclei channel, mask and separated nuclei](outputs/pipeline_overview.png)

## How it works

```text
Microscopy image
  -> one intensity channel (stain separation for the tissue example, grayscale for BBBC038)
  -> Otsu threshold and removal of small specks and holes
  -> distance transform + watershed, to split touching nuclei
  -> one label per nucleus
  -> size, shape and intensity measurements as CSV
  -> precision, recall and F1 when annotations are available
```

**Why watershed.** Thresholding alone merges nuclei that touch into one blob,
which spoils both the count and the size statistics. The distance transform
gives one peak per nucleus, and watershed grows a separate region from each peak.

**Bright or dark nuclei.** BBBC038 mixes images with bright nuclei on a dark
background and dark nuclei on a light one. The pipeline segments each image both
ways and keeps the version that covers less of the image, because nuclei usually
fill only a small part of the view. It never looks at the annotations to decide.

## Results

| BBBC038, 670 images, IoU ≥ 0.5 | Always bright | Bright or dark, chosen per image |
| --- | ---: | ---: |
| Mean F1 per image | 0.655 | **0.746** |

More detail on the second column:

| Metric | Result |
| --- | ---: |
| Median F1 per image | 0.808 |
| Precision, all nuclei pooled | 0.716 |
| Recall, all nuclei pooled | 0.664 |
| F1, all nuclei pooled | 0.689 |

### Where it fails

| Chosen polarity | Images | Mean F1 |
| --- | ---: | ---: |
| Bright nuclei | 548 | 0.801 |
| Dark nuclei | 122 | 0.498 |

The method is much weaker on images with dark nuclei. Of the 20 worst images, 15
are of this kind. In the example below, a single threshold picks up whole cells
instead of the small nuclei inside them, then splits them into pieces: 323
regions for 63 real nuclei.

![A failed image: source, prediction, annotation and outlines](docs/failure_example.png)

In only 2 of the 20 worst images would choosing the other polarity have helped
noticeably, so the threshold itself is the main limit, not the bright-or-dark
choice.

### Tuning that did not help

- **Watershed settings:** 12 combinations on 30 images. The original settings stayed best.
- **Light smoothing (`sigma=0.5`):** better on the 30 images (0.738 to 0.752), but
  slightly worse on all 670 (0.745 against 0.746), so it was dropped.

The 30 images come from the same 670 used for the final score, so there is no
separate test set. A fixed split should come before any further tuning.

## Run it

Python 3.12.

```bash
pip install -r requirements.txt
python src/pipeline.py
```

This needs no download. It uses a tissue image that ships with scikit-image,
finds 321 nuclei, and writes the measurements and the figure above to `outputs/`.
There are no annotations for this image, so that count is not checked.

### Benchmark

Download `stage1_train.zip` from the [BBBC038 page](https://bbbc.broadinstitute.org/BBBC038)
and extract it to `data/bbbc038/stage1_train/`.

```bash
# Quick check on 10 images
python src/pipeline.py --bbbc038-dir data/bbbc038/stage1_train --max-images 10

# All 670 images
python src/pipeline.py --bbbc038-dir data/bbbc038/stage1_train
```

Both commands overwrite the benchmark CSVs in `outputs/`. After a full run, add
one of these flags to the same command:

| Flag | What it does |
| --- | --- |
| `--export-qc` | Saves comparison figures for the lowest-scoring images |
| `--analyze-qc` | Labels the likely reason each of them failed |
| `--tune-watershed` | Repeats the watershed settings test |
| `--tune-preprocessing` | Repeats the smoothing test |

### Tests

```bash
pip install pytest
pytest
```

## Measurements per nucleus

| Field | Meaning |
| --- | --- |
| `area`, `perimeter` | Size in pixels |
| `circularity` | `4π·area / perimeter²`, 1.0 for a perfect circle |
| `aspect_ratio`, `eccentricity` | How elongated it is |
| `mean_intensity`, `max_intensity` | Brightness |
| `centroid-0`, `centroid-1` | Row and column position |

Benchmark runs also record the image ID and the chosen polarity.

## Layout

```text
src/pipeline.py                      the whole pipeline and its command line
tests/                               tests on small synthetic images
outputs/cell_measurements.csv        measurements for the tissue example
outputs/bbbc038_image_metrics.csv    score for each of the 670 images
outputs/bbbc038_manifest.csv         image sizes, polarity and annotation counts
outputs/bbbc038_qc_low_f1/           ranking and failure reasons for the 20 worst images
outputs/bbbc038_tuning/              results of the two tuning tests
```

## Next steps

1. Set aside a fixed test split.
2. Try local thresholding on the images with dark nuclei.
3. Compare with a trained model such as Cellpose or StarDist.

## Data credit

BBBC038 is from the [Broad Bioimage Benchmark Collection](https://bbbc.broadinstitute.org/BBBC038)
and is in the public domain (CC0). It is not included in this repo.

## License

MIT, see [LICENSE](LICENSE). The BBBC038 images are separate and in the public domain (CC0).
