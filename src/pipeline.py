"""
Cell Segmentation & Morphological Analysis Pipeline
====================================================

Pipeline: raw microscopy image -> preprocessing -> segmentation
          -> connected component labeling -> per-cell morphology
          & intensity measurements -> CSV + visual QC outputs.

Dataset:
    scikit-image's bundled `immunohistochemistry` sample image
    (512x512 RGB, hematoxylin/DAB-stained tissue section showing
    cell nuclei). Ships with the skimage package itself, so the
    pipeline runs fully offline / reproducibly. Swap in any other
    image (fluorescence, brightfield, EM, etc.) by changing
    `load_image()` -- the rest of the pipeline is dataset-agnostic
    as long as you hand it a 2D intensity image.

Usage:
    python pipeline.py
    python pipeline.py --bbbc038-dir data/bbbc038/stage1_train --max-images 10
"""

import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from skimage import data, color, filters, io, morphology, measure, segmentation, util
from skimage.feature import peak_local_max
from scipy import ndimage as ndi

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------
def load_image():
    """Load the sample IHC image and isolate the hematoxylin (nuclei) channel."""
    rgb = data.immunohistochemistry()

    # Color deconvolution: separate stains (Hematoxylin / DAB / Eosin-like)
    # so we get a clean, single-channel "nuclei" image instead of just
    # grayscale-averaging the RGB (which mixes stains together).
    hed = color.rgb2hed(rgb)
    nuclei_channel = hed[:, :, 0]  # Hematoxylin channel -> stains nuclei

    # Rescale to 0-1 for consistent downstream thresholding
    nuclei_channel = (nuclei_channel - nuclei_channel.min()) / (
        nuclei_channel.max() - nuclei_channel.min()
    )
    return rgb, nuclei_channel


# ---------------------------------------------------------------------
# 2. Preprocessing
# ---------------------------------------------------------------------
def preprocess(img):
    """Denoise + contrast-normalize before segmentation."""
    denoised = filters.gaussian(img, sigma=1.0)
    return denoised


# ---------------------------------------------------------------------
# 3. Segmentation (Otsu threshold + marker-controlled watershed
#    to split touching/overlapping nuclei)
# ---------------------------------------------------------------------
def segment(
    img, foreground="bright", min_object_size=25, peak_min_distance=7,
    gaussian_sigma=0.0,
):
    """Segment bright or dark nuclei from a normalized intensity image."""
    if foreground not in {"bright", "dark"}:
        raise ValueError("foreground must be 'bright' or 'dark'")
    smoothed = filters.gaussian(img, sigma=gaussian_sigma) if gaussian_sigma else img
    working_img = smoothed if foreground == "bright" else 1 - smoothed
    thresh = filters.threshold_otsu(working_img)
    binary = working_img > thresh

    # Clean small noise objects / fill holes
    binary = morphology.remove_small_objects(binary, max_size=min_object_size)
    binary = morphology.remove_small_holes(binary, max_size=min_object_size)

    # Distance transform + local maxima -> markers for watershed.
    # This is what separates touching cells instead of merging them
    # into one blob, which plain thresholding + labeling cannot do.
    distance = ndi.distance_transform_edt(binary)
    coords = peak_local_max(distance, min_distance=peak_min_distance, labels=binary)
    mask = np.zeros(distance.shape, dtype=bool)
    mask[tuple(coords.T)] = True
    markers, _ = ndi.label(mask)

    labels = segmentation.watershed(-distance, markers, mask=binary)
    return binary, labels


def segment_auto_polarity(
    img, min_object_size=25, peak_min_distance=7, gaussian_sigma=0.0,
):
    """Choose the bright/dark candidate whose nuclei occupy less of the image.

    Individual nuclei are expected to be a minority of the field of view. This
    distinguishes bright fluorescence nuclei from dark histology nuclei without
    consulting annotations, while retaining a simple, inspectable heuristic.
    """
    bright = segment(
        img, foreground="bright", min_object_size=min_object_size,
        peak_min_distance=peak_min_distance, gaussian_sigma=gaussian_sigma,
    )
    dark = segment(
        img, foreground="dark", min_object_size=min_object_size,
        peak_min_distance=peak_min_distance, gaussian_sigma=gaussian_sigma,
    )
    if bright[0].mean() <= dark[0].mean():
        return *bright, "bright"
    return *dark, "dark"


# ---------------------------------------------------------------------
# 4. Morphological + intensity measurements per cell
# ---------------------------------------------------------------------
def measure_cells(labels, intensity_img):
    props = measure.regionprops_table(
        labels,
        intensity_image=intensity_img,
        properties=(
            "label",
            "area",
            "perimeter",
            "eccentricity",
            "major_axis_length",
            "minor_axis_length",
            "mean_intensity",
            "max_intensity",
            "centroid",
        ),
    )
    df = pd.DataFrame(props)

    # Derived features
    df["circularity"] = (4 * np.pi * df["area"]) / (df["perimeter"] ** 2 + 1e-9)
    df["aspect_ratio"] = df["major_axis_length"] / (df["minor_axis_length"] + 1e-9)

    df = df.rename(columns={"label": "cell_id"})
    cols = [
        "cell_id",
        "area",
        "perimeter",
        "circularity",
        "aspect_ratio",
        "eccentricity",
        "mean_intensity",
        "max_intensity",
        "centroid-0",
        "centroid-1",
    ]
    return df[cols]


def load_bbbc038_image(image_path):
    """Load one BBBC038 image as a normalized 2D intensity image."""
    image = io.imread(image_path)
    if image.ndim == 3:
        image = color.rgb2gray(image[..., :3])
    return util.img_as_float(image)


def labels_from_instance_masks(mask_dir):
    """Combine BBBC038's one-PNG-per-nucleus masks into one label image."""
    mask_paths = sorted(Path(mask_dir).glob("*.png"))
    if not mask_paths:
        raise FileNotFoundError(f"No PNG masks found in {mask_dir}")

    first_mask = io.imread(mask_paths[0]) > 0
    labels = np.zeros(first_mask.shape, dtype=np.int32)
    for label_id, path in enumerate(mask_paths, start=1):
        mask = io.imread(path) > 0
        if mask.shape != labels.shape:
            raise ValueError(f"Mask shape mismatch in {path}")
        if np.any(labels[mask]):
            raise ValueError(f"Overlapping instance masks in {mask_dir}")
        labels[mask] = label_id
    return labels


def instance_metrics(predicted, truth, iou_threshold=0.5):
    """Compute object-level precision/recall/F1 using one-to-one IoU matching."""
    pred_ids = np.unique(predicted)[1:]
    true_ids = np.unique(truth)[1:]
    if len(pred_ids) == 0 or len(true_ids) == 0:
        tp = 0
    else:
        # Build all pairwise intersections in one pass over pixels instead of
        # repeatedly constructing full-image boolean masks for every instance pair.
        n_truth = int(truth.max())
        intersections = np.bincount(
            (predicted.ravel() * (n_truth + 1) + truth.ravel()),
            minlength=(int(predicted.max()) + 1) * (n_truth + 1),
        ).reshape(int(predicted.max()) + 1, n_truth + 1)[1:, 1:]
        pred_areas = np.bincount(predicted.ravel())[1:][:, None]
        truth_areas = np.bincount(truth.ravel())[1:][None, :]
        overlaps = intersections / (pred_areas + truth_areas - intersections)
        # Greedy matching is sufficient here: labels are non-overlapping and this
        # benchmark score is intended as an interpretable baseline, not a leaderboard metric.
        matches = []
        for index in np.dstack(np.unravel_index(np.argsort(overlaps.ravel())[::-1], overlaps.shape))[0]:
            i, j = index
            if overlaps[i, j] < iou_threshold:
                break
            if i not in {x[0] for x in matches} and j not in {x[1] for x in matches}:
                matches.append((i, j))
        tp = len(matches)
    fp = len(pred_ids) - tp
    fn = len(true_ids) - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n_predicted": len(pred_ids), "n_ground_truth": len(true_ids),
        "true_positives": tp, "false_positives": fp, "false_negatives": fn,
        "precision_iou_50": precision, "recall_iou_50": recall,
        "f1_iou_50": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    }


# ---------------------------------------------------------------------
# 5. QC visualization
# ---------------------------------------------------------------------
def save_visual_qc(rgb, nuclei_channel, binary, labels, df):
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))

    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("1. Original image (IHC-stained tissue)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(nuclei_channel, cmap="gray")
    axes[0, 1].set_title("2. Preprocessed nuclei channel\n(color-deconvolved + denoised)")
    axes[0, 1].axis("off")

    axes[1, 0].imshow(binary, cmap="gray")
    axes[1, 0].set_title("3. Segmentation mask (Otsu + cleanup)")
    axes[1, 0].axis("off")

    overlay = color.label2rgb(labels, image=rgb, bg_label=0, alpha=0.4)
    axes[1, 1].imshow(overlay)
    axes[1, 1].set_title(f"4. Watershed labels, n={df.shape[0]} cells")
    axes[1, 1].axis("off")

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "pipeline_overview.png"), dpi=150)
    plt.close(fig)

    # Distribution plots for the extracted morphology features
    fig2, axes2 = plt.subplots(2, 2, figsize=(10, 8))
    feats = ["area", "circularity", "aspect_ratio", "mean_intensity"]
    titles = [
        "Cell area (px^2)",
        "Circularity (1.0 = perfect circle)",
        "Aspect ratio (elongation)",
        "Mean nuclear intensity",
    ]
    for ax, feat, title in zip(axes2.ravel(), feats, titles):
        ax.hist(df[feat], bins=20, color="steelblue", edgecolor="white")
        ax.set_title(title)
        ax.set_xlabel(feat)
        ax.set_ylabel("count")
    plt.tight_layout()
    fig2.savefig(os.path.join(OUT_DIR, "feature_distributions.png"), dpi=150)
    plt.close(fig2)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def run_sample_pipeline():
    """Run the original reproducible demonstration image."""
    rgb, nuclei_channel = load_image()
    pre = preprocess(nuclei_channel)
    binary, labels = segment(pre)
    df = measure_cells(labels, nuclei_channel)

    csv_path = os.path.join(OUT_DIR, "cell_measurements.csv")
    df.to_csv(csv_path, index=False)

    save_visual_qc(rgb, nuclei_channel, binary, labels, df)

    summary = {
        "n_cells_detected": int(df.shape[0]),
        "mean_area": float(df["area"].mean()),
        "median_area": float(df["area"].median()),
        "mean_circularity": float(df["circularity"].mean()),
        "mean_aspect_ratio": float(df["aspect_ratio"].mean()),
        "mean_intensity_avg": float(df["mean_intensity"].mean()),
    }
    print("=== Pipeline summary ===")
    for k, v in summary.items():
        print(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}")

    pd.Series(summary).to_csv(os.path.join(OUT_DIR, "summary_stats.csv"))
    print(f"\nSaved: {csv_path}")
    print(f"Saved: {os.path.join(OUT_DIR, 'pipeline_overview.png')}")
    print(f"Saved: {os.path.join(OUT_DIR, 'feature_distributions.png')}")
    print(f"Saved: {os.path.join(OUT_DIR, 'summary_stats.csv')}")


def run_bbbc038(dataset_dir, max_images=None):
    """Batch-process BBBC038 images and evaluate against its instance masks."""
    dataset_dir = Path(dataset_dir)
    image_paths = sorted(dataset_dir.glob("*/images/*.png"))
    if not image_paths:
        raise FileNotFoundError(
            f"No BBBC038 images found under {dataset_dir}. "
            "Expected <image_id>/images/<image_id>.png."
        )
    if max_images is not None:
        image_paths = image_paths[:max_images]

    measurements = []
    summaries = []
    manifest = []
    for position, image_path in enumerate(image_paths, start=1):
        image_id = image_path.parent.parent.name
        image = load_bbbc038_image(image_path)
        binary, labels, foreground_polarity = segment_auto_polarity(image)
        cells = measure_cells(labels, image)
        cells.insert(0, "image_id", image_id)
        cells.insert(1, "dataset", "BBBC038")
        cells.insert(2, "foreground_polarity", foreground_polarity)
        measurements.append(cells)

        truth = labels_from_instance_masks(image_path.parent.parent / "masks")
        metrics = instance_metrics(labels, truth)
        summaries.append({
            "image_id": image_id, "dataset": "BBBC038",
            "foreground_polarity": foreground_polarity, **metrics,
        })
        manifest.append({
            "image_id": image_id,
            "dataset": "BBBC038",
            "split": "stage1_train",
            "source_archive": "stage1_train.zip",
            "foreground_polarity": foreground_polarity,
            "image_path": image_path.relative_to(dataset_dir).as_posix(),
            "image_height_px": image.shape[0],
            "image_width_px": image.shape[1],
            "n_instance_masks": int(truth.max()),
        })
        print(f"[{position}/{len(image_paths)}] {image_id}: "
              f"{metrics['n_predicted']} predicted, {metrics['n_ground_truth']} truth, "
              f"F1@0.5={metrics['f1_iou_50']:.3f}")

    pd.concat(measurements, ignore_index=True).to_csv(
        os.path.join(OUT_DIR, "bbbc038_cell_measurements.csv"), index=False
    )
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(os.path.join(OUT_DIR, "bbbc038_image_metrics.csv"), index=False)
    pd.DataFrame(manifest).to_csv(os.path.join(OUT_DIR, "bbbc038_manifest.csv"), index=False)
    print(f"\nSaved: {os.path.join(OUT_DIR, 'bbbc038_cell_measurements.csv')}")
    print(f"Saved: {os.path.join(OUT_DIR, 'bbbc038_image_metrics.csv')}")
    print(f"Saved: {os.path.join(OUT_DIR, 'bbbc038_manifest.csv')}")
    print(f"Mean F1@0.5: {summary_df['f1_iou_50'].mean():.3f}")


def export_bbbc038_qc(dataset_dir, count=20):
    """Export source/prediction/truth comparisons for the lowest-F1 images.

    This reuses the saved full-benchmark metrics to select cases, then reruns
    only those selected images to create compact visual review figures.
    """
    dataset_dir = Path(dataset_dir)
    metrics_path = Path(OUT_DIR) / "bbbc038_image_metrics.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Missing {metrics_path}. Run the BBBC038 benchmark before exporting QC."
        )
    metrics = pd.read_csv(metrics_path).sort_values("f1_iou_50", kind="stable")
    selected = metrics.head(count).copy()
    qc_dir = Path(OUT_DIR) / "bbbc038_qc_low_f1"
    qc_dir.mkdir(exist_ok=True)
    selected.to_csv(qc_dir / "low_f1_ranking.csv", index=False)

    for rank, row in enumerate(selected.itertuples(index=False), start=1):
        image_id = row.image_id
        image_path = dataset_dir / image_id / "images" / f"{image_id}.png"
        if not image_path.exists():
            raise FileNotFoundError(f"Expected BBBC038 image not found: {image_path}")
        image = load_bbbc038_image(image_path)
        _, predicted = segment(image, foreground=row.foreground_polarity)
        truth = labels_from_instance_masks(image_path.parent.parent / "masks")

        comparison = color.gray2rgb(image)
        comparison = segmentation.mark_boundaries(
            comparison, truth, color=(0, 1, 0), mode="outer"
        )
        comparison = segmentation.mark_boundaries(
            comparison, predicted, color=(1, 0, 1), mode="outer"
        )
        fig, axes = plt.subplots(1, 4, figsize=(18, 5))
        axes[0].imshow(image, cmap="gray")
        axes[0].set_title("Source")
        axes[1].imshow(color.label2rgb(predicted, image=image, bg_label=0, alpha=0.45))
        axes[1].set_title(f"Prediction (n={row.n_predicted})")
        axes[2].imshow(color.label2rgb(truth, image=image, bg_label=0, alpha=0.45))
        axes[2].set_title(f"Ground truth (n={row.n_ground_truth})")
        axes[3].imshow(comparison)
        axes[3].set_title("Outlines: GT green, prediction magenta")
        for axis in axes:
            axis.axis("off")
        fig.suptitle(
            f"Rank {rank}: {image_id} | F1@IoU0.5={row.f1_iou_50:.3f} | "
            f"polarity={row.foreground_polarity}",
            y=0.98,
        )
        fig.tight_layout()
        fig.savefig(qc_dir / f"{rank:02d}_{image_id}_f1_{row.f1_iou_50:.3f}.png", dpi=150)
        plt.close(fig)

    print(f"Saved {len(selected)} QC figures: {qc_dir}")
    print(f"Saved: {qc_dir / 'low_f1_ranking.csv'}")


def analyze_bbbc038_qc(dataset_dir, count=20):
    """Classify likely failure modes for the lowest-F1 benchmark cases.

    The alternative-polarity F1 is an evaluation diagnostic only. It uses the
    supplied masks to determine whether the fixed inference-time polarity rule
    selected the worse candidate; annotations are never used during inference.
    """
    dataset_dir = Path(dataset_dir)
    metrics_path = Path(OUT_DIR) / "bbbc038_image_metrics.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Missing {metrics_path}. Run the BBBC038 benchmark before QC analysis."
        )
    selected = pd.read_csv(metrics_path).sort_values("f1_iou_50", kind="stable").head(count)
    records = []
    for row in selected.itertuples(index=False):
        image_id = row.image_id
        image_path = dataset_dir / image_id / "images" / f"{image_id}.png"
        image = load_bbbc038_image(image_path)
        truth = labels_from_instance_masks(image_path.parent.parent / "masks")
        alternative_polarity = "dark" if row.foreground_polarity == "bright" else "bright"
        _, alternative_labels = segment(image, foreground=alternative_polarity)
        alternative = instance_metrics(alternative_labels, truth)

        if alternative["f1_iou_50"] >= row.f1_iou_50 + 0.15:
            failure_mode = "polarity_selection"
        elif row.n_predicted >= 1.3 * row.n_ground_truth:
            failure_mode = "over_segmentation"
        elif row.n_predicted <= 0.7 * row.n_ground_truth:
            failure_mode = "under_segmentation_or_missed_nuclei"
        else:
            failure_mode = "boundary_or_detection_mismatch"
        records.append({
            "image_id": image_id,
            "selected_polarity": row.foreground_polarity,
            "selected_f1_iou_50": row.f1_iou_50,
            "alternative_polarity": alternative_polarity,
            "alternative_f1_iou_50": alternative["f1_iou_50"],
            "f1_gain_from_alternative": alternative["f1_iou_50"] - row.f1_iou_50,
            "selected_n_predicted": row.n_predicted,
            "n_ground_truth": row.n_ground_truth,
            "alternative_n_predicted": alternative["n_predicted"],
            "failure_mode": failure_mode,
        })

    analysis = pd.DataFrame(records).sort_values("selected_f1_iou_50", kind="stable")
    qc_dir = Path(OUT_DIR) / "bbbc038_qc_low_f1"
    qc_dir.mkdir(exist_ok=True)
    analysis_path = qc_dir / "failure_mode_analysis.csv"
    analysis.to_csv(analysis_path, index=False)
    print(f"Saved: {analysis_path}")
    print("Failure modes:")
    print(analysis["failure_mode"].value_counts().to_string())


def summarize_instance_metrics(metrics):
    """Return macro and pooled instance metrics for a list of image results."""
    frame = pd.DataFrame(metrics)
    tp = frame["true_positives"].sum()
    fp = frame["false_positives"].sum()
    fn = frame["false_negatives"].sum()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "mean_f1_iou_50": frame["f1_iou_50"].mean(),
        "median_f1_iou_50": frame["f1_iou_50"].median(),
        "micro_precision_iou_50": precision,
        "micro_recall_iou_50": recall,
        "micro_f1_iou_50": 2 * precision * recall / (precision + recall)
        if precision + recall else 0.0,
        "mean_predicted_instances": frame["n_predicted"].mean(),
    }


def tune_bbbc038_watershed(dataset_dir, validation_images=30):
    """Evaluate a small, reproducible watershed grid on stratified images.

    Images are selected at evenly spaced F1 ranks from the completed baseline,
    retaining both easy and difficult modalities. The original settings are
    included as the reference row. This is a validation experiment only; its
    results do not overwrite the full-benchmark outputs.
    """
    dataset_dir = Path(dataset_dir)
    metrics_path = Path(OUT_DIR) / "bbbc038_image_metrics.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Missing {metrics_path}. Run the BBBC038 benchmark before tuning."
        )
    if validation_images < 2:
        raise ValueError("validation_images must be at least 2")
    baseline = pd.read_csv(metrics_path).sort_values("f1_iou_50", kind="stable")
    selection_indices = np.unique(
        np.rint(np.linspace(0, len(baseline) - 1, validation_images)).astype(int)
    )
    selected = baseline.iloc[selection_indices].copy()
    settings = [
        (25, 7),  # completed-baseline setting
        (25, 9), (25, 11), (25, 13),
        (50, 7), (50, 9), (50, 11), (50, 13),
        (75, 7), (75, 9), (75, 11), (75, 13),
    ]
    cached_images = []
    for row in selected.itertuples(index=False):
        image_id = row.image_id
        image_path = dataset_dir / image_id / "images" / f"{image_id}.png"
        cached_images.append((
            image_id,
            load_bbbc038_image(image_path),
            labels_from_instance_masks(image_path.parent.parent / "masks"),
        ))

    results = []
    for min_object_size, peak_min_distance in settings:
        per_image = []
        for image_id, image, truth in cached_images:
            _, labels, polarity = segment_auto_polarity(
                image,
                min_object_size=min_object_size,
                peak_min_distance=peak_min_distance,
            )
            per_image.append(instance_metrics(labels, truth))
        summary = summarize_instance_metrics(per_image)
        results.append({
            "min_object_size": min_object_size,
            "peak_min_distance": peak_min_distance,
            "validation_images": len(cached_images),
            **summary,
        })
        print(
            f"min_object_size={min_object_size}, peak_min_distance={peak_min_distance}: "
            f"mean F1={summary['mean_f1_iou_50']:.3f}, "
            f"micro F1={summary['micro_f1_iou_50']:.3f}"
        )

    tuning_dir = Path(OUT_DIR) / "bbbc038_tuning"
    tuning_dir.mkdir(exist_ok=True)
    result_frame = pd.DataFrame(results).sort_values(
        ["mean_f1_iou_50", "micro_f1_iou_50"], ascending=False, kind="stable"
    )
    result_path = tuning_dir / "watershed_grid_results.csv"
    selection_path = tuning_dir / "validation_image_selection.csv"
    result_frame.to_csv(result_path, index=False)
    selected.to_csv(selection_path, index=False)
    best = result_frame.iloc[0]
    print(f"Saved: {result_path}")
    print(f"Saved: {selection_path}")
    print(
        "Best setting: "
        f"min_object_size={int(best.min_object_size)}, "
        f"peak_min_distance={int(best.peak_min_distance)}, "
        f"mean F1={best.mean_f1_iou_50:.3f}"
    )


def tune_bbbc038_preprocessing(dataset_dir, validation_images=30):
    """Test Gaussian smoothing on the same F1-stratified tuning selection."""
    dataset_dir = Path(dataset_dir)
    tuning_dir = Path(OUT_DIR) / "bbbc038_tuning"
    selection_path = tuning_dir / "validation_image_selection.csv"
    metrics_path = Path(OUT_DIR) / "bbbc038_image_metrics.csv"
    if selection_path.exists():
        selected = pd.read_csv(selection_path)
    elif metrics_path.exists():
        baseline = pd.read_csv(metrics_path).sort_values("f1_iou_50", kind="stable")
        indices = np.unique(
            np.rint(np.linspace(0, len(baseline) - 1, validation_images)).astype(int)
        )
        selected = baseline.iloc[indices].copy()
        tuning_dir.mkdir(exist_ok=True)
        selected.to_csv(selection_path, index=False)
    else:
        raise FileNotFoundError(
            f"Missing {metrics_path}. Run the BBBC038 benchmark before tuning."
        )

    cached_images = []
    for row in selected.itertuples(index=False):
        image_id = row.image_id
        image_path = dataset_dir / image_id / "images" / f"{image_id}.png"
        cached_images.append((
            load_bbbc038_image(image_path),
            labels_from_instance_masks(image_path.parent.parent / "masks"),
        ))

    results = []
    for gaussian_sigma in (0.0, 0.5, 1.0, 1.5):
        per_image = []
        for image, truth in cached_images:
            _, labels, _ = segment_auto_polarity(image, gaussian_sigma=gaussian_sigma)
            per_image.append(instance_metrics(labels, truth))
        summary = summarize_instance_metrics(per_image)
        results.append({
            "gaussian_sigma": gaussian_sigma,
            "validation_images": len(cached_images),
            **summary,
        })
        print(
            f"gaussian_sigma={gaussian_sigma:.1f}: "
            f"mean F1={summary['mean_f1_iou_50']:.3f}, "
            f"micro F1={summary['micro_f1_iou_50']:.3f}"
        )

    result_frame = pd.DataFrame(results).sort_values(
        ["mean_f1_iou_50", "micro_f1_iou_50"], ascending=False, kind="stable"
    )
    result_path = tuning_dir / "preprocessing_grid_results.csv"
    result_frame.to_csv(result_path, index=False)
    best = result_frame.iloc[0]
    print(f"Saved: {result_path}")
    print(
        f"Best smoothing: gaussian_sigma={best.gaussian_sigma:.1f}, "
        f"mean F1={best.mean_f1_iou_50:.3f}"
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Cell segmentation and morphology pipeline")
    parser.add_argument(
        "--bbbc038-dir", type=Path,
        help="Path to extracted BBBC038 stage1_train directory; enables batch evaluation.",
    )
    parser.add_argument(
        "--max-images", type=int,
        help="Optional cap on BBBC038 images, useful for quick validation runs.",
    )
    parser.add_argument(
        "--export-qc", action="store_true",
        help="Export visual QC for the lowest-F1 BBBC038 images from saved metrics.",
    )
    parser.add_argument(
        "--qc-count", type=int, default=20,
        help="Number of lowest-F1 BBBC038 images to export with --export-qc (default: 20).",
    )
    parser.add_argument(
        "--analyze-qc", action="store_true",
        help="Diagnose failure modes for the lowest-F1 BBBC038 images using annotations.",
    )
    parser.add_argument(
        "--tune-watershed", action="store_true",
        help="Run a stratified BBBC038 watershed parameter sweep without overwriting baseline outputs.",
    )
    parser.add_argument(
        "--tuning-images", type=int, default=30,
        help="Number of F1-stratified images for --tune-watershed (default: 30).",
    )
    parser.add_argument(
        "--tune-preprocessing", action="store_true",
        help="Test Gaussian smoothing on the F1-stratified BBBC038 tuning images.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.bbbc038_dir:
        if args.export_qc:
            export_bbbc038_qc(args.bbbc038_dir, args.qc_count)
        elif args.analyze_qc:
            analyze_bbbc038_qc(args.bbbc038_dir, args.qc_count)
        elif args.tune_watershed:
            tune_bbbc038_watershed(args.bbbc038_dir, args.tuning_images)
        elif args.tune_preprocessing:
            tune_bbbc038_preprocessing(args.bbbc038_dir, args.tuning_images)
        else:
            run_bbbc038(args.bbbc038_dir, args.max_images)
    else:
        run_sample_pipeline()


if __name__ == "__main__":
    main()
