"""Classification and segmentation evaluation metrics."""

import numpy as np


def validate_confusion_matrix(matrix):

    # Convert the input into a numerical array.
    matrix = np.asarray(matrix, dtype=np.float64)

    # Verify the confusion matrix dimensions.
    if matrix.ndim != 2:
        raise ValueError("Expected a two-dimensional matrix.")

    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Expected a square confusion matrix.")

    # Verify the confusion matrix values.
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite confusion matrix values.")

    if (matrix < 0).any():
        raise ValueError("Negative confusion matrix values.")

    if not np.equal(matrix, np.floor(matrix)).all():
        raise ValueError("Expected integer pixel or sample counts.")

    if matrix.sum() == 0:
        raise ValueError("Empty confusion matrix.")

    return matrix


def classification_metrics(matrix):

    # Validate the classification confusion matrix.
    matrix = validate_confusion_matrix(matrix)

    # Retrieve correctly classified samples.
    tp = np.diag(matrix)

    # Calculate actual and predicted class counts.
    actual = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)

    # Calculate class-wise precision.
    precision = np.divide(
        tp,
        predicted,
        out=np.zeros_like(tp),
        where=predicted > 0
    )

    # Calculate class-wise recall.
    recall = np.divide(
        tp,
        actual,
        out=np.zeros_like(tp),
        where=actual > 0
    )

    # Calculate class-wise F1 scores.
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) > 0
    )

    # Return the classification metrics.
    return {
        "accuracy": float(tp.sum() / matrix.sum()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "correct_predictions": int(tp.sum()),
        "total_predictions": int(matrix.sum())
    }


def semantic_metrics(matrix):

    # Validate the segmentation confusion matrix.
    matrix = validate_confusion_matrix(matrix)

    # Calculate the class intersections.
    intersection = np.diag(matrix)

    # Calculate the class unions.
    union = (
        matrix.sum(axis=1)
        + matrix.sum(axis=0)
        - intersection
    )

    # Calculate IoU for classes with non-empty unions.
    iou = np.divide(
        intersection,
        union,
        out=np.full_like(intersection, np.nan),
        where=union > 0
    )

    # Return dataset-level segmentation metrics.
    return {
        "class_iou": iou,
        "mean_iou": float(np.nanmean(iou)),
        "pixel_accuracy": float(
            intersection.sum() / matrix.sum()
        )
    }


def binary_mask_iou(prediction, target):

    # Convert both masks to arrays.
    prediction = np.asarray(prediction)
    target = np.asarray(target)

    # Verify that both masks have identical dimensions.
    if prediction.shape != target.shape:
        raise ValueError("Mask dimensions do not match.")

    # Verify that the masks contain binary values.
    if not np.isin(prediction, [0, 1]).all():
        raise ValueError("Prediction mask is not binary.")

    if not np.isin(target, [0, 1]).all():
        raise ValueError("Target mask is not binary.")

    # Convert both masks to Boolean arrays.
    prediction = prediction.astype(bool)
    target = target.astype(bool)

    # Calculate the intersection and union.
    intersection = np.logical_and(
        prediction, target
    ).sum()

    union = np.logical_or(
        prediction, target
    ).sum()

    # Treat an empty union as undefined.
    if union == 0:
        return float("nan")

    return float(intersection / union)
