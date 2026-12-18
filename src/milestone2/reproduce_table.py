"""Reproduce semantic segmentation results from saved artifacts."""

import argparse
import re

from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import semantic_metrics


def normalize(name):

    # Normalize column names for robust matching.
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def find_column(frame, aliases):

    # Map normalized names to original column names.
    columns = {
        normalize(column): column
        for column in frame.columns
    }

    # Find the first matching column.
    for alias in aliases:

        if normalize(alias) in columns:
            return columns[normalize(alias)]

    raise KeyError(
        f"Missing columns: {aliases}. "
        f"Available: {list(frame.columns)}"
    )


def load_confusion_matrix(path, expected_pixels):

    # Support the original CSV storage formats.
    for header, index_col in [
        (0, 0),
        (0, None),
        (None, None)
    ]:

        try:

            matrix = pd.read_csv(
                path,
                header=header,
                index_col=index_col
            ).to_numpy(dtype=np.float64)

            if (
                matrix.shape == (3, 3)
                and np.isfinite(matrix).all()
                and (matrix >= 0).all()
                and np.equal(matrix, np.floor(matrix)).all()
                and matrix.sum() == expected_pixels
            ):

                return matrix.astype(np.int64)

        except (ValueError, TypeError):

            continue

    raise ValueError("Invalid saved confusion matrix.")


def reproduce_table(root):

    # Define the repository-relative result paths.
    results = Path(root) / "results" / "milestone2"

    semantic = results / "semantic_segmentation_corrected"

    reference = pd.read_csv(
        results / "final_comparison"
        / "required_tables"
        / "table_2_2_semantic_segmentation.csv"
    )

    # Define the original validation metric aliases.
    aliases = {
        "Validation Mean IoU": [
            "val_mean_iou", "val_miou",
            "val_mean_iou_pct", "val_miou_pct",
            "Validation Mean IoU", "VAL mIoU (%)"
        ],
        "Validation Pet IoU": [
            "val_pet_iou", "val_iou_pet",
            "val_pet_iou_pct", "val_iou_pet_pct",
            "Validation Pet IoU"
        ],
        "Validation Background IoU": [
            "val_background_iou", "val_iou_background",
            "val_background_iou_pct",
            "val_iou_background_pct",
            "Validation Background IoU"
        ],
        "Validation Border IoU": [
            "val_border_iou", "val_iou_border",
            "val_border_iou_pct", "val_iou_border_pct",
            "Validation Border IoU"
        ],
        "Validation Pixel Accuracy": [
            "val_pixel_accuracy", "val_pixel_acc",
            "val_pixel_accuracy_pct", "val_pixel_acc_pct",
            "Validation Pixel Accuracy"
        ]
    }

    # Retain historical configuration and timing information.
    reproduced = reference.copy()

    # Reconstruct the validation experiment records.
    for index, row in reference.iterrows():

        run = row["Run"]

        histories = sorted(
            semantic.rglob(f"*{run}*history*.csv")
        )

        if len(histories) != 1:
            raise ValueError(f"Invalid history count for {run}")

        history = pd.read_csv(histories[0])

        epoch_col = find_column(
            history, ["epoch", "epoch_number"]
        )

        miou_col = find_column(
            history, aliases["Validation Mean IoU"]
        )

        best = history.loc[history[miou_col].idxmax()]

        reproduced.loc[index, "Best Epoch"] = int(
            best[epoch_col]
        )

        reproduced.loc[index, "Epochs Completed"] = len(
            history
        )

        for metric, names in aliases.items():

            column = find_column(history, names)

            value = float(best[column])

            if history[column].max() <= 1:
                value *= 100

            reproduced.loc[index, metric] = value

    # Select the best validation experiment.
    best_index = reproduced["Validation Mean IoU"].idxmax()

    reproduced["Selected"] = (
        reproduced.index == best_index
    )

    # Load the original TEST confusion matrix.
    matrix = load_confusion_matrix(
        semantic / "final_evaluation"
        / "semantic_test_confusion_matrix.csv",
        expected_pixels=3662 * 256 * 256
    )

    # Independently calculate the TEST metrics.
    metrics = semantic_metrics(matrix)

    values = {
        "TEST Mean IoU (%)": metrics["mean_iou"] * 100,
        "TEST Pet IoU (%)": metrics["class_iou"][0] * 100,
        "TEST Background IoU (%)":
            metrics["class_iou"][1] * 100,
        "TEST Border IoU (%)":
            metrics["class_iou"][2] * 100,
        "TEST Pixel Accuracy (%)":
            metrics["pixel_accuracy"] * 100
    }

    # Assign TEST metrics only to the selected model.
    for column, value in values.items():

        reproduced[column] = np.nan
        reproduced.loc[best_index, column] = value

    # Verify the reconstructed validation and TEST values.
    numeric_columns = [
        "Best Epoch",
        "Epochs Completed",
        *aliases.keys(),
        *values.keys()
    ]

    for column in numeric_columns:

        tolerance = (
            0 if column in [
                "Best Epoch", "Epochs Completed"
            ] else 0.01
        )

        np.testing.assert_allclose(
            reproduced[column].to_numpy(dtype=float),
            reference[column].to_numpy(dtype=float),
            atol=tolerance,
            rtol=0,
            equal_nan=True
        )

    # Verify the original model selection.
    expected = reference["Selected"].astype(str).str.lower()

    actual = reproduced["Selected"].astype(str).str.lower()

    assert expected.equals(actual)

    return reproduced


if __name__ == "__main__":

    # Read the repository root and optional output path.
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd()
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None
    )

    args = parser.parse_args()

    # Reproduce the required results table.
    table = reproduce_table(args.root)

    print(table.to_string(index=False))

    # Save the reproduced table when requested.
    if args.output is not None:

        args.output.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        table.to_csv(args.output, index=False)

    print("TABLE 2.2 REPRODUCTION PASSED.")
