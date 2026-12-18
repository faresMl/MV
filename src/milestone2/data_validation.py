"""Dataset split and segmentation annotation utilities."""

import numpy as np


def validate_splits(train_names, val_names, test_names):

    # Convert each split into a list.
    train_names = list(train_names)
    val_names = list(val_names)
    test_names = list(test_names)

    # Convert the image names into sets.
    train = set(train_names)
    val = set(val_names)
    test = set(test_names)

    # Check for duplicate image names within each split.
    if len(train) != len(train_names):
        raise ValueError("Duplicate TRAIN image names.")

    if len(val) != len(val_names):
        raise ValueError("Duplicate VAL image names.")

    if len(test) != len(test_names):
        raise ValueError("Duplicate TEST image names.")

    # Check for image overlap between different splits.
    if train & val or train & test or val & test:
        raise ValueError("Dataset split overlap detected.")

    return {
        "train": len(train),
        "val": len(val),
        "test": len(test)
    }


def validate_trimap(mask):

    # Convert the trimap into a numerical array.
    mask = np.asarray(mask)

    # Require a non-empty two-dimensional trimap.
    if mask.ndim != 2 or mask.size == 0:
        raise ValueError("Invalid trimap dimensions.")

    # Verify the original Oxford-IIIT Pet trimap labels.
    if not np.isin(mask, [1, 2, 3]).all():
        raise ValueError("Unexpected trimap class values.")

    # Require at least one annotated pet pixel.
    return bool(np.any(mask == 1))


def semantic_target(mask):

    # Verify the original trimap.
    if not validate_trimap(mask):
        raise ValueError("Trimap contains no pet pixels.")

    # Map original labels 1, 2, 3 to labels 0, 1, 2.
    return np.asarray(mask, dtype=np.int64) - 1


def instance_target(mask):

    # Verify that the trimap contains a pet annotation.
    if not validate_trimap(mask):
        raise ValueError("Trimap contains no pet pixels.")

    # Retain pet pixels and exclude the border class.
    return (np.asarray(mask) == 1).astype(np.uint8)
