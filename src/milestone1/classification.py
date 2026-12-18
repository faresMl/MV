"""NumPy nearest-neighbour classification."""

import numpy as np

def fit_standardizer(X_train):

    X_train = np.asarray(X_train, dtype=np.float64)

    mean = np.mean(X_train, axis=0)

    std = np.std(X_train, axis=0)

    # Identify constant feature columns
    constant_mask = np.all(
        X_train == X_train[0],
        axis=0
    )

    mean[constant_mask] = X_train[0, constant_mask]

    # Prevent division by zero
    safe_std = std.copy()

    safe_std[constant_mask | (std == 0)] = 1.0

    return mean, safe_std


def transform_standardizer(X, mean, std):

    X = np.asarray(X, dtype=np.float64)

    return (X - mean) / std


def squared_euclidean_distances(X_query, X_train):

    X_query = np.asarray(X_query, dtype=np.float64)

    X_train = np.asarray(X_train, dtype=np.float64)

    query_squared = np.sum(X_query ** 2, axis=1)

    train_squared = np.sum(X_train ** 2, axis=1)

    distances = (
        query_squared[:, None]
        + train_squared[None, :]
        - 2 * (X_query @ X_train.T)
    )

    # Correct small negative floating-point errors
    np.maximum(distances, 0, out=distances)

    return distances


def cosine_distances(X_query, X_train):

    X_query = np.asarray(X_query, dtype=np.float64)

    X_train = np.asarray(X_train, dtype=np.float64)

    # Calculate L2 norms
    query_norms = np.linalg.norm(
        X_query,
        axis=1
    )

    train_norms = np.linalg.norm(
        X_train,
        axis=1
    )

    # Calculate all pairwise dot products
    dot_products = X_query @ X_train.T

    # Calculate denominator for every image pair
    denominator = (
        query_norms[:, None]
        * train_norms[None, :]
    )

    # Calculate cosine similarity safely
    similarity = np.divide(
        dot_products,
        denominator,
        out=np.zeros_like(dot_products),
        where=denominator > 0
    )

    # Correct floating-point errors
    np.clip(similarity, -1, 1, out=similarity)

    # Convert similarity into distance
    distances = 1 - similarity

    return distances


def calculate_distances(X_query, X_train, metric):

    if metric == "euclidean":

        return squared_euclidean_distances(
            X_query,
            X_train
        )

    elif metric == "cosine":

        return cosine_distances(
            X_query,
            X_train
        )

    else:

        raise ValueError(
            f"Unsupported distance metric: {metric}"
        )


def predict_1nn(X_query, X_train, y_train):

    distances = squared_euclidean_distances(
        X_query,
        X_train
    )

    nearest_indices = np.argmin(
        distances,
        axis=1
    )

    predictions = y_train[nearest_indices]

    return predictions


def find_nearest_neighbors(distances, k):

    if not 1 <= k <= distances.shape[1]:

        raise ValueError("Invalid number of neighbors")

    sorted_indices = np.argsort(
        distances,
        axis=1,
        kind="stable"
    )

    nearest_indices = sorted_indices[:, :k]

    return nearest_indices.copy()


def majority_vote(neighbor_labels):

    classes, counts = np.unique(
        neighbor_labels,
        return_counts=True
    )

    maximum_votes = np.max(counts)

    winning_classes = classes[
        counts == maximum_votes
    ]

    # Return the nearest neighbor belonging
    # to one of the winning classes

    for label in neighbor_labels:

        if label in winning_classes:

            return label


def predict_from_neighbors(
    nearest_indices,
    y_train,
    k
):

    if not 1 <= k <= nearest_indices.shape[1]:

        raise ValueError("Invalid number of neighbors")

    neighbor_labels = y_train[
        nearest_indices[:, :k]
    ]

    predictions = np.empty(
        len(neighbor_labels),
        dtype=y_train.dtype
    )

    for i, labels in enumerate(neighbor_labels):

        predictions[i] = majority_vote(labels)

    return predictions


def predict_knn(
    X_query,
    X_train,
    y_train,
    k,
    metric
):

    distances = calculate_distances(
        X_query,
        X_train,
        metric
    )

    nearest_indices = find_nearest_neighbors(
        distances,
        k
    )

    predictions = predict_from_neighbors(
        nearest_indices,
        y_train,
        k
    )

    return predictions


def calculate_accuracy(y_true, y_pred):

    y_true = np.asarray(y_true)

    y_pred = np.asarray(y_pred)

    return float(np.mean(y_true == y_pred))


def calculate_confusion_matrix(
    y_true,
    y_pred,
    n_classes=37
):

    y_true = np.asarray(y_true)

    y_pred = np.asarray(y_pred)

    assert y_true.shape == y_pred.shape

    assert np.all(
        (y_true >= 1) & (y_true <= n_classes)
    )

    assert np.all(
        (y_pred >= 1) & (y_pred <= n_classes)
    )

    matrix = np.zeros(
        (n_classes, n_classes),
        dtype=np.int64
    )

    np.add.at(
        matrix,
        (y_true - 1, y_pred - 1),
        1
    )

    return matrix


def calculate_macro_f1(confusion_matrix):

    matrix = np.asarray(
        confusion_matrix,
        dtype=np.float64
    )

    true_positives = np.diag(matrix)

    false_positives = (
        matrix.sum(axis=0)
        - true_positives
    )

    false_negatives = (
        matrix.sum(axis=1)
        - true_positives
    )

    numerator = 2 * true_positives

    denominator = (
        2 * true_positives
        + false_positives
        + false_negatives
    )

    f1_per_class = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 0
    )

    macro_f1 = np.mean(f1_per_class)

    return float(macro_f1)


def evaluate_predictions(
    y_true,
    y_pred,
    n_classes=37
):

    matrix = calculate_confusion_matrix(
        y_true,
        y_pred,
        n_classes
    )

    accuracy = calculate_accuracy(
        y_true,
        y_pred
    )

    macro_f1 = calculate_macro_f1(matrix)

    assert matrix.sum() == len(y_true)

    assert np.isclose(
        accuracy,
        np.trace(matrix) / matrix.sum()
    )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "correct_predictions": int(
            np.trace(matrix)
        ),
        "total_predictions": len(y_true),
        "confusion_matrix": matrix
    }


