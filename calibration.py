import os
import numpy as np
import matplotlib.pyplot as plt


def reliability_diagram(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10):
    """
    Bin predictions by max predicted probability; for each bin, compute
    the empirical accuracy.

    Returns (bucket_centers, bucket_accuracies, bucket_counts), all of length n_bins.
    """
    probs = np.asarray(probs)
    y_true = np.asarray(y_true)

    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    correct = predictions == y_true

    edges = np.linspace(0, 1, n_bins + 1)

    bucket_centers = []
    bucket_accuracies = []
    bucket_counts = []

    for i in range(n_bins):
        left = edges[i]
        right = edges[i + 1]

        if i == n_bins - 1:
            in_bin = (confidences >= left) & (confidences <= right)
        else:
            in_bin = (confidences >= left) & (confidences < right)

        count = np.sum(in_bin)

        if count == 0:
            accuracy = 0.0
        else:
            accuracy = np.mean(correct[in_bin])

        center = (left + right) / 2

        bucket_centers.append(center)
        bucket_accuracies.append(float(accuracy))
        bucket_counts.append(int(count))

    return (
        np.array(bucket_centers),
        np.array(bucket_accuracies),
        np.array(bucket_counts)
    )


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """
    ECE = sum over bins of (bucket_count / N) * |bucket_accuracy - bucket_confidence|.
    """
    probs = np.asarray(probs)
    y_true = np.asarray(y_true)

    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    correct = predictions == y_true

    edges = np.linspace(0, 1, n_bins + 1)
    n = len(y_true)

    ece = 0.0

    for i in range(n_bins):
        left = edges[i]
        right = edges[i + 1]

        if i == n_bins - 1:
            in_bin = (confidences >= left) & (confidences <= right)
        else:
            in_bin = (confidences >= left) & (confidences < right)

        count = np.sum(in_bin)

        if count == 0:
            continue

        bucket_accuracy = np.mean(correct[in_bin])
        bucket_confidence = np.mean(confidences[in_bin])

        ece += (count / n) * abs(bucket_accuracy - bucket_confidence)

    return float(ece)


def plot_reliability(centers, accs, counts, output_path: str) -> None:
    """
    Save a matplotlib reliability diagram to output_path.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    plt.figure(figsize=(8, 6))

    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    plt.bar(
        centers,
        accs,
        width=0.08,
        alpha=0.7,
        edgecolor="black",
        label="Model accuracy"
    )

    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    plt.title("Reliability Diagram")
    plt.ylim(0, 1)
    plt.xlim(0, 1)
    plt.legend()
    plt.grid(True, alpha=0.3)

    for center, acc, count in zip(centers, accs, counts):
        if count > 0:
            plt.text(center, acc + 0.03, str(count), ha="center", fontsize=9)

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()