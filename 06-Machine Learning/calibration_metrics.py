"""Held-out probability calibration diagnostics for binary classifiers."""
from numbers import Integral

import numpy as np


def _validate_inputs(y_true, probabilities):
    labels = np.asarray(y_true)
    scores = np.asarray(probabilities, dtype=float)

    if labels.ndim != 1 or scores.ndim != 1 or labels.size == 0 or labels.size != scores.size:
        raise ValueError("Labels and probabilities must be non-empty one-dimensional arrays of equal length")
    if any(isinstance(value, (bool, np.bool_)) for value in labels.tolist()):
        raise ValueError("Boolean labels are not accepted; use explicit 0/1 labels")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Binary labels must contain only 0 and 1")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Probabilities must be finite values in [0, 1]")

    return labels.astype(np.int8, copy=False), scores


def probability_calibration(y_true, probabilities, *, n_bins=10):
    """Return Brier score, equal-width ECE, and per-bin reliability data.

    Empty bins are retained with null statistics so chart consumers do not
    silently shift bin positions. The final bin includes probability 1.0.
    This function reports diagnostics; it does not fit or alter a model.
    """
    if isinstance(n_bins, bool) or not isinstance(n_bins, Integral) or not 2 <= n_bins <= 100:
        raise ValueError("n_bins must be an integer in [2, 100]")

    labels, scores = _validate_inputs(y_true, probabilities)
    bin_ids = np.minimum((scores * n_bins).astype(np.int64), n_bins - 1)
    bins = []
    expected_calibration_error = 0.0

    for index in range(n_bins):
        selected = bin_ids == index
        count = int(np.sum(selected))
        lower = index / n_bins
        upper = (index + 1) / n_bins

        if count == 0:
            bins.append({
                "lower_bound": lower,
                "upper_bound": upper,
                "count": 0,
                "mean_probability": None,
                "observed_frequency": None,
                "absolute_gap": None,
            })
            continue

        mean_probability = float(np.mean(scores[selected]))
        observed_frequency = float(np.mean(labels[selected]))
        absolute_gap = abs(mean_probability - observed_frequency)
        expected_calibration_error += (count / labels.size) * absolute_gap
        bins.append({
            "lower_bound": lower,
            "upper_bound": upper,
            "count": count,
            "mean_probability": mean_probability,
            "observed_frequency": observed_frequency,
            "absolute_gap": absolute_gap,
        })

    return {
        "sample_count": int(labels.size),
        "n_bins": int(n_bins),
        "brier_score": float(np.mean((scores - labels) ** 2)),
        "expected_calibration_error": float(expected_calibration_error),
        "binning": "equal_width; final bin includes probability 1.0",
        "bins": bins,
    }
