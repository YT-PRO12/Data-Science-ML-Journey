"""Validation-set threshold selection for imbalanced binary classifiers."""
import math
from numbers import Real

import numpy as np
from sklearn.metrics import precision_recall_curve


def _validate_labels_and_probabilities(y_true, probabilities, *, require_both_classes):
    labels = np.asarray(y_true)
    scores = np.asarray(probabilities, dtype=float)

    if labels.ndim != 1 or scores.ndim != 1 or labels.size != scores.size or labels.size == 0:
        raise ValueError("Labels and probabilities must be non-empty one-dimensional arrays of equal length")
    if any(isinstance(value, (bool, np.bool_)) for value in labels.tolist()):
        raise ValueError("Boolean labels are not accepted; use explicit 0/1 labels")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Binary labels must contain only 0 and 1")
    labels = labels.astype(np.int8, copy=False)

    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Probabilities must be finite values in [0, 1]")
    if require_both_classes and np.unique(labels).size != 2:
        raise ValueError("Threshold selection requires both validation classes")
    return labels, scores


def select_threshold(y_true, probabilities, *, min_recall=0.90, min_precision=None):
    """Choose a validation threshold maximizing F1 subject to metric floors.

    Tie-breaking prefers higher precision and then a higher threshold, which
    avoids needlessly increasing the number of positive predictions. The
    function accepts validation data only; callers must keep the final test
    set untouched until the threshold policy has been selected.
    """
    if isinstance(min_recall, bool) or not isinstance(min_recall, Real) or not math.isfinite(float(min_recall)):
        raise ValueError("min_recall must be a finite number")
    if not 0 <= float(min_recall) <= 1:
        raise ValueError("min_recall must be in [0, 1]")
    if min_precision is not None:
        if isinstance(min_precision, bool) or not isinstance(min_precision, Real) or not math.isfinite(float(min_precision)):
            raise ValueError("min_precision must be a finite number")
        if not 0 <= float(min_precision) <= 1:
            raise ValueError("min_precision must be in [0, 1]")

    labels, scores = _validate_labels_and_probabilities(
        y_true, probabilities, require_both_classes=True
    )
    precision, recall, thresholds = precision_recall_curve(labels, scores)

    candidates = []
    for index, threshold in enumerate(thresholds):
        p = float(precision[index])
        r = float(recall[index])
        if r + 1e-12 < float(min_recall):
            continue
        if min_precision is not None and p + 1e-12 < float(min_precision):
            continue
        f1 = 0.0 if p + r == 0 else 2 * p * r / (p + r)
        candidates.append((f1, p, float(threshold), r))

    if not candidates:
        raise ValueError("No validation threshold satisfies the requested precision/recall floors")

    best = max(candidates, key=lambda item: (item[0], item[1], item[2]))
    return {
        "threshold": best[2],
        "validation_precision": best[1],
        "validation_recall": best[3],
        "validation_f1": best[0],
        "selection_policy": "maximum F1 subject to supplied metric floors; ties prefer precision then higher threshold",
    }


def evaluate_threshold(y_true, probabilities, threshold):
    """Evaluate a fixed threshold on a separate holdout set."""
    if isinstance(threshold, bool) or not isinstance(threshold, Real) or not math.isfinite(float(threshold)):
        raise ValueError("threshold must be a finite number")
    if not 0 <= float(threshold) <= 1:
        raise ValueError("threshold must be in [0, 1]")

    labels, scores = _validate_labels_and_probabilities(
        y_true, probabilities, require_both_classes=False
    )
    predicted = scores >= float(threshold)
    positive = labels == 1
    negative = ~positive

    tp = int(np.sum(predicted & positive))
    fp = int(np.sum(predicted & negative))
    tn = int(np.sum(~predicted & negative))
    fn = int(np.sum(~predicted & positive))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "threshold": float(threshold),
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "support": int(labels.size),
    }
