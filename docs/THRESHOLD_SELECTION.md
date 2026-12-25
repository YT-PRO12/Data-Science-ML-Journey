# Threshold selection without test-set leakage

A probability threshold converts a binary classifier score into a positive or
negative decision. Changing the threshold changes false positives and false
negatives; the default `0.5` is not automatically optimal for an imbalanced
task.

## Recommended split protocol

1. Split the data into training, validation, and final test partitions.
2. Fit preprocessing and the model using training data only.
3. Use validation labels and probabilities to choose a threshold that meets
   the project's precision/recall constraints.
4. Freeze the model and threshold.
5. Evaluate once on the untouched test partition and report the confusion
   matrix, precision, recall, specificity, and F1.

Do not repeatedly inspect the holdout test set while tuning the threshold.
Doing so leaks test information into model selection and makes the final
performance estimate optimistic.

## Example

From this directory:

```python
from threshold_selection import select_threshold, evaluate_threshold

selection = select_threshold(
    y_validation,
    validation_probabilities,
    min_recall=0.90,
    min_precision=0.50,
)
final_metrics = evaluate_threshold(
    y_test,
    test_probabilities,
    selection["threshold"],
)
print(selection)
print(final_metrics)
```

The selector maximizes validation F1 subject to optional metric floors. Ties
prefer higher precision and then a higher threshold. If the constraints cannot
be met, it raises an error instead of silently relaxing them.

This helper assumes a binary target encoded as 0/1 and calibrated probability
outputs in [0, 1]. It does not calibrate the model, choose a clinically or
operationally appropriate recall target, or establish fairness. Threshold
policy and false-positive/false-negative costs must be justified for the
application.
