# Evaluating imbalanced classification

Accuracy can hide poor performance on a minority class. Choose metrics only
after defining the positive class and the cost of false positives versus false
negatives.

## Start with the confusion matrix

| | Predicted positive | Predicted negative |
| --- | --- | --- |
| Actual positive | True positive (TP) | False negative (FN) |
| Actual negative | False positive (FP) | True negative (TN) |

- **Precision** = TP / (TP + FP): among predicted positives, how many were
  correct?
- **Recall** = TP / (TP + FN): among actual positives, how many were found?
- **F1** = harmonic mean of precision and recall.
- **Specificity** = TN / (TN + FP): among actual negatives, how many were
  correctly rejected?
- **Balanced accuracy** = average of sensitivity and specificity.

Always report the positive label and the treatment of undefined denominators.
For multi-class tasks, state whether metrics are macro-, micro-, or
support-weighted.

## Thresholds and ranking

A probability threshold changes the precision/recall trade-off. Select a
threshold on validation data, not on the held-out test set. Precision-recall
curves and average precision are often informative when the positive class is
rare; ROC-AUC can still look strong while precision is low at practical
thresholds.

Probability calibration is a separate question from ranking quality. A model
that ranks examples well is not necessarily producing reliable probabilities.

## Experimental checklist

1. Split data before fitting transformations or selecting thresholds.
2. Use stratified splits for independent classification samples when suitable.
3. Fit imputers, scalers, encoders, feature selection, and resampling only on
   training data.
4. Compare against a simple majority-class or domain baseline.
5. Report confusion matrix, per-class precision/recall/F1, support, and the
   chosen threshold.
6. Record random seeds and the dataset snapshot.
7. Explain the consequences of false positives and false negatives.

Metrics are evidence about a test sample, not proof that a model is safe or
valid in a different population.
