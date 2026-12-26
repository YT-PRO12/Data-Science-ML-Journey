# Probability calibration diagnostics

`06-Machine Learning/calibration_metrics.py` computes held-out reliability
diagnostics for binary classifiers without fitting or changing the model.

It reports:

- **Brier score:** the mean squared error between predicted probabilities and
  binary outcomes. Lower is better.
- **Expected calibration error (ECE):** the sample-weighted absolute difference
  between mean confidence and observed positive frequency across equal-width
  probability bins. Lower is better, but the value depends on the binning rule.
- **Reliability-bin data:** counts, mean predicted probability, observed event
  frequency, and absolute gap. Empty bins remain present with null statistics.

The final bin includes probability 1.0. The implementation validates binary
labels, finite probabilities in [0, 1], and a bounded integer bin count.

Calibration is different from discrimination: a model can rank examples well
and still produce overconfident probabilities. Use a held-out set, compare
models on the same split, report the bin count, and do not tune the model on the
final test set. ECE is a descriptive summary, not a substitute for inspecting
the reliability diagram or considering uncertainty in small bins.

Run the offline regression suite with:

```bash
python -m unittest discover -s "06-Machine Learning/tests" -p "test_*.py" -v
```
