# Reproducible notebook workflow

A notebook is an executable record of analysis. Its output is useful only when
another person can identify the input data, dependencies, execution order, and
evaluation assumptions.

## Before exploration

1. Create an isolated Python environment.
2. Record Python and package versions.
3. Record the dataset source, retrieval date, and file checksum when permitted.
4. Keep raw data read-only; write cleaned data to a separate location.
5. Avoid committing credentials, private records, or licensed data without
   distribution permission.

## During analysis

- Restart the kernel and run cells from top to bottom before publishing.
- Set random seeds for randomized splits and estimators where supported.
- Keep train, validation, and test sets separate.
- Fit scalers, imputers, encoders, feature selectors, and resampling only on
  training data; apply the fitted transformation to later splits.
- Compare a simple baseline before tuning a more complex model.
- Record class balance and per-class precision, recall, and F1, not accuracy
  alone.

## Results and limitations

Report the metric definition, decision threshold, split strategy, and sample
size. Distinguish notebook experiments from deployed systems. For health,
education, or other high-impact settings, document dataset bias, leakage risks,
missingness, and the limits of any prediction.

## Suggested final review

```text
[ ] Clean kernel run completed
[ ] Data source and version recorded
[ ] No secrets or private data committed
[ ] Preprocessing fitted only on training data
[ ] Baseline and evaluation metrics reported
[ ] Limitations and reproducibility steps documented
```
