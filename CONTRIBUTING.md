# Contributing to Data Science & Machine Learning Journey

This repository is a learning record built around notebooks, concepts, and small experiments. The goal is reproducible reasoning, not a collection of unexplained outputs.

## Notebook standards

- Give each notebook a clear learning objective and a short outline.
- Prefer relative paths and document where a dataset comes from, its version, license, and expected local location.
- Do not commit private, personal, or restricted datasets. Use small synthetic fixtures when a reproducible example is needed.
- Restart the kernel and run cells from top to bottom before marking a notebook as verified.
- Remove stale output, machine-specific paths, and accidental environment details when they obscure the lesson.
- Pin or record important dependency versions when behavior depends on them.

## ML experiment standards

Separate data before fitting preprocessing. Fit imputers, encoders, scalers, feature selection, and resampling only on training data. Keep a simple baseline, record the split strategy and random seed, and select metrics that reflect the task and class balance. Explain false positives and false negatives when the consequences differ.

Distinguish exploratory observations from statistically supported conclusions. Do not make causal claims from correlations or present a learning notebook as a clinically validated or production model.

## Workflow and review

Create a focused branch, use a descriptive conventional commit such as `docs(pandas): explain missing-value trade-offs` or `feat(ml): add stratified baseline comparison`, and use the PR template. Include the dataset provenance, environment, exact notebook/script checks, and limitations. Keep certification notes factual and link to verifiable evidence.