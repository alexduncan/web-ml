# Roadmap Proposals and Status

This document preserves proposals from the former root README roadmap and records
which related capabilities are implemented now. A proposal marked future or
unimplemented is not an approved delivery commitment. The authoritative model
identifiers and statuses are in [Model Inventory](../public-api/models.md); current constraints
and existing APIs are in [Current Limitations](../public-api/current-limitations.md).

## Model evaluation and selection

- **Implemented:** Random Search and Hyperband; see
  [Hyperparameters and tuning support](../public-api/hyperparameters.md) and
  [Current Limitations](../public-api/current-limitations.md).
- **Implemented:** Nested cross-validation; see
  [Worker-Backed Training](worker-training.md).
- **Implemented:** Fixed-option `crossValidate`, optional full-data refit and
  shared out-of-sample diagnostics via `diagnoseModel`; see
  [Metrics](../public-api/metrics.md).
- **Implemented:** Bayesian correlated and corrected resampled t-tests for comparing two
  cross-validated models (`bayesianCorrelatedTTest`, `correctedResampledTTest`); see
  [Cross-validated model comparison](../public-api/model-comparison.md).
- **Implemented:** The currently exported and tuning metrics described in
  [Metrics](../public-api/metrics.md).
- **Implemented:** Optional held-out training reports, per-trial tuning reports,
  pooled and per-fold nested-CV reports, and multi-label LogisticRegression
  tuning and nested CV with seeded iterative stratification.
- **Implemented:** Model-specific opt-in live diagnostics, exact worker-built
  neighbour trees, stable chunked Naive Bayes and cooperative native SVM
  cancellation; see [Metrics](../public-api/metrics.md).
- **Implemented:** validation-based binary decision-threshold tuning through
  direct training-client tuning requests, `createTuner()` Random Search and
  Hyperband, and nested cross-validation. See
  [Hyperparameters and tuning support](../public-api/hyperparameters.md) for scorer, label,
  probability, and model constraints.

## Model and learning-task proposals

The former roadmap included Lasso regression, Random Forests, Gradient Boosting,
DBSCAN, Gaussian Mixture Models, t-SNE, UMAP, multi-armed bandits, tabular
Q-learning, and Deep Q-Networks. Those algorithms are not implemented in the
current public training API. The [model inventory](../public-api/models.md) also preserves
other future model ideas from the existing specification, including hierarchical
clustering, CNN/GRU/LSTM architectures, BERT, and GloVe.

These names are retained as historical proposals so contributors can distinguish
them from supported models. No objective, schedule, API, or product commitment
for them is established by their presence here.

## Numerical backend direction

The repository supports progressive, model-specific WebAssembly adoption where
numerical conformance, worker integration, hydration, packaging, and end-to-end
performance justify it. It does not commit to rewriting every TypeScript
provider. WebGPU was named in an earlier vision draft but remains unimplemented
and exploratory; evaluate it against end-to-end workload evidence before
proposing a backend. See [Numerical Computing Core](numerical-computing-core.md).

Partitioned classifier evaluation, same-split baselines, stratified holdout validation and standalone ROC, precision-recall, calibration, confusion-matrix and threshold curves are implemented as described in [Metrics](../public-api/metrics.md).
