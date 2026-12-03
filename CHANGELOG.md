# Changelog

All notable changes to `web-ml` are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html). Before `1.0.0`, an increase in the MINOR version may include breaking changes.

Each release credits its contributors. Entries before `0.2.0` are not back-filled.

## [Unreleased]

## [0.4.0] - 2026-12-03

Contributors: Alex Duncan.

### Added

- Logistic regression supports joint softmax for single-label classification with three or more classes. Set `multiClass: 'multinomial'` with any existing solver to get class probabilities that sum to one.
- `estimateTrainingCost` reports scheduled fits, estimated peak memory, and relative work within a model family from request metadata. Tuning and nested cross-validation share the estimator's memory calculation for their budget checks.
- Evaluation can reuse seeded or caller-defined partition plans across fixed cross-validation, nested cross-validation, and holdout validation. Plans bind to targets and can be saved as JSON or in IndexedDB. `pairedPartitionScores` checks partition and scoring compatibility before aligning cross-validation scores for model comparison.
- `MLPClassifier` and `MLPRegressor` support validation-loss early stopping with configurable patience and best-weight restoration, L2 weight regularization through `alpha`, and a fitted `stopReason_`.
- Gaussian, Bernoulli, and Multinomial Naive Bayes expose `predictLogProba` and `unsupportedRows`, and accept `classPrior` records keyed by class label.
- Observable training queues report waiting and started events, including elapsed wait when a run starts. Evaluation and tuning expose queue updates through their event streams.

### Changed

- Training requests join the browser origin's shared queue in lock-request order. Queued and active requests are released when their page is destroyed.
- Nested cross-validation timing now includes request validation and data loading. The timing reference defines page and worker measurement intervals, and the dataset guide documents how reported row indices map to provider input, including concatenated datasets.
- Releases ship as GitHub Releases tarballs with SHA-256 checksums. Added `bun run release`, tag-triggered publishing, Linux CI, and public contribution and security reporting guidance.

### Fixed

- Decision-tree and MLP `predict` and `predictProba`, and `evaluateRegression`, no longer throw `Expected an NDArray` in the built browser package. These paths include holdout and cross-validation scoring. The bundles now contain one copy of `numpy-ts`, and the build checks that the built package predicts the same as source.
- Naive Bayes assigns exact zero probability to classes with zero prior in new fits and falls back to normalized class priors when all joint likelihoods are impossible. Bernoulli and Multinomial models preserve impossible log probabilities through JSON round trips. Refit older models to recover exact zeros where a prior was previously floored.
- Logistic regression handles rounding near convergence in L-BFGS line searches. Adam honors `fitIntercept: false` across target modes.
- Concurrent tuning trials share the matching worker pool. The search releases its pool on completion, failure, or cancellation. Worker kernels release temporary WebAssembly allocations and bound row-dependent workspace for MLP, k-means, and logistic regression.
- Compute-worker startup errors identify the attempted script and startup stage. Single-target OLS can fall back to JavaScript when the native solve cannot allocate.

## [0.3.0] - 2026-11-27

Contributors: Alex Duncan.

### Added

- Configurable tabular preprocessing, including datetime feature expansion.
- Decision-tree categorical splits, pruning, leaf budgets, and class weights.
- Pre-training dataset diagnostics that run in workers with cooperative cancellation.
- A balanced-accuracy metric and a shared scorer vocabulary for threshold objectives, fixed cross-validation scoring, and permutation scoring.
- Grouped permutation importance with keyed streams for grouped inspection.
- A read-only test-environment check (`bun run check:test-environment`) and a macOS testing guide.

### Changed

- Whole-repository formatting is now tracked and enforced with Prettier, dprint, and Zig.
- Workflow records and consumer-request intake moved to the shared records format.

## [0.2.0] - 2026-11-21

Contributors: Alex Duncan.

### Added

- Versioned package tarball releases (`bun run pack:release`) with checksums and verified contents.
- A rigorous model-evaluation framework: cross-validated model comparison, nested tuning with refit, classifier evaluation outputs, baselines and curves, and classifier model internals and explanations.
- Live training diagnostics and a fitted-model hook for holdout evaluation.
- Differential tests against scikit-learn for regressors and classifiers, including edge cases.

### Fixed

- Stratified partition feasibility checks and k-nearest-neighbours vote label identity.
