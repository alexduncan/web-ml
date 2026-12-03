# Specification Index

Specifications govern the intended behavior and implementation of `web-ml`.
Agents must read the project vision and this index before planning a task, then
read every applicable specification and its related references. If implementation
and specification disagree, record the discrepancy instead of silently treating
either as the intended behavior.

## Directory layout

| Directory                         | Audience and contents                                                                                                                                                                                                                     |
| --------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`public-api/`](public-api/)      | The consumer-facing contract: model inventory, options, metrics, limitations, timing semantics, and the machine-readable model catalogue. Published with the npm package (`package.json` `"files"`); downstream repositories may read it. |
| [`internals/`](internals/)        | Implementation requirements: worker orchestration, numerical backends, WebAssembly and LIBSVM build flow, dataset ingestion, test strategy, and roadmap proposals. Not published; not a contract for consumers.                           |
| [`plans/`](plans/README.md)       | Feature lifecycle plans (`stub` → `draft` → `ready-for-review` → `ready` → `implemented` → `archived`).                                                                                                                                   |
| [`requests/`](requests/README.md) | Capability requests from consumers, turned into plans or declined by `/create-plan`.                                                                                                                                                      |

[`VISION.md`](VISION.md) and [`ARCHITECTURE.md`](ARCHITECTURE.md) stay at the
root because they govern every subdirectory.

## Governing documents

- [Project Vision and Architectural Principles](VISION.md) — Project purpose,
  scope, durable principles, trade-off criteria, and unresolved future direction.
- [System Architecture](ARCHITECTURE.md) — Current component responsibilities,
  system-wide invariants, and the distinction between implemented architecture
  and planned evolution.

## Public API (`public-api/`)

- [Model inventory](public-api/models.md) — Implemented model identifiers and task
  families, plus future model ideas carried forward from the former root roadmap.
- [Package distribution](public-api/package-distribution.md) — Packed contents,
  relative layout, bundled-licence notices, `0.MINOR.PATCH` versioning and release
  tarball naming.
- [Machine-readable model specifications](public-api/model-specifications/README.md) —
  Versioned JSON documents, schema/index shapes, packaged documentation paths,
  validation boundary, and contributor update policy.
- [Hyperparameters](public-api/hyperparameters.md) — Current worker-path option
  types, defaults, accepted ranges, option semantics, and unsupported options for
  each estimator.
- [Tabular preprocessing](public-api/tabular-preprocessing.md) — Opt-in, fold-fitted tabular
  imputation, standardisation and one-hot encoding: raw packing, fit and apply rules, the
  fitted transformer and its portable state, result paths, failure modes and memory.
- [Pre-training dataset diagnostics](public-api/dataset-diagnostics.md) — Dataset summaries,
  missingness, correlation and VIF, dimensionality, class balance and findings before fitting.
- [Metrics](public-api/metrics.md) — Currently exported metrics, training progress
  values, tuning scores, nested-CV metrics, and distinctions from unimplemented
  metric proposals.
- [Current limitations](public-api/current-limitations.md) — Audited supported task
  shapes, numerical and API limitations, known defects, tuning constraints, and
  browser deployment requirements.
- [Stratified partition feasibility](public-api/stratified-partitions.md) —
  `checkStratifiedPartition`: pre-flight fold-count, class-capacity and holdout rules, issue
  codes, exact limits and the equivalence contract with the entry points.
- [Shared partition plans](public-api/partition-plans.md) — Seeded and caller-defined
  partitions, target binding, JSON and IndexedDB persistence, and paired scores.
- [Estimating training cost](public-api/training-cost.md) — `estimateTrainingCost`: scheduled fit
  count, budget-check and advisory memory, work cost and per-stage plan for `train`, `crossValidate`,
  `holdoutValidate`, tuning and nested requests, without reading rows.
- [Cross-validated model comparison](public-api/model-comparison.md) —
  `bayesianCorrelatedTTest` and `correctedResampledTTest`: paired per-partition score comparison with
  a region of practical equivalence or a p-value, validation, equations, accuracy and `baycomp`
  correspondence.
- [Training metrics and timing](public-api/timing.md) — public duration definitions.
- [Model inspection](public-api/model-inspection.md) — Decision tree structure, paths and
  importances; Naive Bayes priors and joint log-likelihood; logistic `decisionFunction`;
  `featureContributions`; MLP `validationFraction`, early stopping, best-weight restoration and `stopReason_`; `permutationImportance`.

## Internals (`internals/`)

- [Worker-Backed Training](internals/worker-training.md) — Public worker-only
  fitting contract, page/orchestrator/compute-worker boundaries, locking,
  scheduling, cancellation, model integration, tuning, nested cross-validation,
  and artifact requirements. Its "Public training contract" section describes
  consumer-visible behavior and is a candidate to split into `public-api/`.
- [Numerical Computing Core](internals/numerical-computing-core.md) — Internal
  numerical task/provider boundary, current algorithm kernels, correctness
  expectations, and backend migration guidance.
- [Model Backend Status](internals/model-backends.md) — Production backend for
  every implemented model ID, including remaining TypeScript paths and migration
  notes.
- [Dataset Provider Architecture](internals/dataset-provider.md) — Unified data
  ingestion, zero-copy batching, memory handling, and preprocessing pipelines.
- [SVM implementation and build](internals/svm.md) — LIBSVM 3.37 source/build flow,
  C ABI, native ownership, supported SVC/SVR API, worker behavior, and SVM change
  checklist. The legacy [`src/models/support-vector-machines/README.md`](../src/models/support-vector-machines/README.md) points here.
- [Roadmap proposals](internals/roadmap.md) — Status of evaluation capabilities and
  uncommitted proposals retained from the former README roadmap.
- [Classification metrics notes](internals/notes/classification-metrics.md) —
  Working matrix of classification metric availability per model.
- [Unit tests](internals/testing/unit-tests.md) — Dated assertion inventory, Bun
  integration harness, known test gaps, and current limits of repository-level
  verification.
- [Differential testing](internals/testing/differential-testing.md) — Optional,
  worker-backed numerical comparisons against pinned scikit-learn reference
  estimators.
- [Model evaluation](internals/testing/model-evaluation.md) — Four-layer protocol,
  evidence, reproducibility and timing boundaries.
- [Evaluation inventory](internals/testing/model-evaluation-inventory.md) — Model
  coverage, reference mappings and exclusions.
- [Test environment check](internals/testing/test-environment.md) — Read-only check of the
  test toolchain, Python environment, Chromium and tree state, with printed fix commands.

## Plans and records

Plans are listed only in the [plan index](plans/README.md); do not add plan entries here.

- [Plan index](plans/README.md) — Status table for `web-ml` implementation plans and the lifecycle used by the shared workflow. Shared workflow and CI plans live in `agent-workflow`.
- [Consumer requests](requests/README.md) — Inbox, active plan ownership and permanent decision receipts for completed requests.
- [Deferred work](plans/BACKLOG.md) — Confirmed improvements and their source evidence. The owning planning session promotes an item when an indexed plan takes responsibility.
- [Workflow records migration ledger](notes/workflow-records-migration.tsv) — Pinned source locations, classifications and evidence from the initial inventory.

## Finding specifications for a change

| Change area                                                                                            | Read these first                                                                                                                                                                                                                                                                                      |
| ------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Any repository task                                                                                    | [Vision](VISION.md), then this index and all linked requirements relevant to the task                                                                                                                                                                                                                 |
| Public API, model options, or supported algorithms                                                     | [Model inventory](public-api/models.md), [Hyperparameters](public-api/hyperparameters.md), [Current limitations](public-api/current-limitations.md), and [Metrics](public-api/metrics.md) when metrics are affected                                                                                   |
| Fitted-model inspection, contributions, tree structure, MLP validation loss, or permutation importance | [Model inspection](public-api/model-inspection.md), [Hyperparameters](public-api/hyperparameters.md), and [Current limitations](public-api/current-limitations.md)                                                                                                                                    |
| Model JSON metadata, catalogue, or published metadata assets                                           | [Machine-readable model specifications](public-api/model-specifications/README.md), [Model inventory](public-api/models.md), [Hyperparameters](public-api/hyperparameters.md), and [Metrics](public-api/metrics.md)                                                                                   |
| Training client, workers, orchestration, cancellation, tuning, or cross-validation                     | [System Architecture](ARCHITECTURE.md), [Worker-Backed Training](internals/worker-training.md), [Shared partition plans](public-api/partition-plans.md), [Estimating training cost](public-api/training-cost.md), [Unit Tests](internals/testing/unit-tests.md), and relevant API/algorithm documents |
| Numerical algorithm or TypeScript/WebAssembly backend                                                  | [Model Backend Status](internals/model-backends.md), [Numerical Computing Core](internals/numerical-computing-core.md), [Worker-Backed Training](internals/worker-training.md), and the affected model documents                                                                                      |
| SVC, SVR, LIBSVM, or native model state                                                                | [SVM implementation and build](internals/svm.md), [Worker-Backed Training](internals/worker-training.md), and [Hyperparameters](public-api/hyperparameters.md)                                                                                                                                        |
| Documentation or test changes                                                                          | This index, the affected specification(s), [Unit Tests](internals/testing/unit-tests.md), [Differential Testing](internals/testing/differential-testing.md), and [Test environment check](internals/testing/test-environment.md)                                                                      |
| Agent workflow, plans, or plan gates                                                                   | [Plan index](plans/README.md) and the repository [`AGENTS.md`](../AGENTS.md)                                                                                                                                                                                                                          |

## Related documentation outside this directory

- [Root README](../README.md) — User-facing installation, runtime requirements,
  examples, and public limitations.
- [Running the tests](../TESTING.md) — Overview of every test and evaluation
  command, with step-by-step macOS setup and run instructions.
- [Progress events guide](../user-guide/progress-events.md) — How applications
  consume training, tuning, and nested-CV events.
- [Instrumentation & Diagnostics guide](../user-guide/diagnostics.md) — How to
  monitor library status, memory, and global errors.
- [SVM source-directory pointer](../src/models/support-vector-machines/README.md) — Directs SVM contributors
  to the canonical specification.

Update this index whenever a specification is added, renamed, moved, or removed.
