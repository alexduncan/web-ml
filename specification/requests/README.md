# Consumer requests

<!-- request-intake-format: 2 -->

Consumers submit one new UTF-8 Markdown body per request to the ignored `specification/requests/.pending/` inbox in the registered primary `web-ml` checkout. Use the shared `create-plan/assets/upstream-request.md` template, a real date and lowercase kebab-case in `YYYY-MM-DD-<slug>.md`, and a create-only write. Place `<!-- request-body-format: 2 -->` on the first nonblank line after the title and label each requested outcome with a distinct `Q1`, `Q2`, and so on. Link the eventual decision at `specification/requests/receipts/<basename>` from the consumer plan. Unmarked submissions remain legacy.

Keep `main` checked out in the primary `web-ml` checkout throughout intake. A standalone `/create-plan` searches tracked open bodies first, then eligible inbox files by basename. For a named request it considers only that basename. The receiver decides against the [project vision](../VISION.md) and records a plan link or decline reason with `bun run plans:records request-decide`. A request describes a general library capability.

The v2 receipt is created with the first decision. It links to the body while active and to `archive/<basename>` after archival. Legacy requests retain their canonical URLs, which become compatibility receipts when the original bodies move. The [plan index](../plans/README.md) links to plans and verification records. The maintainer may remove the ignored original after confirming the landed decision.

After archival, the [backlog](../plans/BACKLOG.md) keeps stable source references for deferred outcomes.

## Open requests

- [Exact calibration bin outcome counts](2026-11-26-calibration-bin-outcome-counts.md)
- [Pairwise association between raw feature columns](2026-11-26-pairwise-feature-association.md)
- [Live validation run metrics](2026-11-25-live-validation-run-metrics.md)
- [Inspection output shapes and documentation](2026-11-23-15-inspection-output-shapes-documentation.md)

## Requests with active work

- [Model internals and explanations](2026-11-21-classifier-model-internals-and-explanations.md)
- [Nested tuning, fitted-model hooks and trial reports](2026-11-21-nested-tuning-trials-fitted-model-hook-and-robust-trial-reports.md)
- [Tuning trial training scores and absent-class reports](2026-11-23-02-tuning-trial-training-scores-and-absent-class-reports.md)
- [MLP early stopping and weight decay](2026-11-23-03-mlp-early-stopping-and-weight-decay.md)
- [Multinomial logistic regression](2026-11-23-07-multinomial-logistic-regression.md)
- [Cost-sensitive and subgroup metrics](2026-11-23-08-cost-sensitive-and-subgroup-metrics.md)
- [Training cost estimation](2026-11-23-09-training-cost-estimation.md)
- [Multiclass strategy wrappers](2026-11-23-12-multiclass-strategy-wrappers.md)
- [Queued training and worker inference](2026-11-23-13-queued-training-and-worker-prediction.md)

## Archived request receipts

- [Naive Bayes probability edge cases](2026-11-23-10-naive-bayes-probability-edge-cases.md)
- [Public contract clarifications](2026-11-23-14-public-contract-clarifications.md)
- [Long-running fitted-model hooks](receipts/2026-11-28-long-running-fitted-model-hooks.md)
- [Grouped permutation importance](receipts/2026-11-26-grouped-permutation-importance.md)
- [Balanced accuracy scorer vocabulary](2026-11-23-01-balanced-accuracy-scoring-everywhere.md)
- [Bayesian correlated t-test](2026-11-21-bayesian-correlated-t-test.md)
- [Classifier evaluation outputs, baselines and curves](2026-11-21-classifier-evaluation-outputs-baselines-and-curves.md)
- [Holdout fitted artefacts](2026-11-21-holdout-evaluation-fitted-artefacts.md)
- [SemVer package releases](2026-11-21-semver-package-tarball-releases.md)
- [Rigorous model evaluation](2026-11-21-web-ml-rigorous-evaluation-specification.md)
- [Configurable tabular preprocessing](2026-11-23-04-configurable-tabular-preprocessing.md)
- [Decision tree pruning and categorical splits](2026-11-23-05-decision-tree-pruning-and-categorical-splits.md)
- [Pre-training dataset diagnostics](2026-11-23-06-pre-training-dataset-diagnostics.md)
- [Datetime feature expansion](2026-11-23-11-datetime-feature-expansion.md)
