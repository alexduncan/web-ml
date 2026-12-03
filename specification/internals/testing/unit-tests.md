# Unit Tests

This is an assertion inventory, not an architectural or implementation contract.
Read [Worker-Backed Training](../worker-training.md) for required worker integration
behavior, [Current Limitations](../../public-api/current-limitations.md) for known defects
that deserve regression coverage, and [Differential Testing](differential-testing.md)
for numerical comparisons against an independent reference implementation.

Updated on 21 November 2026 for live diagnostics, neighbour indexes, chunked
Naive Bayes and native SVM cancellation. This is an
assertion inventory, not an instrumented line/branch coverage report. Tests are
colocated with their implementation, except reusable dataset tests under `test/datasets`.

**Coverage terminology:** “Worker” means a test submits through the public client
and checks its hydrated result. “Internal” means it calls `fitInternal()` or the
internal PCA function directly. Internal tests cover kernels and inference but do
not prove the corresponding worker protocol, reduction, or hydration behavior.
“Smoke” means basic execution/type/shape/prediction checks, not full option parity
or a benchmark-quality guarantee.

The Bun preload installs SharedWorker/dedicated-orchestrator bridges, a nested
worker probe, and a Web Locks test double. These use the production orchestrator
runtime and real compute workers. IndexedDB tests use `fake-indexeddb`. This is
useful integration coverage, but does not constitute testing in actual browsers.

The plan implementation log records current full-suite, TypeScript, WASM and
package verification results. Passing Bun bridges does not prove browser parity.

Live-diagnostic tests cover typed request validation, throttled/coalesced events,
on/off fitted-state parity and finite metric availability. Neighbour tests compare
KD/Ball results with exhaustive search, check worker-certified pruning and
untrusted JSON/cache fallback, including recursive wrappers. Naive Bayes tests
cover stable chunk merges and prequential scores. Native SVM tests exercise poll
flags, entry/iteration/pair/calibration aborts, heap and handle cleanup, callback
failure, iteration-limit and missing-gap hooks, pair/fold counts and equal-starting
native RNG parity. These are Bun and native-WASM tests, not browser tests.

## All Classification Models

The following checks recur across classification models. There is no single
parameterized conformance suite that applies every check to every classifier;
the table records the actual coverage rather than implying uniform coverage.

- **Training and prediction:** all eight classifier families have internal or
  dedicated model tests, plus public worker fit/hydration/prediction coverage in
  the model suites or [training client suite](../../../src/training/training-client.test.ts).
- **Quality:** every classifier has a seeded Iris holdout accuracy check. Some use
  binary subsets/labels rather than all three classes, and several use internal
  fitting. Synthetic tests add separability, XOR, token-count, or binary-feature
  checks depending on the model.
- **Probabilities:** every classifier has at least one probability check, but
  bounds, normalization, class order, and binary/multiclass shapes are not tested
  uniformly. SVC tests enable `probability: true`.
- **Unfitted prediction:** covered for every classifier. Selected constructor
  errors, feature mismatches, and unsupported class counts are covered unevenly.
- **Persistence:** LogisticRegression checks in-memory `toJSON()`/`fromJSON()` and
  portable WASM state hydration. These tests do not perform a JSON text
  stringify/parse round-trip.

| Classifier             | Iris holdout fitting path                                                                      | Probability assertions                                                           | Model-suite validation                                                                            | Persistence assertions                        |
| ---------------------- | ---------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- | --------------------------------------------- |
| LogisticRegression     | Worker; binary Iris, one-vs-rest and multinomial multiclass, and multi-label indicator targets | Binary two-column rows; independent output matrix dimensions; sigmoid bounds     | Penalty/class-weight options, invalid targets, and unfitted prediction                            | Worker hydration and `toJSON()`/`fromJSON()`  |
| MLPClassifier          | Internal; three-class Iris, accuracy > 0.75                                                    | Multiclass shape/bounds/sums; worker binary one-output state and two-column sums | Invalid iterations/rate; unfitted prediction/probabilities; single class                          | Labels and one probability preserved          |
| DecisionTreeClassifier | Worker; three-class Iris, accuracy > 0.9                                                       | Shape, bounds, row sums                                                          | Depth/sample limits; unfitted/mismatched prediction; valid one-class stump                        | Labels preserved                              |
| KNeighborsClassifier   | Internal; three-class Iris, accuracy > 0.93                                                    | Three-class row sums and shape; typed-label worker votes in both weight modes    | Neighbor/power bounds; unfitted/mismatched prediction; too few training rows                      | Typed axis and cutoff via JSON text restore   |
| GaussianNB             | Internal; three-class Iris, accuracy > 0.9                                                     | Shape, bounds, row sums; worker zero-smoothing finiteness                        | Smoothing/prior length; unfitted/mismatched prediction; single class                              | Labels preserved                              |
| MultinomialNB          | Worker; three-class Iris, accuracy > 0.5                                                       | Smoothing probability ordering/normalization; zero-count finite outputs          | Alpha/prior length; negative features; unfitted/mismatched prediction                             | Labels preserved                              |
| BernoulliNB            | Worker; binary Iris, accuracy > 0.9                                                            | Shape, bounds, sums; worker unsmoothed event probabilities                       | Alpha/prior length; unfitted/mismatched prediction                                                | Labels preserved                              |
| SVC                    | Internal; setosa vs other, accuracy ≥ 0.95                                                     | Calibrated bounds/sums and preserved probability values on import                | Parameter errors; empty/ragged/mismatched/non-finite/single-class inputs; sample weights rejected | Labels and calibrated probabilities preserved |

Sources: [logistic](../../../src/models/linear/logistic-regression.test.ts),
[MLP](../../../src/models/neural-networks/mlp-classifier.test.ts),
[tree](../../../src/models/trees/decision-tree-classifier.test.ts),
[neighbors](../../../src/models/distance-based/k-neighbors-classifier.test.ts),
[Gaussian](../../../src/models/bayesian/gaussian-nb.test.ts),
[Multinomial](../../../src/models/bayesian/multinomial-nb.test.ts),
[Bernoulli](../../../src/models/bayesian/bernoulli-nb.test.ts),
[SVC](../../../src/models/support-vector-machines/support-vector-classifier.test.ts).

## All Regression Models

The following checks recur across regression models; as with classifiers, they
are not enforced through one common conformance suite.

- **Training and prediction:** all six regressors have public worker smoke
  coverage, alongside dedicated internal/worker algorithm tests.
- **Numerical fitting:** synthetic lines, quadratics, steps, and neighbor
  interpolation test expected behavior. Most numeric comparisons use tolerances,
  but some legacy tests assert exact floating-point R²/prediction equality.
- **Diabetes datasets:** all six use Diabetes data, but this does not mean every
  test asserts held-out quality. LinearRegression and MLPRegressor worker checks
  focus on shapes/finite outputs; SVR's dedicated Diabetes case fits and predicts
  the same 50 rows.
- **Persistence:** all six exercise in-memory reconstruction. LinearRegression's
  restored model check asserts output shape only; other round-trips compare
  prediction values. None tests actual JSON text persistence.
- **Validation:** unfitted/mismatched prediction and hyperparameter rejection are
  common but incomplete. Shared request validation tests cover selected algorithms,
  not every regression model and every invalid-input combination.

| Regressor             | Numerical/quality checks                                                                                                             | Diabetes check                                                                      | Validation and persistence limits                                                         |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| LinearRegression      | Internal line coefficients/intercept; worker OLS/SGD L2 parity and Adam with none/L2                                                 | Worker holdout shape/finite coefficient/input-form checks; no held-out R² threshold | Empty/mismatched training; internal NaN propagation; restored prediction shape only       |
| PolynomialRegression  | Internal quadratic and interaction-only fit/extrapolation; worker Adam none/L2 and L2 bias exemption                                 | Internal holdout R² > 0.35                                                          | Degree bounds; unfitted/mismatched prediction; reconstructed prediction value             |
| MLPRegressor          | Worker loss decreases; internal quadratic R² > 0.7                                                                                   | Worker finite predictions/history on scaled BMI/target subset; no quality threshold | Iteration/rate bounds; unfitted prediction; reconstructed prediction value                |
| DecisionTreeRegressor | All four criteria in direct and worker paths; criterion-specific leaves and split predictions; Poisson zero/negative-target handling | Internal holdout R² > 0.2                                                           | Structure bounds/unsupported criterion; unfitted/mismatched prediction; round-trip values |
| KNeighborsRegressor   | Internal k=1 identity, uniform/distance interpolation, duplicate exact matches                                                       | Internal holdout R² > 0.3                                                           | Neighbor/power bounds; unfitted/mismatched prediction/too few rows; round-trip values     |
| SVR                   | Internal linear R² > 0.9 and quadratic RBF R² > 0.85                                                                                 | Internal 50-row prediction shape/support-state checks, without a holdout            | Bounds, unfitted/mismatched prediction, non-finite/weighted targets; round-trip values    |

Sources: [linear](../../../src/models/linear/linear-regression.test.ts),
[polynomial](../../../src/models/linear/polynomial-regression.test.ts),
[MLP](../../../src/models/neural-networks/mlp-regressor.test.ts),
[tree](../../../src/models/trees/decision-tree-regressor.test.ts),
[neighbors](../../../src/models/distance-based/k-neighbors-regressor.test.ts),
[SVR](../../../src/models/support-vector-machines/support-vector-regressor.test.ts).

## Model Specific Tests

### Estimators and dimensionality reduction

| Model                  | Current model-specific assertions                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| LinearRegression       | OLS remains default; worker Adam fixed-rate validation and finite none/L2 fits; OLS/SGD L2 agreement without intercept. Separate WASM tests compare OLS and SGD kernels.                                                                                                                                                                                                                                                                                                                                                                 |
| PolynomialRegression   | OLS remains default; Adam none/L2 worker fits; quadratic extrapolation, interaction-only products, and optional bias exempt from worker L2.                                                                                                                                                                                                                                                                                                                                                                                              |
| LogisticRegression     | Adam default and fixed-rate validation; Adam/coordinate descent support all penalties; L-BFGS supports none/L2; solver output/history coverage across binary, OVR, and multi-label modes; L-BFGS line-search acceptance (exact and rounding-aware) and tight-`tol` convergence; `fitIntercept: false` keeps Adam intercepts at zero in binary, one-vs-rest and multi-label modes. `decisionFunction` shapes, sigmoid and argmax agreement, exact additive-term sums, explicit column-count errors on every method.                       |
| MLPClassifier          | Adam default/fixed-rate and tolerance options; internal XOR accuracy ≥ 0.75; seeded Iris loss decrease; binary worker output has one sigmoid and two probability columns. `validationFraction`: null attributes when absent, aligned curves and first-minimum `bestEpoch_`, training on the split rows only, bit-identical repeats per path, objective identity on the validation rows, rejected fractions and single-row classes, hydration and legacy state.                                                                           |
| MLPRegressor           | Adam default/fixed-rate and tolerance options; seeded quadratic approximation; worker loss reduction and finite Diabetes predictions. `validationFraction` coverage mirrors the classifier, with the shuffle split and infeasible-split rejection.                                                                                                                                                                                                                                                                                       |
| DecisionTreeClassifier | XOR, depth-one stump, one-class stump, leaf probability distributions. Direct task test checks a feature-shard split score/threshold; large worker test exercises feature distribution. Node statistics: identical worker and direct statistics on a tie-free fixture for each criterion, count and impurity consistency, legacy-state hydration, PCA pipeline hydration; inspection: structure arrays, `apply`/`decisionPath` routing including `NaN`, hand-computed importances, copies and legacy errors; `nodeImpurity` hand values. |
| DecisionTreeRegressor  | Four regression criteria, mean/median leaf rules, Poisson nonnegative-target constraint, constant target, deterministic ties, and JSON round trips.                                                                                                                                                                                                                                                                                                                                                                                      |
| KNeighborsClassifier   | k=1 identity, typed-label worker predictions and probability columns in both modes, neighbor indices and distances, metric smoke checks, and duplicate exact matches. A pre-fix snapshot checks axis-order ties, reciprocal weights and exact matches. JSON text restores the cutoff and probabilities. A large worker test checks sharding, row count and buffer detachment.                                                                                                                                                            |
| KNeighborsRegressor    | Uniform vs inverse-distance interpolation, returned indices/distances, and duplicate exact-match averaging. Metric loop actually tests Manhattan, Euclidean, and Minkowski.                                                                                                                                                                                                                                                                                                                                                              |
| GaussianNB             | Empirical means and finite worker probabilities at zero smoothing. Log-space posteriors when linear densities underflow, exact zero priors, unsupported rows, label-keyed priors and alias precedence, JSON round trips, exact additive sums, and wrong-column validation.                                                                                                                                                                                                                                                               |
| MultinomialNB          | Text counts, Laplace smoothing, rejection of negative features, and sufficient statistics. Log-space posteriors, exact zero priors, unsupported rows, label-keyed priors in fitting and live metrics, JSON round trips of negative-infinite log probabilities, and exact additive sums.                                                                                                                                                                                                                                                  |
| BernoulliNB            | Binary presence and absence, binarisation threshold, and the presence log-probability formula. Log-space posteriors, exact zero priors, unsupported rows, array/label-keyed prior validation, JSON round trips of negative-infinite log probabilities, and exact additive sums.                                                                                                                                                                                                                                                          |
| SVC                    | Linear/RBF/poly/sigmoid kernels; fixed LIBSVM decision values and support vectors; coefficient/support/intercept shapes; three-class OVO label mapping; calibrated probability-state import; malformed serialized rho rejected.                                                                                                                                                                                                                                                                                                          |
| SVR                    | Linear extrapolation, nonlinear RBF fit, epsilon-SVR examples, support-vector state, and rejection of weighted/non-finite targets. No direct epsilon-effect comparison.                                                                                                                                                                                                                                                                                                                                                                  |
| KMeans                 | Seeded two-cluster assignments/inertia; duplicate-valued empty-cluster recovery remains finite; empty/too-many-clusters rejected. Direct reducer verifies farthest-point reinitialization; client smoke checks hydrated labels.                                                                                                                                                                                                                                                                                                          |
| PCA                    | Internal collinear variance, Iris orthogonality/explained variance, full-component variance ratios, scaling shape, component bounds, invalid scale/center combination, empty/NaN rejection. Worker tests verify hydrated reusable transforms, JSON state round-trip, PCA-plus-regression prediction and pipeline state round-trip, and MultinomialNB compatibility rejection.                                                                                                                                                            |

Inspection functions (`src/inspection/`) have their own tests:
`featureContributions` (exact sums for all four models, layout, `TypeError`,
oversized `RangeError`) and `permutationImportance` (determinism, per-column
streams, exact zeros for unused columns, mean/std, rejections, single-output
rule, abort behaviour, grouped units, keyed streams and the zero-guard key pair,
group and key validation including `null` and the option snapshot, grouped prediction
count and abort, and tensor input with one-hot groups).

Additional sources: [linear WASM](../../../src/models/linear/linear-regression-wasm.test.ts),
[KMeans](../../../src/models/clustering/k-means.test.ts), [PCA](../../../src/models/dimensionality-reduction/pca.test.ts),
[worker kernels](../../../src/training/worker-compute.test.ts).

### Training, orchestration, and resources

The shared [`expectNoWasmLeak`](../../../test/wasm-heap.ts) fixture requires
64 MiB of free heap, warms up the operation and a 2 MiB allocation probe, then
checks the probe again after repeated synchronous runs. It requires the exact
free-byte count to return to baseline and checks for heap-exhaustion warnings.
The probe and headroom make these fixtures meaningful without claiming to rule
out all fragmentation. Worker tests cover MLP gradients and optimizer updates,
k-means initialization, assignment and reduction, logistic L-BFGS and coordinate
sweep, TypeScript linear kernels, PCA and polynomial expansion. Chunk equivalence
and observed operation dimensions cover MLP, k-means and logistic objective
row boundaries; cancellation cleanup and polynomial view ownership have focused
coverage too.

- Controlled-clock nested cross-validation tests verify that the run duration includes provider loading while fold and refit durations exclude it. Controlled-clock engine tests cover ordinary and PCA `fitDurationMs` boundaries,
  including PCA transformation and assembly, and excluded setup and handoff.
  Client tests cover optional timing, failure/cancellation identity, and real PCA
  pipeline tuning without exposing timing on tuning results.
- [TrainingClient](../../../src/training/training-client.test.ts): worker startup failure
  and orchestrator crash propagation; ordered events; dedicated fallback for absent
  SharedWorker or failed nested-worker capability; missing workers/locks errors;
  dedicated lock serialization/release after cancellation; FIFO; pre-aborted,
  active linear/SVC, and queued cancellation; transferable-buffer fallback;
  runtime switches between numerical/SVM jobs; SVC/SVR portable hydration;
  all added estimator families; selected invalid dimensions, non-finite values,
  missing targets, encoded labels, and incomplete streams; unsupported MLP/logistic
  options; PCA pipeline worker-profile sequencing, hydrated prediction and state
  serialization; large neighbor and tree worker distribution and ownership transfer.
- [Class-label options](../../../src/training/class-label-options.test.ts): weights applied
  by original label for numeric, string and boolean axes in either request order, null-prototype
  and own `__proto__`/`constructor`/`toString` records after worker transport, rejection of
  arrays, `Map`, class instances, custom prototypes, unknown or ambiguous keys and non-positive
  weights before data is read (including inside a tuning domain), positive-only multi-label
  weights, declared-but-unobserved SVC labels, NB observed-axis order and priors (including
  per-fold and PCA failures), `>=` cutoff identity on a reversed axis, and one PCA classifier axis
  through direct tuning, the facade and nested CV.
- [Partitions](../../../src/training/partitions.test.ts): frozen historical fold arrays,
  xorshift32 and Fisher-Yates traversal, `stratifiedTrainTestSplit` quotas and remainder ties,
  golden indices, seed sensitivity, ownership and the `invalid-request` policy; byte-identical
  outer holdouts across both CV APIs live in the nested CV suite.
- [Dataset diagnostics kernel](../../../src/training/dataset-diagnostics-kernel.test.ts),
  [facade](../../../src/training/dataset-diagnostics.test.ts) and runtime trace tests:
  independent statistics and partition references, large-offset precision, subnormal quartile
  interpolation and extreme numeric ranges, missingness boundaries, worker lifecycle, cancellation, cache isolation
  and preprocessing equivalence.
- [Tabular preprocessing](../../../src/training/tabular-preprocessing.test.ts): hand-computed
  fills and scales, mode ties, unseen and missing categories, code-order and unused-entry
  invariance, type-sensitive names, v1 conversion and v2 round trip, per-column strategies,
  grouping, ordinal, indicators, scaling and output mappings, `numerical-failure`
  for non-finite outputs, and rejection of malformed schemas, codes and rows.
- [Datetime features](../../../src/training/tabular-datetime.test.ts) and
  [datetime training paths](../../../src/training/tabular-cv.test.ts): DST gaps and repeats,
  leap days, year boundaries, pre-1582 instants, zones, mean clamping, encode-and-fit
  round trips and fold isolation through the `crossValidate` hook.
- [Ordinary tabular training](../../../src/training/tabular-training.test.ts): hand-prepared
  references for every source kind and PCA width, validation isolation, placement and
  admission, overflow before prediction, unfilled loans, allocation and environment limits,
  live/cached/hydrated agreement, retained dictionaries, shared-memory transport and cancellation.
- [IndexedDB provider](../../../src/training/IndexedDBDatasetProvider.test.ts): pagination,
  constant fills and rejection of unsupported, duplicate or malformed steps before storage opens.
- [Capability probe](../../../src/training/worker-capability.test.ts): readiness,
  loading failure, timeout, unavailable nested Worker, and constructor failure.
- [Worker profiles](../../../src/training/worker-profiles.test.ts): algorithm grouping
  and versioned WASM/backend identity mappings.
- [Worker tasks](../../../src/training/worker-compute.test.ts): profile warmup/unrelated
  task rejection; deterministic linear reduction and optimizer tasks; Logistic
  solver state updates; finite MLP, K-means, and PCA preparation; all four tree
  regression criterion split scores; ordered neighbor preparation; Multinomial
  sufficient statistics; empty-cluster reduction.
- [Resource teardown](../../../src/training/training-engine.test.ts): aliased worker
  values are disposed exactly once. This is a focused helper test, not a heap-leak
  or repeated-training memory test.
- [Event stream](../../../src/training/event-stream.test.ts): adjacent unread progress
  is coalesced while the terminal event is retained.

### Tuning and nested cross-validation

- [Tuning memory goldens](../../../src/training/tuning-memory.test.ts): `planTuningMemory` plans, errors and
  over-budget figures captured from the unrefactored planner (`test/tuning-memory-golden*.ts`), a property test
  that the estimate is monotone in rows, width and the largest fold, and the page-safety module-graph tests for
  `tuning-memory.ts` and `tuning-schedule.ts`. [Fit schedule](../../../src/training/fit-schedule.test.ts):
  chunk-rule fold sizes, nested search shapes pinned to `createFoldAssignments`, and fit counts including Hyperband.
- [Training cost estimate](../../../src/training/training-cost.test.ts): golden `checkedBytes` through `tune` and
  tuning-`train` inputs, advisory literals with their arithmetic, planned memory and concurrency, validation,
  overflow order, preprocessing widths against fitted transformers, side-effect and seed independence, and the
  module-graph page-safety test. [Type test](../../../src/training/training-cost-types.test.ts): the self-compiling
  overload test with `@ts-expect-error` negatives. [Parity](../../../src/training/training-cost-parity.test.ts):
  observed fits equal `fitCount` for every entry point (including failing folds and Hyperband (a)-(c)) and the
  real budget check fails at `peakMemoryBytes − 1` and passes at `peakMemoryBytes`. [Cost table](../../../src/training/training-cost-models.test.ts):
  hand-computed work values and the meta-estimator extension point.
- [Tabular tuning](../../../src/training/tabular-tuning.test.ts): training-only holdout fits
  through the facade and direct client, winner snapshots on `bestResult`, completed-lookup
  restoration, run-level holdout failures and pre-aborted signals, fold-dependent PCA component
  domains for pipelines and standalone PCA, per-fold manual scores, thresholds and refits, resumed
  Hyperband rungs, finite-feature checks, pooled adjusted R² counts, covariance memory budgeting
  and cancellation.
- [Tabular CV](../../../src/training/tabular-cv.test.ts): fold-specific transformers in fixed and
  nested CV against hand-fitted complements, refit transformer, overflow, unwritten cells,
  cancellation between folds, nested PCA against a manual encoding, fold-dependent component
  domains and adjusted R² with fold and pooled counts.
- [Stratified partition feasibility](../../../src/training/partition-feasibility.test.ts):
  exhaustive comparison with a literal replay of each entry point's check sequence for up to three
  classes (fixed CV, nested CV and holdout), the closed-form outer-training shortfall against a
  fold-by-fold reference, `maxEqualFolds` exactness and the large-count cost bound, input validation
  and purity. [Nested CV](../../../src/training/cross-validation.test.ts) and
  [fixed CV](../../../src/training/cross-validate.test.ts) add the fold-block formula against
  `createFoldAssignments` tallies, worker-backed boundary runs against the check with frozen
  outer `validationIndices`, rejection-order cases and out-of-contract cases;
  [partitions](../../../src/training/partitions.test.ts) pins the split helper's rejection order.
- [Duration definitions](../../../scripts/duration-definitions.test.ts): compares exported duration fields and TSDoc with the canonical table through the TypeScript compiler API.
- [Public package verifier](../../../scripts/verify-public-package.test.ts): every registered guide
  example compiles against the source entry, and a temporary fixture package proves the checker
  fails for a missing or ambiguous fence, a source-entry manifest and an export absent from the
  emitted declarations even when the source tree has it.
- [Bundled numpy-ts verifier](../../../scripts/verify-bundled-numpy-ts.test.ts): the copy detector
  on synthetic artifacts and on two temporary `Bun.build` outputs (mixed root and `core`
  specifiers are flagged, `core`-only passes), and the comparator against the source entry and
  fake bundled entries whose `predict` throws, diverges, or whose `evaluateRegression` throws.
  It never reads `dist/`.
- [Markdown links](../../../scripts/check-markdown-links.test.ts): relative links, anchors and
  `specification/README.md` coverage across root, user-guide and specification Markdown, with
  fixtures for each failure reason and the slug rule.

- [Fitted-model hook](../../../src/training/fitted-model-hook.test.ts): hook validation, tensor disposal
  exactly once, `callback-failed` wrapping with `cause`, abort races and swallowed late rejections.
  [Fixed CV](../../../src/training/cross-validate.test.ts), [nested CV](../../../src/training/cross-validation.test.ts)
  and [tabular CV](../../../src/training/tabular-cv.test.ts) add call counts and order, exact indices,
  predictions that reproduce fold scores, preprocessing tensors against the reference encoding and a
  retrain from `trainingFeatures`, fold and refit duration boundaries, disposal counts, cancellation and
  failure. Nested tests also cover `includeTrials`, refit equivalence with a direct fit, refit assignment
  seed `outerFolds + 1` and pre-fit rejection. The tuning tests cover `foldScores`, threshold-cutoff fold
  scores, failed Hyperband rungs reported as pruned, `bestTrialId`, legacy cached results without the new
  fields, and robust pooled reports for multiclass SVC and GaussianNB with `metricsError` isolation.
- [Tuner scheduler](../../../src/training/Tuner.test.ts): reproducible categorical,
  integer, and log-uniform samples; full Hyperband brackets; deterministic
  promotions/progress and maximum-resource winner selection; mean inner-fold
  scores before selection and winner refit; separate fold checkpoints/resumption;
  duration retention for completed, failed, and pruned trials; unsupported
  Hyperband/resources/scoring rejection; SVC probability prerequisite;
  worker-crash cleanup. Scheduler tests use supplied evaluation callbacks and must
  be distinguished from end-to-end numerical tests.
- [Tuning client](../../../src/training/TuningClient.test.ts): worker Random Search and
  hydrated winner; Hyperband resume parity against uninterrupted SGD/Adam linear
  and polynomial fits, all LogisticRegression solvers, and both MLP solvers;
  invalid solver/penalty search rejection; memory preflight/concurrency; invalid separate source
  row counts; isolated shared-data path; SVM cache/polynomial expansion budget
  rejection; active cancellation and event completion; namespaced PCA pipeline
  search; scaled PCA reconstruction scoring with a constant feature.
- [WeightCache](../../../src/training/WeightCache.test.ts): copied typed state in fake
  IndexedDB, fold-key isolation, stale-entry cleanup, missing IndexedDB, and quota
  failure mapped to a stable storage error.
- [Nested CV](../../../src/training/cross-validation.test.ts): repeatable balanced and
  stratified assignments; linear inner tuning/outer scoring/aggregate metrics;
  PCA pipeline fitting inside each nested training fold;
  selected Hyperband iteration budget; SVC/SVR tensor prediction path; untouched
  caller arrays; fold events; source dimensions, negative RMSLE targets, invalid
  fold counts/class capacities, and pre-dispatch cancellation. These examples are
  not a full nested-CV run for every supported estimator.
- **Threshold and report coverage:** pooled cutoff selection, first-label SVC
  orientation, fitted versus configured axes, absent probabilities, unseen
  fold-local labels, single-class behavior, retained report budgets, seeded
  multi-label folds and direct caller assignments have focused assertions.

### Inputs, metrics, and reusable datasets

- [Dataset providers](../../../src/training/DatasetProvider.test.ts): array providers and combined order, offsets, child views, skipped empty children, weighted progress and constructor errors.

- [Array inputs](../../../src/core/array-inputs.test.ts): nested/typed rows, structural
  tensors, array preservation, numeric vectors, categorical label extraction,
  and flattened storage order. Public structural type compatibility is exercised.
- [Classification reports](../../../src/metrics/classification-report.test.ts) and
  [scorer reductions](../../../src/metrics/scorers.test.ts): count, loss, ranking,
  availability, unseen-label, multi-label (including one-label ranking), and
  configured-axis numerical fixtures, including balanced-accuracy alias equality.
  [Threshold counts](../../../src/core/classification-threshold.test.ts) compare
  the count formulae with shared scorers. [Classification metrics](../../../src/metrics/classification.test.ts)
  cover balanced accuracy axes and errors; [fixed CV](../../../src/training/cross-validate.test.ts)
  covers unscorable folds and probability alignment.
- [Regression reports](../../../src/metrics/regression-report.test.ts): constant
  targets, zero-target MAPE, negative logarithmic domains, multi-output averaging,
  structural tensors and adjusted-R² eligibility.
- [Model comparison](../../../src/metrics/model-comparison.test.ts): reference values for
  the Bayesian correlated and corrected resampled t-tests, probabilities summing to one, exact swap
  symmetry, monotonicity in the mean difference, zero-variance rows, validation order and error codes,
  array-like inputs, and the no-worker import-graph check.
- [Student-t distribution](../../../src/metrics/student-t.test.ts): internal CDF identities,
  special values, monotonicity on dense grids, lower-tail relative accuracy against closed forms and
  high-precision references, continued-fraction convergence, and the no-import check.
- [Datasets](../../../test/datasets/datasets.test.ts): Iris/Diabetes dimensions, labels,
  reference values, and deterministic seeded train/test splits including labels.

### Reusable test datasets

Worker-backed estimator tests should reuse `loadIris`, `loadDiabetes`,
`trainTestSplit`, and the packing helpers exported by
[`test/datasets/index.ts`](../../../test/datasets/index.ts) where applicable. Seed
splits and randomized model options so results stay repeatable.

## Differential comparison helpers

Offline [`scripts/evaluation`](../../../scripts/evaluation/) tests cover manifests,
dataset materialisation, metric oracles, worker metamorphisms, paired quality,
robustness, browser infrastructure and deterministic report integrity. Mock
reference and browser adapters keep these tests independent of Python and Chromium.
The [evaluation protocol](model-evaluation.md) defines the opt-in real runs.

The comparison utility tests were added on 20 October 2026 and are separate from
the dated model-coverage count above. They run under Bun without Python or
scikit-learn:

- [`compare.test.ts`](../../../scripts/sklearn-reference/compare.test.ts) checks
  absolute-relative tolerance behavior, threshold failures, shape mismatch,
  non-finite rejection, malformed helper output, and pinned-version validation.
  Classifier checks cover exact labels, reordered probability columns, class-set
  and matrix-shape mismatches, missing or duplicate reference cases and coverage
  of every classification model ID in the public catalogue.
  The duplicate KNN fixture checks the five-neighbour and exact-match
  majorities. Three-class cases detect swapped OvR columns and row normalisation.
  Binary margin checks cover native class order, sign and magnitude, missing
  vectors, invalid shapes, non-finite values and invalid comparison tolerances.
- Worker-backed estimator comparisons are run only by the optional command
  documented in [Differential Testing](differential-testing.md).

- **Fisher's Iris:** 150 samples, four continuous sepal/petal measurements, and
  three balanced classes with 50 samples each. Ronald A. Fisher's 1936 dataset is
  public domain. Setosa supports linearly separable checks; the overlap between
  versicolor and virginica exercises nonlinear classifiers, trees, neighbors,
  Gaussian likelihoods, and multiclass networks. The fixture is a lightweight
  TypeScript constant.
- **Efron's Diabetes:** 442 samples, ten continuous baseline measurements, and
  one disease-progression target. The 2004 dataset by Efron, Hastie, Johnstone,
  and Tibshirani is documented as public domain/CC0. Correlated measurements and
  a continuous target support regression, shrinkage, nonlinear expansion,
  neighbor, tree, and SVM checks.

The source documentation records Iris as public domain and Diabetes as
public-domain/CC0. `bun run fetch:datasets` regenerates the typed fixture source;
tests and examples that import these test fixtures require neither filesystem
dataset reads nor network access at runtime.

## Development environment check

- [Test environment check](../../../scripts/check-test-environment.test.ts): runs the real
  `scripts/check-test-environment.sh` under `/bin/bash` against a fixture checkout with stub
  executables on an isolated `PATH` and `HOME`. It asserts status classification and the
  macOS Command Line Tools skip rule, the printed fix commands, exit codes and `--strict`,
  argument errors, and read-only behaviour through a before and after file snapshot and a
  call log that never contains an install, download or elevation. The `emsdk` cases cover a
  missing, mismatched and failing `emcc`, including a write-denial output, and the `EM_CACHE`
  that every `emcc` probe sees.
- [Emscripten activation](../../../scripts/activate-emsdk.test.ts): sources
  `scripts/activate-emsdk.sh` under `set -euo pipefail` with stub `emcc` executables. It asserts
  the default and caller-set `EM_CACHE`, that it survives `emsdk_env.sh`, the sanity-check skip
  on the version probe, and the three failure reports (no SDK and no `emcc`, another version,
  `emcc` failed to run with its output and any write-denial path). A stub `mkdir` exercises
  cache-creation failures with BSD and GNU path diagnostics and a diagnostic without a path.

## Coverage gaps

The [backlog](../../plans/BACKLOG.md) tracks the reviewed test gaps, including
estimator conformance, numerical gradients, worker lifecycle and real-browser
deployment. Its source references preserve the detailed test inventory.

The scaled PCA regression with a constant feature is covered in
[TuningClient.test.ts](../../../src/training/TuningClient.test.ts). Zero-smoothing JSON text
regressions for BernoulliNB and MultinomialNB run in the
[posterior tests](../../../src/models/bayesian/posterior.test.ts) and
[robustness evaluation](../../../scripts/evaluation/robustness.test.ts).

## Partitioned classifier evaluation coverage

Colocated curve tests pin ties, endpoints, calibration bins, singleton handling, validation and threshold counts. Shared evaluation tests cover alignment, source-order scatter, mixed SVC capabilities, baseline determinism and buffer ownership. Fixed-CV, holdout and nested tests cover error precedence, partition identity, events, timing, one-class holdout, frozen preprocessing, PCA, mixed calibration and cancellation cleanup. Holdout hook and returned-fit tests cover call count and order, fresh index buffers, preprocessing tensors and their single disposal, callback failure, cancellation while the hook is pending, `returnFit` ownership (kept, disposed on failure and on abort after the run body, untouched by a later `cancel()`), restoration through `toJSON()`/`fromJSON()`, training-only preprocessing statistics, the fit-only timing boundary and argument validation.
