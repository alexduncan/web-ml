# Worker-Backed Training

The public [duration definitions](../public-api/timing.md#duration-definitions) govern timing boundaries.

This specification owns the training request lifecycle, browser-worker boundaries,
and integration requirements for algorithms added to or changed in the worker
system. The system-wide component map is in
[`ARCHITECTURE.md`](../ARCHITECTURE.md); public examples and consumer requirements
are in the root [`README.md`](../../README.md).

## Public training contract

Dataset diagnostics use protocol version 8 and a `run-start` mode of
`dataset-diagnostics`; success returns `diagnostics-result`, while failure and
cancellation use the existing `failure` and `event` replies. The lock body resolves
diagnostics metadata before `run-input-ready`, bypasses training metadata validation
and all cache operations, then posts the diagnostics result. No non-terminal event
is emitted. The page primes diagnostics input buffers with `+Infinity` for features
and `NaN` for targets, then streams ordinary batches; the engine loads them through
the shared loader and applies raw feature validation. Explicit feature `NaN` is
missing, while infinity and unwritten cells reject. Training runs without validation
and without preprocessing still zero-fill their dense page buffers. Diagnostics
checks targets only when classification uses them and applies no algorithm-specific
fit checks. Computation runs in cancellable row chunks on the orchestrator without
starting compute workers. See [dataset diagnostics](../public-api/dataset-diagnostics.md).

- Every training operation is submitted through
  `createTrainingClient().train(...)`. Do not add or restore a synchronous
  estimator `fit()` method or a synchronous PCA training export.
- Estimator constructors configure options. An ordinary `TrainingRun.result`
  resolves asynchronously to `{ model }`, containing the fitted estimator or
  reusable fitted `PCA` transformer. Tuning retains its `TuningResult`. Prediction
  and model inspection remain synchronous.
- The client returns a run handle immediately. Its event stream, result promise,
  cancellation signal, and optional cache operations must remain aligned with
  worker cleanup and hydration.
- Training requires usable Web Workers and Web Locks. Fail with a clear
  `environment-not-supported` error when either is unavailable. Never fall back
  to main-thread or uncoordinated training.

## Events and timing

Compute startup makes up to two attempts. A native error while a slot awaits `ready`
includes the selected worker filename, startup stage and any browser message; an
opaque event instead directs the caller to Network and Console. The final attempt's
text passes through the existing `worker-startup-failed` failure and event transport.
Synchronous orchestrator constructor failures and generic client preparation errors
can also produce that code. Asynchronous orchestrator connection failures can be
reported as `worker-crashed`, while protocol and unsupported-environment failures
retain their respective codes. Neither startup nor diagnostic status deadlines
measure time awaiting a fitted-model hook; a subsequent fit can fail independently.

The private orchestrator status query uses a two-second local or five-second
ephemeral deadline and raises `worker-timeout` internally. `diagnostics.getStatus()`
handles the failure and returns default orchestrator counts, so it is not a public
evaluation error or a compute-worker readiness deadline.

Compute wire protocol version 2 carries optional per-task progress with matching run, task, iteration and attempt identifiers. Each invocation ends with one result, error or cancelled reply. Progress is throttled to 50 ms per task except forced snapshots; retries may restart counts. SVM polls the shared cancellation flag inside native fitting. A cancellation acknowledgement ends the grace wait; an unresponsive internal worker is terminated after the grace period.

Orchestrator protocol version 8 carries the page's busy-period liveness lock name as well as the optional boolean `liveMetrics` request field. The latter is accepted on ordinary requests and passed to a PCA pipeline’s estimator, but is invalid on tuning requests or nested estimator requests. Validation occurs before input consumption. Progress metrics are typed by algorithm; existing loss and inertia are independent of the flag. MLP live scoring uses the training forward pass only, never the separate validation shards. Lazy metric factories run only after throttle admission.

Each run exposes one async event stream. Consume it once and fan out updates from
that consumer. Unread progress events may be coalesced, and ordinary training
updates are throttled to roughly 50 ms; consumers should treat an event as the
latest snapshot, not as a record of every iteration.

Each training request emits one `phase: 'queued'`, then zero or more `queue` waiting
snapshots. `runsAhead` is optional, counts all requests for the training lock, and
may lag by up to one poll interval. A lock manager without query emits an uncounted
waiting event; with query, an unreconciled snapshot during a grant or abort emits no
waiting event for that poll. On admission, exactly one `queue` started event
reports `waitedMs` from the lock request to grant callback entry, before input and
`phase: 'loading-data'`. Cancellation before admission or a lock failure can end
without started; later failure can occur before loading. Dataset diagnostics share
the lock but emit no training queue events.

Only `progress`, `tuning-progress`, and `queue` waiting updates coalesce. Fixed
CV and holdout replace only matching trailing updates in the same wrapper and fold.
Nested CV removes a matching unread inner update and appends its replacement; progress
types match across folds, while waiting matches only within the same fold. Each
inner search retains its latest unread waiting snapshot. Nested refit updates do
not coalesce. Started, phases, warnings and terminal events are never coalesced.

- A training `progress` event has a `fraction` from 0 through 1. It is weighted
  overall run progress, not the percentage of the current phase or an elapsed-time
  estimate. `completed` and `total` describe algorithm-specific work units such
  as rows, iterations, shards, tree nodes, or steps.
- `phase` events identify work such as queueing, data loading, initialization,
  training, transformation, and finalization; phase events do not carry a
  percentage.
- SVC and SVR count completed non-calibration binary solves; opt-in snapshots
  describe the current solve, including calibration folds.
- `tuning-progress` reports completed and total candidate evaluations, active
  evaluations, the current rung, and the best score when available. Hyperband
  counts a promoted candidate again at its next rung; with inner cross-validation,
  an evaluation completes after all inner-fold scores have been aggregated.
  Failed candidate evaluations also count as completed. This ratio does not
  include all final work such as refitting and hydration.
- Nested cross-validation emits outer-fold start/completion events and wraps
  inner-search events. Outer-fold completion is the reliable unit for whole-run
  progress; inner progress describes only the current fold's search.
- A progress fraction of 1 does not mean that the fitted model is ready.
  `completed` or successful settlement of `run.result` is the completion signal.

Each public run handle also exposes a `trainingMetrics` promise with
`durationMs`. It settles with `result` and rejects with the same error on
failure or cancellation:

Training and tuning durations are measured in the orchestrator after lock admission; cross-validation and holdout durations are measured on the page. See the [duration definitions](../public-api/timing.md#duration-definitions) for each interval and its exclusions.

See the [progress events guide](../../user-guide/progress-events.md) and
[training timing guide](../public-api/timing.md) for consumer examples.

## Page-side client boundary

The page-side client is a typed-batch transfer, cancellation, event, cache, and
result-hydration proxy. It may validate that an individual batch has the owned,
contiguous typed buffers needed for transfer. It must not:

- validate or pack the complete dataset;
- allocate training tensors or run training kernels;
- choose or schedule compute shards;
- run iterative training loops or reduce partial results.

The client prefers one named `SharedWorker` orchestrator per origin, after that
worker confirms that it can start nested module workers. If `SharedWorker` is
unavailable or the capability probe fails, use a dedicated orchestrator worker
for that page. Both paths transfer fresh, owned contiguous typed-array buffers.
Yielding a batch transfers ownership and detaches those buffers; the caller must
not reuse them. Do not mutate or transfer caller-owned source arrays in
nested-cross-validation composition.

Both worker variants request the origin lock as each request arrives, so all
pages and library copies wait in origin-wide lock request order.

The page holds a liveness lock while it has work. A destroyed page's queued and
active runs are released. A busy page may be ineligible for, or evicted from,
the browser's back/forward cache due to Web Locks; an idle page and its
orchestrator, including the dedicated fallback, hold and await no `web-ml:` lock.

Ordinary supervised requests may supply a separate validation partition. The
client transfers bounded owned batch buffers or fills an exact-size provider loan
for one partition at a time. Only metadata crosses in the request. The
orchestrator fits on training rows, evaluates the held-out rows after fitting,
and forwards optional metrics with the portable result. It yields between scoring
chunks so cancellation can be observed before cache completion. Incomplete cached
runs require fresh training and validation sources when resumed.

Tuning selects scores on the configured class axis and may retain per-trial
reports on the fitted axis or the pooled configured axis for inner folds. It
budgets retained reports and concurrent evaluation scratch before dispatch,
and scorer-only counting paths avoid a dense confusion matrix.

Nested cross-validation scatters each outer holdout's outputs once into the
source-row pool. Fold reports use their fitted axes; pooled reports use the
configured class axis and preserve probability, ranking and adjusted-R²
availability across all contributing models. Fixed CV keeps its separate
mean-of-fold summaries and source-ordered diagnostics.

## Orchestrator runtime and scheduling

Both SharedWorker and dedicated-worker entrypoints must use the same orchestrator
runtime. The runtime owns:

- training and tuning request validation, including dimensions, encoded labels,
  values, and options;
- batch ingestion and complete data assembly;
- FIFO command scheduling and progress aggregation;
- cancellation, cleanup, and compute-worker lifecycle;
- algorithm dispatch, shard scheduling, iteration loops, and deterministic
  reductions or ordered result assembly.

Every orchestrator must acquire the exclusive origin-scoped Web Lock
`web-ml:training` **before accepting a run's batches** and hold it until training
and worker cleanup finish. The lock is required even with a SharedWorker, so
distinct worker URLs and library copies cannot train simultaneously. It also
preserves one active training run across per-page fallback orchestrators. Strict
serialization is enforced because browser memory limits are a major concern;
multiple large datasets training concurrently would easily cause out-of-memory
crashes on the client.

The runtime requests the lock when `run-start` arrives, without a per-orchestrator
dispatch chain. Each fold, search or refit requests it separately, allowing another
page's run between requests. The `web-ml:` prefix is reserved for coordination.
An orchestrator whose lock client identity is unknown holds a transient marker only
while busy and releases it once identified or idle. A liveness watcher releases a
lost page's runs without closing the endpoint; the empty endpoint record may remain.
No message is posted for released runs or to closed endpoints. A cache entry is
cleared when the orchestrator processed cancellation before release or close;
otherwise its incomplete marker remains. The existing completion-write race is an
exception: an abort observed after the completed-state write clears the entry,
including when release or close caused that abort.

The lock serializes independent runs across an origin; it does not prevent
compute workers from running in parallel inside the active run. Tuning may
schedule concurrent candidate work within that run. Ordinary shardable training
uses up to four workers, bounded by browser-reported logical concurrency and
approximately one worker per 1,024 rows. Small datasets still use a background
worker. The ordinary training API has no worker-count option; tuning exposes
`maxWorkers`.

A tuning run holds at most one stage pool at a time. Acquisitions and releases
are serialized through pool startup; trials share a pool when resource, worker
profile, backend identity and shared-memory mode match. If startup fails, trials
already waiting for the same key receive the same error. The pool is terminated
on replacement, startup failure, rung completion or search exit.

## Compute workers and backend boundary

Compute workers execute typed tasks and return numeric partials or portable model
state. Keep worker entrypoints as thin execution shells that initialize their
runtime, call the core task implementation, and serialize messages; do not embed
algorithmic behavior in worker entrypoint files.

The versioned compute-backend contract is the boundary for model-specific
numerical work. Tasks use typed buffers with explicit dimensions. Copy values
into WebAssembly memory and copy numeric outputs or portable state back out.
Never serialize or transfer native pointers, borrowed WebAssembly views, or
module-owned memory. The TypeScript reference provider uses `numpy-ts` internally
for models that have not migrated; public declarations must use web-ml-owned
structural tensor types, never `numpy-ts` or `NDArrayCore` types.
The TypeScript reference provider's kernels follow the WASM-memory rule in
[Numerical Computing Core](numerical-computing-core.md) and never rely on garbage
collection to return WASM memory between tasks.

Initialize each compute-worker profile's required backend. LinearRegression and
PolynomialRegression's linear stage use the model-versioned Zig/WebAssembly
linear backend. LogisticRegression uses its model-versioned Zig/WebAssembly
backend. Other model families currently use the bundled TypeScript/`numpy-ts`
provider, except SVC/SVR, which use LIBSVM WebAssembly. Keep backend selection
and model-specific numerical requirements in
[`numerical-computing-core.md`](numerical-computing-core.md).

Use multiple compute workers when a correct deterministic reduction exists.
Document an algorithmic reason for any single-worker algorithm. LIBSVM SVC and
SVR are the explicit current exception: each requires one full-data fit because
independently fitted native models cannot be reduced into the same model.

## Worker profiles and artifact packaging

Keep compute-worker bundles grouped by shared task kernels: linear, logistic,
MLP, clustering, PCA, trees, neighbors, Naive Bayes, and SVM. Each entrypoint
must import only its profile executor so bundling can tree-shake unrelated task
handlers and unused TypeScript-backend exports. Do not restore one all-model
compute-worker artifact.

When adding or versioning a model-specific WebAssembly module, update all of the
following together:

1. the algorithm-to-module map and worker-pool identity;
2. compute-worker backend initialization and the existing asynchronous
   hydration path, before synchronous prediction;
3. build entrypoints, package files and exports, and deployment documentation;
4. worker-artifact verification and colocated task, reducer, client, hydration,
   cancellation, and option-parity tests.

Pin the Zig compiler in `scripts/zig.version` and use reproducible,
model-versioned filenames under `dist/wasm`. Consumer bundles must keep both
orchestrator entrypoints, `training-worker-probe.js`, and the grouped
compute-worker entrypoints available beside one another so their relative URLs
resolve after deployment.

## Algorithm integration checklist

For every estimator added or changed:

1. Add a discriminator-specific training request. Validate dimensions, encoded
   labels, finite values, and options inside the worker path.
2. Add typed compute tasks, worker execution, and deterministic reduction or
   ordered assembly.
3. Return portable model state and hydrate it into the matching estimator before
   `run.result` resolves. PCA hydrates its fitted means, effective scales,
   components, and explained-variance statistics into `PCA`.
4. Ensure each advertised option changes worker behavior or reject it as
   unsupported in the orchestrator. Narrow public option types when the estimator
   does not implement a claimed capability. Do not silently ignore options or
   retain stale solver, pruning, or search claims.
5. Keep estimator, worker, and hydrated inference behavior aligned for solver
   objectives, numerical boundaries, and public output shapes.
6. Add regression coverage for the affected behavior, including the polynomial
   bias exemption and one-output binary MLP worker state where relevant.
7. Update the README examples, affected specifications, TypeDoc, worker
   entrypoint packaging, and model-support documentation in the same change.

Decision-tree classifier nodes record `samples`, `classCounts` and weighted
impurity in portable state; regressor nodes record `samples` and impurity through
`regressorNodeImpurity` on the orchestrator. The orchestrator resolves sample
minimums for each fit, uses the shared best-first frontier when `maxLeafNodes`
is set and applies shared cost-complexity pruning after growth. The split payload
includes `classWeights` only for a non-unit resolved vector. MLP `validationFraction`
splits the fit rows on the orchestrator (stratified for the classifier, seeded
shuffle for the regressor), gathers contiguous training and validation buffers,
trains on the training shards only and, each epoch before the update,
dispatches the existing `mlp-gradient` task over validation shards with the
same parameters, discarding gradients and reducing the loss partials in shard
order. The result carries `validationLossCurve` and `stopReason`; resumed runs reject the
option. With `alpha > 0` the orchestrator passes `l2Rate = alpha / nTrain` and an
`unregularizedParameters` mask of every bias index to `adam-update`/`optimizer-update` (with
`alpha: 0` the payload is unchanged) and adds `(l2Rate / 2)·Σ weights²` on the pre-update
parameters to the returned loss before it enters history and progress. Early stopping is
evaluated on the orchestrator: after each epoch's validation loss it updates the improvement
counter and, when restoration applies, keeps an owned `state.slice()` of the best parameters; after
the update it folds the `tol` and early-stopping tests into the single `stop` flag (tol first), so
the stopping epoch's progress event is still forced before the loop breaks, and the final layers
are built from the snapshot. A non-finite training loss fails the update task before any
early-stopping check. See [Model inspection](../public-api/model-inspection.md).

Decision trees distribute split-candidate scoring across feature shards at each
node and reduce ties deterministically in feature order. With categorical features,
the request carries a categorical mask and every shard returns `classCount + 14`
values: the usual `classCount + 6` values followed by eight 32-bit bitset words
encoding the left codes. Without a mask the original result width is unchanged.
The orchestrator decodes the winning set, keeps it with a deferred frontier split,
and routes a row left only for a code in that set.

### Split-scoring rule

- **S1, direct classifier:** parent impurity uses numpy-ts over labels; candidate
  children use running integer counts and sums of squares or `c log2(c)`, with
  gain `parent - (left/n)*leftImpurity - (right/n)*rightImpurity`.
- **S2, direct regressor:** parent and children use full target slices: two-pass
  variance for squared/Friedman MSE, mean absolute deviation around the averaged
  median for absolute error, and mean Poisson deviance for Poisson.
- **S3, worker classifier:** parent impurity loops over counts; children use the
  same running count statistics as S1, but gain is `parent - childImpurity` after
  grouping the two weighted child terms. These arithmetic groupings can differ.
- **S4, worker regressor:** split scoring uses running sums, one-pass variance,
  sum-form Poisson deviance and Fenwick ranks with the lower median for absolute
  error. Recorded regressor impurity instead uses the sorted shared kernel.
- **S5, weighted classifier:** if any resolved class weight differs from 1, both
  paths use the shared `weightedClassifierGain` on integer counts, multiplying
  each class count once, summing in class order and using shared `nodeImpurity`.
  Gain is `parent - (W_left/W_parent)*leftImpurity - (W_right/W_parent)*rightImpurity`.
  Unit weights use S1/S3 unchanged and omit the `classWeights` payload.

### Categorical scoring rule

- **CS1:** Build level tables in original row order; form each candidate's child
  class counts by ascending code, then sum squares and `c log2(c)` in class order.
- **CS2:** The direct classifier uses the existing numpy parent impurity and the
  CS1 child counts with the S1 gain grouping.
- **CS3:** The worker classifier uses its count-based parent and CS1 child counts
  with the S3 gain grouping.
- **CS4:** The direct regressor evaluates child target slices in original row
  order; the worker uses level sums and right equals total minus left, rebuilding
  Fenwick trees for each absolute-error candidate.
- **CS5:** Non-unit class weights use the shared weighted gain on CS1 integer
  counts; unit weights retain CS2 or CS3.

LogisticRegression supports SGD, Adam, L-BFGS, and cyclic coordinate descent for
binary, one-vs-rest or multinomial single-label, and binary-indicator
multi-label outputs. All four solvers support `multiClass: 'multinomial'` with
their existing penalty rules; multinomial SGD and Adam shards run the TypeScript
`softmax-gradient` task, and L-BFGS and coordinate descent take an
`objective: 'multinomial'` field. Adam and coordinate descent support all
existing penalties; L-BFGS accepts only none/L2. Preserve independent sigmoid
semantics for multi-label outputs, apply class weights in the worker path, and
keep penalty updates aligned with hydrated inference. Tuning and nested CV
accept indicator targets; fixed CV and PCA pipelines do not support multi-label.

### PCA pipelines

The `pca-pipeline` training request combines one `PCAOptions` step with one
supported supervised estimator request. The orchestrator first fits PCA in the
PCA worker profile, then fits the estimator in its own worker profile using the
training projection and original targets. The pipeline result carries portable
PCA state without duplicating the full training projection and the estimator's
portable state. Hydration creates a `PCAPipeline` whose synchronous prediction
methods transform with the retained PCA state before delegating to the estimator.

MultinomialNB is rejected as a downstream estimator because PCA scores may be
negative. Pipeline option validation delegates to the existing estimator rules.
A classification pipeline has one class axis: outer and embedded `classLabels` are
compared on the originally submitted request, a conflict is `invalid-request` before any
source is read, and a single declaration is propagated to every candidate, refit and
hydrated result.
Random Search uses `pca.<option>` and `estimator.<option>` search paths and only
supports Random Search (not Hyperband). Nested cross-validation includes the
pipeline: each candidate PCA fit sees only its candidate-training rows; the
selected PCA is refit on all outer-training rows; outer holdouts are transformed
only with that fitted state. Fold fitting remains in workers, and caller-owned
source arrays remain unchanged.

### Tabular preprocessing in the engine

`validatePreprocessingMetadata` validates the per-column options through the shared resolver.
The fitted transform dispatches fitting, application and state handling through a per-kind handler table.
Its datetime handler uses `Intl.DateTimeFormat` for named-zone calendar parts in the orchestrator
worker and call-local bounded memos; UTC uses UTC date methods.

An opt-in request keeps an original-width request for transport and an encoded-width child
request for solver, validation and scoring. The orchestrator ingests raw rows, fits the
transformer from the training source (`fitTabularPreprocessor`), writes the encoded fitting
matrix once into shared memory, replaces the run's request with the encoded child, and
validates it at the encoded width, so PCA components are checked against the actual fit
width and the downstream estimator against its projection width. The child never carries
`preprocessing`, so no stage can preprocess twice. Validation rows are loaded raw and
transformed once with the frozen state before any prediction; a non-finite result is a
`numerical-failure` that releases the lock and writes no cache entry. The portable
`preprocessorState` is stored once on the outer fitted result.

For tuning, `prepareTabularTuning` learns one transform per distinct fitting partition (the
explicit-holdout training partition, each inner fold's complement and the search-training
partition used by the final refit), scans every transformed fit and holdout row in bounded
chunks for finiteness, checks the PCA component domain against each partition's encoded
width, and budgets the search at the widest width before any candidate is dispatched. Each
evaluation re-encodes its split into a fresh shared matrix; checkpoints store the fold's
`preprocessorState`, and a resumed rung is refused unless it matches that fold's transform.
`estimateCandidateMemory` accounts for full-width PCA covariance state: one squared Float64
partial per worker, the copies returned to the orchestrator, the reduced covariance and the
eigensolver's input copy, vectors and scratch.

Fixed and nested cross-validation compose these fits on the page. Outer assignments from the seeded
generator or supplied plan determine how to slice the raw rows. The fold's hydrated transformer is
applied to its holdout in the scoring realm. An outer-holdout overflow stops the run before the next fold.

Do not expose per-sample weights in `TrainingBatch` unless the relevant worker
algorithms consume them with behavior matching the estimator. The `classWeight` option of
LogisticRegression and SVC is not a per-sample batch weight; its keys are matched by
`String(label)` against the declared axis with own-property lookups.

## Tuning and nested cross-validation

The `TrainingClient.train` tuning overload preserves the target algorithm in
`TuningTrainingRun<TTarget>` and its best model and parameters. Custom structural
`TrainingClient` implementations must satisfy both this overload and the generic
fallback, or declare `train` as `TrainingClient['train']`. If cancellation settles
a run during asynchronous hydration, the client disposes any subsequently hydrated
native model, including native estimators inside pipelines or tuning results.

### Shared memory arithmetic and cost estimation

The tuning memory arithmetic lives in `src/training/tuning-memory.ts`: `computeTuningMemory(input, environment)`
returns every byte term (dataset, retained reports, per-trial, the compared total), the budget, the planned
evaluations and the concurrency plan from counts alone (`data` narrowed to its three counts, inner-fold sizes
instead of an assignment array). `planTuningMemory` in `training-engine.ts` is a thin wrapper: it tallies fold sizes
through the shared `tallyFoldSizes` only under the existing guard, calls `computeTuningMemory` with
`resolveTuningEnvironment()`, throws the unchanged over-budget message (built by `tuningMemoryExceededMessage`) and
returns the unchanged `TuningMemoryPlan`. The pca-pipeline concurrency override is applied by the post-ingest caller
through `effectiveTuningConcurrency`, which `estimateTrainingCost` also calls. The engine's `workerCount` is a
one-line wrapper over `workerSlotCount`. Schedules (`tuning-schedule.ts`, `fit-schedule.ts`) and the work-cost table
(`training-cost-models.ts`) are page-safe and import no orchestrator code; the module graph of
`training-cost.ts` excludes `training-engine.ts`, `Tuner.ts`, `WeightCache.ts` and worker entrypoints.

One fit is one estimator fit dispatched by the orchestrator: a `trainCandidate` call from `evaluate` or `finalize`,
a top-level pca-pipeline fit, or one algorithm dispatch of `executeRequest`. The test-only
`setFitObserverTestSeam(observer | null)` is invoked once per fit at exactly those four sites with
`{ kind: 'candidate' | 'refit' | 'request', algorithm }`; production code installs nothing, and a throwing observer
fails that fit, which the parity tests use to simulate failures. Any change to a fit schedule, tuning memory term,
per-model memory term, iteration default or dominant work term updates the shared functions and the parity tests;
see [Estimating training cost](../public-api/training-cost.md).

`crossValidate` is a page-side composition of sequential worker fits with fixed
options. Its seeded path uses the shared partition builder and fresh owned fold batches,
disposes each fold model and pools held-out diagnostics in source-row order.
Optional refit trains all rows once after the folds; the caller owns the returned
model and must dispose SVC/SVR models. Cancellation propagates to the active fit.
`diagnoseModel` computes the same diagnostics for a separate held-out provider.

Seeded partition-capacity rejections of `crossValidate`, `nestedCrossValidate` and
`stratifiedTrainTestSplit` are decided by the shared predicates in
`src/training/partition-feasibility.ts` (`foldCountIssue`, `firstClassBelow`,
`firstOuterTrainingShortfall`, `isValidTestRatio`, `holdoutQuotaBounds`), each called in place at
the position and with the message the entry point already used. `validateAllFoldCapacities` uses
`firstOuterTrainingShortfall`, whose closed form equals the per-class tally of the outer
assignment; the per-fold recheck on the real inner training labels stays as a backstop. The public
`checkStratifiedPartition` composes the same predicates; see
[Stratified partition feasibility](../public-api/stratified-partitions.md).

The page-side [partition plan](../public-api/partition-plans.md) builder constructs nested
outer, inner and optional refit assignments at the same seeded call sites. Given a supplied
plan, the page takes an owned snapshot and validates structure, keys, loaded targets and nested
multi-label coverage before the first outer fold. Supplied plans bypass the seeded stratified
class-capacity checks. The page hands each search its applicable inner IDs through the
existing `innerFoldAssignments` and `innerFoldCount` fields. The optional
`web-ml-partition-plans` IndexedDB store belongs to the calling page and stores
portable plan records. The orchestrator owns tuning checkpoints and training state.

Tuning is one orchestrator request under the same origin lock. Random Search
supports estimator families accepted by the training client. Resumable Hyperband
supports SGD and Adam for LinearRegression and PolynomialRegression; SGD, Adam,
L-BFGS, and coordinate descent for LogisticRegression; and SGD and Adam for
MLPClassifier and MLPRegressor. OLS remains the ordinary Linear/Polynomial
default and is not eligible for Hyperband. If a Hyperband Linear/Polynomial
request omits `solver`, use SGD as the iterative baseline.

One Hyperband resource unit is one full-model SGD/Adam update, one accepted
L-BFGS step including its capped line search, or one complete coordinate sweep.
Hyperband controls the iteration budget; reject `maxIter`, `maxIterations`, or
`nIterations` search dimensions. Validate all solver/penalty and
solver/learning-rate combinations before evaluation. L-BFGS candidates may use
only no penalty or L2.

Each checkpoint stores portable fitted parameters, objective history, and all
solver state needed to continue the same update sequence. Adam state includes
both moment arrays and the step count; L-BFGS stores its curvature-pair history;
coordinate descent stores its convergence state. Keep optimizer data in tuning's
IndexedDB checkpoints and remove it from the hydrated winner. Keep iteration
resource constraints, memory preflight, cache lifecycle, and scorer compatibility aligned with
[`hyperparameters.md`](../public-api/hyperparameters.md) and
[`current-limitations.md`](../public-api/current-limitations.md).
PCA pipelines participate in Random Search through namespaced PCA and estimator
options; they are not Hyperband targets. Nested CV may tune a PCA pipeline with
Random Search, preserving train-only PCA fitting at each inner and outer level.

Classifier searches may request binary `thresholdTuning` with `accuracy` or
binary `f1` through all three public entrypoints: a direct
`createTrainingClient().train(...)` hyperparameter-tuning request,
`createTuner().search(...)`, or `nestedCrossValidate(...)`. All three use the
same option shape, `{ positiveLabel?: ClassificationLabel }`. An ordinary
classifier fit request to `createTrainingClient().train(...)` does not tune a
threshold because it has no validation search. Candidate evaluators return
validation probabilities and positive indicators to the orchestrator; they do
not use the estimator's default `predict()` cutoff to rank that candidate. For
fold-aware searches, pool the candidate's inner out-of-fold probabilities before
choosing one cutoff. Each Hyperband rung selects a cutoff from that rung's
validation predictions. Fit the selected estimator on the full search-training
rows, then carry the selected cutoff and positive label with the tuning result.
Hydration applies the cutoff to the fitted classifier (or the downstream
estimator in a PCA pipeline); the classifier's portable JSON state preserves it.

This behavior is restricted to single-label binary classifiers with
`predictProba()`. LogisticRegression's fixed `threshold` and automatic selection
cannot be combined. Multiclass and LogisticRegression multi-label prediction
policies are not inferred by the binary tuner. SVC must train calibrated
probabilities with `probability: true` in its fixed options, or a probability
search domain whose every value is `true`.

Nested cross-validation is a page-side composition layer. It may build seeded
fold assignments from caller-owned typed arrays, emit fresh owned batches, call
the fold-aware tuner, and score outer holdouts with synchronous estimator
prediction. It must not run fitting kernels on the page, mutate or transfer
caller-owned source arrays, or retain fitted models across outer folds.

For nested cross-validation:

- seed generated fold assignments, stratifying single-label classifier folds and shuffling
  regression folds without stratification. Use validated assignments for supplied plans;
- for multi-label LogisticRegression, iteratively stratify the full indicator rows when generating
  folds. Validate positive and negative coverage for each label in every fold and training
  complement for seeded and supplied assignments. Direct inner CV preserves caller assignments
  and validates the same coverage;
- aggregate each candidate's scores across all inner folds before ranking or
  Hyperband promotion;
- when binary threshold tuning is requested, pool inner out-of-fold probabilities
  and select the cutoff before evaluating the untouched outer fold;
- refit the selected candidate on all outer-training rows before outer scoring;
- score only the untouched outer fold;
- keep fold checkpoints separate in IndexedDB; and
- release each fold's temporary arrays and fitted model before advancing. Seeded single-label and
  regression runs hash inner assignments one fold at a time. Seeded multi-label runs prepare all
  inner assignments before the first outer fold to validate coverage. Supplied plans keep their
  owned snapshot for the run.

The utility runs outer folds sequentially under the origin lock. The final nested-CV result keeps
no fitted fold models. Two opt-in request fields add retained data:

- `includeTrials` copies each outer search's `trials` and `bestTrialId` onto its fold result
  (memory `outerFolds × trials × innerFolds` doubles plus parameter objects). Nested searches pass no
  `trialMetrics`, so these summaries carry `foldScores` but no `metrics`.
- `refit` repeats the same inner search over all rows after the outer folds. Seeded runs generate
  the refit assignment with `deriveSeed(randomState ?? 0, outerFolds + 1)` and apply the usual
  generation and capacity rules. Outer fold `f` uses partition argument `f + 1`, and the outer
  assignment uses the raw seed. With a supplied plan, refit requires the plan's `refitAssignments`.
  Both paths validate their refit assignment before the first outer fold so a failure produces
  `invalid-request` before any fit. Events `refit-start`, `refit-progress` and
  `refit-complete` precede `completed`. Checkpoint keys already contain the engine's per-run id and each
  search clears its entries when it ends, so no key change is needed. The caller owns the returned model;
  the run disposes it on failure or cancellation after hydration.

`onModel` is a page-side hook passed in the run options of `crossValidate`, `nestedCrossValidate` and
`holdoutValidate`, never in a request, so it is never structured-cloned, cached or sent to a worker. It receives hydrated
models only: each outer winner and the refit model (never inner-search models), sequentially and awaited;
`holdoutValidate` calls it once with `kind: 'holdout'` after evaluation collection and before `fold-complete`.
See the [duration definitions](../public-api/timing.md#duration-definitions) for hook and disposal timing. A
throwing or rejecting hook fails the run with `TrainingError` code `callback-failed` (message `onModel
hook failed: …`, original value as `cause`); an abort while a hook is pending settles the run as
cancelled without waiting and disposes the model and the hook's feature tensors at settlement. The
shared implementation is `src/training/fitted-model-hook.ts`.

Error codes include `callback-failed` beside `invalid-request`, `unsupported-algorithm`,
`environment-not-supported`, `worker-startup-failed`, `worker-crashed`, `worker-protocol-error`,
`numerical-failure`, `wasm-out-of-memory`, `worker-timeout` and `storage-unavailable`. It is raised only
on the page and is never retriable.

Tuning results carry per-partition `foldScores` on each trial summary and `bestTrialId` on the result;
the winner payload crosses the worker boundary by structured clone and `hydrate.ts` copies `bestTrialId`
only when present, so entries stored under a caller `cacheKey` before these fields existed hydrate
without them. Trial reports are isolated from trial status: a non-fatal, non-abort report failure keeps
the score and records `metricsError`.

## LIBSVM-specific integration

SVC and SVR fit one complete training set in one SVM worker. The worker result is
portable model state imported into the initialized page-realm module. Native
polls read shared cancellation during the synchronous fit; termination remains
a fallback if an internal worker fails to acknowledge cancellation. Preserve
the stock C-SVC one-vs-one and epsilon-SVR API, supported kernels, and native
ownership boundaries. Do not invent unsupported loss histories, sample weights,
or OVR output.

The canonical detailed build, bridge, API, state, and change requirements are in
[`svm.md`](svm.md).

## Partitioned classifier evaluation and holdout

The page-side holdout run uses the stratified splitter for a seeded request. A supplied holdout plan
provides the validation indices and the run uses their ascending complement for training. Either
path makes exactly one worker training request. It emits fold-start with index 0 and count 1, forwards fold-progress, then fold-complete with held-out accuracy in both score fields, followed by a payload-free completed event. Failure and cancellation each emit one terminal event, close the stream and reject both promises with the same error. See the [duration definitions](../public-api/timing.md#duration-definitions) for run and fit timing. With `returnFit` the run keeps the hydrated model, preprocessor and a page-side fit duration in `result.fit` and does not dispose the model; it disposes it exactly once on failure, on cancellation and when the signal aborts after the run body returned but before settlement. `returnFit` and `onModel` are never placed in the worker training request.

Fixed and nested CV collect opt-in held-out outputs while each fit is alive. Resubstitution uses only that fit’s training complement and its frozen preprocessing/PCA state; baselines count that same complement. Probability matrices are collected only when needed, with one partition’s training scratch at a time. Collection and pooling check cancellation, and fits are disposed on failure, cancellation or completion.
