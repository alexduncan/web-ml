# Estimating training cost

`estimateTrainingCost(input, options?)` reports, before a run starts, how many model fits a request will perform,
how much memory it needs, and a unitless measure of its work. It takes the request you would pass to `train`,
`crossValidate`, `holdoutValidate`, `createTuner().search` or `nestedCrossValidate`, tagged with that entry point,
and returns a plain object. It is exported from the package root.

The function is synchronous and has no side effects. It reads counts (`sampleCount`, `featureCount`,
`targetCount`), request fields, caller-supplied `innerFoldAssignments` or partition plans (request data, not
rows), optional `classCounts`, and device values. It never calls `load`, never iterates `batches`, never creates a
`Worker`, takes a Web Lock, opens IndexedDB, caches anything or mutates the request. It holds no state between
calls, equal inputs give deep-equal results, and a `randomState` never changes any field.

## Types

```ts
interface TrainCostEstimateInput {
	readonly kind: 'train';
	readonly request: TrainingRequest; // a tuning request is estimated as 'tune'
}
interface CrossValidationCostEstimateInput<A extends CrossValidationAlgorithm = CrossValidationAlgorithm> {
	readonly kind: 'cross-validate';
	readonly request: CrossValidationRequest<A>;
}
interface HoldoutCostEstimateInput<A extends NestedCVClassifier = NestedCVClassifier> {
	readonly kind: 'holdout';
	readonly request: HoldoutValidationRequest<A>;
}
interface TuningCostEstimateInput<
	A extends Exclude<TrainingAlgorithm, 'hyperparameter-tuning'> = Exclude<TrainingAlgorithm, 'hyperparameter-tuning'>
> {
	readonly kind: 'tune';
	readonly request: TunerSearchRequest<A>;
}
interface NestedCostEstimateInput<A extends NestedCVAlgorithm = NestedCVAlgorithm> {
	readonly kind: 'nested';
	readonly request: NestedCrossValidationRequest<A>;
}
type TrainingCostEstimateInput =
	| TrainCostEstimateInput
	| CrossValidationCostEstimateInput
	| HoldoutCostEstimateInput
	| TuningCostEstimateInput
	| NestedCostEstimateInput;

interface TrainingCostEstimateOptions {
	/** Rows per encoded class (index = class code). Makes stratified fold shapes exact. */
	readonly classCounts?: readonly number[];
	readonly environment?: {
		readonly hardwareConcurrency?: number; // positive integer
		readonly deviceMemoryGiB?: number; // positive and finite
		readonly sharedMemory?: boolean;
	};
}

interface TrainingCostStage {
	readonly kind: 'fit' | 'folds' | 'search' | 'refit' | 'refit-search';
	readonly outerFold?: number; // nested searches only, 0-based
	readonly sampleCount: number; // rows this stage fits on (its largest partition)
	readonly fitCount: number;
	readonly peakMemoryBytes: number;
	readonly plannedMemoryBytes: number; // >= peakMemoryBytes
	readonly concurrentEvaluations: number; // 0 for a search stage over budget; 1 for advisory stages
	readonly workCost: number;
}

interface TrainingCostEstimate {
	readonly fitCount: number;
	readonly peakMemoryBytes: number;
	readonly plannedMemoryBytes: number;
	readonly memoryBound: 'exact' | 'upper-bound';
	readonly memoryBasis: 'budget-check' | 'advisory';
	readonly memoryBudgetBytes: number | null;
	readonly exceedsBudget: boolean;
	readonly workCost: number;
	readonly workCostFamily: string;
	readonly maxWorkers: number | null;
	readonly concurrentEvaluations: number;
	readonly environment: {
		readonly hardwareConcurrency: number;
		readonly deviceMemoryGiB: number | null;
		readonly sharedMemory: boolean;
	};
	readonly stages: readonly TrainingCostStage[];
}

function estimateTrainingCost(
	input: TrainingCostEstimateInput,
	options?: TrainingCostEstimateOptions
): TrainingCostEstimate;
```

The request objects of the five entry points cannot be told apart by shape (a cross-validation and a holdout
request are both `{ algorithm, data, … }`), so `kind` names the entry point. There is one overload per kind, each
repeating that entry point's own algorithm constraint, so any request the entry point accepts, whether a literal
for one algorithm or a variable typed with the entry point's widest instantiation, is accepted unchanged. A
sixth overload accepts an already widened `TrainingCostEstimateInput` value. A regression algorithm with
`'holdout'`, `'pca-pipeline'` with `'cross-validate'`, and an unknown `kind` are compile-time errors; at run time
an unknown `kind` throws `invalid-request`. The result is a fresh object: mutating it has no effect on later calls.

## Stages and fit counts

A fit is one estimator fit dispatched by the orchestrator: a candidate or refit fit inside a search, or one
algorithm dispatch of a request. A `pca-pipeline` fit counts once; a polynomial regression's internal solve is not
a separate fit. `fitCount` is the **scheduled** count. It equals the number of fits a run performs when no fit
fails and nothing is cancelled, for every kind and strategy, and it is otherwise an **upper bound**: a failing
fold skips the rest of its trial; a failed Hyperband entrant is never promoted, but its slot still counts toward
the next rung's keep count (`max(1, ceil(entrants / eta))`), so a rung usually shrinks only when many entrants
fail; an all-failed search skips its final refit; a fatal error or cancellation stops scheduling. Callers that need
the dispatched count after a run read the run's own results.

| Entry point                      | Stages                                                                          | `fitCount`                                                             |
| -------------------------------- | ------------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| `train` (non-tuning)             | `fit`                                                                           | 1                                                                      |
| `train` (tuning request), `tune` | `search`                                                                        | `E × F` plus 1 with inner folds; see below                             |
| `cross-validate`                 | `folds`, then `refit` when `refit` is `true`                                    | `folds + (refit ? 1 : 0)`                                              |
| `holdout`                        | `fit`                                                                           | 1                                                                      |
| `nested`                         | one `search` per outer fold (`outerFold` set), then `refit-search` when `refit` | `outerFolds × (E × innerFolds + 1) + (refit ? E × innerFolds + 1 : 0)` |

`E` is `nTrials` for random search, and for Hyperband the planned evaluation count (the sum of every bracket's
rung sizes, the count the tuner's `totalTrials` reports; `{ maxResource: 9, eta: 3 }` gives 23). `F` is
`innerFoldCount` for a fold search, whose winner is refitted once (the `+ 1`), and 1 for an explicit holdout search,
which reuses its champion and has no refit. Every term is multiplied by the work-cost entry's
`fitsPerEstimatorFit` (1 for every algorithm today). Top-level `fitCount` and `workCost` are sums over stages;
`peakMemoryBytes`, `plannedMemoryBytes` and `concurrentEvaluations` are maxima.

Holdout sizes follow the run: a holdout request on `N` rows scores `round(testRatio × N)` rows and fits the
remaining `N − round(testRatio × N)` (for example 50 rows at 0.3 give 35 and 15). Fold sizes follow the chunk rule
that fold assignment applies to each stratification group: fold `f` of a group of `g` rows holds
`floor((f + 1) g / folds) − floor(f g / folds)` rows. A caller-supplied partition plan or
`innerFoldAssignments` array gives exact sizes by tallying its assignments. Fold and holdout sizes depend only on
class sizes, fold count and fold index, never on a seed.

## Memory

### Tuning and nested runs: the budget check

For `tune`, a tuning `train` request and every search of a `nested` run, `peakMemoryBytes` is exactly the value the
orchestrator's budget check compares with `memoryBudgetBytes`: the dataset, retained reports and one live
candidate (`datasetBytes + retainedReportBytes + perTrialBytes`). It is computed by the same function as the
check, so the figures cannot drift. `memoryBasis` is `'budget-check'`, `memoryBudgetBytes` is the request's budget
or the default, `maxWorkers` is the resolved requested worker count, and `exceedsBudget` is
`peakMemoryBytes > memoryBudgetBytes`, the run's exact failure condition. With an upper bound, `exceedsBudget:
false` guarantees the check passes; `true` means it may fail.

Per stage, `plannedMemoryBytes` is the figure at the concurrency the run uses and is never below
`peakMemoryBytes`:

- Within budget, `concurrentEvaluations` is the planner's concurrency (1 for a `pca-pipeline` search, whose
  concurrency the engine forces to 1) and `plannedMemoryBytes = datasetBytes + retainedReportBytes +
  concurrentEvaluations × perTrialBytes`, never above the budget.
- Over budget, the run fails before any evaluation, so `concurrentEvaluations` is 0 for every algorithm and
  `plannedMemoryBytes = peakMemoryBytes`, the least the run would need.

**Planner row count.** The planner's dataset term counts the rows of the provider it receives. For a fold search
that is the training data. For a holdout search the client passes the training and validation data combined, so the
planner counts `trainingData.sampleCount + validationData.sampleCount`; a nested search counts the stage's own
rows. A stage's `sampleCount` stays the rows one fit trains on. `featureCount` and `targetCount` are the training
provider's.

**Encoded width.** With `preprocessing` the dataset term uses the encoded width plus raw storage at the source
width (`rows × featureCount × 8`). The width comes from column metadata alone, never rows: a numeric or ordinal
column contributes one column, a datetime column contributes its selected outputs (two per cyclical selection,
one per calendar, elapsed or weekend selection), every enabled missing indicator adds one, and a one-hot column
contributes at most its transport dictionary plus one when a constant fill value lies outside it, capped by
`maxCategories` (the infrequent bucket is part of the capped value width). Numeric, ordinal and datetime widths are
exact for a valid fit; any one-hot column makes the figure an upper bound because the observed labels and their
grouping depend on the fit rows.

### Plain training, cross-validation and holdout: advisory

`train` (non-tuning), `crossValidate` and `holdoutValidate` have no budget. Their figure is advisory:
`memoryBasis: 'advisory'`, `memoryBudgetBytes` and `maxWorkers` are `null`, `exceedsBudget` is `false`, and every
stage has `concurrentEvaluations` 1 and `plannedMemoryBytes = peakMemoryBytes`, because folds and fits run one at a
time. The stage peak is

`peakMemoryBytes = candidateBytes + datasetBytes + partitionBytes + evalScratchBytes`

where each term is the planner's own form evaluated at the rows the entry point materialises, fits and scores:

- `datasetBytes = N × (W + T) × 8 + rawBytes` for `N` materialised rows, encoded width `W` (`featureCount` without
  preprocessing), `T` targets and `rawBytes = N × featureCount × 8` with preprocessing (else 0). `N` is `n` plus
  the `validation` rows for `train`, and `n` for fold and holdout stages.
- `partitionBytes` equals `datasetBytes` for fold and holdout stages (the assembled partition copy) and 0 for
  `train`.
- `candidateBytes` is the per-model memory estimate of the algorithm at the fit rows, with
  `workerSlotCount(fitRows, 4)` compute workers (1 for support-vector models).
- `evalScratchBytes` is the evaluation scratch of the scored rows. No fixed-option cross-validation scorer retains
  rows or probabilities, so it is `min(scoredRows, 4096) × max(1, T) × 8`.

A `crossValidate` stage reports the maximum over folds. A classifier without `classCounts` has unknown fold sizes
and uses the bound "fit rows `n`, scored rows `n − (folds − 1)`", flagged `'upper-bound'`. The figure ignores
`sharedMemory`. The candidate term is the same per-model estimate the budget check uses, so both figures include
the model-specific terms: the MLP best-weight copy (`8 × parameters` bytes when restoration is in effect, which
`earlyStopping` enables by default), multinomial logistic regression's optimiser state (`22 × K × (featureCount + 1)
× 8` bytes) and, with coordinate descent, its `n × K × 8`-byte logit buffer, and the decision tree categorical-split
level table.

`memoryBound` is `'exact'` for dense requests and for preprocessing with only numeric, ordinal or datetime
columns when the fold sizes are exact. It is `'upper-bound'` with any one-hot column, for a nested multi-label
request, for a stratified nested classifier without `classCounts`, and for a classifier `crossValidate` without
`classCounts`.

## Options

**`classCounts`** holds the rows per encoded class (non-negative safe integers). It makes stratified fold shapes
exact for `crossValidate` and nested classifiers. The class axis is the declared `classLabels` length when labels
are declared (then `classCounts.length` must equal it; zero entries are allowed) and otherwise `classCounts.length`.
The counts must sum to `sampleCount`. A nested single-label classifier with neither `classLabels` nor `classCounts`
throws `invalid-request`, because nested cross-validation resolves its class axis from the rows; without declared
labels the last count must be positive, as that run resolves the axis `0..max(target)`.

**`environment`** overrides device values the run would read: `hardwareConcurrency` (a positive integer),
`deviceMemoryGiB` (positive and finite) and `sharedMemory`. Omitted fields are probed on the calling thread with
exactly the engine's readers: `navigator.hardwareConcurrency` with `0` or missing resolving to 2, `navigator.deviceMemory`
(non-finite or non-positive values resolve to `null`), and `SharedArrayBuffer` with cross-origin isolation. The
resolved values are echoed in `result.environment`. Parity with a run is exact given equal values; page and
orchestrator report the same values in Chromium, other engines expose no `deviceMemory` on either side, and an
explicit `memoryBudgetBytes` or `maxWorkers` removes the dependence on probing. The default budget is
`min(256 MiB, floor(0.1 × deviceMemoryGiB × 2^30))` bytes (128 MiB when device memory is unavailable) and the default worker
count is `max(1, hardwareConcurrency − 1)`.

**Preprocessing without shared memory.** Every entry point fails at ingestion with `environment-not-supported`
when `preprocessing` is set and shared memory is unavailable. The estimator therefore throws `TrainingError`
`environment-not-supported` (`'estimateTrainingCost: tabular preprocessing requires SharedArrayBuffer and
cross-origin isolation; pass options.environment.sharedMemory to estimate for another environment.'`) for every
kind, after request validation and before any memory figure. A caller estimating for a cross-origin-isolated
orchestrator from a page that is not isolated passes `sharedMemory: true`. Dense budgeted runs do not need shared
memory; without it each concurrent evaluation also holds transfer copies of the dataset, which the figure includes.
If an allocation failure makes a run fall back to non-shared buffers after ingestion, the run needs the extra
copies this estimate (which probes shared memory) omits; such a run is already near exhaustion.

## Work cost

`workCost` is the sum of per-fit work and per-scored-row prediction work, taken from a table keyed by algorithm:

| Algorithm                                               | Fit work                                                                                                                                                                             | Predict work per row |
| ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------- |
| `linear-regression`, `polynomial-regression`            | OLS `n·p² + p³`; iterative `n·p·I` (`p` is the expanded width for polynomial)                                                                                                        | `p`                  |
| `logistic-regression`                                   | `n·p·M·I`; `M` is 1 for two classes, `K` for one-vs-rest and multinomial, the target count for multi-label; L-BFGS multiplies by 20, multinomial coordinate descent costs `n·K²·p·I` | `p·M`                |
| `mlp-classifier`, `mlp-regressor`                       | `n·P·I`, `P` = parameter count with the engine's default hidden layer                                                                                                                | `P`                  |
| `support-vector-classifier`, `support-vector-regressor` | `n²·p`                                                                                                                                                                               | `n·p`                |
| `k-neighbors-*`                                         | `n·p`, or `n·p·⌈log2(n+1)⌉` with a tree index                                                                                                                                        | `n·p`                |
| `decision-tree-*`                                       | `n·p·⌈log2(n+1)⌉·D` plus pruning and categorical-split terms; `D = min(maxDepth, maxLeafNodes − 1)`                                                                                  | `D`                  |
| `gaussian-nb`, `multinomial-nb`, `bernoulli-nb`         | `n·p·K`                                                                                                                                                                              | `p·K`                |
| `k-means`                                               | `n·p·k·I`                                                                                                                                                                            | `p·k`                |
| `pca`                                                   | `n·p² + p³`                                                                                                                                                                          | `p·c`                |
| `pca-pipeline`                                          | PCA term plus the estimator term at the retained width                                                                                                                               | sum of both          |

`n` is the fit rows, `p` the delivered width (the encoded width with preprocessing), `K` the class count (the
declared label count, else `classCounts.length`, else 2) and `I` the iteration limit resolved with the engine's own
defaults (1000 for linear and logistic regression, 200 for MLP, 300 for K-means; an MLP's `earlyStopping` never
raises `maxIter`, so `workCost` stays an upper bound). A Hyperband evaluation uses the resource it adds as `I`. A
search charges every planned evaluation across its folds, taking the worst-case value of each searched domain key,
plus the winner's refit. Scored partitions are every validation fold or holdout partition scored after a fit,
including a plain `train` request's `validation` rows and the outer folds of a nested run. Refits score nothing.

`workCostFamily` is the model family of the algorithm (for example `'linear'`, `'neural-networks'`). The figures
are order-of-magnitude, worst-case counts (iteration limits, balanced trees), comparable only between
configurations of one family, and are not a time. Compare estimates of different families only through
`fitCount` and memory. A later request may add a calibrated time helper.

## Validation and overflow

The estimator validates only what it reads and throws `TrainingError` `invalid-request` synchronously for: an
unknown `kind` or a non-object request; counts that are not non-negative safe integers; `folds`, `outerFolds`,
`innerFolds` or `innerFoldCount` that are not integers of at least 2; `nTrials` that is not a positive safe
integer; Hyperband fields (with the scheduler's own messages); `testRatio` outside `(0, 1)`; `innerFoldAssignments`
that are not a `Uint32Array` with one entry per training row, hold a value at or above `innerFoldCount`, leave a
fold empty or lack `innerFoldCount`; `maxWorkers` and `memoryBudgetBytes` (with the planner's messages); invalid
`classCounts` or class-label combinations; and invalid `environment` values. Other request errors are the entry
point's to report: the estimate of a request the entry point rejects is meaningless.

Every returned count and byte figure is a safe integer, and overflow is reported by three rules:

1. A budgeted stage throws what the orchestrator's check throws for the same input: `wasm-out-of-memory`
   `'The tuning memory estimate exceeds safe integer range.'` for an unsafe dataset or model term, and, for an unsafe
   later term (retained reports, evaluation scratch, per-trial or total), `wasm-out-of-memory` with the check's
   over-budget message carrying that figure. A safe over-budget figure does not throw; it returns
   `exceedsBudget: true`.
2. An advisory stage with an unsafe figure throws `wasm-out-of-memory`
   `'estimateTrainingCost: the memory estimate exceeds safe integer range.'`.
3. A fit count that is not a safe integer throws `invalid-request`
   `'estimateTrainingCost: the fit count exceeds safe integer range.'`. A work cost that is not finite throws
   `invalid-request` `'estimateTrainingCost: the work cost is not finite.'`.

When several overflow, every stage's memory figure is evaluated first (rules 1 and 2, in stage order), then the
fit count, then the work cost. A huge `nTrials` together with `trialMetrics` therefore reports the memory error,
which is also what the run reports before dispatching any fit.

## Keeping the estimate in step

The budget check and the estimator share their arithmetic in `src/training/tuning-memory.ts`
(`computeTuningMemory`), with schedules in `tuning-schedule.ts` and `fit-schedule.ts` and the work table in
`training-cost-models.ts`. A change to a fit schedule, a tuning memory term, a per-model memory term, an iteration
default or a model's dominant work term must change those shared functions rather than add a parallel formula, and
must extend the parity tests (`training-cost-parity.test.ts`) that compare the estimator with observed fits and with
the budget check at `peakMemoryBytes − 1` and `peakMemoryBytes`. A meta-estimator registers a work-cost entry with
`fitsPerEstimatorFit` (orchestrator fits per estimator fit) and `subModelsPerFit` (sub-models one fit trains, used
only by the entry's own formulas) and computes its work as the sum of base-entry work at each sub-fit's rows.

## Standalone example

```ts
import { estimateTrainingCost, type DatasetProvider } from 'web-ml';

// The estimator reads only the counts; the rows are never loaded.
const data: DatasetProvider = {
	sampleCount: 20_000,
	featureCount: 30,
	targetCount: 1,
	async load() {
		throw new Error('The estimator never loads rows.');
	}
};

const estimate = estimateTrainingCost({
	kind: 'nested',
	request: {
		algorithm: 'logistic-regression',
		data,
		classLabels: [0, 1],
		outerFolds: 5,
		innerFolds: 3,
		searchSpace: { maxIter: { kind: 'integer', min: 50, max: 400 } },
		scoring: 'accuracy',
		strategy: { kind: 'random-search', nTrials: 12, randomState: 7 },
		randomState: 1
	}
});

console.log(estimate.fitCount); // 5 × (12 × 3 + 1) = 185 scheduled fits
console.log(estimate.peakMemoryBytes, estimate.memoryBound);
if (estimate.exceedsBudget) console.warn('The memory budget would reject this search.');
```
