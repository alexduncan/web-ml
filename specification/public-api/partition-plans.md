# Shared partition plans

Create a partition plan to evaluate multiple estimators on the same held-out source rows. Fixed
cross-validation uses a k-fold plan, nested cross-validation uses a nested plan, and classifier
holdout uses a holdout plan. Each training split is the ascending complement of its validation
rows. A provider assigns source indices in the order it writes rows through `load`.

Creation, validation, JSON encoding and score pairing are synchronous and page- or worker-safe.
The evaluation entry points compose worker-backed fits. The optional store uses the calling
origin's IndexedDB.

## Plan types

```ts
type PartitionPlanKind = 'k-fold' | 'nested' | 'holdout';
type PartitionTask = 'classification' | 'regression' | 'multi-label';

interface PartitionTargetBinding {
	readonly width: number;
	readonly digest: string;
}

type PartitionProvenance =
	| { readonly source: 'caller' }
	| {
			readonly source: 'seeded';
			readonly generator: 'xorshift32-fisher-yates/1';
			readonly randomState: number;
			readonly task: PartitionTask;
			readonly stratification: 'class' | 'multi-label-iterative' | 'none';
			readonly testRatio?: number;
	  };

interface PartitionPlanBase {
	readonly format: 'web-ml/partition-plan';
	readonly version: 1;
	readonly kind: PartitionPlanKind;
	readonly sampleCount: number;
	readonly targets: PartitionTargetBinding;
	readonly provenance: PartitionProvenance;
	readonly datasetKey?: string;
	readonly partitionKey: string;
}

interface KFoldPartitionPlan extends PartitionPlanBase {
	readonly kind: 'k-fold';
	readonly folds: number;
	readonly assignments: Uint32Array;
}

interface NestedPartitionPlan extends PartitionPlanBase {
	readonly kind: 'nested';
	readonly outerFolds: number;
	readonly innerFolds: number;
	readonly outerAssignments: Uint32Array;
	readonly innerAssignments: readonly Uint32Array[];
	readonly refitAssignments?: Uint32Array;
	readonly refitKey?: string;
}

interface HoldoutPartitionPlan extends PartitionPlanBase {
	readonly kind: 'holdout';
	readonly validationIndices: Uint32Array;
}

type PartitionPlan = KFoldPartitionPlan | NestedPartitionPlan | HoldoutPartitionPlan;
```

`assignments` and `outerAssignments` have one zero-based validation fold ID per source row.
`innerAssignments[f]` uses the row order of outer fold `f`'s ascending training complement.
`refitAssignments` uses all source rows and is present exactly when `refitKey` is present.
`validationIndices` is a strictly ascending, nonempty subset of source rows.

Plans own copies of their typed arrays. The plan object, its target binding and provenance,
and the outer list of inner assignments are frozen. Treat the typed arrays as read-only.
Changes to their contents fail structural or key validation when a plan is used.

## Creating plans

```ts
interface PartitionTargetsInput {
	readonly targets: Float64Array;
	readonly targetCount?: number;
	readonly datasetKey?: string;
}

type CreatePartitionPlanInput = PartitionTargetsInput & (
	| { readonly kind: 'k-fold'; readonly task: PartitionTask; readonly folds: number; readonly randomState?: number }
	| { readonly kind: 'nested'; readonly task: PartitionTask; readonly outerFolds: number;
	    readonly innerFolds: number; readonly refit?: boolean; readonly randomState?: number }
	| { readonly kind: 'holdout'; readonly testRatio: number; readonly randomState?: number }
);

function createPartitionPlan(input: CreatePartitionPlanInput): PartitionPlan;
function partitionPlanFromAssignments(input: PartitionAssignmentsInput): PartitionPlan;
function loadPartitionTargets(data: DatasetProvider, options?: { readonly signal?: AbortSignal }): Promise<Float64Array>;
```

`createPartitionPlan` narrows its result when the input has a known kind. Given inputs an
evaluation run accepts, the plan's assignments and result key match what the seeded run uses
byte for byte. Use the same row order, targets, width, task, counts, seed and, for nested refit,
the same refit setting. Seeded plans default to seed zero and use the versioned
`xorshift32-fisher-yates/1` generator. Its initial state and traversal are those of
[`stratifiedTrainTestSplit`](metrics.md#reproducible-partitions). Single-label folds stratify by
encoded class, regression shuffles without stratification, and multi-label folds use iterative
stratification. Holdout generation is single-label stratification.

Nested generation uses the original seed for the outer assignment and a derived seed for each
inner assignment. The derivation starts with the unsigned 32-bit value
`Math.trunc(seed) ^ Math.imul(partition, 0x9e3779b1)`. XOR that value with its unsigned
16-bit right shift, multiply it modulo 2³² by `0x7feb352d`, then XOR it with its unsigned
15-bit right shift and take the unsigned result. The partition argument is `f + 1` for outer
fold `f` and `outerFolds + 1` for refit. Creation includes refit by default. A seeded
evaluation run generates refit assignments only when it requests refit. Future algorithms
that change seeded assignments need a new generator ID.

`partitionPlanFromAssignments` accepts `PartitionTargetsInput` and `kind`, plus `folds`
and `assignments` for k-fold, `outerFolds`, `innerFolds`, `outerAssignments`,
`innerAssignments` and optional `refitAssignments` for nested, or `validationIndices`
for holdout. Each assignment must be a `Uint32Array`. Every declared fold must receive a
row. An inner array has one ID per row in its outer training complement, and a refit array
has one ID per source row. The count of inner folds is at most the smallest outer complement.
Caller plans record `{ source: 'caller' }`. They can represent groups assigned entirely to
one fold when the caller provides appropriate assignments.

`targetCount` defaults to one. It is a positive safe integer and must be one for seeded
classification or any holdout. The target array must be nonempty and have a length divisible
by the target width. The resulting `sampleCount` must be between 2 and 4,294,967,295 inclusive.
Single-label seeded classification and holdout require integer codes from 0 through
4,294,967,295. Fold counts are integers from two through the applicable row count.
`datasetKey` is an optional caller label of 1–256 UTF-16 code units.

Both creation functions throw `TrainingError` with code `invalid-request` for invalid
inputs. Their validation messages start with the function name and a colon. An out-of-range
fold ID reports `fold id out of range at row ${i}.` and an empty fold reports
`fold ${f} is empty.`. A wrong inner length reports
`innerAssignments[${f}] must have ${m} entries.`. In seeded nested creation, a small
outer complement reports
`createPartitionPlan: outer fold ${f} leaves ${m} training rows, fewer than ${innerFolds} inner folds.`.
Stratification failures carry the splitter's original messages. The builders lack estimator,
label-axis and priors information, so a run can still reject a successfully created plan.
Use [`checkStratifiedPartition`](stratified-partitions.md) to check seeded class capacity.

`loadPartitionTargets` calls the provider once in the evaluation row order. It allocates
`sampleCount × featureCount` feature values and `sampleCount × targetCount` target values,
forwards the optional signal and returns the owned targets. Allocation, provider and
cancellation failures propagate to the caller.

## Target binding and keys

`targets.digest` is `fnv1a64:` followed by 16 lowercase hexadecimal digits. Hash the targets
in source-row order as IEEE-754 binary64 values, little-endian. Encode signed zero as positive
zero and every NaN as the bit pattern `0x7ff8000000000000`. Use the 64-bit FNV-1a offset
`0xcbf29ce484222325`. For each byte, XOR it with the current state and multiply by
`0x100000001b3` modulo 2⁶⁴.

| Target values            | Digest                     |
| ------------------------ | -------------------------- |
| Empty stream             | `fnv1a64:cbf29ce484222325` |
| `[0]` or `[-0]`          | `fnv1a64:a8c7f832281a39c5` |
| `[1, 2]`                 | `fnv1a64:2f121cea1c5c97f8` |
| `[NaN]` with any payload | `fnv1a64:aa96293229a2e940` |

Both `partitionKey` and `refitKey` use the same hash and the prefix `wmlpk1:`. The stream
starts with the ASCII bytes of the applicable tag, without a terminator. Append the sample
count as a little-endian unsigned 32-bit integer, then the target width and numeric digest as
little-endian unsigned 64-bit integers. Append these fields as little-endian unsigned 32-bit
integers, with arrays in their stored order and without separate array lengths.

| Tag       | Remaining fields                                                                |
| --------- | ------------------------------------------------------------------------------- |
| `k-fold`  | `folds`, `assignments`                                                          |
| `nested`  | `outerFolds`, `innerFolds`, `outerAssignments`, then each `innerAssignments[f]` |
| `holdout` | `validationIndices`                                                             |
| `refit`   | `innerFolds`, `refitAssignments`                                                |

For four single-target rows `[0, 0, 1, 1]`, the digest is `fnv1a64:5f673ae75f942905`.
Two folds assigned as `[0, 1, 0, 1]` give `wmlpk1:bd78ee94007a73cd`. A nested plan with
two outer and two inner folds, outer IDs `[0, 0, 1, 1]`, inner IDs `[0, 1]` for each
outer fold and refit IDs `[0, 1, 0, 1]` gives `wmlpk1:65323e11e61d11cf` for the
partition and `wmlpk1:c493f55e5f39d880` for refit. Holdout indices `[1, 2]` give
`wmlpk1:b69ebf411c991356`.

Provenance and `datasetKey` are outside the key. A caller plan and a seeded plan with the
same binding and assignments have equal keys. Changing a seed changes the partition key
when it changes the assignments. Refit assignments have their own key and leave the
score-bearing partition key unchanged.

The binding covers row count, width and the target sequence. Feature edits and permutations
among rows with identical targets can pass this check. Applications can use `datasetKey`
to label the data. The digest is for detecting mismatches. It provides no cryptographic
integrity or confidentiality.

## Using plans in evaluation

Set `partitions` on `crossValidate`, `nestedCrossValidate`, or `holdoutValidate` with the
matching kind. Nested validation accepts both providers and the deprecated source arrays.
A supplied plan provides the fold counts. A request can still supply matching fold counts.
Code that reads a request's `folds`, `outerFolds` or `innerFolds` must handle their absence
on the planned branch.

The run snapshots and validates the plan before any fit. Errors go through the `failed`
event and the rejected result, with code `invalid-request`. A plan failure emits no
`fold-start` or `outer-fold-start`. The table gives the plan checks in order. Other
request checks still apply at their existing validation points.

| Phase | Check                                                                      | Message                                                                         |
| ----- | -------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| A     | Malformed plan, invalid structure or key mismatch                          | `Invalid partition plan: ${reason}`                                             |
| A     | Wrong kind                                                                 | `partitions must be a ${expected} partition plan.`                              |
| A     | Seed supplied with a plan                                                  | `partitions cannot be combined with randomState.`                               |
| A     | Ratio supplied with a holdout plan                                         | `partitions cannot be combined with testRatio.`                                 |
| A     | Supplied fold count differs                                                | `folds does not match the partition plan.` (also `outerFolds` and `innerFolds`) |
| A     | Refit requested without refit assignments                                  | `The partition plan has no refitAssignments, which refit requires.`             |
| B     | Source row count differs                                                   | `The partition plan expects ${plan.sampleCount} rows, but the data has ${n}.`   |
| C     | Width or target digest differs                                             | `The partition plan does not match the dataset targets.`                        |
| C     | Nested multi-label coverage fails in outer, inner or requested refit folds | The existing multi-label coverage message                                       |

Phase A runs before reading counts or loading targets. The effective counts come from the
plan. The existing dimension checks use those counts before Phase B. Data with too few
rows for the plan's count may therefore fail with `Invalid data dimensions or fold count.`,
`outerFolds must be between two and sampleCount.`, or
`innerFolds must be between two and sampleCount - 1.`. Fixed CV and holdout check the row
count before loading targets. Nested CV checks it after loading and validating source
dimensions and targets. Phase C compares the loaded, source-order targets used by the
splitter, including when preprocessing is enabled.

Single-label runs with supplied folds bypass the seeded stratified capacity checks, including
the initial outer class-count guard in nested CV. Label checks, scorer checks, class-weight
and priors validation still apply. A valid caller plan can leave a class absent from a
training complement, which may affect the fitted class axis or cause estimator-specific
failures. Nested multi-label plans must preserve positive and negative coverage in each
validation fold and its training complement, including the inner folds of each outer
complement and the refit folds when refit is requested.

Every successful run returns `partitionKey`, including seeded runs. Nested runs return
`refitKey` when they performed refit. The task in the plan's provenance describes how the
folds were generated. Use the same plan across algorithms when its target binding matches
and each algorithm's own request checks permit the evaluation.

## JSON codec and IndexedDB store

`encodePartitionPlan(plan)` returns JSON and `parsePartitionPlan(text)` returns a validated
plan. The version-one JSON has the same metadata fields as the plan and adds
`"encoding": "base64-u32le"`. Every assignment field is standard padded base64 over its
little-endian unsigned 32-bit values. The `innerAssignments` value is an array of such strings.
Refit assignments and their key appear together or are both omitted.

The parser rejects malformed JSON, unknown fields, unsupported format, version or encoding,
invalid base64, structural violations and keys that disagree with the contents. Errors have
code `invalid-request` with the prefix `Invalid partition plan: `. A mismatch reports
`partitionKey does not match its contents.` or `refitKey does not match its contents.`.
Round-tripping a valid plan preserves its contents.

`createPartitionPlanStore({ databaseName? })` opens one connection lazily when a method
first accesses IndexedDB. The default database name is `web-ml-partition-plans`. Records
contain a plan, its name and a timestamp. Names contain 1–256 UTF-16 code units.

| Method                            | Result                                                                                                                                                                                                                                                        |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `put(name, plan, { overwrite? })` | Validates and saves the plan, then returns its summary. The same key returns the existing summary. A different key requires `overwrite: true`, otherwise the call rejects with `A partition plan named "${name}" already exists.` and code `invalid-request`. |
| `get(name)`                       | Returns a validated, owned plan or `undefined` when absent. A corrupt record rejects with `Stored partition plan "${name}" is invalid: ${reason}` and code `storage-unavailable`.                                                                             |
| `list()`                          | Returns summaries in ascending name order by UTF-16 code unit.                                                                                                                                                                                                |
| `delete(name)`                    | Returns whether a record was deleted.                                                                                                                                                                                                                         |
| `close()`                         | Closes this store. Later calls reject with `The partition plan store is closed.` and code `storage-unavailable`.                                                                                                                                              |

A summary contains `name`, `partitionKey`, `kind`, `sampleCount`, optional `datasetKey`,
and `savedAt` in epoch milliseconds. Unavailable IndexedDB and open failures reject with
`storage-unavailable` and a cause. The library sets no record expiry. The browser may evict
origin storage. Plans and stored records contain no feature values, target values, or
class-label values.

## Pairing scores and limits

`pairedPartitionScores(a, b)` accepts fixed or nested cross-validation results. It
returns `scoresA` and `scoresB` as owned `Float64Array` values in `foldIndex` order,
the shared `partitionKey`, and the mean validation fraction `testFraction`. For a
complement partitioning it is `1 / folds`, including when the validation sets have
different sizes. Higher scores are worse when the metric is a loss.

The function throws `invalid-request` in the following order.

1. `pairedPartitionScores requires results from the same partition plan.`
2. `pairedPartitionScores requires equal scoring.`
3. `pairedPartitionScores requires at least two folds.`

A fixed-CV result and a nested result use different kinds and keys. Nested results can
pair across different refit settings. The returned arrays and fraction can be passed
directly to the [paired comparison tests](model-comparison.md).

K-fold plans store one 32-bit ID per source row, and holdout plans store one 32-bit index per
validation row. A nested plan retains `outerFolds × sampleCount` IDs across its outer and inner
arrays, plus `sampleCount` IDs if it includes refit. Assembly and validation make a full owned
copy of the assignment arrays. When the input and snapshot are both live, their combined array
bytes are twice the retained plan size, before temporary bookkeeping, fold-local working arrays
and other overhead. Base64 increases encoded array byte sizes by approximately one third.

Library generators provide seeded k-fold, nested and holdout splits. Caller assignments can
preserve groups. Forward-chaining requires explicit training sets because complement plans
otherwise train on future rows. Repeat evaluation by creating one plan per seed.
Fixed `crossValidate` requires one target per row. A k-fold plan with wider targets can
provide `innerFoldAssignments` and `innerFoldCount` to `createTuner().search` for eligible
data in the same row order. The tuner uses those existing fields and performs no plan target
binding check.

## Standalone example

```ts
import { encodePartitionPlan, parsePartitionPlan, partitionPlanFromAssignments } from 'web-ml';

const plan = partitionPlanFromAssignments({
	kind: 'k-fold',
	folds: 2,
	targets: Float64Array.of(0, 0, 1, 1),
	assignments: Uint32Array.of(0, 1, 0, 1)
});
const restored = parsePartitionPlan(encodePartitionPlan(plan));
console.log(restored.partitionKey); // wmlpk1:bd78ee94007a73cd
```
