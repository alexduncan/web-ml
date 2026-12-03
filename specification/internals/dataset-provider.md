# DatasetProvider and Preprocessing Architecture

## 1. Unified Dataset Abstraction

The `DatasetProvider` is the single source of truth for supplying data to `web-ml`. It replaces the legacy async batch iterators and direct `Float64Array` inputs across the training, tuning, and evaluation APIs.

```typescript
/** Rows and reported indices follow the order filled through load; nested source arrays use their own positions. Providers should preserve that order on every load. */
export interface DatasetProvider {
	readonly sampleCount: number;
	readonly featureCount: number;
	readonly targetCount: number;

	/**
	 * Populates pre-allocated dense arrays with the dataset's features and targets.
	 * The caller owns the destination and supplies the views.
	 */
	load(
		features: Float64Array,
		targets?: Float64Array,
		signal?: AbortSignal,
		onProgress?: (fraction: number) => void
	): Promise<void>;
}
```

Row `i` is the zero-based position in the arrays filled by `load`. Reported `validationIndices`, `trainIndices`, `sourceRowIndex`, and hook `trainingIndices` and `validationIndices` refer to loaded provider positions. Nested cross-validation supplied with source arrays instead reports positions in those arrays. A provider should write the same rows in the same order on every load.

## 2. Supported Implementations

The library will export several concrete providers:

- `ArrayDatasetProvider`: Wraps existing `Float64Array` objects (zero-copy if they match the required shape).
- `CombinedDatasetProvider`: Concatenates children in argument order; child row `r` is at the sum of preceding child sample counts plus `r`. Non-empty children load sequentially into exact views at their boundaries; zero-row children are skipped. Child progress is row-weighted and no completion is synthesized. Children observe cancellation, and written rows are not checked.
- `BatchDatasetProvider`: A backwards-compatibility wrapper for legacy async iterable batches.
- `IndexedDBDatasetProvider` (Phase 2): Reads objects directly from an IndexedDB object store, maps object properties to dense arrays, and writes them into the provided buffer.
- `FileSystemDatasetProvider` (Phase 3): Reads files (e.g., images, CSVs) from the local filesystem using the File System Access API.

## 3. Minimizing Resource Usage and Copies

For ordinary training with held-out validation, the orchestrator lends one
partition at a time to a page-side provider. Each loan has exactly
`sampleCount × width` `Float64` elements per feature or target buffer. The
provider fills the loan once and transfers ownership back; the transferred views
detach. The provider must retain its own source data. Legacy batches use owned,
contiguous buffers of exactly `rowCount × width` elements, transferred once and
acknowledged before the next batch. Invalid row counts, dimensions or short target
buffers fail with `invalid-request`; cancellation remains cancellation. Training
and validation are ingested separately and validation rows never enter fitting.

In the legacy architecture, users allocated new `Float64Array` buffers for every batch, which the orchestrator then copied into a `SharedArrayBuffer` using `.set()`.

The validation transport uses ordinary transferable `ArrayBuffer` loans, because
the provider runs on the page while orchestration runs in a worker. The
orchestrator copies the returned partition into its packed destination. Other
training paths retain their existing ingestion behavior.

### Raw tabular transport

For the supported option a `DatasetProvider` carries raw codes: numeric cells as numbers,
categorical cells as positions in the request's transport dictionary and `NaN` for a missing
value. Before the orchestrator calls a raw-mode provider's `load` (for ordinary loading and
for validation loans alike) it fills the feature destination with positive infinity and the
target destination with `NaN`; after `load` it rejects any remaining infinite feature and
every non-finite target. An unwritten cell therefore fails the run instead of looking like
`0` or a missing value, and explicit feature `NaN` stays legal. Dense mode is unchanged and
still rejects every non-finite feature. The fitted transform is applied afterwards in the
orchestrator, which writes the encoded training matrix directly into shared memory.

## 4. Provider-level record fills

`IndexedDBDatasetProvider.create` validates its optional provider-level `preprocessing` steps before
opening IndexedDB. Each step is a stateless constant fill for a configured feature or target; fills
must be finite and columns must not be repeated. The fill is applied to missing record properties
before packing. Mean, median and one-hot are not provider steps: their statistics and vocabulary
belong to request-level, fold-fitted [tabular preprocessing](../public-api/tabular-preprocessing.md).

```typescript
const provider = await IndexedDBDatasetProvider.create({
	dbName: 'AppDB',
	storeName: 'Users',
	features: ['age', 'income'],
	target: 'churn',
	preprocessing: [{ type: 'impute', column: 'income', strategy: 'constant', fillValue: 0 }]
});
```

The source database is not mutated; a provider never learns from held-out rows.
