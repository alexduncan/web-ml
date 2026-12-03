# System Architecture

This document defines the implemented system shape and the architectural
invariants that changes must preserve. It separates those requirements from
planned backend evolution. See [Worker-Backed Training](internals/worker-training.md) for
the full request lifecycle, scheduling, cancellation, and extension checklist;
see [Numerical Computing Core](internals/numerical-computing-core.md) for task and provider
requirements.

## System overview

Compute worker protocol v2 separates progress from terminal replies and carries attempt identity; backend ABI v2 permits an optional progress callback. Native SVM fitting polls the shared cancellation flag. Cancellation acknowledgement can settle the worker grace wait, with termination retained as fallback.

```mermaid
flowchart LR
  App[Browser application] --> Client[Public training client]
  Client -->|SharedWorker after nested-worker probe| Shared[Shared orchestrator]
  Client -->|fallback| Dedicated[Dedicated orchestrator]
  Shared --> Runtime[Shared orchestrator runtime]
  Dedicated --> Runtime
  Runtime -->|typed tasks| Pool[Grouped compute-worker pool]
  Pool --> TS[numpy-ts reference provider]
  Pool --> WASM[Model-specific WebAssembly provider]
  Pool --> LIBSVM[LIBSVM WebAssembly provider]
  Runtime -->|portable result and events| Client
  Client -->|async hydration| Model[Fitted model / PCA]
  Model -->|synchronous prediction| App
```

The SharedWorker and dedicated-worker entrypoints use the same orchestrator
runtime. The first provides a shared in-memory orchestrator for pages using the
same named worker URL. The fallback provides a page-scoped orchestrator; the
origin-scoped Web Lock still coordinates runs across fallback instances.

## Source organization

Implemented model-family code, family-specific numerical sources, and their
colocated tests live under `src/models/<Family ID>/`, using the exact IDs in the
[model inventory](public-api/models.md). For example, PCA is in
`src/models/dimensionality-reduction/`, while SVC and SVR are in
`src/models/support-vector-machines/`. Shared training orchestration and worker
entrypoints remain in `src/training/`; generic input utilities, shared metrics,
and public structural types remain in `src/core/`, `src/metrics/`, and
`src/types.ts`, respectively. Contributor placement guidance and the full
directory map are maintained in [`CONTRIBUTING.md`](../CONTRIBUTING.md).
Model-agnostic inspection of fitted models lives in `src/inspection/`.

## Component responsibilities

### Public API and page-side client

Public estimators configure options and provide synchronous prediction and model
inspection. (We plan to add asynchronous prediction eventually, but deferred it
to simplify the initial worker integration.) Training requests use
`createTrainingClient().train(...)`; a training run returns an event stream and a result promise. The result is hydrated in the
page realm before that promise resolves. PCA resolves to a reusable fitted
`PCA` transformer. A PCA pipeline fits PCA and its supervised estimator in
sequential worker profiles and hydrates both fitted steps. Tuning and nested
cross-validation and fixed-option `crossValidate` compose the same worker-backed
training path. Shared out-of-sample diagnostics also support `diagnoseModel` on
held-out data without fitting on the page. Page-side hooks (`onModel` on `crossValidate` and
`nestedCrossValidate`) receive hydrated models in the page realm; nothing crosses a worker boundary and
the hook is never part of a request, cache key or worker message.

`src/inspection/` holds inspection functions that operate on fitted models on the
calling thread: the synchronous `featureContributions`, and the asynchronous
`permutationImportance`, which calls the model's synchronous `predict`, yields
to the event loop between evaluations and never starts a worker. See
[Model inspection](public-api/model-inspection.md).

The page-side client selects an orchestrator, transfers caller-owned batches,
forwards events and cancellation, and performs result hydration and cache
operations. It may check that each yielded batch is transferable, but it must not
validate or pack the complete dataset, allocate training tensors, run fitting
kernels, schedule shards, or reduce worker results.

### Orchestrator runtime

Dataset diagnostics use the same lock, queue and ingestion path as training. They
compute on the orchestrator without compute workers or training-state cache access.

The orchestrator runtime owns request validation, batch ingestion and assembly,
FIFO run scheduling, progress aggregation, cancellation, compute-worker
lifecycles, algorithm dispatch, shard scheduling, iterative loops, and reduction.
The SharedWorker and dedicated-worker shells remain thin message/serialization
adapters around this common runtime.

Before accepting a run's batches, every orchestrator must acquire the exclusive
origin-scoped Web Lock named `web-ml:training`. It holds that lock through
training and worker cleanup. The lock is required even with a SharedWorker: it
also coordinates separate worker URLs, library copies, and page-scoped fallback
orchestrators. Requests wait in origin-wide lock request order. A destroyed page's
queued and active runs are released. Strict
serialization is enforced because browser memory limits are a major concern;
multiple large datasets training concurrently would easily cause out-of-memory
crashes on the client.

If Web Locks or usable Web Workers are unavailable, training fails with the
stable `environment-not-supported` error. There is no main-thread or
uncoordinated training fallback. Web Locks requires a secure context such as
HTTPS or localhost.

### Compute workers and worker profiles

Compute workers execute typed tasks and return numeric partials or portable model
state. Worker bundles are grouped by shared task kernels (linear, logistic, MLP,
clustering, PCA, trees, neighbors, Naive Bayes, and SVM). Each entrypoint imports
only its profile executor so bundling can remove unrelated handlers.

Shardable work uses deterministic reductions or ordered assembly. Algorithms that
cannot be combined from independent fits, currently LIBSVM SVC and SVR, use one
full-data compute task. The ordinary training pool is bounded by available
logical concurrency, dataset size, and a maximum of four workers; tuning can
schedule concurrent candidate work within its single origin-locked run.

### Numerical providers and model state

The internal versioned compute-backend contract separates typed numerical tasks
from their provider. The current TypeScript provider uses bundled `numpy-ts` for
models that have not migrated. Linear and polynomial regression use the
model-specific Zig/WebAssembly linear module; LogisticRegression uses its
model-specific Zig/WebAssembly module. SVC and SVR use the vendored LIBSVM 3.37
solver compiled to WebAssembly. Other model families currently use the TypeScript
provider.

Backend and native-module types are internal. Public inputs and outputs use
web-ml-owned structural tensor types. A model-specific module is initialized in
its compute-worker runtime and, where required, in the page realm before
hydration. Only copied typed-array values or portable model state cross a worker
boundary. Native pointers, borrowed WebAssembly views, and module-owned memory
remain inside their originating runtime.

## Data transfer and memory

Training input is dense, finite, row-major `Float64Array` data with explicit
sample, feature, target, and batch dimensions. The client transfers each fresh,
owned batch buffer; after yielding it, the caller's buffer is detached and must
not be reused. The orchestrator assembles the declared dataset in memory before
fitting, so an asynchronous iterator is not an out-of-core training interface.

When the page is cross-origin isolated and shared-memory allocation is available,
the engine uses `SharedArrayBuffer` for training data. If cross-origin isolation
is not available, the library throws an `environment-not-supported` error. Shared
memory is a strict requirement for training.

### Tabular preprocessing transport

Encoded width is determined per fit. Unknown-category errors raised during frozen inference surface
as `invalid-request`.

The opt-in top-level `preprocessing` option distinguishes three stages. **Raw transport**:
sources carry source-width codes (numeric values, category positions in a shared transport
dictionary, `NaN` for missing), and the destinations the library lends to a provider are
primed with positive infinity (features) and `NaN` (targets) so an unwritten cell is
detected. **Worker fitting**: the orchestrator, under the origin lock, learns the transformer
from each fit's own training rows, writes the encoded fitting matrix once into a
`SharedArrayBuffer` per live fit, and gives compute tasks views of it; no preprocessing
matrix is returned to the page. **Frozen inference**: the page applies the frozen
state to held-out rows for synchronous prediction and outer-fold scoring, and only an
already-finite transformed matrix ever reaches a numerical kernel. Fits that transform a
holdout (explicit-holdout tuning, inner folds, CV) check finiteness before dispatching any
candidate.

Refit and checkpoint ownership follow the fit: an explicit holdout returns the training-only
fit, an inner-fold search refits on all search-training rows, and every Hyperband checkpoint
stores its fold's portable `preprocessorState` beside its model and is resumed only against
the same fold's transform. A completed keyed record retains the submitted request metadata,
including complete transport dictionaries, while restoration uses only the fitted snapshot.
Memory budgeting uses the encoded width, including the full-width squared covariance
buffers a PCA fit holds at once.

## Packaging and deployment

The package must keep both orchestrator entrypoints, the nested-worker probe,
all grouped compute-worker entrypoints, and each required WebAssembly artifact
available at the relative URLs used by the runtime. Consumer bundlers must
preserve or emit these colocated assets; bundling only the main module is
insufficient. The artifact map, worker-pool backend identity, build entrypoints,
package exports/files, deployment documentation, and artifact verification must
change together when a model-specific module is added or versioned.

Cross-origin isolation is required. The public client rejects with
`environment-not-supported` unless the page is cross-origin isolated and has Web
Locks and workers, so there is no transferable-buffer training mode for a
consumer. The transferable-copy code paths that remain inside the engine are
internal and are not reachable through the client.

## Architectural invariants

For opt-in ordinary validation, the orchestrator evaluates a separate held-out
partition after fitting and returns metrics alongside the portable fitted result.

- Fitting stays worker-only and asynchronous; prediction stays synchronous.
- All orchestrators use the same runtime and acquire the same origin-scoped
  exclusive lock before consuming a run's batches.
- A destroyed page's runs never continue holding the training lock.
- The page client never becomes a numerical or scheduling engine.
- Compute-worker messages contain typed task data with explicit dimensions;
  results contain copied numbers or portable state.
- Backend choice does not alter the public tensor type contract.
- Parallel partials are reduced deterministically; inherently global fitting is
  not represented as reducible shards.
- Required worker and WebAssembly assets remain resolvable after packaging.

## Planned evolution and current implementation

The architecture supports gradual per-model migration from the TypeScript
reference provider to model-versioned WebAssembly providers. Migration is an
accepted approach, but the set and timing of future ports are not committed. A
new provider must conform to the same task contract and preserve objectives,
options, output shapes, numerical boundaries, deterministic behavior, hydration,
and portable state before it replaces a reference path.

WebGPU is not implemented. Its possible use remains exploratory and requires
end-to-end evidence covering transfers, memory, startup and synchronization, in
addition to kernel performance. See the current provider inventory and migration
criteria in [Numerical Computing Core](internals/numerical-computing-core.md).

## Partitioned evaluation ownership

Fixed CV, nested CV outer winners and holdout compose worker-backed fits with synchronous page-side predictions. Optional evaluation retains only requested held-out rows and reports, using frozen preprocessing and PCA state from each fit. Same-split baselines derive from its training complement. Returned typed arrays own ordinary storage and can be cloned or transferred without sharing request or model memory. A holdout can return its evaluated training-partition fit, owned by the caller, when the request opts in. Otherwise the run disposes it. Standalone curve functions operate synchronously on caller-supplied labels and scores.

[Partition plans](public-api/partition-plans.md) are portable page-side values containing
target bindings and fold assignments. Evaluation runs validate a supplied plan before any
fit and derive their existing worker inputs from its assignments. The worker contract
continues to use fold-local batches and tuner assignment arrays.
