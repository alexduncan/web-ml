# Project Vision and Architectural Principles

## Why web-ml exists

`web-ml` provides machine-learning estimators and numerical operations that web
applications can run in the browser. Training is designed to run away from the
page's main thread, while fitted models expose synchronous prediction and
inspection APIs. The library brings a range of common learning tasks to browser
applications without requiring those applications to implement the algorithms
themselves.

The primary users are TypeScript developers building browser applications that
need client-side classification, regression, clustering, dimensionality reduction,
or model selection. The repository's current models and supported tasks are
catalogued in [`models.md`](public-api/models.md).

## Scope and boundaries

The project is browser-first. Its public training API uses browser workers and
typed numeric data; its current numerical implementations use a mix of
`numpy-ts`, model-specific WebAssembly modules, and the vendored LIBSVM solver.
The library is not currently a Node.js or Python runtime, a general preprocessing
pipeline, a prediction service, or a universal public tensor-computing API. It does
implement one bounded, opt-in tabular transformation that every fit learns from its own
training rows (per-column imputation with optional missing indicators, one-hot or ordinal
encoding, optional scaling and datetime expansion into calendar, cyclical, elapsed-time and weekend features,
in a fixed order, with the fitted transformer returned beside the model). Arbitrary transformer
chains, learnt target encodings, search over preprocessing choices and sparse backends remain
out of scope; see [Tabular preprocessing](public-api/tabular-preprocessing.md).

The project does not currently provide a WebGPU backend. Sparse input, online
training, and many algorithms listed as future in the model inventory are also
outside the implemented API. A future label in that inventory records a
possibility, not a product commitment.

The existing vision notes name SharedWorker, WebWorker, shared memory, and
WebGPU as browser technologies of interest, and describe an initial
`numpy-ts`/open-source-solver backend followed by migration toward Zig and
WebAssembly or GPU execution. Repository evidence supports gradual adoption of
WebAssembly where it improves a measured model path. It does not establish a
commitment to migrate every TypeScript implementation or to deliver WebGPU; those
broader future choices remain open.

## Architectural principles

- **Browser-first execution:** model training must not block the page by running
  on its main thread. Worker and asset requirements are part of the library's
  consumer contract.
- **Asynchronous training, synchronous inference:** submit fitting through
  `createTrainingClient().train(...)` and receive a result containing the asynchronously fitted
  model, including reusable PCA transformers and PCA pipelines. Prediction,
  transform, inverse transform, and model inspection remain synchronous.
- **Numerical backend independence:** mathematical model behavior is defined
  independently of Web Worker APIs and the backend that executes it. The
  versioned compute-backend contract allows TypeScript reference kernels and
  model-specific native kernels to coexist.
- **Progressive acceleration:** retain the TypeScript/`numpy-ts` provider as the
  reference for unmigrated models. Adopt a model-specific WebAssembly provider
  only with numerical, worker, hydration, packaging, and performance evidence.
- **Numerical correctness and determinism:** preserve estimator objectives,
  supported options, output shapes, and portable state. Seed randomized behavior
  when requested and use deterministic ordering and reductions where parallel
  work is combined.
- **Portable ownership:** data passed between page, orchestrator, compute worker,
  and WebAssembly is represented by typed buffers and explicit dimensions.
  Returned state owns copied values; native pointers and borrowed module memory
  stay inside their originating runtime.
- **Type safety:** public declarations use web-ml-owned structural tensor types.
  Backend-specific types remain internal so consumers do not depend on a replaceable
  numerical implementation.
- **Maintainable specialization:** group compute workers around shared task
  kernels, and keep algorithm logic out of thin worker entrypoints. Add
  implementation complexity only when a supported model and a tested contract
  need it.

## Evaluating trade-offs

Evaluate a proposed change against the full browser path, not an isolated kernel:

1. Preserve the documented model objective, API options, numerical boundaries,
   determinism, and output/state formats.
2. Account for worker startup, batch transfer, dataset and temporary memory,
   synchronization, cancellation, hydration, and deployment artifacts as well as
   execution time.
3. Prefer deterministic parallel work when partial results can be reduced
   correctly. Keep inherently global algorithms on one worker when independent
   fitting cannot produce an equivalent model.
4. Keep a simpler TypeScript reference path when a native implementation has not
   demonstrated a meaningful end-to-end benefit.
5. Update the governing specifications and public documentation whenever an
   accepted change alters behavior or a contract.

## Direction and unresolved scope

The established direction is to keep browser execution responsive and portable,
improve numerical and worker-backed model coverage, and adopt faster
model-specific kernels incrementally when correctness and measured performance
support the change.

The repository does not establish a committed schedule or target list for future
models, nor a decision to use WebGPU. Use the current specifications and model
inventory for accepted requirements; seek an explicit project decision before
turning an exploratory proposal into a product commitment.
