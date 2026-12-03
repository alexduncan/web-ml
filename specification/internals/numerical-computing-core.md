# Numerical Computing Core

The numerical core supports the implemented models listed in
[`models.md`](../public-api/models.md).
It is an internal set of typed worker-task contracts with multiple providers during
the WASM migration. It is not a separate public tensor API or a universal WASM
runtime.

Read [System Architecture](../ARCHITECTURE.md) for the system-wide component
boundaries and [Worker-Backed Training](worker-training.md) for task, worker, and
model-integration requirements.

## Design rules

Compute backend ABI v2 accepts an optional task progress callback. Worker protocol v2 transports numeric progress and one terminal result, error or cancellation reply; worker-owned native state remains local.

- Each task contract specifies its typed inputs, dimensions, output layout,
  numerical tolerance, and failure cases. Public declarations use web-ml-owned
  tensor types; `numpy-ts` and native WASM types stay internal.
- Source code imports `numpy-ts` only through `numpy-ts/core`. The root specifier's `browser`
  export condition resolves to a separate prebuilt copy, so mixing specifiers bundles two copies
  whose arrays reject each other. Each built `dist/*.js` artifact contains at most one copy, and
  the built package's predictions match source.
  `scripts/verify-bundled-numpy-ts.ts` enforces both during `build:js`.
- A TypeScript provider uses `numpy-ts` for model families that have not migrated.
  A migrated family compiles the relevant shared Zig source into its own
  model-versioned WASM artifact (Zig is chosen because it offers excellent
  manual memory control, trivial C interoperability, and produces very small
  WASM binaries without a heavy runtime). Reuse Zig source at build time; do not add a
  separate `core.wasm` dependency that every model must load.
- The compute realm configures a 256 MiB `numpy-ts` WASM heap with 8 MiB
  scratch. Release every owned intermediate deterministically on success,
  cancellation and other throws, including views and all returned arrays in
  compound results. Transfer ownership explicitly when returning an array.
  MLP gradient, k-means assignment and the logistic objective process rows in
  ascending chunks with a 262,144-element preferred limit per row-dependent
  intermediate; a row wider than that limit is processed alone. Partials are
  accumulated in ascending row order. Model-sized state and other unchunked
  kernels retain their separate shape-dependent memory requirements.
- During migration, some task contracts have both a TypeScript provider and a Zig
  provider. Keep the TypeScript implementation as fallback and conformance
  reference until that family passes numerical, worker, hydration, packaging, and
  performance checks. Remove it from that family's production bundle after the
  WASM migration is complete.
- Compute workers own backend initialization and task dispatch. Inputs copied to
  WASM memory and outputs copied back are ordinary typed arrays. Native pointers,
  borrowed WASM views, and model-module memory never cross worker boundaries.
- Keep tasks coarse enough to amortize JS/WASM calls. Gradient shards, reduced QR
  factors, and full update steps are suitable task units; individual scalar or
  elementwise operations are not.
- Preserve deterministic partial ordering and reductions. A model migration must
  preserve the estimator's objective, options, rank decisions within the declared
  tolerance, output shapes, and portable state.
- Resumable optimizer checkpoints use copied portable numeric buffers. Save every
  value required to continue the same update sequence, including adaptive moments
  and step count, quasi-Newton history, and solver convergence state. Keep these
  details internal to tuning and omit them from the hydrated winner.

## Current model-family needs

| Family (current status)                      | Current numerical work                                                                                                                                                          | Core direction                                                                                                                                                                                                                                                     |
| -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| ✅ LinearRegression and PolynomialRegression | Row-sharded OLS, full-batch SGD, or Adam; PolynomialRegression expands dense features before fitting.                                                                           | Use rank-aware QR in the Linear WASM artifact; `numpy-ts.linalg.lstsq` remains the TypeScript OLS reference. Adam uses fixed documented settings and a portable moment update.                                                                                     |
| ✅ LogisticRegression                        | Weighted sigmoid gradients and SGD/Adam updates; binary, one-vs-rest, multinomial softmax, and independent sigmoid multi-label targets.                                         | Reuse weighted WASM gradients for SGD/Adam; multinomial gradients are TypeScript. TypeScript L-BFGS (none/L2) and cyclic proximal coordinate sweeps (all penalties) retain complete resumable state.                                                               |
| ✅ MLPClassifier and MLPRegressor            | Dense forward propagation, backpropagation, seeded initialization, and ordered full-batch SGD and Adam reduction.                                                               | Keep `numpy-ts` as the provider; fixed-setting Adam stores moments for resumable tuning.                                                                                                                                                                           |
| ✅ PCA                                       | Centering/scaling, feature-covariance construction, symmetric eigendecomposition, training projection, reusable transform and inverse transform.                                | Keep covariance plus `numpy-ts.linalg.eigh` as the TypeScript reference. Benchmark exact SVD for tall, wide, and ill-conditioned inputs; add a PCA-specific Zig/WASM provider only after numerical conformance and end-to-end browser-worker performance evidence. |
| ✅ K-neighbors                               | Dense row preparation, exact KD/Ball index construction, and synchronous exact neighbor queries.                                                                                | Keep distance work TypeScript based until the neighbors family is scheduled for WASM. Do not add a free-standing distance artifact without a family that consumes it.                                                                                              |
| ✅ Decision trees                            | Feature-sharded deterministic split scoring for Gini, entropy, squared-error, Friedman-MSE, absolute-error, and Poisson criteria; recursion remains serial in the orchestrator. | Use median leaves for absolute error, mean leaves otherwise, and reject negative Poisson targets. Keep scoring in the tree worker profile.                                                                                                                         |
| ✅ K-means and Naive Bayes                   | Lloyd assignment/centroid updates, seeded k-means++ initialization, and row-sharded sufficient statistics.                                                                      | Keep the current TypeScript worker providers until those families are chosen for migration.                                                                                                                                                                        |
| ✅ SVC and SVR                               | Full-data LIBSVM optimization and prediction.                                                                                                                                   | Keep the existing LIBSVM WASM integration. Its native model fit is a single full-data task and cannot be reduced from independent shards.                                                                                                                          |

## Algorithm implementation status

✅ means the algorithm is used by a current model's production training or
prediction path. ❌ means it is not implemented for a current model path; a
dependency may still provide the routine internally. The marks describe current
scope, not a promise that every item is a general-purpose public numerical API.

### Implemented

- ✅ **Linear and polynomial OLS:** row-shard QR partials followed by a
  rank-aware, column-pivoted Householder QR solve in the Linear WASM artifact.
  The TypeScript reference uses `numpy-ts.linalg.qr` and `linalg.lstsq`. For
  rank-deficient designs, compare rank, predictions, and residuals rather than
  requiring identical coefficients from different valid least-squares solutions.
- ✅ **Linear and polynomial Ridge OLS:** augmented least squares preserves the
  existing penalty scaling and excludes the intercept and explicitly exempt
  features from regularization.
  The internal `fitInternal()` path solves single-target normal equations with a vector
  right-hand side so `numpy-ts` can fall back to JavaScript if the native solve cannot allocate.
- ✅ **Linear full-batch SGD and shared proximal update:** deterministic ordered
  gradient reduction with the model-supported penalty options. The Zig update
  is used by Linear; TypeScript and Logistic providers use the same task contract
  or Zig helper as appropriate.
- ✅ **Full-batch Adam:** LinearRegression, PolynomialRegression,
  LogisticRegression, and both MLPs use β₁ `0.9`, β₂ `0.999`, ε `1e-8`, and
  learning rate `0.001`. Updates return copied first and second moments with the
  parameters for exact Hyperband continuation. With `fitIntercept: false` every
  LogisticRegression Adam fit (binary, one-vs-rest, multi-label and multinomial)
  zeroes the packed intercept gradients, so the intercepts stay exactly 0.
- ✅ **Logistic full-batch SGD:** Zig/WASM weighted sigmoid-gradient and proximal
  updates support binary, one-vs-rest, and independent-sigmoid multi-label
  outputs (multinomial fits use the same update with TypeScript gradients), including the exposed L1/L2/elastic-net options.
- ✅ **Logistic L-BFGS:** a TypeScript full-data solver uses history size `10`,
  a backtracking search with rate halved after each rejection and a cap of `20`
  evaluations. A trial is accepted by the exact Armijo test with coefficient
  `1e-4`, or, when its loss change is within `1e-10·max(1, |f₀|)`, by the
  approximate sufficient-decrease test `φ'(t) ≤ (2·1e-4 − 1)·φ'(0)` on the
  candidate's directional derivative, so tight `tol` values are not defeated by
  Float64 loss rounding. The first acceptable trial is taken. A search in which
  no trial is acceptable ends the trial with a numerical failure rather than
  counting an unchanged state as an update.
  Convergence uses the gradient infinity norm. It accepts only no penalty or L2.
  With the `objective: 'multinomial'` task field the same search minimises the
  softmax objective below.
- ✅ **Logistic coordinate descent:** TypeScript cyclic proximal coordinate
  sweeps use the `0.25 * sampleWeight * feature²` logistic-curvature upper bound
  plus L2 curvature and a `1e-12` floor; L1 uses proximal soft-thresholding.
  Sweeps support none, L1, L2, and elastic-net penalties. Convergence uses the
  maximum KKT violation after a complete sweep. With `objective: 'multinomial'`
  the sweep visits heads `k = 0 … K−1` and, within each head, features then the
  intercept, keeping an `n × K` Float64 logit buffer. For coordinate `(k, j)`
  the gradient is `Σᵢ ωᵢ·(p_ik − t_ik)·x_ij` (plus `l2Rate·w` for weights) and
  the curvature is `0.25·Σᵢ ωᵢ·x_ij² + l2Rate + 1e-12`; the bound holds because
  the softmax coordinate second derivative is `Σᵢ ωᵢ·p_ik(1 − p_ik)·x_ij²`.
  A sweep costs `O(n·K²·C)`.
- ✅ **Multinomial logistic objective:** with `K ≥ 3` classes, one-hot targets
  and row weight `ωᵢ = sᵢ / S`, the objective is
  `J = Σᵢ ωᵢ·ℓᵢ + ½·l2Rate·‖W‖_F² + l1Rate·‖W‖₁` with
  `ℓᵢ = log Σ_k exp(z_ik) − z_{i,yᵢ}` (row-maximum shift) and gradient
  `G_kj = Σᵢ ωᵢ·(p_ik − t_ik)·x_ij`, so every data-term gradient column sums to
  zero across classes. A multinomial task keeps the single-label encoding:
  one-hot `targets`, `sampleWeights` repeating `sᵢ` in each of a row's `K`
  columns, and `normalizers` with `K` equal entries `S`; any other shape throws
  `Multinomial logistic task encoding is invalid.` The TypeScript
  `softmax-gradient` task has the fields of `logistic-gradient` and returns, per
  head, `[G_k0 … G_k(C−1), G_k,bias, L_k]` with the shard's loss in head 0's slot.
  SGD reuses the Zig `logistic-update` kernel and Adam the TypeScript
  `adam-update` with `lossDivisor: 1`; both apply elementwise penalties identical
  to the multinomial ones. With `fitIntercept: false` every solver keeps the
  intercepts at 0 (see Full-batch Adam). The reported loss is `J` (data term from the shard
  partials plus the penalty of the pre-update state for SGD/Adam; the task's
  value for L-BFGS and coordinate descent), without a `1/K` factor. After the
  last iteration the fit is put in canonical form: fitted intercepts are centred
  across classes and, for `none` and `l2`, each coefficient column is centred as
  well.
  Per-iteration cost is `O(n·C·K)` (L-BFGS: at most 20 evaluations) with `O(K)`
  scratch per row; Adam moments take `2·K·(C+1)` values and L-BFGS history
  `20·K·(C+1)`.
- ✅ **MLP forward and backward propagation:** dense feed-forward networks use
  the TypeScript `numpy-ts` provider, seeded initialization, and ordered
  full-batch gradient reduction.
- ✅ **PCA covariance eigendecomposition:** the TypeScript worker centers and
  optionally scales features, constructs the feature covariance matrix, calls
  `numpy-ts.linalg.eigh`, and transforms samples. The fitted result preserves
  effective scales for transforming and reconstructing new rows.
- ✅ **Decision-tree split scoring:** feature-sharded numeric threshold scoring
  with deterministic tie reduction; classifier criteria are Gini and entropy
  (`log_loss` uses entropy), and regression supports squared error, Friedman
  MSE, absolute error, and Poisson deviance. Absolute-error leaves use medians;
  other regression leaves use means.
- ✅ **K-neighbors:** brute-force and exact KD/Ball search with Euclidean,
  Manhattan, and finite-p Minkowski distances. Fresh worker-built trees can prune
  certified Euclidean/Manhattan bounds; Minkowski and untrusted restored state
  use exact exhaustive paths.
- ✅ **K-means:** seeded k-means++ initialization, Lloyd updates, and
  farthest-sample empty-cluster reinitialization.
- ✅ **Naive Bayes sufficient statistics:** Gaussian, Multinomial, and Bernoulli
  variants use TypeScript worker providers. All fits process ordered chunks of `max(64, ceil(N/32))` rows, sharded deterministically. Gaussian shards compute Welford count, mean and M2; Chan merges shards then chunks in index order, including empty-side identity. Variance is M2/n, with global M2/N used for the existing smoothing floor. This intentionally improves stability and can differ from the previous raw-moment reduction.
- ✅ **SVC and SVR optimization:** vendored LIBSVM 3.37 is compiled to WASM for
  full-data C-SVC and epsilon-SVR fits.

### Not implemented for current model paths

- ❌ **Direct SVD-based PCA:** SVD exists in `numpy-ts`, but current production PCA
  uses covariance plus symmetric eigendecomposition. An initial Bun microbenchmark
  varied by shape: covariance/eigh versus direct SVD measured 3.98/24.27 ms for
  300×16, 34.82/10.22 ms for 48×80, and 2.55/2.13 ms for 120×32. These kernel-only
  figures do not establish a browser end-to-end win and do not justify a Zig/WASM
  artifact. Randomized, truncated, and incremental PCA are also absent.
- ❌ **General reusable Cholesky, LU, and matrix-factorization tasks:** QR is
  currently implemented for the regression path, while PCA uses symmetric
  eigendecomposition. These are not exposed as a general numerical core.
- ❌ **Additional optimizer algorithms:** RMSProp, Adagrad, momentum, Nesterov,
  Newton-CG, SAG/SAGA, and learning-rate schedules are not implemented by current
  estimators. Training also has no row-sampled stochastic or minibatch update
  mode. L-BFGS and coordinate descent are LogisticRegression-only solvers, not
  reusable public numerical APIs.
- ❌ **General automatic differentiation:** MLP backpropagation is model-specific;
  there is no reusable computation graph or autodiff engine.
- ❌ **Approximate neighbor search:** only exact brute-force, KD-tree and
  ball-tree queries are available.
- ❌ **Other neighbor metrics and search tasks:** cosine, Mahalanobis,
  Chebyshev, Hamming, Jaccard, precomputed distances, and a reusable pairwise
  distance-matrix task are absent.
- ❌ **Expanded clustering algorithms:** K-means has one seeded initialization
  and Lloyd updates only; multiple restarts, Elkan, minibatch, and DBSCAN are
  absent.
- ❌ **Sparse numerical operations:** current training inputs and feature
  expansion are dense; there are no CSR/CSC kernels or sparse solvers.
- ❌ **WebGPU provider:** current numerical workers use TypeScript/`numpy-ts` or
  model-specific WASM. No GPU backend or automatic hardware selection exists.

`numpy-ts` currently provides QR, SVD, and least-squares routines for TypeScript
providers; use these before implementing a duplicate TypeScript decomposition.
See the [numpy-ts linear algebra guide](https://numpyts.dev/v1.2.x/guides/numpy-migration).

## Migration priorities

1. **Stable least squares for regression.** The LinearRegression and
   PolynomialRegression production path now emits row-shard QR partials, then
   solves the reduced system with rank-aware column-pivoted Householder QR in
   `linear-regression.v2.wasm`. Its TypeScript provider uses `numpy-ts.linalg.lstsq`.
   Ridge is represented as augmented least squares with the existing `n * alpha / 2`
   scaling; the fitted intercept and explicitly unregularized features are omitted
   from the penalty. This avoids forming `XᵀX` and squaring its condition number.
2. **One optimizer update contract.** The internal `optimizer-update` task reduces
   ordered normalized gradient partials, applies L1/L2 proximal SGD, and returns
   updated parameters plus loss. LinearRegression uses the Zig provider; MLP uses
   the TypeScript provider. LogisticRegression keeps its weighted model-specific
   task but calls the same Zig proximal update helper. Reuse the Zig helper by
   compiling its source into each model artifact.
3. **Migrate by family, not by wish list.** The initial TypeScript PCA comparison
   is shape-dependent; keep the covariance reference until representative browser
   worker measurements justify a model-specific Zig decomposition port. KNN
   distance kernels likewise wait for a neighbors artifact. Add Cholesky, LU, additional optimizers, sparse operations,
   or new metrics only when a supported model needs them and their contracts can
   be exercised through that model's worker path.
4. **Profile hardware before adding it.** Retain workers and copied typed-buffer
   boundaries. Do not assume WASM memory can be shared directly with WebGPU:
   WebGPU buffers have their own usage and mapping ownership rules. Defer WebGPU
   until we implement models that inherently demand massive parallel matrix
   multiplication (like deep CNNs or Transformers) and representative benchmarks show
   a worthwhile end-to-end gain after runtime, peak memory, transfer, and
   synchronization costs are included. See the
   [WebGPU specification](https://www.w3.org/TR/webgpu/).

## Verification for each migrated task

- Run shared conformance cases through every available provider. Least squares
  covers well-conditioned, collinear, rank-deficient, tall, and wide designs,
  Ridge, and intercept handling; compare predictions, rank, and residuals within
  tolerances. Use the optional [scikit-learn differential-testing methodology](testing/differential-testing.md)
  for model-level comparisons when estimator semantics align; analytic and
  provider-conformance tests remain the primary correctness checks.
- Check task dimension and value failures, deterministic reductions, cancellation,
  copied result buffers, worker dispatch, model hydration, and option parity.
- Verify that the production worker initializes and uses the declared artifact,
  and update the model-to-artifact map, worker-pool identity, build entrypoint,
  package export, deployment table, and artifact verification with ABI changes.
- Benchmark runtime, peak memory, and buffer-transfer overhead before changing
  worker grouping or adding a hardware backend. Keep grouped worker bundles
  tree-shakeable and preserve the worker-only training API.

Exact KD and Ball neighbour indexes are built and semantically certified in a compute worker. Both retain exact axis-aligned boxes; Euclidean/Manhattan bounds use the same monotone per-coordinate arithmetic as point distance and prune only when strictly greater than the current worst distance. Minkowski and uncertified restoration use exhaustive search. Packed KD storage is n + 2Md doubles; Ball adds centroids and radii for n + 3Md + M, plus retained rows and scratch. Page hydration only checks structure and copies O(payload size); cached and JSON restores never rebuild or trust pruning bounds.
