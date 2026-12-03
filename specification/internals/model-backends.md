# Model Backend Status

This document records the production numerical backend used by every implemented
model ID. It distinguishes that route from TypeScript reference implementations,
internal fitting helpers, and worker profiles. The model inventory defines which
IDs are implemented; the [System Architecture](../ARCHITECTURE.md),
[Worker-Backed Training](worker-training.md), and
[Numerical Computing Core](numerical-computing-core.md) remain the governing
requirements.

The TypeScript provider is identified as `typescript@1` for worker-pool matching.
`numpy-ts` can internally dispatch eligible low-level operations to its own WASM
kernels; those dependency-level kernels are part of the TypeScript provider here,
not separate model-specific web-ml backends.

Naive Bayes uses deterministic ordered chunks and TypeScript shard statistics. Gaussian summaries use Welford updates and Chan merges; discrete counts preserve their existing formulas. The chunk schedule is the same whether live diagnostics are enabled or disabled.

## Implemented model backends

| Model ID                    | Production training and inference backend                                                                                                                                                                                                                               | Worker profile / artifact                                                | Reference or remaining TypeScript path                                                                                                                                                                                                                                                                                            |
| --------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `bernoulli-nb`              | TypeScript sufficient-statistics training and TypeScript prediction                                                                                                                                                                                                     | `naive-bayes`; `typescript@1`                                            | Production TypeScript/`numpy-ts` provider.                                                                                                                                                                                                                                                                                        |
| `gaussian-nb`               | TypeScript sufficient-statistics training and TypeScript prediction                                                                                                                                                                                                     | `naive-bayes`; `typescript@1`                                            | Production TypeScript/`numpy-ts` provider.                                                                                                                                                                                                                                                                                        |
| `multinomial-nb`            | TypeScript sufficient-statistics training and TypeScript prediction                                                                                                                                                                                                     | `naive-bayes`; `typescript@1`                                            | Production TypeScript/`numpy-ts` provider.                                                                                                                                                                                                                                                                                        |
| `k-neighbors-classifier`    | TypeScript row preparation, distance search, and prediction                                                                                                                                                                                                             | `neighbors`; `typescript@1`                                              | Production TypeScript/`numpy-ts` provider.                                                                                                                                                                                                                                                                                        |
| `k-neighbors-regressor`     | TypeScript row preparation, distance search, and prediction                                                                                                                                                                                                             | `neighbors`; `typescript@1`                                              | Production TypeScript/`numpy-ts` provider.                                                                                                                                                                                                                                                                                        |
| `linear-regression`         | Zig/WASM OLS and SGD tasks plus the TypeScript Adam update; WASM prediction after module initialization                                                                                                                                                                 | `linear`; `linear-regression.v2.wasm` (`linear-regression-wasm@2`)       | TypeScript task kernels remain as a conformance reference. The estimator also retains an internal `fitInternal()` implementation and a TypeScript prediction fallback when the page realm has not initialized the module. Production hydration initializes WASM before returning a trained estimator.                             |
| `logistic-regression`       | Zig/WASM gradients for SGD/Adam, TypeScript Adam reduction, and TypeScript full-data L-BFGS/coordinate-descent updates; WASM prediction. Multinomial (`multiClass: 'multinomial'`) gradients, objective and prediction are TypeScript; SGD reuses the Zig update kernel | `logistic`; `logistic-regression.v1.wasm` (`logistic-regression-wasm@1`) | The estimator retains an internal TypeScript `fitInternal()` implementation and prediction fallback if its module is not initialized. Production hydration initializes WASM before returning a trained estimator. A native multinomial kernel awaits measured evidence.                                                           |
| `polynomial-regression`     | TypeScript polynomial feature expansion followed by Zig/WASM OLS/SGD or the TypeScript Adam update with the linear gradient kernel; TypeScript expansion and, unless Linear WASM is already initialized in the page realm, TypeScript linear prediction                 | `linear`; `linear-regression.v2.wasm` (`linear-regression-wasm@2`)       | The legacy internal fit path expands and fits with TypeScript/`numpy-ts`. Polynomial result hydration does not initialize page-side Linear WASM, so current predictions use the `LinearRegression` TypeScript fallback unless another action initialized that module. See [migration work](#polynomialregression-migration-work). |
| `mlp-classifier`            | TypeScript/`numpy-ts` SGD/Adam training and prediction                                                                                                                                                                                                                  | `mlp`; `typescript@1`                                                    | Production TypeScript provider; no model-specific WASM artifact.                                                                                                                                                                                                                                                                  |
| `mlp-regressor`             | TypeScript/`numpy-ts` SGD/Adam training and prediction                                                                                                                                                                                                                  | `mlp`; `typescript@1`                                                    | Production TypeScript provider; no model-specific WASM artifact.                                                                                                                                                                                                                                                                  |
| `k-means`                   | TypeScript/`numpy-ts` initialization, assignment, and reduction                                                                                                                                                                                                         | `clustering`; `typescript@1`                                             | Production TypeScript provider; no model-specific WASM artifact.                                                                                                                                                                                                                                                                  |
| `pca`                       | TypeScript/`numpy-ts` fitting, transform, and inverse transform                                                                                                                                                                                                         | `pca`; `typescript@1`                                                    | Production TypeScript provider; covariance eigendecomposition uses `numpy-ts.linalg.eigh`.                                                                                                                                                                                                                                        |
| `decision-tree-classifier`  | TypeScript split scoring and tree construction/prediction                                                                                                                                                                                                               | `tree`; `typescript@1`                                                   | Production TypeScript provider; no model-specific WASM artifact.                                                                                                                                                                                                                                                                  |
| `decision-tree-regressor`   | TypeScript split scoring and tree construction/prediction                                                                                                                                                                                                               | `tree`; `typescript@1`                                                   | Production TypeScript provider; no model-specific WASM artifact.                                                                                                                                                                                                                                                                  |
| `support-vector-classifier` | Vendored LIBSVM 3.37 compiled to WebAssembly                                                                                                                                                                                                                            | `svm`; `libsvm.js` and `libsvm.wasm`                                     | The optimization and prediction path has no TypeScript solver fallback.                                                                                                                                                                                                                                                           |
| `support-vector-regressor`  | Vendored LIBSVM 3.37 compiled to WebAssembly                                                                                                                                                                                                                            | `svm`; `libsvm.js` and `libsvm.wasm`                                     | The optimization and prediction path has no TypeScript solver fallback.                                                                                                                                                                                                                                                           |

### Composite training request

`pca-pipeline` has no independent backend. It fits PCA and then the selected
supervised estimator through sequential worker profiles. PCA uses its TypeScript
provider; the estimator uses the backend listed for its own model ID.

## PolynomialRegression migration work

PolynomialRegression is already partly on the Linear WASM backend: the worker
expands row shards and then sends the expanded design to the existing Zig/WASM
linear solver. The fitted model also stores the linear coefficients and polynomial
options; its synchronous prediction path expands new rows in TypeScript before
calling the linear predictor.

To remove polynomial feature expansion from the production TypeScript path:

1. Add a deterministic polynomial-expansion export to the existing linear Zig
   module and its TypeScript WASM adapter. Reuse the `linear` worker profile and
   version the artifact/ABI when the export changes.
2. Route the existing row-sharded `polynomial-expand` training tasks through that
   export. Keep host-side feature-count calculation for sizing and reject unsafe
   expanded shapes before allocation.
3. Use the same WASM expansion in synchronous prediction and initialize the
   linear module in the page realm during PolynomialRegression result hydration,
   before `run.result` resolves. Decide how direct synchronous
   `PolynomialRegression.fromJSON()` use establishes that runtime requirement.
4. Preserve feature ordering and semantics for `degree`, `interactionOnly`, and
   `includeBias`, including the constant-column L2 exemption. Check empty/invalid
   dimensions, combinatorial size overflow, copied output ownership, and worker
   cancellation around the new task.
5. Replace or retain `polynomial-features.ts` and the internal `fitInternal()`
   path deliberately. Existing tests exercise internal fitting; migrate those
   assertions to worker integration and WASM conformance coverage if the internal
   path is removed. Keep independent numerical expectations for the WASM result.

The existing Linear WASM least-squares and optimizer kernels do not need to be
reimplemented for this migration. `numpy-ts` also remains required by the other
models that use the TypeScript provider. A planning estimate is **2–4 focused
engineering days** for the production expansion and inference migration, plus
about **one additional day** if the internal TypeScript fitting path and its tests
are removed and replaced. This estimate assumes reuse of the existing linear
artifact and no public option changes.

## Updating this inventory

When a production backend changes, update this table together with the backend
map, worker profile and initialization, artifact packaging/deployment references,
conformance tests, and the detailed specifications for that model. Keep reference
and legacy TypeScript code clearly distinguished from the production route.

K-neighbors tree builds use the TypeScript worker provider and certify semantic bounds before returning copied runtime arrays. Fresh delivery reuses those arrays; cache and JSON restoration use exact exhaustive search without page-side fitting.
