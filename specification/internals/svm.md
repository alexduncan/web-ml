# SVM implementation and build

SVC and SVR use the upstream LIBSVM 3.37 solver (vendoring was simply the fastest
way to ship SVM support without spending months on complex algorithmic development).
This note records how the C++ source becomes a browser and worker runtime, why
the TypeScript adapter exists, and which constraints follow from using LIBSVM's
model and training APIs.

## Source to WebAssembly

The upstream `svm.cpp`, `svm.h`, and `COPYRIGHT` are kept in
[`vendor/libsvm`](../../src/models/support-vector-machines/vendor/libsvm). `svm.h` defines `LIBSVM_VERSION` as `337`; the runtime checks the
same value during initialization so a mismatched artifact fails early.
The independently checked bridge ABI is version 2. Initialization rejects an
older bridge or missing callback-table methods before fitting.

Local patches, marked `web-ml: begin solver progress` / `web-ml: end`, add
the poll and scalar emit ABI in `svm.h`; solver entry, periodic and terminal
polls, finite working-set gap and active-set support counts in `svm.cpp`;
explicit abort status through C-SVC and epsilon-SVR helpers and
`svm_train_one`; and abort cleanup through each pair and probability fold.
The bridge installs and clears per-fit callbacks and its cancellation flag.
There are no changes to the upstream licence, objective, RNG seeding or
non-aborted operation order.

[`libsvm-bridge.cpp`](../../src/models/support-vector-machines/libsvm-bridge.cpp) compiles with LIBSVM. It exposes a small `extern "C"`
interface because Emscripten can call C exports reliably from JavaScript without exposing C++ name
mangling or C++ object layout. The bridge:

- accepts dense, row-major `double` feature and target buffers;
- builds LIBSVM's 1-based `svm_node` rows and sentinel terminators;
- trains C-SVC or epsilon-SVR, predicts, and imports a serialized model;
- copies support vectors, coefficients, intercept data, labels, and probability calibration into
  caller-owned buffers; and
- owns and destroys native model handles inside its WebAssembly instance.

[`scripts/build-svm-wasm.sh`](../../scripts/build-svm-wasm.sh) compiles upstream `svm.cpp` and the
bridge with `em++`. It checks the active compiler against
[`scripts/emsdk.version`](../../scripts/emsdk.version) and emits a
modularized ES module plus `.wasm` under `src/models/support-vector-machines/wasm`. The build targets `web,worker`, disables
the virtual filesystem, enables memory growth, and does not enable pthreads. The generated files
are ignored build outputs, not maintained source files.

Before compiling, the build script checks the active `emcc`; if its version does not match, it
sources `emsdk_env.sh` from `$EMSDK` or the default `$HOME/emsdk` checkout and retries. Set `EMSDK`
when the SDK is installed elsewhere. If no matching SDK is available, the script fails with setup
guidance instead of compiling with a different release. The failure names the cause: no SDK and no
`emcc` on `PATH`, an `emcc` that reports another version (shown), or an `emcc` that failed to run,
with its output and, when that output contains `Operation not permitted`, `Permission denied` or
`Read-only file system`, a line naming the denied path as a probable sandbox write denial. Unless
`EM_CACHE` is already set, [`scripts/activate-emsdk.sh`](../../scripts/activate-emsdk.sh) exports
it as the checkout's git-ignored `.cache/emscripten` before any `emcc` run, and restores it after
`emsdk_env.sh` (which unsets it), so builds never write the SDK's own cache; a new worktree's first
build rebuilds the system libraries there. Its `emcc --version` probes set
`EMCC_SKIP_SANITY_CHECK=1`, because the sanity check writes the cache and erases it when another
`emcc` version wrote it last. Run `bun run build:svm-wasm`; `bun run build` runs
that step before the JS and declaration builds. The JS packaging step copies the generated module,
the `.wasm`, and `vendor/libsvm/COPYRIGHT` into `dist/wasm`; keep the license beside the published
binary. The loader in [`libsvm-wasm.ts`](../../src/models/support-vector-machines/libsvm-wasm.ts) dynamically imports the generated module
and resolves the `.wasm` URL relative to it, so bundlers must preserve those adjacent package
artifacts.

## TypeScript and native ownership

[`adapter.ts`](../../src/models/support-vector-machines/adapter.ts) is shared by the estimator state adapter and worker execution. It validates
matrix/vector dimensions and finite values, packs features contiguously, maps SVC labels to numeric
codes, resolves gamma strategies, and translates `classWeight` into LIBSVM label weights.
Weight records are validated by the shared class-weight validator: a plain or null-prototype
object whose own keys each equal `String(label)` of exactly one **declared** label, with positive
finite weights. Keys are checked against the full declared `classLabels`, so a weight may name a
declared class the fitting rows omit, and own-property lookups keep `constructor`, `toString` and
`__proto__` ordinary. Only observed classes are then translated into LIBSVM label weights. `numpy-ts`
is used for surrounding array operations such as feature variance; the optimization itself is the
upstream LIBSVM solver. It is bundled into the current web-ml output and is not an application-level
installation requirement.

Training is available only through `createTrainingClient().train(...)`. `initializeSvmWasm()` is per
JavaScript realm: the compute worker initializes its own module before fitting, and the client
initializes the main-realm module before hydrating the returned estimator. Native handles are valid
only in the module that created them, so worker replies and JSON exports contain copied typed arrays,
never pointers. `SVC.fromModelState()` and `SVR.fromModelState()` import portable state into the
initialized receiving module. Hydrated estimator instances own their native handle until
`dispose()`.

## Training client and worker behavior

The page-side client transfers owned typed batches to the selected orchestrator, using the
SharedWorker when it can start nested workers and a dedicated-worker fallback otherwise. The
orchestrator acquires the exclusive `web-ml:training` Web Lock, assembles data, and sends one SVC or
SVR task to one compute worker initialized with the `svm` runtime. The optimization is global:
independent row shards cannot be fitted and reduced into an
equivalent LIBSVM model. Pool matching includes both size and runtime so a worker initialized with
`numpy-ts` is not reused as a LIBSVM worker. Other algorithms use the numerical worker runtime.

The synchronous solver polls the shared cancellation flag at entry, periodically
and at termination. Abort propagates through solver arrays, decision functions,
completed class pairs and calibration folds; no partial handle is exported.
The bridge owns the `WebModel`, its feature rows and the successful native
model, and deletes it on failure. Each solver owns its gradients, status,
active-set and alpha arrays; each pair owns its subproblem and decision alpha;
calibration owns its permutation, fold rows, temporary parameters and fold
models. All are released on abort. JavaScript owns copied input allocations and
function-table entries, releases them in `finally`, and copies model arrays
before they cross workers. Heap views are reacquired after allocation or growth.
The worker sends a cancelled reply on the sentinel; termination after the grace
period remains a fallback when an internal worker does not respond.

The emit callback contains only scalar counts and the latest finite available
active-set working-set gap. SVC counts alpha values; SVR maps paired variables
back to samples. Final snapshots describe the last pair or calibration fold,
not the multiclass aggregate. Final means terminated, not necessarily converged;
the iteration limit is distinct. Equal probability states with diagnostics on
and off require equal initial module-global C RNG state; sequential probability
fits in a reused module do not have that guarantee. The worker remains an
execution shell: SVM validation, fitting, model export, and cleanup stay in the shared adapter and
[`worker-compute.ts`](../../src/models/support-vector-machines/worker-compute.ts).

## API surface and LIBSVM limits

The adapter intentionally exposes LIBSVM behavior rather than emulating unrelated optimizer
options:

| API area              | Implemented behavior                                                                |
| --------------------- | ----------------------------------------------------------------------------------- |
| Classification        | C-SVC with LIBSVM one-vs-one multiclass decisions                                   |
| Regression            | epsilon-SVR with a continuous target per sample                                     |
| Kernels               | linear, polynomial, RBF, sigmoid                                                    |
| Parameters            | `C`, `degree`, `coef0`, `tol`, numeric `gamma`, and `epsilon` for SVR               |
| Gamma strings         | TypeScript resolves `'scale'` and `'auto'` to numeric values before the native call |
| SVC extras            | Class weights and optional LIBSVM probability calibration                           |
| Worker request labels | Zero-based numeric target codes mapped through caller-provided `classLabels`        |
| Model attributes      | LIBSVM support counts, pairwise intercepts, and coefficient layout                  |

Per-sample `sampleWeight` is rejected; LIBSVM's SVC class weighting is the supported weighting
mechanism. SGD, `maxIter`, squared-hinge or squared-epsilon objectives, one-vs-rest decisions, and
solver history are not options of this backend. The sampled solver iteration count
is diagnostic, not a retained history. If one of these capabilities becomes a requirement,
choose and document a compatible backend or make an explicit API design change rather than
silently approximating it.

For binary evaluation, the internal decision-score adapter orients LIBSVM's
raw margin toward the selected positive label. LIBSVM's positive margin votes
for `modelLabels[0]`; the adapter reverses it when the selected label is the
other class. This permits ROC-AUC and average precision without probability
calibration. Multiclass ranking requires coupled calibrated probabilities.

## Change checklist

When changing this integration, review all of the following together:

1. Public SVM types and validation in [`types.ts`](../../src/models/support-vector-machines/types.ts) and [`adapter.ts`](../../src/models/support-vector-machines/adapter.ts).
2. The C ABI, option mapping, model extraction/import, and native cleanup in
   [`libsvm-bridge.cpp`](../../src/models/support-vector-machines/libsvm-bridge.cpp) and [`libsvm-wasm.ts`](../../src/models/support-vector-machines/libsvm-wasm.ts).
3. The portable model-state format, JSON conversion, and hydration in
   [`support-vector-classifier.ts`](../../src/models/support-vector-machines/support-vector-classifier.ts) and
   [`support-vector-regressor.ts`](../../src/models/support-vector-machines/support-vector-regressor.ts).
4. Worker task and result types in [`worker-protocol.ts`](../../src/training/worker-protocol.ts), runtime
   initialization in [`training-worker-runtime.ts`](../../src/training/training-worker-runtime.ts), the
   SVM bundle in [`training-worker-svm.ts`](../../src/training/training-worker-svm.ts), pool matching and
   dispatch in [`training-engine.ts`](../../src/training/training-engine.ts), and model extraction in
   [`worker-compute.ts`](../../src/models/support-vector-machines/worker-compute.ts).
5. The colocated estimator and worker tests, including floating-point tolerances and browser/worker
   artifact loading.
6. This specification and the public README when the supported options, build, or worker behavior changes.

Regenerate the WASM module before running the tests with `bun run build:svm-wasm`; the project test
script also performs this build before `bun test`.
