# Scikit-learn Differential Testing

This document defines an optional developer and CI benchmark that compares
web-ml's worker-fitted model outputs with scikit-learn on identical,
deterministic inputs. It checks numerical fidelity; it does not measure runtime
performance, replace unit tests, or make scikit-learn authoritative over the
requirements in this repository.

## Where the benchmark lives

- The Bun entry point is `scripts/benchmark-sklearn.ts`; run it through
  `bun run benchmark:sklearn`.
- Python reference code and its pinned dependency list live in
  `scripts/sklearn-reference/`.
- This testing methodology lives beside the unit-test inventory in
  `specification/internals/testing/`.
- The benchmark fits web-ml through the existing Bun browser harness, production
  orchestrator protocol, compute worker, WASM artifact, and result hydration.
  It must not call `fitInternal()` or substitute a local implementation for
  worker training.

Python is required only for the explicit differential command and its dedicated
CI workflow. The standard `bun run test` command and browser package do not
require Python or scikit-learn. Case inputs and reference results are exchanged
over the child process streams. The captured reference response is briefly
written to a uniquely named file under the system temporary directory for
parsing, then removed. Generated benchmark outputs are not committed.

## Running locally

Use Python 3.12 and install the pinned reference dependency into an isolated
environment:

```bash
python3.12 -m venv "$HOME/.venvs/web-ml-sklearn"
. "$HOME/.venvs/web-ml-sklearn/bin/activate"
python -m pip install -r scripts/sklearn-reference/requirements.txt
bun run build:zig-wasm
bun run build:svm-wasm
bun run benchmark:sklearn
bun run benchmark:sklearn -- --model logistic-regression
```

Set `WEB_ML_SKLEARN_PYTHON` to select a Python executable when the environment
is not activated. For example, use
`WEB_ML_SKLEARN_PYTHON="$HOME/.venvs/web-ml-sklearn/bin/python"` on POSIX systems. Keep the
environment outside the checkout: one inside it makes `git status --porcelain` non-empty, so
evaluation manifests record a dirty tree. `bun run check:test-environment` verifies the Python
environment without installing anything; see [Test environment check](test-environment.md). The runner
also accepts the executable name `python3` by default. It reports actionable
errors if the executable, scikit-learn, or the pinned version is unavailable.

Build both backends with the pinned toolchains in [CONTRIBUTING.md](../../../CONTRIBUTING.md).
The default invocation runs the expanded 44 cases across all 16 models. `--legacy`
selects the original 15 cases and preserves their report contract. `--model <id>` selects one
model, including `--model linear-regression` for the three OLS cases. The JSON
report names each model and case, identifies the installed reference version and
options, and reports the comparisons and their pass status. A failure exits nonzero.

## Reference and worker flow

1. The Bun runner selects deterministic case data and sends it as JSON to the
   Python helper over stdin using
   [`Bun.spawn`](https://bun.sh/docs/runtime/child-process).
2. The helper verifies that the installed scikit-learn version is exactly
   `1.9.1`, fits the matching estimator, and returns fitted values as JSON on
   stdout. Diagnostics go to stderr; structured errors identify missing
   dependencies and version mismatches.
3. Bun fits web-ml with the same features, targets, and estimator options by
   using `createTrainingClient()` and the test harness installed from
   `test/setup.ts`.
4. The runner evaluates the hydrated model on held-out rows through `predict()`.
   The probability cases also call `predictProba()`. Binary RBF SVC calls
   `decisionFunction()` for signed margins. For OLS, the runner reads the
   fitted coefficients and intercept, computes training residuals as `y_train -
   predict(X_train)` and compares the quantities listed below.

All input data are fixed in source. The MLP seeds each implementation. Reports
omit wall clock timing so repeated runs can be compared directly.

## LinearRegression OLS

The three regression cases use ordinary least squares without regularization and
the same intercept setting on both sides.

| Case                     | Design                                                                           | Options                             | Compared quantities                                              |
| ------------------------ | -------------------------------------------------------------------------------- | ----------------------------------- | ---------------------------------------------------------------- |
| `full-rank-intercept`    | Well-conditioned, full-column-rank two-feature design with a known linear target | OLS, no penalty, intercept enabled  | Coefficients, intercept, holdout predictions, training residuals |
| `full-rank-no-intercept` | Same full-rank design with a target generated without a bias term                | OLS, no penalty, intercept disabled | Coefficients, intercept, holdout predictions, training residuals |
| `rank-deficient`         | Two collinear feature columns and a target with nonzero residuals                | OLS, no penalty, intercept enabled  | Holdout predictions and training residuals only                  |

The rank-deficient case does not require matching coefficients. Multiple
coefficient vectors can represent the same minimum-residual fit when the design
matrix is not full rank; predictions and residuals are the meaningful
invariants.

## Classifiers

The classifier fixtures send the same training rows, original labels and holdouts
to both implementations. The worker receives integer target indices and an explicit
class-label table. Python fits the original labels. The runner checks both fitted
class sets against the training labels. Every case checks exact held-out predictions
and requires the reference decisions to span at least two classes.

| Model ID                    | Fixture and matched settings                                                                                                                                            | Additional comparisons                                                                                                      |
| --------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `bernoulli-nb`              | Three unequal class counts, three count features, strict binarisation above 1, alpha 0.5 and empirical priors                                                           | Class probabilities                                                                                                         |
| `multinomial-nb`            | Same three-class counts without binarisation, alpha 0.5 and empirical priors                                                                                            | Class probabilities                                                                                                         |
| `gaussian-nb`               | Three continuous class distributions with positive variance, global variance smoothing 0.01                                                                             | Class probabilities                                                                                                         |
| `k-neighbors-classifier`    | Brute-force Euclidean distance with three uniform votes, plus two five-neighbour cases on shared duplicate rows with uniform and distance weights                       | Class probabilities from votes                                                                                              |
| `decision-tree-classifier`  | One informative feature; Gini and entropy; pruning, leaf budgets, fractional minimums and class weights                                                                 | Labels, probabilities, leaf counts and unpruned cost-complexity paths                                                       |
| `logistic-regression`       | Binary and overlapping, imbalanced three-class targets, intercept, L-BFGS, 300 iterations, solver tolerance 1e-10 and no penalty (scikit-learn `C=float("inf")`)        | Both binary columns or all three independent OvR head probabilities; three multinomial cases also compare fitted parameters |
| `mlp-classifier`            | Separable binary classes, four tanh hidden units, full-batch SGD, step 0.1, 150 epochs and seed 7 in each implementation; no regularization, momentum or early stopping | Labels only, because initial weights and optimizer trajectories differ                                                      |
| `support-vector-classifier` | Binary linear C-SVC with C=1 and tolerance 1e-4, plus binary RBF C-SVC with C=10, gamma=1 and tolerance 1e-8. Calibration is disabled in both cases.                    | Linear labels only. RBF also compares signed decision margins.                                                              |

Each probability matrix must have one row per holdout and one column per training
class. The runner aligns columns by original class identity and compares every
finite cell using the threshold below. Naive Bayes, KNN and the decision tree use
`atol = rtol = 1e-9`. Logistic regression uses `atol = rtol = 1e-5` for
differences in L-BFGS convergence. The RBF margin comparison uses the same
absolute and relative tolerances of 1e-5.

- **Duplicate votes.** At the exact query the five nearest labels are A, A, B,
  B, B. The first three coincide with the query. Uniform voting predicts B with
  probability 3/5. Distance weighting gives weight only to those three exact
  matches and predicts A with probability 2/3. Both columns are checked on this
  query and on two additional holdouts.
- **Multiclass logistic regression.** The worker encodes targets in the order
  green, red, blue. The reference fits `OneVsRestClassifier(LogisticRegression)`
  to original labels, predicts with the wrapper, and takes the probability of
  target 1 from each binary estimator in wrapper class order. This preserves
  the raw sigmoids before the wrapper normalises them. The five holdouts span
  all three predicted labels and include rows whose raw probabilities do not
  sum to one.
- **Multinomial logistic regression.** The fixture `multinomialGroups` has labels
  red, green and blue (`n = 24`): each of `[0, 0]`, `[1, 0]`, `[0, 1]` and `[1, 1]`
  carries all three labels, so no direction separates a class and the
  unpenalised optimum is finite, and class-informative rows follow. Three cases
  use worker `multiClass: 'multinomial'`: `multinomial-l2-lbfgs` (L2, `C = 1`,
  L-BFGS, `1e-10`), `multinomial-l1-cd` (L1, `C = 10`, coordinate descent, `1e-8`)
  and `multinomial-none-lbfgs` (no penalty, L-BFGS, `1e-10`). The reference is
  scikit-learn 1.9.1 `LogisticRegression`, whose multiclass fit is multinomial,
  with `C_sklearn = C / n` because scikit-learn minimises `C·Σℓ + penalty`; the
  penalty is encoded with `l1_ratio` and `C` only (never `penalty`): `l1_ratio: 0`
  with `C = 1/24`, `solver: 'saga'` with `l1_ratio: 1` and `C = 10/24`, and
  `C: 'inf'`. Probabilities use `1e-5`, `1e-4` and `1e-5`. The runner also compares
  `coef_` and `intercept_`, reordered to the reference class order, after
  centring the reference intercepts (and, for `none`/`L2`, coefficient columns)
  with tolerances `1e-5`, `1e-3` and `1e-4`. The L1 case additionally requires
  every reference coefficient above `1e-3` to be non-zero in the worker fit and
  every worker zero to have reference magnitude at most `1e-3`; `C = 10` gives
  two non-zero coefficients out of six. Before comparing, guards reject a
  degenerate reference: a probability row whose top two entries are within `1e-3`,
  no centred coefficient of magnitude at least `100×` the parameter tolerance,
  or (with a zero-pattern threshold) a reference without both non-zero and zero
  coefficients. These cases set no OvR head order, so the raw-versus-normalised
  guard does not apply.
- **Binary RBF margins.** Four holdouts probe the inner cluster and outer ring,
  including (0.73, 0.1) and (0.79, 0.1) on opposite sides near the boundary.
  A positive raw worker margin votes for its fitted `classes_[0]`, and a
  positive scikit-learn margin votes for its fitted `classes_[1]`. The runner
  orients both towards the label `outer` and compares their signed magnitudes.
  It requires a worker tensor shaped `[4, 1]` and four finite reference values.

With scikit-learn 1.9.1, the maximum absolute differences for the new cases
were 0 for uniform KNN, 1.39e-16 for distance KNN, 2.87e-9 across the 15 raw
OvR probabilities and 2.23e-16 across the four RBF margins (rounded up).
The original aggregate runs 15 cases. Filtering the legacy selection by the KNN, logistic and SVC model IDs
runs three, two and two cases respectively. Multilabel targets, other solvers
and hyperparameters, optimizer states and SVC probability calibration remain
outside these comparisons.

## Comparison policy

- Compare only equivalent estimator semantics. Explicitly align solver,
  intercept handling, regularization, class/label ordering, preprocessing, and
  target shape before adding a case.
- Each case declares absolute and relative tolerances for its compared values.
  For each value, the threshold is `atol + rtol * abs(reference)`. The report
  includes the largest absolute error and largest error-to-threshold ratio; a
  ratio above `1` fails the case. Shape differences and non-finite values fail.
- Full-rank OLS begins with `atol = 1e-9` and `rtol = 1e-9`; rank-deficient
  predictions and residuals begin with `atol = 1e-8` and `rtol = 1e-8`. Adjust
  tolerances only with recorded numerical evidence and keep them case-specific.
- Do not compare APIs or behavior the models do not share. Document exclusions
  such as different defaults, optimizer stopping behavior, probability
  calibration, tie breaking, and initialization when adding affected models.
- scikit-learn is an independent reference. If the implementations disagree,
  resolve the mathematical and specification requirements first; do not change
  web-ml behavior solely to match scikit-learn.
- These checks measure numerical output agreement, not speed. Runtime
  measurements belong in the separate benchmark tooling.

## Versioning and failure behavior

The environment pins `scikit-learn==1.9.1` in
`scripts/sklearn-reference/requirements.txt`. This is the stable version chosen
for the plan dated 20 October 2026; see the official
[scikit-learn 1.9 release notes](https://scikit-learn.org/stable/whats_new/v1.9.html).
The helper validates the imported version at runtime, and successful reports
include that version. A mismatch fails before model comparisons so results from
an unreviewed reference version cannot silently enter CI.

The runner must fail clearly for a missing Python executable, missing
scikit-learn dependency, version mismatch, malformed JSON or invalid response
shape, missing model/case output, and numerical tolerance failure. Keep helper
errors distinct from comparison failures to make environment problems
actionable.

## CI

`.github/workflows/sklearn-differential.yml` is a separate workflow triggered
for pull requests and pushes to `main`. It uses Python 3.12, installs
`scripts/sklearn-reference/requirements.txt`, installs Bun dependencies from
`bun.lock`, installs Zig at the version in [`scripts/zig.version`](../../../scripts/zig.version), builds the
Zig artifacts, installs the SDK at the version in [`scripts/emsdk.version`](../../../scripts/emsdk.version), builds
LIBSVM, and runs `bun run benchmark:sklearn`. CI gates the expanded numerical
suite for every model in the public catalogue. The ordinary Bun suite
checks catalogue coverage, response validation and comparison helpers offline.

## Extending coverage

The expanded suite adds Ridge, polynomial regression, KNN regression, tree
regression, MLP regression, SVR, KMeans and PCA cases, with semantic mappings and
exclusions in the [evaluation inventory](model-evaluation-inventory.md). Use
`--output <directory>` to export versioned numerical evidence for the
[four-layer protocol](model-evaluation.md); legacy mode retains its original report.

The squared-error tree regressor cases exercise pruning, leaf budgets and fractional
minimums. Flagged tree cases compare the leaf count; alpha-zero cases also compare
the full pruning path. Poisson, absolute-error and Friedman-MSE pruning paths are
excluded because their scoring or impurity conventions differ from scikit-learn.

Each additional case must specify deterministic inputs, the reference
configuration, semantic exclusions, tolerances and compared invariants. Run it
through the same optional worker-backed CI command. Maintain coverage of every
implemented model in the [model inventory](../../public-api/models.md).
