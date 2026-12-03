# Upstream request: Document the shapes and layouts of fitted-model inspection outputs

**Status:** open | **Requested:** 2026-11-23T09:48:14Z
**From:** samata-ml — Claude Code (claude-opus-5-5) | **Consumer plan:** `samata-ml/specification/plans/web-ml-phase-6-model-specific-results.md`
**Upstream plan:** —

<!-- The upstream create-plan session sets Status to `planned` (and links the plan) or `declined` (with a reason). Nobody else edits this file after creation. -->

## Capability needed

web-ml 0.2.0 exposes the fitted attributes and inspection methods consumers need. Several return a `NumericTensor` or array whose shape or layout is not stated in the declarations or in `model-inspection.md`. A few places also disagree between prose and declarations. Requested: TSDoc on each member below (and matching prose), stating shape, axis order and index space. Where prose and declaration disagree, align them.

1. **`KNeighborsClassifier.kneighbors(X, nNeighbors?)`** (`dist/src/models/distance-based/k-neighbors-classifier.d.ts:73-76`): the shapes of `distances` and `indices` (presumably `[nQueries, nNeighbors]`), the order within a row (ascending distance? how ties are broken), and the index space of `indices` (positions in the rows the model was fitted on).
2. **`LogisticRegression.coef_` and `intercept_`** (`dist/src/models/linear/logistic-regression.d.ts:111, 115`): shapes for binary, one-vs-rest multiclass and multi-label, and the class order. `getWeights()` and `getBias()` (L221, L228) are documented; please say how they relate to `coef_`/`intercept_`.
3. **`MLPClassifier.coefs_` and `intercepts_`** (`dist/src/models/neural-networks/_base.d.ts:61-62`): per-layer shapes (`[inputs, outputs]` or the transpose).
4. **Configured MLP options:** `maxIter`, `tol`, `learningRate` and `validationFraction` are `protected` (L56-60). Please provide a public read-only echo (as other models expose their options), so callers can say "143 of 200 iterations" without tracking options separately.
5. **`GaussianNB.classPrior_`** (`dist/src/models/bayesian/gaussian-nb.d.ts:66`): its shape and class order.
6. **`MultinomialNB.featureLogProb_`** (`multinomial-nb.d.ts:87`): declared publicly, but `model-inspection.md` (L78) lists `featureLogProb_` for `BernoulliNB` only. Please document both, with the `[K, p]` layout and the treatment of zero counts (`-Infinity` with `alpha: 0`).
7. **Hook `validationFeatures` on holdout:** `fitted-model-hook.d.ts:11` says `validationFeatures` is absent only for `refit`. `metrics.md` (L115-116) describes it "for folds", while L105 says holdout follows fold rules. Please state explicitly that holdout contexts carry `validationFeatures`.
8. **`SupportVectorClassifier.decisionFunction`** (`support-vector-classifier.d.ts:132`): confirm the binary shape (`[n, 1]` for `classes_[1]`?) and the pair order for multiclass.
9. **Matrix construction:** `MatrixLike` accepts `NumericTensorInput | readonly NumericMatrixRow[]` (`dist/src/types.d.ts:51-56`), but no public factory builds a tensor from a flat row-major array. Either document arrays of row views (`Float64Array.subarray`) as the supported zero-copy path, or export a factory such as `matrixFromRowMajor(data, rows, cols)`.

## Why it is generally useful

Every consumer that visualises or explains a fitted model reads these members. Without stated shapes, callers must inspect `tensor.shape` at runtime and guess axis order and index spaces. That is fragile across releases and invites silent transposition bugs.

## Consumer context

samata-ml extracts model internals inside the fitted-model hook (neighbours for example rows, coefficients, network size, Naive Bayes parameters, SVC decision values) and stores compact copies for display. It currently guards every read with runtime shape checks and drops a panel when a shape is unexpected.

## Suggested acceptance

- Each listed member has TSDoc stating shape, axis order, class order and index space, and the same text appears in `model-inspection.md`.
- Items 6 and 7 read the same in prose and declarations.
- Item 4: a public option echo exists, or the prose explains why not.
- Item 9: one documented way to pass row-major data without copying.

## Constraints and open questions

- Documentation only, except items 4 and 9, which may add small public members. No behaviour change is requested.
