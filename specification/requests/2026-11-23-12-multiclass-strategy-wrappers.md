# Upstream request: Selectable multiclass strategies (one-vs-rest, one-vs-one, error-correcting output codes)

**Status:** planned | **Requested:** 2026-11-23T09:06:34Z
**From:** samata-ml — Claude Code (claude-opus-5-5) | **Consumer plan:** — (supports `samata-ml/specification/FUTURE.md` "Error-Correcting Output Codes")
**Upstream plan:** [`multiclass-strategy-wrappers.md`](../plans/multiclass-strategy-wrappers.md)

<!-- The upstream create-plan session sets Status to `planned` (and links the plan) or `declined` (with a reason). Nobody else edits this file after creation. -->

## Capability needed

Multiclass handling is fixed per model: Logistic Regression is one-vs-rest (`LogisticRegressionMultiClass = 'ovr'`), SVC is one-vs-one, and other classifiers are natively multiclass (`current-limitations.md` L41-52). No generic strategy option or wrapper exists. Requested: a meta-estimator usable with any binary-capable classifier, for example `multiclassStrategy: 'native' | 'ovr' | 'ovo' | { ecoc: { codeSize, randomState } }` on the training request, or wrapper algorithms with the same effect. It provides:

- **One-vs-rest:** `K` binary models. `predictProba` normalises the scores, documented.
- **One-vs-one:** `K(K − 1)/2` pairwise models, voting with a documented tie-break. Probabilities via pairwise coupling, or unavailable, documented.
- **ECOC:** a random or dense code matrix of `codeSize × K` columns, decoded by Hamming or loss-based distance. The code matrix is exposed (`codeBook_`).
- A public list of the fitted sub-models with their class pairing, so internals and the fitted-model hook work per sub-model.
- Works inside `crossValidate`, tuning and nested cross-validation (strategy as a fixed or tunable option), and with `classLabels` on the declared axis.

## Why it is generally useful

The strategy changes accuracy, calibration and cost, and is a standard comparison in teaching and benchmarking (scikit-learn `OneVsRestClassifier`, `OneVsOneClassifier`, `OutputCodeClassifier`). A generic wrapper also lets binary-only future models handle multiclass without per-model work.

## Consumer context

samata-ml currently fixes each model's multiclass strategy and explains it. It plans to let learners compare native, one-vs-rest, one-vs-one and ECOC for the same model on identical folds.

## Suggested acceptance

- One-vs-rest and one-vs-one wrappers around Logistic Regression and SVC reproduce the native strategies' predictions on fixtures (within tolerance for probability coupling).
- ECOC with an identity code matrix reduces to one-vs-rest.
- The sub-model count matches the strategy. A fold missing a class follows the absent-class rules on the declared axis.
- The default (`native`) leaves current results unchanged.

## Constraints and open questions

- **Cost and memory:** one-vs-one multiplies fits by `(K − 1)/2`. Please include wrapper fits in any cost estimate (`2026-11-23-09-training-cost-estimation.md`).
- **Persistence:** wrapped models need `toJSON`/`fromJSON` for the whole ensemble.
