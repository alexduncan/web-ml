# Upstream request: Live model metrics and documented partition events for holdout and cross-validation runs

**Status:** open | **Requested:** 2026-11-25T15:59:05Z
**From:** samata-ml — Claude Code (claude-opus-5-5) | **Consumer plan:** `samata-ml/specification/plans/live-training-metrics.md`
**Upstream plan:** —

<!-- The upstream create-plan session sets Status to `planned` (and links the plan) or `declined` (with a reason). Nobody else edits this file after creation. -->

## Capability needed

Ordinary training requests can opt into per-model live metrics with `liveMetrics: true` (`BaseTrainingRequest`, `training/types.d.ts:64`; `metrics.md` L7, L173-174). Validation runs cannot: `CrossValidationRequest` and `HoldoutValidationRequest` have no such field, and the public prose does not say which `TrainingEvent` kinds appear inside `fold-progress` or `refit-progress`. Requested, as one coherent capability:

1. **Opt-in live metrics for validation runs.** Accept `liveMetrics?: boolean` (default `false`) on `CrossValidationRequest` and `HoldoutValidationRequest`. When `true`, forward each fit's `progress` events, with the same `ProgressMetricsFor<A>` keys that ordinary training emits, inside `fold-progress` and `refit-progress`. When `false`, behaviour and cost are unchanged.
2. **Documented nested event contents.** State which `TrainingEvent` kinds can appear inside `fold-progress` and `refit-progress`, with and without the flag, and define `progress.fraction`, `completed` and `total` (including for SVC solver iterations, `metrics.md` L298).
3. **Documented partition scores.** Add TSDoc and prose for `fold-complete.score` and `meanScore` (`cross-validate.d.ts:89-92`): which metric, which rows, range, and whether `meanScore` is the equal-weight mean of the folds completed so far. Holdout omits `scoring` (`holdout-validate.d.ts:9-15`) but still emits `fold-complete` with a `score`; declare which metric that is.
4. **Optional: partition duration on the event.** Carry `durationMs` on `fold-complete`, measured exactly as `CrossValidationFoldResult.durationMs` (fit plus scoring, `timing.md` L61-62), so callers can show live times that match the final result.

Failure behaviour: a metric that is unavailable for an algorithm is omitted, exactly as in ordinary training; requesting `liveMetrics` never changes scores, fold assignment or results.

## Why it is generally useful

Cross-validation and holdout are the recommended evaluation paths, and they are the long-running ones. Any interface or notebook that shows progress during validation needs the same in-flight signals that ordinary training already offers: loss curves, convergence, tree growth or support-vector counts. Undocumented event contents force callers to guess, and a guessed score label can misinform users.

## Consumer context

samata-ml runs `crossValidate` and `holdoutValidate` in a worker and consumes `run.events`. It plans to show a per-fold table with each fold's live score, web-ml's running mean and wall-clock timings. Later it would like a small live chart of per-model metrics (for example MLP loss) during long folds. Today it ignores `fold-progress` apart from warnings, and for One-Shot it shows no live score because the holdout score metric is undeclared.

## Suggested acceptance

- With `liveMetrics: true`, a cross-validated MLP run emits `fold-progress` events whose nested `progress.metrics.loss` values are finite, and the same metric keys as an ordinary `train` call for that model.
- With the flag absent, results and event sequences are identical to the current release.
- Public declarations and prose document the nested event kinds, `score`, `meanScore` and holdout's score metric.
- If item 4 is accepted, `fold-complete.durationMs` equals the matching `CrossValidationFoldResult.durationMs`.

## Constraints and open questions

- **Cost:** live metrics may add per-iteration work; keep the default off and document the overhead, as for ordinary training.
- **Throughput:** callers post events across a worker boundary. Should the library throttle `progress` events, or document their maximum frequency?
- **Scoring:** request 2026-11-23-01 adds balanced-accuracy scoring for `crossValidate`. Should holdout gain an explicit `scoring` option too, so that its live score is chosen rather than implied?
