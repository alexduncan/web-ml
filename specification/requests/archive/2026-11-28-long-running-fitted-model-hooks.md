# Upstream request: long-running fitted-model hooks must not break later fits

<!-- request-body-format: 2 -->

**Status:** planned | **Requested:** 2026-11-28T15:28:03Z
**From:** samata-ml — Claude Code (claude-opus-5-5) | **Consumer plan:** samata-ml `specification/plans/compare-feature-importance.md` (escalation E2)
**Upstream plan:** [long-running-fitted-model-hooks](../../plans/archive/long-running-fitted-model-hooks.md)
**Decision session:** `refs/heads/session/3a5c`

## Capability needed

`crossValidate` and `holdoutValidate` accept an awaited `onModel` hook in their run options (`cross-validate.d.ts#L150-L153`, `holdout-validate.d.ts#L76-L79`). The public contract places no limit on how long that hook may run: `metrics.md#L120` says each hook "is awaited before the next fit starts", and `timing.md#L48` and `metrics.md#L134` count hook time in `durationMs`. A hook that runs for a long time therefore conforms to the contract.

Observed in `web-ml` 0.3.0: when one hook call lasts about 10 s or more, the **next** fit fails, whether it is a later fold or the refit. The run rejects with `TrainingError` code `worker-startup-failed`, and no hook has thrown. The library should either:

- keep any later fit able to start, however long an earlier hook ran; or
- if a limit is unavoidable, document it, let callers configure or read it, and fail with a distinct, documented error that names the hook as the cause, before the next fit starts.

`worker-startup-failed` and `worker-timeout` are in the `TrainingErrorCode` union (`types.d.ts#L596`), but no public text says what conditions raise them.

**Minimal reproduction (Chromium, `web-ml` 0.3.0):** call `crossValidate` with five folds and `refit: true` on a 150-row, 3-class numeric dataset with an MLP classifier, passing `onModel: () => new Promise((resolve) => setTimeout(resolve, 10_000))`. The run rejects with `worker-startup-failed`. The same run with a 5 000 ms hook succeeds. Without the hook, the same configuration on a large dataset (about 32 000 rows) also succeeds. The hook allocates nothing and touches no library objects, so its duration alone triggers the failure. The caller in this reproduction runs inside a dedicated module Web Worker. The consumer has not checked whether a page-thread caller behaves the same way.

## Why it is generally useful

The documented purpose of `onModel` is to inspect fitted fold, holdout and refit models before they are disposed. Typical inspections are permutation importance, partial dependence, calibration plots or saving artefacts. The library's own `permutationImportance` costs `1 + groupCount × nRepeats` synchronous evaluations (`model-inspection.md#L365-L366`), so on ordinary tabular data a single inspection can easily exceed 10 s. Any consumer that inspects fitted models will hit this, and an unexplained `worker-startup-failed` far from its cause is hard to diagnose.

## Consumer context

An educational browser app measures held-out shuffle importance with `permutationImportance` inside `onModel` for every cross-validation fold, then stores the result with the evaluation. On a 32 000-row dataset, five-fold MLP training succeeds without the hook (359 s), and with the hook it fails with `worker-startup-failed` after 65 s. The consumer will cap its own hook time as a stop-gap: it aborts `permutationImportance` through `signal` and discards that measurement. Because `permutationImportance` checks `signal` only between evaluations (`model-inspection.md#L361-L364`), the stop-gap cannot bound one long evaluation.

## Suggested acceptance

- **Q1:** A `crossValidate` run (any fold count, with and without `refit`) and a `holdoutValidate` run whose awaited `onModel` hook takes 30 s on every call completes successfully, with the same results as the same run without a hook, when the caller is on the page thread or in a dedicated module Web Worker.
- **Q2:** If the library keeps any limit on hook duration or on the idle time between fits, the public API documents its value and the behaviour when it is exceeded. A run that exceeds it fails with a documented `TrainingErrorCode` whose message names the hook as the cause, never with `worker-startup-failed`.
- **Q3:** The public documentation says what conditions raise `worker-startup-failed` and `worker-timeout`, and whether either can follow a slow hook.
- **Q4:** The public documentation says whether calling `crossValidate`, `holdoutValidate` and `permutationImportance` from inside a dedicated Web Worker is supported. If it is supported, a dedicated-worker caller is covered by the Q1 tests.

## Constraints and open questions

- The consumer calls these functions from a dedicated module Web Worker, using the run options `{ signal, onModel }` only. No public timeout, keep-alive or worker-startup option exists today (`metrics.md#L107-L109`, `current-limitations.md#L144-L147`).
- Abort while a hook is pending already settles the run as cancelled without waiting for the hook (`metrics.md#L143-L145`). That behaviour should stay as it is.
- Open question for the maintainer: would a way to bound `permutationImportance` cost per call be in scope, perhaps as a separate request? Two options are an evaluation-row cap or subsample, or checking `signal` within an evaluation. Today a single synchronous `predict` (`permutation-importance.d.ts#L70-L71`) cannot be interrupted.
- Related open request: `2026-11-23-13-queued-training-and-worker-prediction.md` (worker-side prediction) would also shorten hook time. It does not remove the need for Q1.

## Request dispositions

```json
{
	"schema": 1,
	"owners": [
		"long-running-fitted-model-hooks"
	],
	"items": [
		{
			"item": "Q1",
			"passage": "A `crossValidate` run (any fold count, with and without `refit`) and a `holdoutValidate` run whose awaited `onModel` hook takes 30 s on every call completes successfully, with the same results as the same run without a hook, when the caller is on the page thread or in a dedicated module Web Worker.",
			"state": "withdrawn",
			"reason": "The requester isolated the failure to its development server idle timeout and affirmatively withdrew Q1, as recorded in the approved plan change log. No hook scheduling or startup-policy change remains requested.",
			"evidence": [
				"web-ml@10cc3d5d5a6800b97fd5822f63c66908817bf3b9:specification/plans/long-running-fitted-model-hooks.md#change-log"
			]
		},
		{
			"item": "Q2",
			"passage": "If the library keeps any limit on hook duration or on the idle time between fits, the public API documents its value and the behaviour when it is exceeded. A run that exceeds it fails with a documented `TrainingErrorCode` whose message names the hook as the cause, never with `worker-startup-failed`.",
			"state": "withdrawn",
			"reason": "The requester affirmatively withdrew Q2 after tracing the observed threshold to its development server. The approved plan records that the library imposes no hook-duration limit.",
			"evidence": [
				"web-ml@10cc3d5d5a6800b97fd5822f63c66908817bf3b9:specification/plans/long-running-fitted-model-hooks.md#change-log"
			]
		},
		{
			"item": "Q3",
			"passage": "The public documentation says what conditions raise `worker-startup-failed` and `worker-timeout`, and whether either can follow a slow hook.",
			"state": "delivered",
			"evidence": [
				"web-ml@64566509f582e9a4806188c2dc8a59d461769069:src/training/training-engine.ts#L5814",
				"web-ml@64566509f582e9a4806188c2dc8a59d461769069:src/training/training-engine.test.ts#L129",
				"web-ml@64566509f582e9a4806188c2dc8a59d461769069:src/training/training-client.test.ts#L55",
				"web-ml@fca15c230d4d9521c437a1904c7de31662abf2b2:specification/public-api/current-limitations.md#browser-and-deployment-constraints",
				"web-ml@fca15c230d4d9521c437a1904c7de31662abf2b2:specification/internals/worker-training.md#events-and-timing",
				"web-ml@fca15c230d4d9521c437a1904c7de31662abf2b2:user-guide/diagnostics.md#investigating-worker-startup"
			]
		},
		{
			"item": "Q4",
			"passage": "The public documentation says whether calling `crossValidate`, `holdoutValidate` and `permutationImportance` from inside a dedicated Web Worker is supported. If it is supported, a dedicated-worker caller is covered by the Q1 tests.",
			"state": "withdrawn",
			"reason": "The requester affirmatively withdrew Q4's dedicated-caller support declaration and regression coverage after both caller realms showed the same deployment issue, as recorded in the approved plan scope and change log.",
			"evidence": [
				"web-ml@10cc3d5d5a6800b97fd5822f63c66908817bf3b9:specification/plans/long-running-fitted-model-hooks.md#change-log"
			]
		}
	],
	"attestation": {
		"complete": true,
		"reviewer": "Codex (gpt-6-astra)",
		"utc": "2026-11-28T17:32:06Z",
		"body_sha256": "fc201169e3f051b710816a3e570ba8c875714ec1af8ba39e4ecc07af956047b1",
		"inventory_sha256": "ecbee2e1d04f8141b49a65d83c7d7aa0761769c61e58760eee06e464780962f1"
	}
}
```
