# Upstream request: Return fitted classifier and preprocessing artefacts with holdout evaluation

**Status:** planned | **Requested:** 2026-11-21T12:04:43Z
**From:** samata-ml — Codex (GPT-6) | **Consumer plan:** `samata-ml/specification/plans/web-ml-phase-4-single-model-results.md`
**Upstream plan:** [`specification/plans/holdout-fitted-model-hook.md`](../../plans/archive/holdout-fitted-model-hook.md)

<!-- The upstream create-plan session sets Status to `planned` (and links the plan) or `declined` (with a reason). Nobody else edits this file after creation. -->

## Capability needed

Expose a public opt-in path for a single classifier holdout fit to return both the partitioned classifier evaluation and the fitted classifier and preprocessing artefacts. The evaluation and artefacts refer to the same fit on the training partition. The holdout uses the preprocessing state fitted on the training rows. The existing holdout partition and class-axis contracts still apply.

The evaluation candidate at `f552968462e49fe324679b82349123d161719c1b` exposes complementary entry points. `holdoutValidate` returns partitioned evaluation without the fitted artefacts. `TrainingClient.train` retains the fitted artefacts and provides its existing validation metrics. The API shape is for the library to decide. This request extends the capabilities in [the classifier evaluation request](2026-11-21-classifier-evaluation-outputs-baselines-and-curves.md) to callers that retain their fitted pipeline.

## Why it is generally useful

A consumer can publish an evaluation alongside the model and fitted preprocessing used to produce it. This supports later inference, inspection and reproducibility while keeping training to one fit.

## Consumer context

The consumer currently saves the fitted classifier and preprocessor alongside the holdout report from `TrainingClient.train` with a stratified split. It needs the opt-in partition reports, baselines and per-row outputs introduced by the classifier evaluation work for the same evaluated fit.

## Suggested acceptance

- With fitted artefacts and evaluation requested, one seeded holdout fit returns its train and test row indices, evaluation and restorable fitted classifier and preprocessing state.
- The restored pipeline reproduces the held-out predictions recorded in the evaluation in the original class order. A validation fixture with a train-only preprocessing state verifies that the fitting path excludes holdout rows.
- Cancellation and fit failures use the library's existing failure contracts. A cancelled or failed run returns no successful partial result.
- Callers that omit the new opt-in keep their existing result and runtime behaviour.

## Constraints and open questions

- Keep the existing worker ownership and model serialisation contracts. A caller should be able to obtain the model and preprocessor JSON through public APIs.
- Document the availability of fit-only timing if the holdout contract exposes it. Consumers can label end-to-end duration separately.

## Request dispositions

```json
{
	"schema": 1,
	"owners": [
		"holdout-fitted-model-hook"
	],
	"items": [
		{
			"item": "Q1",
			"passage": "Expose a public opt-in path for a single classifier holdout fit to return both the partitioned classifier evaluation and the fitted classifier and preprocessing artefacts.",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/holdout-validate.ts#L487",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/holdout-validate.test.ts#L1153",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/holdout-validate.test.ts#L1192",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/holdout-validate.test.ts#L1249",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/holdout-validate.test.ts#L1281"
			]
		},
		{
			"item": "Q2",
			"passage": "Document the availability of fit-only timing if the holdout contract exposes it.",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/public-api/timing.md",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/holdout-validate.test.ts#L1372"
			]
		}
	],
	"attestation": {
		"complete": true,
		"reviewer": "Codex (gpt-6.2-astra)",
		"utc": "2026-11-25T11:51:12Z",
		"body_sha256": "f9cb825d149e02d7401b74eea7851e128c06c2e3e7cd3f1cb1bd728f5f1cb7e7",
		"inventory_sha256": "ce59b58d661e1732fbbba6e8e56c00ac3ebe47f838f877f634d2db9ee11309e1"
	}
}
```
