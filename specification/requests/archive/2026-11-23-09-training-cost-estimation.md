# Upstream request: Estimate fits, memory and relative time for a training, tuning or nested request before running it

**Status:** planned | **Requested:** 2026-11-23T09:06:34Z
**From:** samata-ml — Claude Code (claude-opus-5-5) | **Consumer plan:** `samata-ml/specification/plans/web-ml-phase-7-hyperparameter-tuning.md` (D7 compute alert)
**Upstream plan:** [`training-cost-estimation.md`](../../plans/archive/training-cost-estimation.md)

<!-- The upstream create-plan session sets Status to `planned` (and links the plan) or `declined` (with a reason). Nobody else edits this file after creation. -->

## Capability needed

Tuning and nested requests accept `memoryBudgetBytes` and fail with `wasm-out-of-memory` when an internal estimate exceeds it (`tabular-preprocessing.md` L224-225). The estimate itself is not public, ordinary training has no comparable budget (`current-limitations.md` L326-329), and nothing reports how many fits a request will perform. Requested:

`estimateRequest(request)` (or one estimator per entry point), synchronous and side-effect-free, accepting the same request objects as `train`, `crossValidate`, `createTuner().search()` and `nestedCrossValidate`. It returns:

- `fitCount`: the exact number of model fits, including inner fits, refits and Hyperband rungs (an upper bound where pruning makes it data-dependent, flagged as such);
- `peakMemoryBytes`: the same estimate the budget check uses;
- `workCost`: a unitless relative cost per algorithm (for example proportional to rows × features × iterations), documented as comparable only within one algorithm family;
- `exceedsBudget` and the budget used, so callers can warn without triggering the failure.

Optionally, `maxWorkers` and an execution-plan summary (how many fits run in parallel).

## Why it is generally useful

Nested cross-validation multiplies cost quickly (`K_out × (K_in × trials + 1)` plus refits), and browser users can't see that before a tab becomes unresponsive. Any UI over the library needs to warn or cap before starting. Only the library knows its exact fit schedule and memory model, so callers' own estimates drift as the internals change.

## Consumer context

samata-ml shows a non-blocking compute alert before training. Today it computes the fit count itself from its own formula for One-Shot and nested tuning (`nTrials + 1`; `(K + 1) × (K × nTrials + 1)`). That formula will be wrong if web-ml changes its refit or Hyperband schedule. The app also wants to cap inputs like hidden-layer sizes and `maxIter` by an actual memory estimate rather than fixed numbers.

## Suggested acceptance

- `fitCount` equals the number of fit events observed during the run for random search and fixed-option cross-validation, and is an upper bound for Hyperband.
- `peakMemoryBytes` is the value the budget check compares, so `exceedsBudget === true` exactly when the run would fail the budget check.
- The estimator never starts workers, takes locks or reads more than provider metadata.

## Constraints and open questions

- **Provider metadata:** estimation needs the row and column counts without reading rows. Confirm that every `DatasetProvider` exposes them.
- **Time:** wall-clock time depends on the device. A unitless cost is requested deliberately; a calibrated "seconds on this device" helper could be a later addition.

## Request dispositions

```json
{
	"schema": 1,
	"owners": [
		"training-cost-estimation"
	],
	"items": [
		{
			"item": "Q1",
			"passage": "synchronous and side-effect-free, accepting the same request objects as `train`, `crossValidate`, `createTuner().search()` and `nestedCrossValidate`",
			"state": "delivered",
			"evidence": [
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:src/training/training-cost.ts",
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:src/training/index.ts",
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:src/training/training-cost.test.ts",
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:src/training/training-cost-types.test.ts",
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:specification/public-api/training-cost.md"
			]
		},
		{
			"item": "Q2",
			"passage": "`fitCount`: the exact number of model fits, including inner fits, refits and Hyperband rungs",
			"state": "delivered",
			"evidence": [
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:src/training/fit-schedule.ts",
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:src/training/fit-schedule.test.ts",
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:src/training/training-cost-parity.test.ts",
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:specification/public-api/training-cost.md"
			]
		},
		{
			"item": "Q3",
			"passage": "`peakMemoryBytes`: the same estimate the budget check uses;",
			"state": "delivered",
			"evidence": [
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:src/training/tuning-memory.ts",
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:src/training/tuning-memory.test.ts",
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:src/training/training-engine.ts",
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:src/training/training-cost.test.ts",
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:specification/public-api/training-cost.md"
			]
		},
		{
			"item": "Q4",
			"passage": "`workCost`: a unitless relative cost per algorithm",
			"state": "delivered",
			"evidence": [
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:src/training/training-cost-models.ts",
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:src/training/training-cost-models.test.ts",
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:specification/public-api/training-cost.md"
			]
		},
		{
			"item": "Q5",
			"passage": "`exceedsBudget` and the budget used, so callers can warn without triggering the failure.",
			"state": "delivered",
			"evidence": [
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:src/training/training-cost.ts",
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:src/training/training-cost.test.ts",
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:src/training/training-cost-parity.test.ts",
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:specification/public-api/training-cost.md"
			]
		},
		{
			"item": "Q6",
			"passage": "Optionally, `maxWorkers` and an execution-plan summary (how many fits run in parallel).",
			"state": "delivered",
			"evidence": [
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:src/training/training-cost.ts",
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:src/training/training-cost.test.ts",
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:specification/public-api/training-cost.md"
			]
		},
		{
			"item": "Q7",
			"passage": "`fitCount` equals the number of fit events observed during the run for random search and fixed-option cross-validation, and is an upper bound for Hyperband.",
			"state": "delivered",
			"evidence": [
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:src/training/training-cost-parity.test.ts",
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:src/training/training-engine.test.ts"
			]
		},
		{
			"item": "Q8",
			"passage": "`peakMemoryBytes` is the value the budget check compares, so `exceedsBudget === true` exactly when the run would fail the budget check.",
			"state": "delivered",
			"evidence": [
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:src/training/training-cost-parity.test.ts",
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:src/training/tuning-memory.test.ts"
			]
		},
		{
			"item": "Q9",
			"passage": "The estimator never starts workers, takes locks or reads more than provider metadata.",
			"state": "delivered",
			"evidence": [
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:src/training/training-cost.test.ts",
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:test/module-imports.ts",
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:specification/public-api/training-cost.md"
			]
		},
		{
			"item": "Q10",
			"passage": "**Provider metadata:** estimation needs the row and column counts without reading rows.",
			"state": "delivered",
			"evidence": [
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:src/training/training-cost.test.ts",
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:specification/public-api/training-cost.md",
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:README.md"
			]
		},
		{
			"item": "Q11",
			"passage": "A unitless cost is requested deliberately",
			"state": "delivered",
			"evidence": [
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:src/training/training-cost-models.ts",
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:specification/public-api/training-cost.md",
				"web-ml@8092d0db383855ec5fa8228798642b0768b52a96:user-guide/tuning.md"
			]
		}
	],
	"attestation": {
		"complete": true,
		"reviewer": "Claude Code (claude-opus-5-5)",
		"utc": "2026-12-03T11:17:54Z",
		"body_sha256": "265e50a9e520056fae3bab40eed352ed0ca1fb317aaf7da9950b7b9d17db47ae",
		"inventory_sha256": "3e7fa33e8d98c0605f767ad8e9122edff3806ade4ec98b7424cfef4c80252c33"
	}
}
```
