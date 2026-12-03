# Upstream request: Pre-training dataset diagnostics for a supervised request

**Status:** planned | **Requested:** 2026-11-23T09:06:34Z
**From:** samata-ml — Claude Code (claude-opus-5-5) | **Consumer plan:** — (supports `samata-ml/specification/notes/user-experience-decisions.md` §4 and §10)
**Upstream plan:** [`pre-training-dataset-diagnostics.md`](../../plans/archive/pre-training-dataset-diagnostics.md)

<!-- The upstream create-plan session sets Status to `planned` (and links the plan) or `declined` (with a reason). Nobody else edits this file after creation. -->

## Capability needed

The public diagnostics evaluate predictions (`classificationDiagnostics`, `regressionDiagnostics`, `diagnoseModel`). Nothing describes the **input data** before training. `checkStratifiedPartition` covers partition feasibility only. Requested: one function, for example `diagnoseDataset(data, { classLabels?, preprocessing?, algorithm? })`, that takes the same provider and preprocessing a training request would use. It returns structured findings, each with a code, its severity (`info | warning`), the columns involved and the numbers behind it:

1. **Scale disparity:** per numeric input column, the mean, SD, minimum, maximum and IQR, plus a finding when column scales differ by more than a documented ratio and the algorithm is scale-sensitive (KNN, SVC, MLP, penalised Logistic Regression) without standardisation.
2. **Collinearity:** pairwise Pearson correlation for numeric columns (after imputation) with findings for `|r|` above a threshold, and variance inflation factors with findings above a threshold. Both thresholds are configurable, with documented defaults.
3. **Effective dimensionality:** the number of model input columns after encoding (`p_eff`), the number of rows `n`, the minority-class count, and events per variable. Findings when `p_eff` approaches or exceeds the smallest training-partition size.
4. **Class balance:** counts per declared class and the imbalance ratio.
5. **Cardinality:** per categorical column, the level count and the number of rare levels (below a threshold), with a finding when one-hot expansion is large.
6. **Missingness:** per column, the missing count and rate.

Findings are facts and thresholds, not wording: callers phrase advice themselves.

## Why it is generally useful

These checks catch silent problems before compute is spent: unscaled inputs to distance or penalised models, collinearity that destabilises coefficients, and more parameters than samples. Computing them with the same provider and preprocessing as training keeps them consistent with what the model actually sees, including the encoded column count. Every caller would otherwise reimplement them, inconsistently.

## Consumer context

samata-ml shows non-blocking advice before training: standardise for scale-sensitive models, consider regularisation under collinearity or when `p_eff` approaches `n`, and watch out for high-cardinality columns. The repository boundary assigns statistical diagnostics to web-ml, so the app cannot compute these itself.

## Suggested acceptance

- On fixtures, means, SDs, correlations and VIFs match a reference (for example NumPy or statsmodels) within 1e-9.
- `p_eff` equals `featureNamesOut.length` for the same preprocessing.
- Findings fire at the documented thresholds and not below them. A dataset with perfectly collinear columns reports infinite VIF as a distinct, documented value, not as `NaN`.
- Runs in a worker without starting a training run, and is cancellable by `signal`.

## Constraints and open questions

- **Cost:** VIF needs one regression per column. Cap it or skip it above a documented column count.
- **Thresholds:** should the defaults (for example `|r| > 0.8`, `VIF > 5`) live in the library or be required inputs?

## Request dispositions

```json
{
	"schema": 1,
	"owners": [
		"pre-training-dataset-diagnostics"
	],
	"items": [
		{
			"item": "Q1",
			"passage": "per numeric input column, the mean, SD, minimum, maximum and IQR",
			"state": "delivered",
			"evidence": [
				"specification/public-api/dataset-diagnostics.md",
				"src/training/dataset-diagnostics-kernel.test.ts",
				"src/training/input-scale-sensitivity.test.ts"
			]
		},
		{
			"item": "Q2",
			"passage": "pairwise Pearson correlation for numeric columns (after imputation) with findings",
			"state": "delivered",
			"evidence": [
				"specification/public-api/dataset-diagnostics.md",
				"src/training/dataset-diagnostics-kernel.test.ts"
			]
		},
		{
			"item": "Q3",
			"passage": "the number of model input columns after encoding (`p_eff`), the number of rows `n`, the minority-class count, and events per variable",
			"state": "delivered",
			"evidence": [
				"specification/public-api/dataset-diagnostics.md",
				"src/training/dataset-diagnostics-kernel.test.ts",
				"src/training/dataset-diagnostics.test.ts"
			]
		},
		{
			"item": "Q4",
			"passage": "counts per declared class and the imbalance ratio",
			"state": "delivered",
			"evidence": [
				"specification/public-api/dataset-diagnostics.md",
				"src/training/dataset-diagnostics-kernel.test.ts"
			]
		},
		{
			"item": "Q5",
			"passage": "per categorical column, the level count and the number of rare levels",
			"state": "delivered",
			"evidence": [
				"specification/public-api/dataset-diagnostics.md",
				"src/training/dataset-diagnostics-kernel.test.ts"
			]
		},
		{
			"item": "Q6",
			"passage": "per column, the missing count and rate",
			"state": "delivered",
			"evidence": [
				"specification/public-api/dataset-diagnostics.md",
				"src/training/dataset-diagnostics-kernel.test.ts",
				"src/training/dataset-diagnostics.test.ts"
			]
		},
		{
			"item": "Q7",
			"passage": "means, SDs, correlations and VIFs match a reference",
			"state": "delivered",
			"evidence": [
				"src/training/dataset-diagnostics-kernel.test.ts"
			]
		},
		{
			"item": "Q8",
			"passage": "`p_eff` equals `featureNamesOut.length` for the same preprocessing",
			"state": "delivered",
			"evidence": [
				"specification/public-api/dataset-diagnostics.md",
				"src/training/dataset-diagnostics.test.ts"
			]
		},
		{
			"item": "Q9",
			"passage": "Findings fire at the documented thresholds and not below them",
			"state": "delivered",
			"evidence": [
				"specification/public-api/dataset-diagnostics.md",
				"src/training/dataset-diagnostics-kernel.test.ts"
			]
		},
		{
			"item": "Q10",
			"passage": "Runs in a worker without starting a training run, and is cancellable by `signal`",
			"state": "delivered",
			"evidence": [
				"specification/public-api/dataset-diagnostics.md",
				"src/training/dataset-diagnostics.test.ts",
				"src/training/training-orchestrator-runtime.test.ts"
			]
		},
		{
			"item": "Q11",
			"passage": "Cap it or skip it above a documented column count",
			"state": "delivered",
			"evidence": [
				"specification/public-api/dataset-diagnostics.md",
				"src/training/dataset-diagnostics-kernel.test.ts"
			]
		},
		{
			"item": "Q12",
			"passage": "should the defaults (for example `|r| > 0.8`, `VIF > 5`) live in the library or be required inputs?",
			"state": "delivered",
			"evidence": [
				"specification/public-api/dataset-diagnostics.md",
				"src/training/dataset-diagnostics-kernel.test.ts"
			]
		},
		{
			"item": "Q13",
			"passage": "reports infinite VIF as a distinct, documented value, not as `NaN`",
			"state": "delivered",
			"evidence": [
				"specification/public-api/dataset-diagnostics.md",
				"src/training/dataset-diagnostics-kernel.test.ts"
			]
		},
		{
			"item": "Q14",
			"passage": "structured findings, each with a code, its severity (`info | warning`), the columns involved and the numbers behind it",
			"state": "delivered",
			"evidence": [
				"specification/public-api/dataset-diagnostics.md",
				"src/training/dataset-diagnostics.test.ts",
				"src/training/dataset-diagnostics-kernel.test.ts"
			]
		}
	],
	"attestation": {
		"complete": true,
		"reviewer": "Codex (GPT-6)",
		"utc": "2026-11-27T11:52:01Z",
		"body_sha256": "9c81e2f3411bcae2f67dd3ef770035e50631d3c885c4f88cbdc2f700703d2f95",
		"inventory_sha256": "a60310a019dbb1ac2a8fbf9ad5d316bfac1cf0b54cb7360de55a23271b9db5b6"
	}
}
```
