# Upstream request: Datetime columns in tabular preprocessing

**Status:** planned | **Requested:** 2026-11-23T09:06:34Z
**From:** samata-ml — Claude Code (claude-opus-5-5) | **Consumer plan:** — (supports `samata-ml/specification/FUTURE.md` "Datetime feature engineering")
**Upstream plan:** [`datetime-feature-expansion.md`](../../plans/archive/datetime-feature-expansion.md)

<!-- The upstream create-plan session sets Status to `planned` (and links the plan) or `declined` (with a reason). Nobody else edits this file after creation. -->

## Capability needed

`TabularColumn` kinds are only `'numeric' | 'categorical'` (`dist/src/training/tabular-preprocessing.d.ts:3-11`), and no public type or prose mentions dates. Requested: a `datetime` column kind whose values are UTC epoch milliseconds (finite numbers, missing allowed). Preprocessing expands each such column into chosen derived features:

- **Calendar parts:** year, month, day of month, day of week, hour (each selectable);
- **Cyclical encodings:** sine and cosine of month, day of week and hour;
- **Elapsed time:** days since a reference instant fitted on training rows (for example the training minimum), avoiding raw epoch magnitudes;
- **Flags:** weekend, and missing indicator (consistent with any imputation options from `2026-11-23-04-configurable-tabular-preprocessing.md`).

Derived columns appear in `featureNamesOut` with a mapping back to the source column. Time-zone handling is fixed to UTC unless an IANA zone is supplied.

## Why it is generally useful

Dates are common in tabular data, and feeding raw epoch milliseconds to models is a well-known trap: magnitudes around 1e12 dominate distance and gradient computations and can destabilise variance estimates. Expanding them inside the fitted preprocessing keeps the reference instant fitted on training rows only and gives every caller the same safe default.

## Consumer context

samata-ml already detects datetime columns in uploaded CSVs and stores them as UTC epoch milliseconds, but excludes them from model inputs because there is no safe encoding. Learners frequently upload datasets with date columns.

## Suggested acceptance

- Each derived feature matches a reference on fixtures across a daylight-saving change, a leap day and year boundaries. Cyclical pairs lie on the unit circle.
- The elapsed-time reference is fitted on training rows only.
- Missing datetimes follow the documented imputation and indicator behaviour.
- Omitting datetime columns leaves preprocessing unchanged.

## Constraints and open questions

- **Leakage across time:** temporal leakage (training on the future) needs time-series splits, which are out of scope (`current-limitations.md` L333-340). Document that datetime features don't make k-fold validation time-aware.
- **Parsing:** parsing date strings stays with callers; only numeric epoch values are requested.

## Request dispositions

```json
{
	"schema": 1,
	"owners": ["datetime-feature-expansion"],
	"items": [
		{
			"item": "Q1",
			"passage": "column kind whose values are UTC epoch milliseconds (finite numbers, missing allowed)",
			"state": "delivered",
			"evidence": [
				"src/training/tabular-datetime.test.ts",
				"src/training/tabular-preprocessing.test.ts",
				"specification/public-api/tabular-preprocessing.md"
			]
		},
		{
			"item": "Q2",
			"passage": "year, month, day of month, day of week, hour (each selectable)",
			"state": "delivered",
			"evidence": [
				"src/training/tabular-datetime.test.ts",
				"specification/public-api/tabular-preprocessing.md"
			]
		},
		{
			"item": "Q3",
			"passage": "sine and cosine of month, day of week and hour",
			"state": "delivered",
			"evidence": [
				"src/training/tabular-datetime.test.ts",
				"specification/public-api/tabular-preprocessing.md"
			]
		},
		{
			"item": "Q4",
			"passage": "days since a reference instant fitted on training rows",
			"state": "delivered",
			"evidence": [
				"src/training/tabular-datetime.test.ts",
				"src/training/tabular-cv.test.ts",
				"specification/public-api/tabular-preprocessing.md"
			]
		},
		{
			"item": "Q5",
			"passage": "weekend, and missing indicator",
			"state": "delivered",
			"evidence": [
				"src/training/tabular-datetime.test.ts",
				"src/training/tabular-preprocessing.test.ts",
				"specification/public-api/tabular-preprocessing.md"
			]
		},
		{
			"item": "Q6",
			"passage": "with a mapping back to the source column",
			"state": "delivered",
			"evidence": [
				"src/training/tabular-datetime.test.ts",
				"src/training/tabular-preprocessing.test.ts",
				"specification/public-api/tabular-preprocessing.md"
			]
		},
		{
			"item": "Q7",
			"passage": "Time-zone handling is fixed to UTC unless an IANA zone is supplied.",
			"state": "delivered",
			"evidence": [
				"src/training/tabular-datetime.test.ts",
				"specification/public-api/tabular-preprocessing.md"
			]
		},
		{
			"item": "Q8",
			"passage": "Document that datetime features don't make k-fold validation time-aware.",
			"state": "delivered",
			"evidence": [
				"specification/public-api/tabular-preprocessing.md",
				"specification/public-api/current-limitations.md"
			]
		}
	],
	"attestation": {
		"complete": true,
		"reviewer": "Codex (GPT-6)",
		"utc": "2026-11-26T09:09:45Z",
		"body_sha256": "c64c5ff32533ec890ac1d82a19f83352e222a27e2556f66f82510be64d4cbc8a",
		"inventory_sha256": "c085e14ea8227a2e54316361b37c97dc2ce11aefb04facfe1bd0cf0647dbeeaf"
	}
}
```
