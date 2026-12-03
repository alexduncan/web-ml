/**
 * Literal results of the unrefactored `planTuningMemory`, captured by running it on every case
 * of `tuning-memory-golden.ts` (once as written, once with `memoryBudgetBytes: 1`).
 * Do not recompute these through `computeTuningMemory`.
 */

export type GoldenOutcome =
	| {
			readonly plan: {
				readonly requestedWorkers: number;
				readonly concurrency: number;
				readonly workersPerTrial: number;
				readonly poolSize: number;
			};
	  }
	| { readonly error: { readonly code: string; readonly message: string } };

export const goldenExpected: Readonly<Record<string, GoldenOutcome>> = {
	foldDense: { plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 3 } },
	'foldDense-unshared': {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 3 }
	},
	'foldDense-budget-3-trials': {
		plan: { requestedWorkers: 4, concurrency: 1, workersPerTrial: 4, poolSize: 3 }
	},
	'foldDense-trialMetrics': {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 3 }
	},
	'foldDense-defaults-hc0-memory-missing': {
		plan: { requestedWorkers: 1, concurrency: 1, workersPerTrial: 1, poolSize: 1 }
	},
	'foldDense-defaults-hc16-memory-1': {
		plan: { requestedWorkers: 15, concurrency: 4, workersPerTrial: 3, poolSize: 3 }
	},
	'foldDense-memory-invalid': {
		plan: { requestedWorkers: 3, concurrency: 3, workersPerTrial: 1, poolSize: 3 }
	},
	'foldDense-maxWorkers-invalid': {
		error: { code: 'invalid-request', message: 'maxWorkers must be a positive integer.' }
	},
	'foldDense-budget-invalid': {
		error: {
			code: 'invalid-request',
			message: 'memoryBudgetBytes must be a positive safe integer.'
		}
	},
	holdoutDense: {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 2 }
	},
	'holdoutDense-unshared': {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 2 }
	},
	'holdoutDense-trialMetrics': {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 2 }
	},
	'holdoutDense-hyperband': {
		plan: { requestedWorkers: 6, concurrency: 6, workersPerTrial: 1, poolSize: 2 }
	},
	'holdoutDense-hyperband-eta-default': {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 2 }
	},
	holdoutNumericPreprocessing: {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 2 }
	},
	'holdoutNumericPreprocessing-wide': {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 2 }
	},
	'preIngest-placeholder': {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 2 }
	},
	foldNumericPreprocessing: {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 3 }
	},
	holdoutLogistic: {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 2 }
	},
	'holdoutLogistic-thresholdTuning': {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 2 }
	},
	'holdoutLogistic-roc-auc': {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 2 }
	},
	'holdoutLogistic-log-loss-trialMetrics': {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 2 }
	},
	'foldLogistic-multiLabel': {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 1 }
	},
	'foldLogistic-multiLabel-domain': {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 1 }
	},
	'foldLogistic-iterations-domain': {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 1 }
	},
	foldPolynomial: {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 1 }
	},
	'foldPolynomial-interaction-domain': {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 1 }
	},
	holdoutMlpClassifier: {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 1 }
	},
	'holdoutMlpClassifier-binary': {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 1 }
	},
	'holdoutMlpRegressor-hyperband': {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 1 }
	},
	foldSvc: { plan: { requestedWorkers: 4, concurrency: 2, workersPerTrial: 2, poolSize: 2 } },
	holdoutSvr: { plan: { requestedWorkers: 4, concurrency: 2, workersPerTrial: 2, poolSize: 1 } },
	'foldKnn-ball-tree': {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 2 }
	},
	'foldKnn-tree-domain': {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 2 }
	},
	'foldKnn-brute': {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 2 }
	},
	foldDecisionTree: {
		plan: { requestedWorkers: 8, concurrency: 4, workersPerTrial: 2, poolSize: 5 }
	},
	'holdoutDecisionTree-regressor': {
		plan: { requestedWorkers: 8, concurrency: 4, workersPerTrial: 2, poolSize: 4 }
	},
	foldGaussianNb: {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 1 }
	},
	holdoutKMeans: {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 1 }
	},
	holdoutPca: { plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 1 } },
	foldPcaPipeline: {
		plan: { requestedWorkers: 8, concurrency: 4, workersPerTrial: 2, poolSize: 1 }
	},
	'foldPcaPipeline-knn': {
		plan: { requestedWorkers: 8, concurrency: 4, workersPerTrial: 2, poolSize: 1 }
	},
	'holdoutPcaPipeline-logistic': {
		plan: { requestedWorkers: 4, concurrency: 4, workersPerTrial: 1, poolSize: 1 }
	},
	'unsafe-dataset-term': {
		error: {
			code: 'wasm-out-of-memory',
			message: 'The tuning memory estimate exceeds safe integer range.'
		}
	},
	'unsafe-model-term': {
		error: {
			code: 'wasm-out-of-memory',
			message: 'The tuning memory estimate exceeds safe integer range.'
		}
	},
	'unsafe-evaluation-scratch': {
		error: {
			code: 'wasm-out-of-memory',
			message:
				'One tuning trial is estimated to require 288230376152993860 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (268435456).'
		}
	}
};

/** Outcome with `memoryBudgetBytes: 1`: every case fails before any concurrency is chosen. */
export const goldenOverBudget: Readonly<
	Record<string, { readonly code: string; readonly message: string }>
> = {
	foldDense: {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1616576 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'foldDense-unshared': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1616576 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'foldDense-budget-3-trials': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1616576 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'foldDense-trialMetrics': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1777856 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'foldDense-defaults-hc0-memory-missing': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1616576 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'foldDense-defaults-hc16-memory-1': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1616576 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'foldDense-memory-invalid': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1616576 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'foldDense-maxWorkers-invalid': {
		code: 'invalid-request',
		message: 'maxWorkers must be a positive integer.'
	},
	'foldDense-budget-invalid': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1616576 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	holdoutDense: {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1262176 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'holdoutDense-unshared': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1343776 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'holdoutDense-trialMetrics': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1287456 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'holdoutDense-hyperband': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1135328 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'holdoutDense-hyperband-eta-default': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1137632 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	holdoutNumericPreprocessing: {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1411776 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'holdoutNumericPreprocessing-wide': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1738176 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'preIngest-placeholder': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1234976 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	foldNumericPreprocessing: {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 2264576 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	holdoutLogistic: {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1262176 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'holdoutLogistic-thresholdTuning': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1298176 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'holdoutLogistic-roc-auc': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1298176 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'holdoutLogistic-log-loss-trialMetrics': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1330956 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'foldLogistic-multiLabel': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1552176 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'foldLogistic-multiLabel-domain': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1402176 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'foldLogistic-iterations-domain': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1714176 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	foldPolynomial: {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 3126400 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'foldPolynomial-interaction-domain': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1150976 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	holdoutMlpClassifier: {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1138176 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'holdoutMlpClassifier-binary': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1378424 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'holdoutMlpRegressor-hyperband': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1130176 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	foldSvc: {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 105233600 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	holdoutSvr: {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 104965600 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'foldKnn-ball-tree': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1562768 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'foldKnn-tree-domain': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1562768 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'foldKnn-brute': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1389912 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	foldDecisionTree: {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 3888000 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'holdoutDecisionTree-regressor': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 2336000 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	foldGaussianNb: {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1202176 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	holdoutKMeans: {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1108576 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	holdoutPca: {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1108576 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	foldPcaPipeline: {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1202176 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'foldPcaPipeline-knn': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1202176 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'holdoutPcaPipeline-logistic': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 1112576 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	},
	'unsafe-dataset-term': {
		code: 'wasm-out-of-memory',
		message: 'The tuning memory estimate exceeds safe integer range.'
	},
	'unsafe-model-term': {
		code: 'wasm-out-of-memory',
		message: 'The tuning memory estimate exceeds safe integer range.'
	},
	'unsafe-evaluation-scratch': {
		code: 'wasm-out-of-memory',
		message:
			'One tuning trial is estimated to require 288230376152993860 bytes, including fold assembly and reports, exceeding memoryBudgetBytes (1).'
	}
};
