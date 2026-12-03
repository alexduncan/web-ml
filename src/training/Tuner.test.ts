import 'fake-indexeddb/auto';
import { describe, expect, it } from 'bun:test';
import { TrainingError } from './errors';
import { SCORER_DEFINITIONS } from '../metrics/scorers';
import { evaluateRegression } from '../metrics/regression-report';
import type { HyperparameterTuningTrainingRequest, LinearRegressionTrainingResult } from './types';
import { WeightCache, type TuningCheckpoint } from './WeightCache';
import { rocAucScore } from '../metrics/ranking';
import {
	captureTrialReport,
	executeTuningSearch,
	hyperbandBrackets,
	resolveTuningMultiLabel,
	sampleSearchSpace,
	validateTuningRequest
} from './Tuner';

function makeRequest(
	strategy: HyperparameterTuningTrainingRequest['strategy']
): HyperparameterTuningTrainingRequest<'linear-regression'> {
	return {
		algorithm: 'hyperparameter-tuning',
		targetAlgorithm: 'linear-regression',
		trainingSampleCount: 4,
		validationSampleCount: 2,
		data: {
			sampleCount: 6,
			featureCount: 1,
			targetCount: 1,
			batches: (async function* () {})()
		},
		baseOptions: { solver: 'sgd' },
		searchSpace: {
			learningRate: { kind: 'log-uniform', min: 0.001, max: 0.1 }
		},
		scoring: 'r2',
		strategy
	};
}

function result(value: number): LinearRegressionTrainingResult {
	return {
		algorithm: 'linear-regression',
		coefficients: { data: new Float64Array([value]), shape: [1] },
		intercept: value,
		history: [{ iteration: 1, loss: 1 }],
		iterations: 1
	};
}

function seededRandom(seed: number): () => number {
	let state = seed >>> 0;
	return () => {
		state = (state + 0x6d2b79f5) >>> 0;
		let value = state;
		value = Math.imul(value ^ (value >>> 15), value | 1);
		value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
		return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
	};
}

describe('hyperparameter tuning scheduler', () => {
	it('selects distinct threshold objectives and canonicalizes the alias', async () => {
		const request = {
			...makeRequest({ kind: 'random-search', nTrials: 1 }),
			targetAlgorithm: 'decision-tree-classifier',
			baseOptions: {},
			searchSpace: { maxDepth: { kind: 'categorical', values: [1] } },
			classLabels: ['A', 'B'],
			thresholdTuning: {},
			scoring: 'accuracy',
			trainingSampleCount: 5,
			validationSampleCount: 0,
			innerFoldCount: 2,
			innerFoldAssignments: new Uint32Array([0, 0, 0, 1, 1]),
			data: {
				sampleCount: 5,
				featureCount: 1,
				targetCount: 1,
				batches: (async function* () {})()
			}
		} as HyperparameterTuningTrainingRequest;
		const samples = [
			{
				probabilities: new Float64Array([0.1, 0.2, 0.3]),
				positiveTargets: new Uint8Array([0, 0, 0])
			},
			{
				probabilities: new Float64Array([0.4, 0.35]),
				positiveTargets: new Uint8Array([0, 1])
			}
		];
		const run = (scoring: 'accuracy' | 'balanced-accuracy' | 'recall-macro') =>
			executeTuningSearch({
				runId: 51401,
				request: { ...request, scoring },
				cache: new WeightCache(),
				concurrency: 1,
				releaseRung: async () => {},
				progress: () => {},
				evaluate: async (trialId, _params, _resource, _resume, fold) => ({
					result: result(trialId),
					score: 0,
					thresholdSamples: samples[fold!]!
				})
			});
		const accuracy = await run('accuracy'),
			alias = await run('balanced-accuracy'),
			canonical = await run('recall-macro');
		expect(alias.bestDecisionThreshold).not.toBe(accuracy.bestDecisionThreshold);
		expect([
			alias.bestDecisionThreshold,
			alias.bestScore,
			[...alias.trials[0]!.foldScores!]
		]).toEqual([
			canonical.bestDecisionThreshold,
			canonical.bestScore,
			[...canonical.trials[0]!.foldScores!]
		]);
	});
	it('rejects single-rate and probability threshold objectives', () => {
		const request = {
			...makeRequest({ kind: 'random-search', nTrials: 1 }),
			targetAlgorithm: 'decision-tree-classifier',
			baseOptions: {},
			searchSpace: { maxDepth: { kind: 'categorical', values: [1] } },
			classLabels: ['A', 'B'],
			thresholdTuning: {}
		} as HyperparameterTuningTrainingRequest;
		for (const scoring of ['recall', 'false-positive-rate', 'log-loss', 'roc-auc'] as const)
			expect(() => validateTuningRequest({ ...request, scoring })).toThrow(
				'Threshold tuning requires one of these scorers: accuracy, balanced-accuracy, recall-macro, f1, f1-macro, precision-macro, matthews-correlation.'
			);
	});
	it('rejects balanced accuracy for multi-label tuning while retaining macro recall', () => {
		const request = {
			...makeRequest({ kind: 'random-search', nTrials: 1 }),
			targetAlgorithm: 'logistic-regression',
			data: {
				sampleCount: 6,
				featureCount: 1,
				targetCount: 2,
				batches: (async function* () {})()
			},
			classLabels: ['A', 'B'],
			baseOptions: { multiLabel: true, solver: 'sgd' },
			searchSpace: { learningRate: { kind: 'categorical', values: [0.01] } },
			scoring: 'balanced-accuracy'
		} as unknown as HyperparameterTuningTrainingRequest;
		expect(() => validateTuningRequest(request)).toThrow(
			"'balanced-accuracy' is defined for single-label classification; use 'recall-macro' for the per-label macro recall."
		);
		expect(() => validateTuningRequest({ ...request, scoring: 'recall-macro' })).not.toThrow();
	});
	it('resolves and validates PCA pipeline multi-label mode after domain overrides', () => {
		const base = {
			...makeRequest({ kind: 'random-search', nTrials: 1 }),
			targetAlgorithm: 'pca-pipeline',
			pipelineEstimator: {
				algorithm: 'logistic-regression',
				classLabels: ['A', 'B'],
				options: { multiLabel: true }
			},
			baseOptions: {},
			searchSpace: {
				'pca.nComponents': { kind: 'categorical', values: [1] },
				'estimator.multiLabel': { kind: 'categorical', values: [false] }
			},
			scoring: 'accuracy'
		} as unknown as HyperparameterTuningTrainingRequest;
		expect(() => validateTuningRequest(base)).not.toThrow();
		expect(() =>
			validateTuningRequest({
				...base,
				searchSpace: {
					...base.searchSpace,
					'estimator.multiLabel': { kind: 'categorical', values: [true] }
				}
			})
		).toThrow('not supported by PCA pipelines');
		expect(() =>
			validateTuningRequest({
				...base,
				searchSpace: {
					...base.searchSpace,
					'estimator.multiLabel': { kind: 'categorical', values: [true, false] }
				}
			})
		).toThrow('uniformly true or false');
	});
	it('selects one threshold from pooled folds and scatters its report in source order', async () => {
		const request = {
			...makeRequest({ kind: 'random-search', nTrials: 1 }),
			targetAlgorithm: 'decision-tree-classifier',
			baseOptions: {},
			searchSpace: { maxDepth: { kind: 'categorical', values: [1] } },
			scoring: 'f1',
			classLabels: ['A', 'B'],
			thresholdTuning: { positiveLabel: 'A' },
			trialMetrics: { completeMetrics: true },
			trainingSampleCount: 4,
			validationSampleCount: 0,
			innerFoldCount: 2,
			innerFoldAssignments: new Uint32Array([0, 1, 0, 1]),
			data: {
				sampleCount: 4,
				featureCount: 1,
				targetCount: 1,
				batches: (async function* () {})()
			}
		} as HyperparameterTuningTrainingRequest;
		const folds = [
			{ truth: ['A', 'A'], values: [0.9, 0.4] },
			{ truth: ['B', 'B'], values: [0.8, 0.1] }
		];
		const output = await executeTuningSearch({
			runId: 51051,
			request,
			cache: new WeightCache(),
			concurrency: 1,
			releaseRung: async () => {},
			progress: () => {},
			evaluate: async (trialId, _params, _resource, _resume, foldIndex) => {
				const fold = folds[foldIndex!]!;
				const probabilities = Float64Array.from(
					fold.values.flatMap((value) => [value, 1 - value])
				);
				return {
					result: result(trialId),
					score: 0,
					thresholdSamples: {
						probabilities: Float64Array.from(fold.values),
						positiveTargets: Uint8Array.from(
							fold.truth.map((value) => Number(value === 'A'))
						)
					},
					pooled: {
						task: 'classification',
						classes: ['A', 'B'],
						truth: fold.truth,
						predicted: ['A', 'B'],
						probabilities,
						probabilitySource: 'neighbor-vote',
						unseenTruth: false
					}
				};
			}
		});
		const metrics = output.trials[0]!.metrics;
		if (!metrics || metrics.task !== 'binary') throw new Error('Expected binary report.');
		expect(output.bestScore).toBeCloseTo(0.8);
		expect(metrics.f1).toBeCloseTo(output.bestScore);
		expect(metrics.positiveLabel).toBe('A');
		expect([...metrics.confusionMatrix]).toEqual([2, 0, 1, 1]);
	});
	it('orients pooled binary margins to the second declared label for a reversed axis', async () => {
		const request = {
			...makeRequest({ kind: 'random-search', nTrials: 1 }),
			targetAlgorithm: 'support-vector-classifier',
			baseOptions: {},
			searchSpace: { C: { kind: 'categorical', values: [1] } },
			scoring: 'accuracy',
			classLabels: ['B', 'A'],
			trialMetrics: { completeMetrics: true },
			trainingSampleCount: 6,
			validationSampleCount: 0,
			innerFoldCount: 2,
			innerFoldAssignments: new Uint32Array([0, 1, 0, 1, 0, 1]),
			data: {
				sampleCount: 6,
				featureCount: 1,
				targetCount: 1,
				batches: (async function* () {})()
			}
		} as HyperparameterTuningTrainingRequest;
		const folds = [
			{ truth: ['A', 'B', 'A'], margins: [0.9, -0.2, 0.1] },
			{ truth: ['B', 'A', 'B'], margins: [-0.5, 0.4, 0.3] }
		];
		const output = await executeTuningSearch({
			runId: 51052,
			request,
			cache: new WeightCache(),
			concurrency: 1,
			releaseRung: async () => {},
			progress: () => {},
			evaluate: async (trialId, _params, _resource, _resume, foldIndex) => {
				const fold = folds[foldIndex!]!;
				return {
					result: result(trialId),
					score: 0.5,
					pooled: {
						task: 'classification',
						classes: ['B', 'A'],
						truth: fold.truth,
						predicted: fold.margins.map((m) => (m > 0 ? 'A' : 'B')),
						decisionScores: Float64Array.from(fold.margins),
						unseenTruth: false
					}
				};
			}
		});
		const metrics = output.trials[0]!.metrics;
		if (!metrics || metrics.task !== 'binary') throw new Error('Expected binary report.');
		expect(output.trials[0]!.status).toBe('completed');
		expect(metrics.positiveLabel).toBe('A');
		const truth = ['A', 'B', 'B', 'A', 'A', 'B'],
			margins = new Float64Array([0.9, -0.5, -0.2, 0.4, 0.1, 0.3]);
		const expected = rocAucScore(truth, margins, { labels: ['B', 'A'], positiveLabel: 'A' });
		if (!metrics.rocAuc.available) throw new Error('Expected ROC-AUC.');
		expect(metrics.rocAuc.value).toBeCloseTo(expected, 12);
	});
	it('drops margins for a three-label declared axis with two-class folds', async () => {
		const request = {
			...makeRequest({ kind: 'random-search', nTrials: 1 }),
			targetAlgorithm: 'support-vector-classifier',
			baseOptions: {},
			searchSpace: { C: { kind: 'categorical', values: [1] } },
			scoring: 'accuracy',
			classLabels: ['A', 'B', 'C'],
			trialMetrics: {},
			trainingSampleCount: 4,
			validationSampleCount: 0,
			innerFoldCount: 2,
			innerFoldAssignments: new Uint32Array([0, 1, 1, 0]),
			data: {
				sampleCount: 4,
				featureCount: 1,
				targetCount: 1,
				batches: (async function* () {})()
			}
		} as HyperparameterTuningTrainingRequest;
		const folds = [
			{ truth: ['A', 'C'], predicted: ['A', 'A'] },
			{ truth: ['A', 'B'], predicted: ['A', 'C'] }
		];
		const output = await executeTuningSearch({
			runId: 51053,
			request,
			cache: new WeightCache(),
			concurrency: 1,
			releaseRung: async () => {},
			progress: () => {},
			evaluate: async (trialId, _params, _resource, _resume, foldIndex) => {
				const fold = folds[foldIndex!]!;
				return {
					result: result(trialId),
					score: 0.5,
					pooled: {
						task: 'classification',
						classes: ['A', 'B', 'C'],
						truth: fold.truth,
						predicted: fold.predicted,
						decisionScores: Float64Array.from([0.1, -0.1]),
						unseenTruth: true
					}
				};
			}
		});
		const summary = output.trials[0]!;
		expect(summary.status).toBe('completed');
		expect(summary.metricsError).toBeUndefined();
		expect(summary.metrics?.task).toBe('multiclass');
	});
	it('keeps the trial and its score when a pooled report fails, but propagates fatal and abort errors', async () => {
		const run = async (error: unknown) => {
			const request = {
				...makeRequest({ kind: 'random-search', nTrials: 1 }),
				targetAlgorithm: 'support-vector-classifier',
				baseOptions: {},
				searchSpace: { C: { kind: 'categorical', values: [1] } },
				scoring: 'accuracy',
				classLabels: ['A', 'B'],
				trialMetrics: {},
				trainingSampleCount: 4,
				validationSampleCount: 0,
				innerFoldCount: 2,
				innerFoldAssignments: new Uint32Array([0, 1, 0, 1]),
				data: {
					sampleCount: 4,
					featureCount: 1,
					targetCount: 1,
					batches: (async function* () {})()
				}
			} as HyperparameterTuningTrainingRequest;
			return executeTuningSearch({
				runId: 51054,
				request,
				cache: new WeightCache(),
				concurrency: 1,
				releaseRung: async () => {},
				progress: () => {},
				evaluate: async (trialId) => ({
					result: result(trialId),
					score: 0.75,
					pooled: {
						task: 'classification',
						classes: ['A', 'B'],
						get truth(): string[] {
							throw error;
						},
						predicted: ['A', 'B'],
						unseenTruth: false
					}
				})
			});
		};
		const output = await run(new Error('report exploded'));
		const summary = output.trials[0]!;
		expect(summary.status).toBe('completed');
		expect(summary.score).toBe(0.75);
		expect(summary.metrics).toBeUndefined();
		expect(summary.metricsError).toBe('report exploded');
		expect(output.bestScore).toBe(0.75);
		const text = await run('plain string');
		expect(text.trials[0]!.metricsError).toBe('plain string');
		await expect(run(new TrainingError('storage-unavailable', 'gone'))).rejects.toMatchObject({
			code: 'storage-unavailable'
		});
		const abort = new DOMException('stop', 'AbortError');
		await expect(run(abort)).rejects.toBe(abort);
	});
	it('captures non-fatal report failures and rethrows fatal and abort errors', () => {
		expect(captureTrialReport(() => 5)).toEqual({ report: 5 });
		expect(
			captureTrialReport(() => {
				throw new TrainingError('numerical-failure', 'bad rows');
			})
		).toEqual({ error: 'bad rows' });
		expect(
			captureTrialReport(() => {
				throw 7;
			})
		).toEqual({ error: '7' });
		expect(() =>
			captureTrialReport(() => {
				throw new TrainingError('wasm-out-of-memory', 'oom');
			})
		).toThrow('oom');
		expect(() =>
			captureTrialReport(() => {
				throw new DOMException('stop', 'AbortError');
			})
		).toThrow('stop');
	});
	it('records fold scores and the winning trial for fold-aware and holdout Random Search', async () => {
		const folded = {
			...makeRequest({ kind: 'random-search', nTrials: 4, randomState: 3 }),
			trainingSampleCount: 6,
			validationSampleCount: 0,
			innerFoldAssignments: new Uint32Array([0, 1, 2, 0, 1, 2]),
			innerFoldCount: 3,
			data: {
				sampleCount: 6,
				featureCount: 1,
				targetCount: 1,
				batches: (async function* () {})()
			}
		} as HyperparameterTuningTrainingRequest;
		const foldScore = (trialId: number, fold: number) => 0.1 * trialId + 0.01 * fold;
		const run = (request: HyperparameterTuningTrainingRequest, runId: number) =>
			executeTuningSearch({
				runId,
				request,
				cache: new WeightCache(),
				concurrency: 2,
				releaseRung: async () => {},
				progress: () => {},
				evaluate: async (trialId, _params, _resource, _resume, foldIndex) => {
					if (trialId === 3) throw new Error('trial three failed');
					return { result: result(trialId), score: foldScore(trialId, foldIndex ?? 0) };
				}
			});
		const output = await run(folded, 51060);
		expect(output.trials.map((trial) => trial.trialId)).toEqual([1, 2, 3, 4]);
		for (const trial of output.trials) {
			if (trial.trialId === 3) {
				expect(trial.status).toBe('failed');
				expect(trial.error).toBe('trial three failed');
				expect(trial.foldScores).toBeUndefined();
				expect('foldScores' in trial).toBe(false);
				continue;
			}
			expect(trial.status).toBe('completed');
			expect(trial.foldScores).toBeInstanceOf(Float64Array);
			expect(trial.foldScores!.length).toBe(3);
			expect([...trial.foldScores!]).toEqual(
				[0, 1, 2].map((f) => foldScore(trial.trialId, f))
			);
			const mean = trial.foldScores!.reduce((total, value) => total + value, 0) / 3;
			expect(Math.abs(mean - trial.score!)).toBeLessThan(1e-12);
		}
		expect(output.bestTrialId).toBe(4);
		const winner = output.trials.find((trial) => trial.trialId === output.bestTrialId)!;
		expect(winner.status).toBe('completed');
		expect(winner.params).toEqual(output.bestParams);
		expect(winner.score).toBe(output.bestScore);
		const holdout = await executeTuningSearch({
			runId: 51061,
			request: makeRequest({ kind: 'random-search', nTrials: 2 }),
			cache: new WeightCache(),
			concurrency: 1,
			releaseRung: async () => {},
			progress: () => {},
			evaluate: async (trialId) => ({ result: result(trialId), score: 0.5 })
		});
		for (const trial of holdout.trials) {
			expect(trial.foldScores!.length).toBe(1);
			expect(trial.foldScores![0]).toBe(trial.score!);
		}
		expect(holdout.bestTrialId).toBe(1);
	});
	it('keeps a single-partition trial completed with its score and metricsError when the report fails', async () => {
		const request = {
			...makeRequest({ kind: 'random-search', nTrials: 1 }),
			trialMetrics: {}
		} as HyperparameterTuningTrainingRequest;
		const output = await executeTuningSearch({
			runId: 51064,
			request,
			cache: new WeightCache(),
			concurrency: 1,
			releaseRung: async () => {},
			progress: () => {},
			evaluate: async (trialId) => ({
				result: result(trialId),
				score: 0.75,
				metricsError: 'report exploded'
			})
		});
		expect(output.trials.length).toBe(1);
		const summary = output.trials[0]!;
		expect(summary.status).toBe('completed');
		expect(summary.score).toBe(0.75);
		expect(summary.metricsError).toBe('report exploded');
		expect('metrics' in summary).toBe(false);
		expect(output.bestScore).toBe(0.75);
	});
	it('scores each fold at the selected pooled cutoff when thresholds are tuned', async () => {
		const request = {
			...makeRequest({ kind: 'random-search', nTrials: 1 }),
			targetAlgorithm: 'decision-tree-classifier',
			baseOptions: {},
			searchSpace: { maxDepth: { kind: 'categorical', values: [1] } },
			scoring: 'f1',
			classLabels: ['A', 'B'],
			thresholdTuning: { positiveLabel: 'A' },
			trainingSampleCount: 4,
			validationSampleCount: 0,
			innerFoldCount: 2,
			innerFoldAssignments: new Uint32Array([0, 1, 0, 1]),
			data: {
				sampleCount: 4,
				featureCount: 1,
				targetCount: 1,
				batches: (async function* () {})()
			}
		} as HyperparameterTuningTrainingRequest;
		const folds = [
			{ truth: ['A', 'A'], values: [0.9, 0.4] },
			{ truth: ['B', 'B'], values: [0.8, 0.1] }
		];
		for (const scoring of ['f1', 'accuracy'] as const) {
			const output = await executeTuningSearch({
				runId: 51062,
				request: { ...request, scoring },
				cache: new WeightCache(),
				concurrency: 1,
				releaseRung: async () => {},
				progress: () => {},
				evaluate: async (trialId, _params, _resource, _resume, foldIndex) => {
					const fold = folds[foldIndex!]!;
					return {
						result: result(trialId),
						score: 0,
						thresholdSamples: {
							probabilities: Float64Array.from(fold.values),
							positiveTargets: Uint8Array.from(
								fold.truth.map((value) => Number(value === 'A'))
							)
						}
					};
				}
			});
			const cutoff = output.bestDecisionThreshold!;
			const expected = folds.map((fold) => {
				let tp = 0,
					fp = 0,
					fn = 0;
				fold.values.forEach((value, i) => {
					const predicted = value >= cutoff,
						positive = fold.truth[i] === 'A';
					if (predicted && positive) tp++;
					else if (predicted) fp++;
					else if (positive) fn++;
				});
				return scoring === 'accuracy'
					? (2 - fp - fn) / 2
					: tp + fp + fn === 0
						? 0
						: (2 * tp) / (2 * tp + fp + fn);
			});
			const trial = output.trials[0]!;
			expect([...trial.foldScores!]).toEqual(expected);
			expect(trial.score).toBe(output.bestScore);
			if (scoring === 'f1') {
				expect([...trial.foldScores!]).toEqual([1, 0]);
				expect(output.bestScore).toBeCloseTo(0.8);
			}
		}
	});
	it('keeps fold scores on completed Hyperband rungs and reports failed rung evaluations as pruned', async () => {
		const request = {
			...makeRequest({ kind: 'hyperband', maxResource: 9, eta: 3, cooldownMs: 0 }),
			trialMetrics: {},
			trainingSampleCount: 6,
			validationSampleCount: 0,
			innerFoldAssignments: new Uint32Array([0, 1, 0, 1, 0, 1]),
			innerFoldCount: 2,
			data: {
				sampleCount: 6,
				featureCount: 1,
				targetCount: 1,
				batches: (async function* () {})()
			}
		} as HyperparameterTuningTrainingRequest;
		const output = await executeTuningSearch({
			runId: 51063,
			request,
			cache: new WeightCache(),
			concurrency: 1,
			releaseRung: async () => {},
			progress: () => {},
			evaluate: async (trialId, _params, resource) => {
				if (trialId === 2 && resource === 1) throw new Error('early failure');
				if (trialId === 9 && resource === 9) throw new Error('final failure');
				return {
					result: result(trialId),
					score: trialId,
					pooled: {
						task: 'regression',
						truth: Float64Array.from([1, 2, 3]),
						predicted: Float64Array.from([1, 2, 3]),
						outputCount: 1
					}
				};
			}
		});
		expect(output.trials.some((trial) => trial.status === 'failed')).toBe(false);
		const early = output.trials.find((t) => t.trialId === 2 && t.resource === 1)!;
		const late = output.trials.find((t) => t.trialId === 9 && t.resource === 9)!;
		for (const [entry, message] of [
			[early, 'early failure'],
			[late, 'final failure']
		] as const) {
			expect(entry.status).toBe('pruned');
			expect(entry.error).toBe(message);
			for (const key of ['score', 'foldScores', 'metrics', 'metricsError'])
				expect(key in entry).toBe(false);
			expect(entry.trialId).not.toBe(output.bestTrialId);
		}
		for (const trial of output.trials.filter((t) => t.error === undefined)) {
			expect(trial.score).toBe(trial.trialId);
			expect(trial.foldScores!.length).toBe(2);
			expect(trial.metrics).toBeDefined();
		}
		expect(output.trials.some((t) => t.status === 'pruned' && t.error === undefined)).toBe(
			true
		);
		const winner = output.trials.find(
			(t) => t.trialId === output.bestTrialId && t.resource === 9
		)!;
		expect(winner.status).toBe('completed');
		expect(winner.score).toBe(output.bestScore);
		expect(winner.error).toBeUndefined();
		expect(output.bestParams).toEqual({ ...winner.params, maxIter: 9 });
	});
	it('resolves Hyperband winners to resource parameters and ties to the lower trial id', async () => {
		const request = {
			...makeRequest({ kind: 'hyperband', maxResource: 3, eta: 3, cooldownMs: 0 }),
			targetAlgorithm: 'logistic-regression',
			baseOptions: {},
			searchSpace: { C: { kind: 'log-uniform', min: 0.01, max: 1 } },
			classLabels: ['A', 'B'],
			scoring: 'accuracy'
		} as HyperparameterTuningTrainingRequest;
		const output = await executeTuningSearch({
			runId: 51064,
			request,
			cache: new WeightCache(),
			concurrency: 1,
			releaseRung: async () => {},
			progress: () => {},
			evaluate: async (trialId) => ({ result: result(trialId), score: 0.5 }),
			finalize: async () => result(1)
		});
		const winner = output.trials.find(
			(t) => t.trialId === output.bestTrialId && t.resource === 3
		)!;
		expect(winner.status).toBe('completed');
		expect(winner.score).toBe(output.bestScore);
		expect('maxIter' in winner.params).toBe(false);
		expect('nIterations' in winner.params).toBe(false);
		expect(output.bestParams).toEqual({ ...winner.params, maxIter: 3, nIterations: 3 });
		const finalists = output.trials.filter((t) => t.resource === 3 && t.status === 'completed');
		expect(output.bestTrialId).toBe(Math.min(...finalists.map((t) => t.trialId)));
	});
	it('keeps fully evaluated Hyperband reports on pruned rungs', async () => {
		const request = {
			...makeRequest({ kind: 'hyperband', maxResource: 3, eta: 3, cooldownMs: 0 }),
			trialMetrics: {}
		};
		const metrics = evaluateRegression({
			yTrue: new Float64Array([1]),
			yPred: new Float64Array([1]),
			sampleCount: 1,
			outputCount: 1
		});
		const output = await executeTuningSearch({
			runId: 51050,
			request,
			cache: new WeightCache(),
			concurrency: 1,
			releaseRung: async () => {},
			progress: () => {},
			evaluate: async (trialId) => ({ result: result(trialId), score: trialId, metrics })
		});
		const pruned = output.trials.filter((trial) => trial.status === 'pruned');
		expect(pruned.length).toBeGreaterThan(0);
		expect(pruned.every((trial) => trial.metrics === metrics)).toBe(true);
	});
	it('chooses the correct direction for every built-in scorer', async () => {
		let runId = 51000;
		const expectedDirections: Record<keyof typeof SCORER_DEFINITIONS, 'min' | 'max'> = {
			accuracy: 'max',
			f1: 'max',
			precision: 'max',
			recall: 'max',
			'true-negative-rate': 'max',
			'false-positive-rate': 'min',
			'false-negative-rate': 'min',
			'f1-macro': 'max',
			'precision-macro': 'max',
			'recall-macro': 'max',
			'balanced-accuracy': 'max',
			'matthews-correlation': 'max',
			'log-loss': 'min',
			'brier-score': 'min',
			'roc-auc': 'max',
			'average-precision': 'max',
			r2: 'max',
			'explained-variance': 'max',
			'mean-squared-error': 'min',
			'root-mean-squared-error': 'min',
			'mean-absolute-error': 'min',
			'median-absolute-error': 'min',
			'mean-absolute-percentage-error': 'min',
			'max-error': 'min',
			'mean-squared-log-error': 'min',
			'root-mean-squared-log-error': 'min',
			'validation-inertia': 'min',
			'reconstruction-error': 'min'
		};
		expect(Object.keys(SCORER_DEFINITIONS).sort()).toEqual(
			Object.keys(expectedDirections).sort()
		);
		for (const [scoring, definition] of Object.entries(SCORER_DEFINITIONS)) {
			const expectedDirection =
				expectedDirections[scoring as keyof typeof expectedDirections];
			expect(definition.direction).toBe(expectedDirection);
			const common = makeRequest({ kind: 'random-search', nTrials: 2 });
			const request = (
				definition.task === 'classification' || definition.task === 'binary'
					? {
							...common,
							targetAlgorithm: 'decision-tree-classifier',
							classLabels: ['A', 'B'],
							baseOptions: {},
							searchSpace: { maxDepth: { kind: 'categorical', values: [1, 2] } }
						}
					: definition.task === 'clustering'
						? {
								...common,
								targetAlgorithm: 'k-means',
								baseOptions: {},
								searchSpace: { nClusters: { kind: 'categorical', values: [1, 2] } }
							}
						: definition.task === 'pca'
							? {
									...common,
									targetAlgorithm: 'pca',
									baseOptions: {},
									searchSpace: {
										nComponents: { kind: 'categorical', values: [1] }
									}
								}
							: common
			) as HyperparameterTuningTrainingRequest;
			const output = await executeTuningSearch({
				runId: runId++,
				request: {
					...request,
					scoring: scoring as HyperparameterTuningTrainingRequest['scoring']
				},
				cache: new WeightCache(),
				concurrency: 1,
				releaseRung: async () => {},
				progress: () => {},
				evaluate: async (trialId) => ({ result: result(trialId), score: trialId })
			});
			expect(output.bestScore).toBe(expectedDirection === 'max' ? 2 : 1);
		}
	});
	it('checks scorer task, SVC probability domains and report size before fitting', () => {
		const base = {
			...makeRequest({ kind: 'random-search', nTrials: 1 }),
			targetAlgorithm: 'support-vector-classifier',
			baseOptions: {},
			searchSpace: { C: { kind: 'categorical', values: [1] } },
			classLabels: ['A', 'B'],
			scoring: 'roc-auc'
		} as HyperparameterTuningTrainingRequest;
		expect(() => validateTuningRequest(base)).not.toThrow();
		expect(() => validateTuningRequest({ ...base, scoring: 'brier-score' })).toThrow();
		expect(() => validateTuningRequest({ ...base, classLabels: ['A', 'B', 'C'] })).toThrow();
		expect(() =>
			validateTuningRequest({ ...base, scoring: 'precision', classLabels: ['A', 'B', 'C'] })
		).toThrow();
		expect(() =>
			validateTuningRequest({
				...base,
				scoring: 'accuracy',
				classLabels: Array.from({ length: 4097 }, (_, i) => `${i}`),
				trialMetrics: {}
			})
		).toThrow();
		expect(() =>
			validateTuningRequest({
				...base,
				scoring: 'log-loss',
				searchSpace: {
					C: { kind: 'categorical', values: [1] },
					probability: { kind: 'categorical', values: [true] }
				}
			})
		).not.toThrow();
		expect(() =>
			validateTuningRequest({
				...base,
				scoring: 'log-loss',
				baseOptions: { probability: true },
				searchSpace: {
					C: { kind: 'categorical', values: [1] },
					probability: { kind: 'categorical', values: [true, false] }
				}
			})
		).toThrow();
	});
	it('samples domains reproducibly with the provided random source', () => {
		const space = {
			activation: { kind: 'categorical', values: ['relu', 'tanh'] },
			width: { kind: 'integer', min: 4, max: 16 },
			learningRate: { kind: 'log-uniform', min: 1e-4, max: 1e-1 }
		} as const;
		const first = sampleSearchSpace(space, seededRandom(71));
		const second = sampleSearchSpace(space, seededRandom(71));
		expect(first).toEqual(second);
		expect(first.width).toBeGreaterThanOrEqual(4);
		expect(first.width).toBeLessThanOrEqual(16);
		expect(first.learningRate).toBeGreaterThanOrEqual(1e-4);
		expect(first.learningRate).toBeLessThanOrEqual(1e-1);
	});

	it('creates all full-Hyperband brackets from low resource to maximum resource', () => {
		const brackets = hyperbandBrackets({ kind: 'hyperband', maxResource: 9, eta: 3 });
		expect(brackets).toEqual([
			{ initialTrials: 9, budgets: [1, 3, 9] },
			{ initialTrials: 5, budgets: [3, 9] },
			{ initialTrials: 3, budgets: [9] }
		]);
	});

	it('promotes deterministically, reports progress, and selects only maximum-resource models', async () => {
		const request = makeRequest({
			kind: 'hyperband',
			maxResource: 9,
			eta: 3,
			randomState: 11,
			cooldownMs: 0
		});
		const evaluated: Array<{ trialId: number; resource: number }> = [];
		const released: Array<number | undefined> = [];
		const progress: Array<{
			trialsCompleted: number;
			totalTrials: number;
			activeTrials: number;
			rung: number;
			bestScore?: number;
		}> = [];
		const output = await executeTuningSearch({
			runId: 41001,
			request,
			cache: new WeightCache(),
			concurrency: 4,
			releaseRung: async (resource) => {
				released.push(resource);
			},
			progress: (event) => progress.push(event),
			evaluate: async (trialId, _params, resource = 0, _resume, _fold, recordDuration) => {
				evaluated.push({ trialId, resource });
				recordDuration?.(resource * 10);
				return { result: result(trialId), score: 0.75 };
			}
		} as never);
		expect(evaluated).toHaveLength(23);
		expect(
			evaluated.filter((trial) => trial.resource === 9).map((trial) => trial.trialId)
		).toEqual([1, 10, 11, 15, 16, 17]);
		expect(output.bestResult.algorithm).toBe('linear-regression');
		expect(
			output.bestResult.algorithm === 'linear-regression' ? output.bestResult.intercept : 0
		).toBe(1);
		expect(released).toHaveLength(7);
		expect(output.trials.filter((trial) => trial.status === 'pruned').length).toBe(11);
		expect(output.trials.every((trial) => trial.durationMs > 0)).toBe(true);
		expect(progress.at(-1)).toMatchObject({
			trialsCompleted: 23,
			totalTrials: 23,
			activeTrials: 0
		});
		const verification = new WeightCache();
		expect(await verification.get(41001, 0, -1)).toBeUndefined();
		await verification.clearRun(41001);
	});

	it('keeps elapsed time for failed tuning trials when another candidate succeeds', async () => {
		const output = await executeTuningSearch({
			runId: 41011,
			request: makeRequest({ kind: 'random-search', nTrials: 2, randomState: 11 }),
			cache: new WeightCache(),
			concurrency: 1,
			releaseRung: async () => undefined,
			progress: () => undefined,
			evaluate: async (trialId, _params, _resource, _resume, _fold, recordDuration) => {
				recordDuration?.(trialId * 7);
				if (trialId === 1) throw new Error('Expected candidate failure.');
				return { result: result(trialId), score: 0.5 };
			}
		} as never);
		expect(output.trials.map(({ status, durationMs }) => [status, durationMs])).toEqual([
			['failed', 7],
			['completed', 14]
		]);
	});

	it('averages candidate scores across inner folds before selection and refits the winner', async () => {
		const request: HyperparameterTuningTrainingRequest<'linear-regression'> = {
			...makeRequest({ kind: 'random-search', nTrials: 2, randomState: 4 }),
			trainingSampleCount: 6,
			validationSampleCount: 0,
			innerFoldAssignments: new Uint32Array([0, 1, 0, 1, 0, 1]),
			innerFoldCount: 2,
			data: {
				sampleCount: 6,
				featureCount: 1,
				targetCount: 1,
				batches: (async function* () {})()
			}
		};
		const foldCalls: string[] = [];
		let finalized: Readonly<Record<string, unknown>> | undefined;
		const output = await executeTuningSearch({
			runId: 41005,
			request,
			cache: new WeightCache(),
			concurrency: 1,
			releaseRung: async () => undefined,
			progress: () => undefined,
			evaluate: async (
				trialId: number,
				_params: unknown,
				_resource: unknown,
				_resume: unknown,
				foldIndex?: number
			) => {
				foldCalls.push(`${trialId}:${foldIndex}`);
				const score = trialId === 1 ? (foldIndex === 0 ? 0.9 : 0.1) : 0.6;
				return { result: result(trialId), score };
			},
			finalize: async (params: Readonly<Record<string, unknown>>) => {
				finalized = params;
				return result(77);
			}
		} as never);
		expect(foldCalls).toEqual(['1:0', '1:1', '2:0', '2:1']);
		expect(output.bestScore).toBeCloseTo(0.6, 12);
		expect(output.trials[0]?.score).toBeCloseTo(0.5, 12);
		expect(output.trials[1]?.score).toBeCloseTo(0.6, 12);
		expect(finalized).toEqual(output.bestParams);
		expect(
			output.bestResult.algorithm === 'linear-regression' && output.bestResult.intercept
		).toBe(77);
	});

	it('resumes and deletes Hyperband checkpoints independently for each inner fold', async () => {
		const request: HyperparameterTuningTrainingRequest<'linear-regression'> = {
			...makeRequest({
				kind: 'hyperband',
				minResource: 1,
				maxResource: 3,
				eta: 3,
				cooldownMs: 0
			}),
			trainingSampleCount: 6,
			validationSampleCount: 0,
			innerFoldAssignments: new Uint32Array([0, 1, 0, 1, 0, 1]),
			innerFoldCount: 2,
			data: {
				sampleCount: 6,
				featureCount: 1,
				targetCount: 1,
				batches: (async function* () {})()
			}
		};
		const resumed: string[] = [];
		const output = await executeTuningSearch({
			runId: 41006,
			request,
			cache: new WeightCache(),
			concurrency: 3,
			releaseRung: async () => undefined,
			progress: () => undefined,
			evaluate: async (
				trialId: number,
				_params: unknown,
				resource: number,
				previous: TuningCheckpoint | undefined,
				foldIndex?: number
			) => {
				if (previous) {
					resumed.push(
						`${trialId}:${foldIndex}:${(previous?.result as LinearRegressionTrainingResult).intercept}`
					);
				}
				return { result: result(trialId * 10 + (foldIndex ?? 0)), score: trialId };
			},
			finalize: async () => result(99)
		} as never);
		expect(resumed.length).toBeGreaterThan(0);
		for (const entry of resumed) {
			const [trialId, foldIndex, intercept] = entry.split(':').map(Number);
			expect(intercept).toBe(trialId! * 10 + foldIndex!);
		}
		expect(
			output.bestResult.algorithm === 'linear-regression' && output.bestResult.intercept
		).toBe(99);
		const verification = new WeightCache();
		expect(await verification.get(41006, 1, 0, 0)).toBeUndefined();
		await verification.clearRun(41006);
	});

	it('rejects unsupported Hyperband algorithms and non-resumable iteration domains', () => {
		const unsupported = {
			...makeRequest({ kind: 'hyperband', maxResource: 9 }),
			targetAlgorithm: 'k-means',
			searchSpace: { nClusters: { kind: 'integer', min: 2, max: 4 } },
			scoring: 'validation-inertia'
		} as unknown as HyperparameterTuningTrainingRequest;
		expect(() => validateTuningRequest(unsupported)).toThrow('cannot resume k-means');

		const invalidBudgetDomain = {
			...makeRequest({ kind: 'hyperband', maxResource: 9 }),
			searchSpace: { maxIter: { kind: 'integer', min: 2, max: 8 } }
		} as unknown as HyperparameterTuningTrainingRequest;
		expect(() => validateTuningRequest(invalidBudgetDomain)).toThrow(
			'controls iteration count'
		);
	});

	it('rejects a scoring metric that does not match the estimator family', () => {
		const invalidScoring = {
			...makeRequest({ kind: 'random-search', nTrials: 2 }),
			scoring: 'accuracy'
		} as unknown as HyperparameterTuningTrainingRequest;
		expect(() => validateTuningRequest(invalidScoring)).toThrow('requires a classifier');
	});

	it('requires probability estimates before accepting SVC log-loss scoring', () => {
		const request = {
			...makeRequest({ kind: 'random-search', nTrials: 2 }),
			targetAlgorithm: 'support-vector-classifier',
			searchSpace: { C: { kind: 'uniform', min: 0.1, max: 2 } },
			classLabels: ['negative', 'positive'],
			scoring: 'log-loss'
		} as unknown as HyperparameterTuningTrainingRequest;
		expect(() => validateTuningRequest(request)).toThrow('requires probability: true');
		expect(() =>
			validateTuningRequest({ ...request, baseOptions: { probability: true } })
		).not.toThrow();
	});

	it('checks SVC pipeline probability search domains for loss and threshold selection', () => {
		const request = {
			...makeRequest({ kind: 'random-search', nTrials: 1 }),
			targetAlgorithm: 'pca-pipeline',
			pipelineEstimator: { algorithm: 'support-vector-classifier', classLabels: ['A', 'B'] },
			baseOptions: {},
			searchSpace: {
				'pca.nComponents': { kind: 'categorical', values: [1] },
				'estimator.probability': { kind: 'categorical', values: [true] }
			},
			scoring: 'log-loss'
		} as unknown as HyperparameterTuningTrainingRequest;
		expect(() => validateTuningRequest(request)).not.toThrow();
		expect(() =>
			validateTuningRequest({
				...request,
				scoring: 'f1',
				thresholdTuning: { positiveLabel: 'A' }
			})
		).not.toThrow();
		const mixed = {
			...request.searchSpace,
			'estimator.probability': { kind: 'categorical', values: [true, false] }
		} as HyperparameterTuningTrainingRequest['searchSpace'];
		expect(() =>
			validateTuningRequest({
				...request,
				searchSpace: mixed,
				pipelineEstimator: { ...request.pipelineEstimator!, options: { probability: true } }
			})
		).toThrow();
		expect(() =>
			validateTuningRequest({
				...request,
				scoring: 'f1',
				thresholdTuning: {},
				searchSpace: mixed,
				pipelineEstimator: { ...request.pipelineEstimator!, options: { probability: true } }
			})
		).toThrow();
	});

	it('stops scheduling after a worker crash and clears cached state', async () => {
		const request = makeRequest({ kind: 'random-search', nTrials: 20 });
		const cache = new WeightCache();
		let calls = 0;
		await expect(
			executeTuningSearch({
				runId: 41002,
				request,
				cache,
				concurrency: 2,
				releaseRung: async () => undefined,
				progress: () => undefined,
				evaluate: async () => {
					calls += 1;
					throw new TrainingError('worker-crashed', 'Worker stopped unexpectedly.');
				}
			} as never)
		).rejects.toMatchObject({ code: 'worker-crashed' });
		expect(calls).toBeLessThanOrEqual(2);
		const verification = new WeightCache();
		expect(await verification.get(41002, 0, -1)).toBeUndefined();
		await verification.clearRun(41002);
	});

	describe('multinomial and multi-label exclusion', () => {
		const message =
			"multiClass 'multinomial' cannot be combined with multiLabel: multi-label targets use independent sigmoid outputs.";
		const request = (baseOptions: unknown, searchSpace: unknown) => ({
			targetAlgorithm: 'logistic-regression',
			baseOptions,
			searchSpace
		});
		it('rejects fixed and searched multinomial strategies with multi-label targets', () => {
			expect(() =>
				resolveTuningMultiLabel(
					request({ multiLabel: true, multiClass: 'multinomial' }, {})
				)
			).toThrow(message);
			expect(() =>
				resolveTuningMultiLabel(
					request(
						{ multiLabel: true },
						{ multiClass: { kind: 'categorical', values: ['ovr', 'multinomial'] } }
					)
				)
			).toThrow(message);
			expect(() =>
				resolveTuningMultiLabel(
					request(
						{ multiClass: 'multinomial' },
						{ multiLabel: { kind: 'categorical', values: [true] } }
					)
				)
			).toThrow(message);
		});
		it('allows multinomial single-label searches and ovr multi-label searches', () => {
			expect(
				resolveTuningMultiLabel(
					request(
						{},
						{ multiClass: { kind: 'categorical', values: ['ovr', 'multinomial'] } }
					)
				)
			).toBe(false);
			expect(
				resolveTuningMultiLabel(
					request(
						{ multiLabel: true },
						{ multiClass: { kind: 'categorical', values: ['ovr'] } }
					)
				)
			).toBe(true);
		});
	});
});
