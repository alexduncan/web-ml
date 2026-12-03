import 'fake-indexeddb/auto';
import { describe, expect, it } from 'bun:test';
import { LinearRegression, LogisticRegression } from '../models/linear';
import { MLPClassifier, MLPRegressor } from '../models/neural-networks';
import { PCAPipeline } from '../models/dimensionality-reduction';
import { createTuner } from './TuningClient';
import { createTrainingClient } from './training-client';
import { createMultiLabelFoldAssignments } from './cross-validation';
import { crossValidate } from './cross-validate';
import { createPartitionPlan } from './partition-plan';
import { diagnoseModel } from './model-diagnostics';
import { ArrayDatasetProvider } from './DatasetProvider';
import type { TrainingData, TrainingEvent } from './types';

function data(features: number[], targets: number[]): TrainingData {
	return {
		sampleCount: targets.length,
		featureCount: 1,
		targetCount: 1,
		batches: (async function* () {
			yield {
				rowCount: targets.length,
				features: new Float64Array(features),
				targets: new Float64Array(targets)
			};
		})()
	};
}

function matrixData(features: number[], targets: number[]): TrainingData {
	return {
		sampleCount: targets.length,
		featureCount: 2,
		targetCount: 1,
		batches: (async function* () {
			yield {
				rowCount: targets.length,
				features: new Float64Array(features),
				targets: new Float64Array(targets)
			};
		})()
	};
}

function pcaData(features: number[], sampleCount: number): TrainingData {
	return {
		sampleCount,
		featureCount: 2,
		targetCount: 0,
		batches: (async function* () {
			yield { rowCount: sampleCount, features: new Float64Array(features) };
		})()
	};
}

function indicatorData(start: number, count: number): TrainingData {
	const targets = new Float64Array(count * 3),
		features = new Float64Array(count);
	for (let row = 0; row < count; row++) {
		const pattern = (start + row) % 8;
		features[row] = start + row;
		for (let c = 0; c < 3; c++) targets[row * 3 + c] = (pattern >> c) & 1;
	}
	return {
		sampleCount: count,
		featureCount: 1,
		targetCount: 3,
		batches: (async function* () {
			yield { rowCount: count, features, targets };
		})()
	};
}

async function collect(events: AsyncIterable<TrainingEvent>): Promise<TrainingEvent[]> {
	const collected: TrainingEvent[] = [];
	for await (const event of events) collected.push(event);
	return collected;
}

function tensorValues(value: { readonly size: number; iget(index: number): unknown }): number[] {
	return Array.from({ length: value.size }, (_, index) => Number(value.iget(index)));
}

describe('Tuner public client', () => {
	it('accepts a k-fold plan through the existing inner-fold fields', async () => {
		const features = Array.from({ length: 12 }, (_, row) => row);
		const labels = features.map((row) => row % 2);
		const plan = createPartitionPlan({
			kind: 'k-fold',
			task: 'classification',
			targets: Float64Array.from(labels),
			folds: 3,
			randomState: 7
		});
		const result = await createTuner().search({
			algorithm: 'decision-tree-classifier',
			trainingData: data(features, labels),
			innerFoldAssignments: plan.assignments,
			innerFoldCount: plan.folds,
			classLabels: ['no', 'yes'],
			searchSpace: { maxDepth: { kind: 'categorical', values: [2, 3] } },
			scoring: 'accuracy',
			strategy: { kind: 'random-search', nTrials: 2, randomState: 13 }
		}).result;
		expect(result.trials).toHaveLength(2);
		for (const trial of result.trials) expect(trial.foldScores).toHaveLength(plan.folds);
	});

	it('uses the same scores and selection for balanced accuracy and macro recall', async () => {
		for (const algorithm of ['decision-tree-classifier', 'gaussian-nb'] as const) {
			const run = (scoring: 'balanced-accuracy' | 'recall-macro') =>
				createTuner().search({
					algorithm,
					trainingData: data(
						Array.from({ length: 18 }, (_, i) => i),
						Array.from({ length: 18 }, (_, i) => i % 3)
					),
					innerFoldAssignments: Uint32Array.from(
						{ length: 18 },
						(_, i) => Math.floor(i / 3) % 3
					),
					innerFoldCount: 3,
					classLabels: ['A', 'B', 'C'],
					searchSpace:
						algorithm === 'decision-tree-classifier'
							? { maxDepth: { kind: 'categorical', values: [2, 3] } }
							: { varSmoothing: { kind: 'categorical', values: [1e-9, 1e-8] } },
					scoring,
					strategy: { kind: 'random-search', nTrials: 2, randomState: 42 }
				} as never).result;
			const a = await run('balanced-accuracy');
			const b = await run('recall-macro');
			expect(a.bestParams).toEqual(b.bestParams);
			expect(a.bestScore).toBe(b.bestScore);
			expect(a.bestTrialId).toBe(b.bestTrialId);
			expect(a.trials.map((t) => t.foldScores && [...t.foldScores])).toEqual(
				b.trials.map((t) => t.foldScores && [...t.foldScores])
			);
		}
	}, 30000);
	it('tunes tree pruning and leaf budgets through worker trials', async () => {
		const result = await createTuner().search({
			algorithm: 'decision-tree-classifier',
			trainingData: data([0, 1, 2, 3, 4, 5], [0, 0, 0, 1, 1, 1]),
			validationData: data([0, 5], [0, 1]),
			classLabels: ['A', 'B'],
			searchSpace: {
				ccpAlpha: { kind: 'uniform', min: 0, max: 0.1 },
				maxLeafNodes: { kind: 'integer', min: 2, max: 4 }
			},
			scoring: 'accuracy',
			strategy: { kind: 'random-search', nTrials: 2 }
		}).result;
		expect(result.trials).toHaveLength(2);
	});
	it('agrees on multi-label scorers with and without trial reports', async () => {
		for (const scoring of [
			'accuracy',
			'f1-macro',
			'precision-macro',
			'recall-macro',
			'matthews-correlation',
			'log-loss',
			'brier-score',
			'roc-auc',
			'average-precision'
		] as const) {
			const scores: number[] = [];
			for (const report of [false, true]) {
				const result = await createTuner().search({
					algorithm: 'logistic-regression',
					trainingData: indicatorData(0, 24),
					validationData: indicatorData(0, 8),
					classLabels: ['A', 'B', 'C'],
					searchSpace: { multiLabel: { kind: 'categorical', values: [true] } },
					baseOptions: { solver: 'sgd', maxIter: 3 },
					scoring,
					...(report ? { trialMetrics: { completeMetrics: true } } : {}),
					strategy: { kind: 'random-search', nTrials: 1 }
				}).result;
				scores.push(result.bestScore);
			}
			expect(scores[0]).toBeCloseTo(scores[1]!, 10);
		}
	}, 30000);
	it('rejects invalid multi-label modes, shapes, scorers and caller fold coverage', async () => {
		const base = {
			algorithm: 'logistic-regression',
			trainingData: indicatorData(0, 24),
			innerFoldAssignments: Uint32Array.from({ length: 24 }, (_, row) => Math.floor(row / 8)),
			innerFoldCount: 3,
			classLabels: ['A', 'B', 'C'],
			searchSpace: { multiLabel: { kind: 'categorical', values: [true] } },
			baseOptions: { solver: 'sgd', maxIter: 2 },
			scoring: 'accuracy',
			strategy: { kind: 'random-search', nTrials: 1 }
		} as const;
		const attempts = [
			{
				...base,
				searchSpace: { multiLabel: { kind: 'categorical', values: [true, false] } }
			},
			{ ...base, searchSpace: { multiLabel: { kind: 'categorical', values: ['true'] } } },
			{ ...base, searchSpace: { multiLabel: { kind: 'categorical', values: [] } } },
			{ ...base, searchSpace: { multiLabel: { kind: 'integer', min: 0, max: 1 } } },
			{ ...base, classLabels: ['A', 'B'] },
			{ ...base, classLabels: undefined },
			{ ...base, scoring: 'f1' },
			{ ...base, thresholdTuning: {} },
			{
				...base,
				innerFoldCount: 2,
				innerFoldAssignments: Uint32Array.from({ length: 24 }, (_, row) => row % 2)
			}
		];
		const alias = await Promise.allSettled([
			createTuner().search({ ...base, scoring: 'balanced-accuracy' }).result
		]);
		expect(alias[0]).toMatchObject({
			status: 'rejected',
			reason: {
				code: 'invalid-request',
				message:
					"'balanced-accuracy' is defined for single-label classification; use 'recall-macro' for the per-label macro recall."
			}
		});
		for (const request of attempts) {
			const run = createTuner().search(request as never),
				events = collect(run.events);
			const [result] = await Promise.allSettled([run.result]);
			expect(result).toMatchObject({
				status: 'rejected',
				reason: { code: 'invalid-request' }
			});
			expect((await events).some((event) => event.type === 'tuning-progress')).toBe(false);
		}
		const malformedTargets = new Float64Array(72);
		malformedTargets[5] = 2;
		const malformed: TrainingData = {
			sampleCount: 24,
			featureCount: 1,
			targetCount: 3,
			batches: (async function* () {
				yield { rowCount: 24, features: new Float64Array(24), targets: malformedTargets };
			})()
		};
		const invalidRun = createTuner().search({ ...base, trainingData: malformed }),
			invalidEvents = collect(invalidRun.events);
		const [invalidResult] = await Promise.allSettled([invalidRun.result]);
		expect(invalidResult).toMatchObject({
			status: 'rejected',
			reason: { code: 'invalid-request' }
		});
		expect((await invalidEvents).some((event) => event.type === 'tuning-progress')).toBe(false);
	});
	it('lets an all-false mode domain override a true fixed option', async () => {
		const result = await createTuner().search({
			algorithm: 'logistic-regression',
			trainingData: data([0, 1, 2, 3], [0, 0, 1, 1]),
			validationData: data([0.5, 2.5], [0, 1]),
			classLabels: ['A', 'B'],
			searchSpace: { multiLabel: { kind: 'categorical', values: [false] } },
			baseOptions: { multiLabel: true, solver: 'sgd', maxIter: 3 },
			scoring: 'accuracy',
			trialMetrics: {},
			strategy: { kind: 'random-search', nTrials: 1 }
		}).result;
		expect(result.trials[0]!.metrics?.task).toBe('binary');
	});
	it('defaults multi-label classes only for two indicator columns', async () => {
		const features = Float64Array.from({ length: 20 }, (_, row) => row),
			targets = new Float64Array(40);
		for (let row = 0; row < 20; row++) {
			targets[row * 2] = row % 2;
			targets[row * 2 + 1] = Math.floor(row / 2) % 2;
		}
		const data: TrainingData = {
			sampleCount: 20,
			featureCount: 1,
			targetCount: 2,
			batches: (async function* () {
				yield { rowCount: 20, features, targets };
			})()
		};
		const result = await createTrainingClient().train({
			algorithm: 'hyperparameter-tuning',
			targetAlgorithm: 'logistic-regression',
			data,
			trainingSampleCount: 16,
			validationSampleCount: 4,
			searchSpace: { multiLabel: { kind: 'categorical', values: [true] } },
			baseOptions: { solver: 'sgd', maxIter: 2 },
			scoring: 'accuracy',
			trialMetrics: {},
			strategy: { kind: 'random-search', nTrials: 1 }
		}).result;
		const metrics = result.trials[0]!.metrics;
		expect(metrics?.task).toBe('multi-label');
		if (metrics?.task === 'multi-label') expect(metrics.labels).toEqual([0, 1]);
	});
	it('scores multi-label holdout and caller-assigned inner folds on every indicator column', async () => {
		const common = {
			algorithm: 'logistic-regression',
			classLabels: ['A', 'B', 'C'],
			searchSpace: { multiLabel: { kind: 'categorical', values: [true] } },
			baseOptions: { solver: 'sgd', maxIter: 3 },
			scoring: 'accuracy',
			trialMetrics: { completeMetrics: true },
			strategy: { kind: 'random-search', nTrials: 1 }
		} as const;
		const direct = await createTrainingClient().train({
			algorithm: 'hyperparameter-tuning',
			targetAlgorithm: 'logistic-regression',
			data: indicatorData(0, 32),
			trainingSampleCount: 24,
			validationSampleCount: 8,
			classLabels: common.classLabels,
			searchSpace: common.searchSpace,
			baseOptions: common.baseOptions,
			scoring: common.scoring,
			trialMetrics: common.trialMetrics,
			strategy: common.strategy
		}).result;
		expect(direct.trials[0]!.metrics?.task).toBe('multi-label');
		const holdout = await createTuner().search({
			...common,
			trainingData: indicatorData(0, 24),
			validationData: indicatorData(0, 8)
		}).result;
		const heldMetrics = holdout.trials[0]!.metrics;
		expect(heldMetrics?.task).toBe('multi-label');
		if (heldMetrics?.task === 'multi-label')
			expect(heldMetrics.accuracy).toBe(holdout.bestScore);
		const provider = new ArrayDatasetProvider(
			8,
			1,
			3,
			new Float64Array(8),
			new Float64Array(24)
		);
		await expect(
			diagnoseModel(holdout.bestModel, provider, { classLabels: ['A', 'B', 'C'] })
		).rejects.toThrow('Multi-label classifiers');
		const fixed = crossValidate({
			algorithm: 'logistic-regression',
			data: provider,
			folds: 2,
			options: { multiLabel: true },
			scoring: 'accuracy',
			classLabels: ['A', 'B', 'C']
		});
		const [fixedResult] = await Promise.allSettled([fixed.result]);
		expect(fixedResult).toMatchObject({
			status: 'rejected',
			reason: { code: 'invalid-request' }
		});
		const inner = await createTuner().search({
			...common,
			trainingData: indicatorData(0, 24),
			innerFoldAssignments: Uint32Array.from({ length: 24 }, (_, row) => Math.floor(row / 8)),
			innerFoldCount: 3
		}).result;
		const metrics = inner.trials[0]!.metrics;
		expect(metrics?.task).toBe('multi-label');
		if (metrics?.task === 'multi-label') {
			expect(metrics.sampleCount).toBe(24);
			expect([...metrics.support]).toEqual([12, 12, 12]);
			expect(metrics.accuracy).toBeCloseTo(inner.bestScore);
		}
		const targets = new Float64Array(72);
		for (let row = 0; row < 24; row++)
			for (let c = 0; c < 3; c++) targets[row * 3 + c] = ((row % 8) >> c) & 1;
		const callerAssignment = Uint32Array.from({ length: 24 }, (_, row) => Math.floor(row / 8));
		expect(callerAssignment).not.toEqual(createMultiLabelFoldAssignments(targets, 3, 3, 0));
		const confusion = new Uint32Array(12);
		let exact = 0;
		for (let fold = 0; fold < 3; fold++) {
			const indices = Array.from({ length: 24 }, (_, row) => row).filter(
				(row) => callerAssignment[row] !== fold
			);
			const trainingFeatures = Float64Array.from(indices),
				trainingTargets = new Float64Array(indices.length * 3);
			indices.forEach((row, i) =>
				trainingTargets.set(targets.subarray(row * 3, (row + 1) * 3), i * 3)
			);
			const trainingData: TrainingData = {
				sampleCount: indices.length,
				featureCount: 1,
				targetCount: 3,
				batches: (async function* () {
					yield {
						rowCount: indices.length,
						features: trainingFeatures,
						targets: trainingTargets
					};
				})()
			};
			const model = (
				await createTrainingClient().train({
					algorithm: 'logistic-regression',
					classLabels: ['A', 'B', 'C'],
					options: { multiLabel: true, solver: 'sgd', maxIter: 3 },
					data: trainingData
				}).result
			).model;
			const held = Array.from({ length: 24 }, (_, row) => row).filter(
					(row) => callerAssignment[row] === fold
				),
				predictions = model.predictMultiLabel(held.map((row) => [row]));
			for (let i = 0; i < held.length; i++) {
				let match = true;
				for (let c = 0; c < 3; c++) {
					const truth = targets[held[i]! * 3 + c] === 1,
						predicted = predictions[i]!.includes(common.classLabels[c]!);
					if (truth !== predicted) match = false;
					confusion[c * 4 + (truth ? (predicted ? 0 : 2) : predicted ? 1 : 3)]!++;
				}
				if (match) exact++;
			}
		}
		if (metrics?.task === 'multi-label') {
			expect([...metrics.labelConfusion]).toEqual([...confusion]);
			expect(metrics.accuracy).toBeCloseTo(exact / 24);
		}
	});
	it('rejects invalid scoring domains before fitting', async () => {
		const attempts = [
			() =>
				createTuner().search({
					algorithm: 'k-neighbors-classifier',
					trainingData: data([0, 1], [0, 0]),
					validationData: data([2], [1]),
					classLabels: ['A', 'B'],
					searchSpace: { nNeighbors: { kind: 'categorical', values: [1] } },
					scoring: 'log-loss',
					strategy: { kind: 'random-search', nTrials: 1 }
				}).result,
			() =>
				createTuner().search({
					algorithm: 'k-neighbors-regressor',
					trainingData: data([0, 1], [1, 1]),
					validationData: data([2], [0]),
					searchSpace: { nNeighbors: { kind: 'categorical', values: [1] } },
					scoring: 'mean-absolute-percentage-error',
					strategy: { kind: 'random-search', nTrials: 1 }
				}).result,
			() =>
				createTuner().search({
					algorithm: 'k-neighbors-regressor',
					trainingData: data([0, 1], [1, 1]),
					validationData: data([2], [-1]),
					searchSpace: { nNeighbors: { kind: 'categorical', values: [1] } },
					scoring: 'mean-squared-log-error',
					strategy: { kind: 'random-search', nTrials: 1 }
				}).result,
			() =>
				createTuner().search({
					algorithm: 'pca',
					trainingData: pcaData([0, 0, 1, 1], 2),
					validationData: pcaData([2, 2], 1),
					searchSpace: { nComponents: { kind: 'categorical', values: [1] } },
					scoring: 'reconstruction-error',
					trialMetrics: {},
					strategy: { kind: 'random-search', nTrials: 1 }
				}).result
		];
		for (const attempt of attempts) {
			const [outcome] = await Promise.allSettled([attempt()]);
			expect(outcome).toMatchObject({
				status: 'rejected',
				reason: { code: 'invalid-request' }
			});
		}
	});
	it('orients SVC trial margins to an explicitly selected first class', async () => {
		const result = await createTuner().search({
			algorithm: 'support-vector-classifier',
			trainingData: data([-2, -1, 1, 2], [0, 0, 1, 1]),
			validationData: data([-2, -1, 1, 2], [0, 0, 0, 1]),
			classLabels: ['A', 'B'],
			baseOptions: { probability: true, kernel: 'linear' },
			searchSpace: { C: { kind: 'categorical', values: [1] } },
			scoring: 'f1',
			thresholdTuning: { positiveLabel: 'A' },
			trialMetrics: { completeMetrics: true },
			strategy: { kind: 'random-search', nTrials: 1 }
		}).result;
		const report = result.trials[0]!.metrics;
		if (!report || report.task !== 'binary') throw new Error('Expected binary report.');
		expect(report.positiveLabel).toBe('A');
		expect(report.f1).toBeCloseTo(result.bestScore);
		expect(report.rocAuc.available).toBe(true);
		if (report.rocAuc.available) expect(report.rocAuc.value).toBeCloseTo(1);
		result.bestModel.dispose();
	});
	it('agrees on regression scorers with and without trial reports', async () => {
		for (const scoring of [
			'r2',
			'explained-variance',
			'mean-squared-error',
			'root-mean-squared-error',
			'mean-absolute-error',
			'median-absolute-error',
			'mean-absolute-percentage-error',
			'max-error',
			'mean-squared-log-error',
			'root-mean-squared-log-error'
		] as const) {
			const scores: number[] = [];
			for (const report of [false, true]) {
				const result = await createTuner().search({
					algorithm: 'k-neighbors-regressor',
					trainingData: data([0, 1, 2], [1, 2, 3]),
					validationData: data([0, 1, 2], [1, 3, 5]),
					searchSpace: { nNeighbors: { kind: 'categorical', values: [1] } },
					scoring,
					...(report ? { trialMetrics: {} } : {}),
					strategy: { kind: 'random-search', nTrials: 1 }
				}).result;
				scores.push(result.bestScore);
			}
			expect(scores[0]).toBeCloseTo(scores[1]!, 10);
		}
	});
	it('supports inner-CV log loss with pooled trial metrics', async () => {
		const result = await createTuner().search({
			algorithm: 'k-neighbors-classifier',
			trainingData: data([0, 0.2, 0.4, 2, 2.2, 2.4], [0, 0, 0, 1, 1, 1]),
			innerFoldAssignments: new Uint32Array([0, 1, 2, 0, 1, 2]),
			innerFoldCount: 3,
			classLabels: ['A', 'B'],
			searchSpace: { nNeighbors: { kind: 'categorical', values: [1] } },
			scoring: 'log-loss',
			trialMetrics: {},
			strategy: { kind: 'random-search', nTrials: 1 }
		}).result;
		expect(result.bestScore).toBeCloseTo(1e-15, 12);
		const metrics = result.trials[0]!.metrics;
		expect(metrics?.task).toBe('binary');
		if (metrics?.task === 'binary')
			expect(metrics.logLoss.available && metrics.logLoss.value).toBeCloseTo(1e-15, 12);
	});
	it('budgets retained trial reports when limiting concurrency and rejecting over-budget runs', async () => {
		const labels = Array.from({ length: 400 }, (_, i) => `class-${i}`);
		const makeRun = (memoryBudgetBytes: number) =>
			createTuner().search({
				algorithm: 'k-neighbors-classifier',
				trainingData: data([0, 1, 2, 3], [0, 0, 1, 1]),
				validationData: data([0.5, 2.5], [0, 1]),
				classLabels: labels,
				searchSpace: { nNeighbors: { kind: 'categorical', values: [1] } },
				scoring: 'accuracy',
				trialMetrics: {},
				strategy: { kind: 'random-search', nTrials: 4 },
				maxWorkers: 4,
				memoryBudgetBytes
			});
		const run = makeRun(5_000_000),
			events = collect(run.events);
		await run.result;
		const active = (await events)
			.filter((event) => event.type === 'tuning-progress')
			.map((event) => (event.type === 'tuning-progress' ? event.activeTrials : 0));
		expect(Math.max(...active)).toBe(1);
		const [failure] = await Promise.allSettled([makeRun(2_000_000).result]);
		expect(failure).toMatchObject({
			status: 'rejected',
			reason: { code: 'wasm-out-of-memory' }
		});
	});

	it('budgets retained reports across Hyperband rungs', async () => {
		const labels = Array.from({ length: 400 }, (_, i) => `class-${i}`);
		const values = Array.from({ length: labels.length }, (_, i) => i);
		const makeRun = (memoryBudgetBytes: number) =>
			createTuner().search({
				algorithm: 'logistic-regression',
				trainingData: data(values, values),
				validationData: data([0.5, 2.5], [0, 1]),
				classLabels: labels,
				baseOptions: { solver: 'sgd' },
				searchSpace: { learningRate: { kind: 'categorical', values: [0.05] } },
				scoring: 'accuracy',
				trialMetrics: {},
				strategy: { kind: 'hyperband', maxResource: 3, eta: 3, cooldownMs: 0 },
				maxWorkers: 4,
				memoryBudgetBytes
			});
		const run = makeRun(6_300_000),
			events = collect(run.events);
		await run.result;
		const active = (await events)
			.filter((event) => event.type === 'tuning-progress')
			.map((event) => (event.type === 'tuning-progress' ? event.activeTrials : 0));
		expect(Math.max(...active)).toBe(1);
		const [failure] = await Promise.allSettled([makeRun(4_000_000).result]);
		expect(failure).toMatchObject({
			status: 'rejected',
			reason: { code: 'wasm-out-of-memory' }
		});
	});
	it('distinguishes average precision and AUC support on one-class holdouts', async () => {
		for (const [scoring, target, valid] of [
			['average-precision', 1, true],
			['roc-auc', 1, false],
			['average-precision', 0, false],
			['roc-auc', 0, false]
		] as const) {
			const run = createTuner().search({
				algorithm: 'k-neighbors-classifier',
				trainingData: data([0, 1], [0, 1]),
				validationData: data([0.5, 0.5], [target, target]),
				classLabels: ['A', 'B'],
				searchSpace: { nNeighbors: { kind: 'categorical', values: [1] } },
				scoring,
				strategy: { kind: 'random-search', nTrials: 1 }
			});
			const [result] = await Promise.allSettled([run.result]);
			if (valid) {
				expect(result.status).toBe('fulfilled');
				if (result.status === 'fulfilled') expect(result.value.bestScore).toBe(1);
			} else
				expect(result).toMatchObject({
					status: 'rejected',
					reason: { code: 'invalid-request' }
				});
		}
	});
	it('uses exact constant-target R² with and without trial reports', async () => {
		for (const target of [0, 0.1])
			for (const report of [false, true]) {
				const result = await createTuner().search({
					algorithm: 'k-neighbors-regressor',
					trainingData: data([0, 1, 2], [target, target, target]),
					validationData: data([0, 1, 2], [0.1, 0.1, 0.1]),
					searchSpace: { nNeighbors: { kind: 'categorical', values: [1] } },
					scoring: 'r2',
					...(report ? { trialMetrics: {} } : {}),
					strategy: { kind: 'random-search', nTrials: 1 }
				}).result;
				expect(result.bestScore).toBe(target === 0 ? 0 : 1);
				if (report) {
					const metrics = result.trials[0]!.metrics;
					expect(metrics?.task).toBe('regression');
					if (metrics?.task === 'regression') expect(metrics.r2).toBe(result.bestScore);
				}
			}
	});
	it('uses the requested positive label for threshold trial reports', async () => {
		const result = await createTuner().search({
			algorithm: 'k-neighbors-classifier',
			trainingData: data([0, 1, 2, 3], [0, 0, 1, 1]),
			validationData: data([0, 1, 2, 3], [0, 0, 0, 1]),
			classLabels: ['A', 'B'],
			searchSpace: { nNeighbors: { kind: 'categorical', values: [1] } },
			scoring: 'f1',
			thresholdTuning: { positiveLabel: 'A' },
			trialMetrics: { completeMetrics: true },
			strategy: { kind: 'random-search', nTrials: 1 }
		}).result;
		const report = result.trials[0]!.metrics;
		if (!report || report.task !== 'binary') throw new Error('Expected binary report.');
		expect(report.positiveLabel).toBe('A');
		expect(report.f1).toBeCloseTo(6 / 7);
		expect(result.bestScore).toBeCloseTo(report.f1);
	});
	it('uses configured multiclass selection while a holdout report uses the fitted binary axis', async () => {
		for (const scoring of ['average-precision', 'brier-score'] as const)
			for (const report of [false, true]) {
				const result = await createTuner().search({
					algorithm: 'k-neighbors-classifier',
					trainingData: data([0, 1], [0, 1]),
					validationData: data([0.5, 0.5], [0, 0]),
					classLabels: ['A', 'B', 'C'],
					searchSpace: { nNeighbors: { kind: 'categorical', values: [2] } },
					scoring,
					...(report ? { trialMetrics: { completeMetrics: true } } : {}),
					strategy: { kind: 'random-search', nTrials: 1 }
				}).result;
				expect(result.bestScore).toBeCloseTo(scoring === 'average-precision' ? 1 : 0.5);
				if (report) {
					const metrics = result.trials[0]!.metrics;
					expect(metrics?.task).toBe('binary');
					if (!metrics || metrics.task !== 'binary')
						throw new Error('Expected binary report.');
					expect(metrics.brierScore).toEqual({ available: true, value: 0.25 });
					expect(metrics.averagePrecision).toEqual({
						available: false,
						reason: 'undefined-for-validation-classes'
					});
				}
			}
	});
	it('preserves configured positive-class F1 and corrects singleton log loss', async () => {
		for (const scoring of ['f1', 'log-loss'] as const) {
			const result = await createTuner().search({
				algorithm: 'k-neighbors-classifier',
				trainingData: data([0, 1], [0, 0]),
				validationData: data([0.5], [0]),
				classLabels: ['A', 'B'],
				searchSpace: { nNeighbors: { kind: 'categorical', values: [1] } },
				scoring,
				trialMetrics: {},
				strategy: { kind: 'random-search', nTrials: 1 }
			}).result;
			const report = result.trials[0]!.metrics;
			if (!report || report.task !== 'binary') throw new Error('Expected binary report.');
			expect(report.positiveLabel).toBe('A');
			expect(report.f1).toBe(1);
			if (scoring === 'f1') expect(result.bestScore).toBe(0);
			else {
				expect(result.bestScore).toBeCloseTo(1e-15, 12);
				expect(report.logLoss.available && report.logLoss.value).toBeCloseTo(1e-15, 12);
			}
		}
	});
	it('scores accuracy without a dense report for a large configured vocabulary', async () => {
		const labels = Array.from({ length: 4097 }, (_, i) => `class-${i}`);
		const result = await createTuner().search({
			algorithm: 'decision-tree-classifier',
			trainingData: data([0, 1], [0, 0]),
			validationData: data([2], [0]),
			classLabels: labels,
			searchSpace: { maxDepth: { kind: 'categorical', values: [1] } },
			scoring: 'accuracy',
			strategy: { kind: 'random-search', nTrials: 1 }
		}).result;
		expect(result.bestScore).toBe(1);
		expect('metrics' in result.trials[0]!).toBe(false);
	});
	it('pools configured multiclass axes across inner folds with unseen local truths', async () => {
		const result = await createTuner().search({
			algorithm: 'k-neighbors-classifier',
			trainingData: data([0, 0, 10, 10], [0, 0, 1, 2]),
			innerFoldAssignments: new Uint32Array([0, 1, 1, 0]),
			innerFoldCount: 2,
			classLabels: ['A', 'B', 'C'],
			searchSpace: { nNeighbors: { kind: 'categorical', values: [1] } },
			scoring: 'accuracy',
			trialMetrics: { completeMetrics: true },
			strategy: { kind: 'random-search', nTrials: 1 }
		}).result;
		const report = result.trials[0]!.metrics;
		expect(result.bestScore).toBeCloseTo(0.5);
		expect(report?.task).toBe('multiclass');
		if (!report || report.task !== 'multiclass') throw new Error('Expected multiclass report.');
		expect(report.classes).toEqual(['A', 'B', 'C']);
		expect([...report.confusionMatrix]).toEqual([2, 0, 0, 0, 0, 1, 0, 1, 0]);
		expect([...report.support]).toEqual([2, 1, 1]);
		expect(report.f1).toBeCloseTo(1 / 3);
		expect(report.logLoss).toEqual({ available: false, reason: 'unseen-validation-labels' });
		expect(report.rocAuc).toEqual({ available: false, reason: 'unseen-validation-labels' });
		const without = await createTuner().search({
			algorithm: 'k-neighbors-classifier',
			trainingData: data([0, 0, 10, 10], [0, 0, 1, 2]),
			innerFoldAssignments: new Uint32Array([0, 1, 1, 0]),
			innerFoldCount: 2,
			classLabels: ['A', 'B', 'C'],
			searchSpace: { nNeighbors: { kind: 'categorical', values: [1] } },
			scoring: 'accuracy',
			strategy: { kind: 'random-search', nTrials: 1 }
		}).result;
		expect(without.bestScore).toBe(result.bestScore);
		expect(without.bestParams).toEqual(result.bestParams);
		expect('metrics' in without.trials[0]!).toBe(false);
		const standard = await createTuner().search({
			algorithm: 'k-neighbors-classifier',
			trainingData: data([0, 0, 10, 10], [0, 0, 1, 2]),
			innerFoldAssignments: new Uint32Array([0, 1, 1, 0]),
			innerFoldCount: 2,
			classLabels: ['A', 'B', 'C'],
			searchSpace: { nNeighbors: { kind: 'categorical', values: [1] } },
			scoring: 'accuracy',
			trialMetrics: {},
			strategy: { kind: 'random-search', nTrials: 1 }
		}).result;
		const standardMetrics = standard.trials[0]!.metrics;
		if (!standardMetrics || standardMetrics.task !== 'multiclass')
			throw new Error('Expected multiclass report.');
		expect(standardMetrics.rocAuc).toEqual({ available: false, reason: 'not-requested' });
		expect(standardMetrics.logLoss).toEqual({
			available: false,
			reason: 'unseen-validation-labels'
		});
	});
	it('keeps multiclass SVC accuracy tuning usable with trial reports', async () => {
		const search = (trialMetrics?: { readonly completeMetrics?: boolean }) =>
			createTuner().search({
				algorithm: 'support-vector-classifier',
				trainingData: data([0, 0, 10, 10], [0, 0, 1, 2]),
				innerFoldAssignments: new Uint32Array([0, 1, 1, 0]),
				innerFoldCount: 2,
				classLabels: ['A', 'B', 'C'],
				baseOptions: { kernel: 'linear' },
				searchSpace: { C: { kind: 'categorical', values: [1] } },
				scoring: 'accuracy',
				...(trialMetrics ? { trialMetrics } : {}),
				strategy: { kind: 'random-search', nTrials: 1 }
			}).result;
		const without = await search();
		const withReport = await search({});
		const complete = await search({ completeMetrics: true });
		for (const outcome of [without, withReport, complete]) {
			expect(outcome.bestScore).toBeCloseTo(0.5);
			expect(outcome.trials[0]!.status).toBe('completed');
			outcome.bestModel.dispose();
		}
		expect(withReport.bestParams).toEqual(without.bestParams);
		expect(withReport.bestScore).toBe(without.bestScore);
		for (const outcome of [withReport, complete]) {
			const trial = outcome.trials[0]!;
			expect(trial.metricsError).toBeUndefined();
			const report = trial.metrics;
			if (!report || report.task !== 'multiclass')
				throw new Error('Expected multiclass report.');
			expect(report.classes).toEqual(['A', 'B', 'C']);
			expect([...report.support]).toEqual([2, 1, 1]);
			expect(report.accuracy).toBeCloseTo(0.5);
			expect(report.logLoss.available).toBe(false);
			expect(report.brierScore.available).toBe(false);
		}
		const full = complete.trials[0]!.metrics;
		if (!full || full.task !== 'multiclass') throw new Error('Expected multiclass report.');
		expect(full.rocAuc.available).toBe(false);
		expect(full.averagePrecision.available).toBe(false);
	}, 30000);
	it('pools a non-SVC classifier whose folds observe a subset of the declared classes', async () => {
		const search = (trialMetrics?: Record<string, never>) =>
			createTuner().search({
				algorithm: 'gaussian-nb',
				trainingData: data([0, 0, 10, 10], [0, 0, 1, 2]),
				innerFoldAssignments: new Uint32Array([0, 1, 1, 0]),
				innerFoldCount: 2,
				classLabels: ['A', 'B', 'C'],
				searchSpace: { varSmoothing: { kind: 'categorical', values: [1e-9] } },
				scoring: 'accuracy',
				...(trialMetrics ? { trialMetrics } : {}),
				strategy: { kind: 'random-search', nTrials: 1 }
			}).result;
		const without = await search();
		const withReport = await search({});
		expect(withReport.bestScore).toBe(without.bestScore);
		expect(withReport.bestParams).toEqual(without.bestParams);
		const trial = withReport.trials[0]!;
		expect(trial.status).toBe('completed');
		expect(trial.metricsError).toBeUndefined();
		const report = trial.metrics;
		if (!report || report.task !== 'multiclass') throw new Error('Expected multiclass report.');
		expect(report.classes).toEqual(['A', 'B', 'C']);
		expect([...report.support]).toEqual([2, 1, 1]);
		expect(report.logLoss).toEqual({ available: false, reason: 'unseen-validation-labels' });
		expect('metrics' in without.trials[0]!).toBe(false);
		expect('metricsError' in without.trials[0]!).toBe(false);
	}, 30000);
	it('keeps the fitted axis and decision margins on a binary SVC holdout report', async () => {
		const result = await createTuner().search({
			algorithm: 'support-vector-classifier',
			trainingData: data([-2, -1, 1, 2], [0, 0, 1, 1]),
			validationData: data([-2, -1, 1, 2], [0, 0, 1, 1]),
			classLabels: ['A', 'B'],
			baseOptions: { kernel: 'linear' },
			searchSpace: { C: { kind: 'categorical', values: [1] } },
			scoring: 'accuracy',
			trialMetrics: { completeMetrics: true },
			strategy: { kind: 'random-search', nTrials: 1 }
		}).result;
		const report = result.trials[0]!.metrics;
		if (!report || report.task !== 'binary') throw new Error('Expected binary report.');
		expect(report.classes).toEqual(['A', 'B']);
		expect(report.rocAuc.available).toBe(true);
		expect(result.trials[0]!.metricsError).toBeUndefined();
		result.bestModel.dispose();
	}, 30000);
	it('scores scaled PCA with constant features without non-finite failures', async () => {
		const result = await createTuner().search({
			algorithm: 'pca',
			trainingData: pcaData([1, 0, 1, 1, 1, 2], 3),
			validationData: pcaData([1, 3, 1, 4], 2),
			searchSpace: { nComponents: { kind: 'categorical', values: [1] } },
			baseOptions: { scale: true },
			scoring: 'reconstruction-error',
			strategy: { kind: 'random-search', nTrials: 1, randomState: 5 }
		}).result;
		expect(Number.isFinite(result.bestScore)).toBe(true);
	});
	it('runs Random Search over PCA and estimator options in a pipeline', async () => {
		const result = await createTuner().search({
			algorithm: 'pca-pipeline',
			pipelineEstimator: {
				algorithm: 'linear-regression',
				options: { penalty: 'l2', solver: 'ols' }
			},
			trainingData: matrixData([0, 0, 1, 1, 2, 2, 3, 3], [1, 3, 5, 7]),
			validationData: matrixData([4, 4, 5, 5], [9, 11]),
			searchSpace: {
				'pca.nComponents': { kind: 'categorical', values: [1] },
				'estimator.alpha': { kind: 'categorical', values: [0.01, 0.1] }
			},
			baseOptions: {
				pcaOptions: { center: true },
				estimatorOptions: { penalty: 'l2', solver: 'ols' }
			},
			scoring: 'r2',
			strategy: { kind: 'random-search', nTrials: 2, randomState: 4 }
		}).result;
		expect(result.bestModel).toBeInstanceOf(PCAPipeline);
		expect(result.trials).toHaveLength(2);
		expect(result.bestParams['pca.nComponents']).toBe(1);
	});
	it('runs seeded Random Search through the worker orchestrator and hydrates the winner', async () => {
		const run = createTuner().search({
			algorithm: 'logistic-regression',
			trainingData: data([0, 0.5, 1, 1.5, 4, 4.5, 5, 5.5], [0, 0, 0, 0, 1, 1, 1, 1]),
			validationData: data([0.25, 5.25], [0, 1]),
			searchSpace: {
				learningRate: { kind: 'categorical', values: [0.03, 0.06] }
			},
			baseOptions: { solver: 'sgd', maxIter: 150, tol: 0 },
			classLabels: ['negative', 'positive'],
			scoring: 'accuracy',
			strategy: { kind: 'random-search', nTrials: 2, randomState: 8 },
			maxWorkers: 2
		});
		const eventsPromise = collect(run.events);
		const result = await run.result;
		const events = await eventsPromise;
		expect(result.algorithm).toBe('logistic-regression');
		expect(result.bestModel).toBeInstanceOf(LogisticRegression);
		expect(result.bestScore).toBe(1);
		expect(result.trials).toHaveLength(2);
		expect(events.some((event) => event.type === 'phase' && event.phase === 'tuning')).toBe(
			true
		);
		expect(events.some((event) => event.type === 'tuning-progress')).toBe(true);
		expect(events.at(-1)?.type).toBe('completed');
	});

	it('resumes Hyperband LogisticRegression checkpoints to the same maximum-resource state', async () => {
		const trainingData = data([0, 0.5, 1, 1.5, 4, 4.5, 5, 5.5], [0, 0, 0, 0, 1, 1, 1, 1]);
		const validationData = data([0.25, 5.25], [0, 1]);
		const options = { solver: 'adam' as const, maxIter: 2, tol: 0 };
		const tuned = await createTuner().search({
			algorithm: 'logistic-regression',
			trainingData,
			validationData,
			searchSpace: { solver: { kind: 'categorical', values: ['adam'] } },
			baseOptions: { maxIter: options.maxIter, tol: options.tol },
			classLabels: ['negative', 'positive'],
			scoring: 'accuracy',
			strategy: { kind: 'hyperband', minResource: 1, maxResource: 9, eta: 3, cooldownMs: 0 },
			maxWorkers: 2
		}).result;
		const direct = (
			await createTrainingClient().train({
				algorithm: 'logistic-regression',
				options: { ...options, maxIter: 9, nIterations: 9 },
				classLabels: ['negative', 'positive'],
				data: data([0, 0.5, 1, 1.5, 4, 4.5, 5, 5.5], [0, 0, 0, 0, 1, 1, 1, 1])
			}).result
		).model;
		expect(tuned.bestModel).toBeInstanceOf(LogisticRegression);
		const resumedScores = tensorValues(tuned.bestModel.predictProbability([[0.25], [5.25]]));
		const directScores = tensorValues(direct.predictProbability([[0.25], [5.25]]));
		resumedScores.forEach((score, index) =>
			expect(score).toBeCloseTo(directScores[index]!, 10)
		);
	});

	it('returns fold scores and the winning trial through worker transport for both strategies', async () => {
		const features = [0, 0.5, 1, 1.5, 4, 4.5, 5, 5.5],
			labels = [0, 1, 0, 1, 0, 1, 0, 1];
		const folds = new Uint32Array([0, 0, 1, 1, 0, 0, 1, 1]);
		const linear = await createTuner().search({
			algorithm: 'linear-regression',
			trainingData: data(
				features,
				features.map((value) => 2 * value + 1)
			),
			innerFoldAssignments: folds,
			innerFoldCount: 2,
			searchSpace: { learningRate: { kind: 'log-uniform', min: 0.001, max: 0.05 } },
			baseOptions: { solver: 'sgd', maxIter: 2 },
			scoring: 'mean-squared-error',
			strategy: { kind: 'hyperband', maxResource: 3, eta: 3, cooldownMs: 0, randomState: 4 }
		}).result;
		const linearWinner = linear.trials.find(
			(t) => t.trialId === linear.bestTrialId && t.resource === 3
		)!;
		expect(linearWinner.status).toBe('completed');
		expect(linearWinner.score).toBe(linear.bestScore);
		expect(linear.bestParams).toEqual({ ...linearWinner.params, maxIter: 3 });
		for (const trial of linear.trials.filter((t) => t.score !== undefined))
			expect(trial.foldScores!.length).toBe(2);
		const logistic = await createTrainingClient().train({
			algorithm: 'hyperparameter-tuning',
			targetAlgorithm: 'logistic-regression',
			data: data(features, labels),
			trainingSampleCount: 8,
			validationSampleCount: 0,
			innerFoldAssignments: folds,
			innerFoldCount: 2,
			classLabels: ['A', 'B'],
			searchSpace: { solver: { kind: 'categorical', values: ['adam'] } },
			baseOptions: { tol: 0 },
			scoring: 'accuracy',
			strategy: { kind: 'hyperband', maxResource: 3, eta: 3, cooldownMs: 0, randomState: 4 }
		}).result;
		const logisticWinner = logistic.trials.find(
			(t) => t.trialId === logistic.bestTrialId && t.resource === 3
		)!;
		expect(logisticWinner.status).toBe('completed');
		expect(logisticWinner.score).toBe(logistic.bestScore);
		expect(logistic.bestParams).toEqual({
			...logisticWinner.params,
			maxIter: 3,
			nIterations: 3
		});
		const random = await createTuner().search({
			algorithm: 'linear-regression',
			trainingData: data(
				features,
				features.map((value) => 2 * value + 1)
			),
			validationData: data([2, 3], [5, 7]),
			searchSpace: { learningRate: { kind: 'log-uniform', min: 0.001, max: 0.05 } },
			baseOptions: { solver: 'sgd', maxIter: 2 },
			scoring: 'mean-squared-error',
			strategy: { kind: 'random-search', nTrials: 3, randomState: 9 }
		}).result;
		const winner = random.trials.find((t) => t.trialId === random.bestTrialId)!;
		expect(winner.params).toEqual(random.bestParams);
		expect(winner.score).toBe(random.bestScore);
		expect(random.trials.every((t) => t.foldScores?.length === 1)).toBe(true);
	}, 60000);
	it('resumes Hyperband MLPClassifier checkpoints to the same maximum-resource state', async () => {
		const trainingFeatures = [0, 0.5, 1, 1.5, 4, 4.5, 5, 5.5];
		const trainingLabels = [0, 0, 0, 0, 1, 1, 1, 1];
		const tuned = await createTuner().search({
			algorithm: 'mlp-classifier',
			trainingData: data(trainingFeatures, trainingLabels),
			validationData: data([0.25, 5.25], [0, 1]),
			searchSpace: { solver: { kind: 'categorical', values: ['adam'] } },
			baseOptions: { hiddenLayerSizes: [3], randomState: 19 },
			classLabels: ['negative', 'positive'],
			scoring: 'accuracy',
			strategy: { kind: 'hyperband', maxResource: 3, eta: 3, cooldownMs: 0 },
			maxWorkers: 2
		}).result;
		const direct = (
			await createTrainingClient().train({
				algorithm: 'mlp-classifier',
				options: { hiddenLayerSizes: [3], randomState: 19, solver: 'adam', maxIter: 3 },
				classLabels: ['negative', 'positive'],
				data: data(trainingFeatures, trainingLabels)
			}).result
		).model;
		expect(tuned.bestModel).toBeInstanceOf(MLPClassifier);
		const resumed = tensorValues(tuned.bestModel.predictProba([[0.25], [5.25]]));
		const uninterrupted = tensorValues(direct.predictProba([[0.25], [5.25]]));
		resumed.forEach((score, index) => expect(score).toBeCloseTo(uninterrupted[index]!, 10));
	});

	it('resumes Hyperband MLPRegressor checkpoints to the same maximum-resource state', async () => {
		const trainingFeatures = [0, 0.5, 1, 1.5, 4, 4.5, 5, 5.5];
		const trainingTargets = [0, 0.5, 1, 1.5, 4, 4.5, 5, 5.5];
		const tuned = await createTuner().search({
			algorithm: 'mlp-regressor',
			trainingData: data(trainingFeatures, trainingTargets),
			validationData: data([0.25, 5.25], [0.25, 5.25]),
			searchSpace: { solver: { kind: 'categorical', values: ['adam'] } },
			baseOptions: { hiddenLayerSizes: [3], randomState: 19 },
			scoring: 'r2',
			strategy: { kind: 'hyperband', maxResource: 3, eta: 3, cooldownMs: 0 },
			maxWorkers: 2
		}).result;
		const direct = (
			await createTrainingClient().train({
				algorithm: 'mlp-regressor',
				options: { hiddenLayerSizes: [3], randomState: 19, solver: 'adam', maxIter: 3 },
				data: data(trainingFeatures, trainingTargets)
			}).result
		).model;
		expect(tuned.bestModel).toBeInstanceOf(MLPRegressor);
		const resumed = tensorValues(tuned.bestModel.predict([[0.25], [5.25]]));
		const uninterrupted = tensorValues(direct.predict([[0.25], [5.25]]));
		resumed.forEach((prediction, index) =>
			expect(prediction).toBeCloseTo(uninterrupted[index]!, 10)
		);
	});

	it('resumes Hyperband SGD LinearRegression checkpoints to the same maximum-resource state', async () => {
		const trainingFeatures = [0, 1, 2, 3, 4, 5];
		const trainingTargets = [1, 3, 5, 7, 9, 11];
		const tuned = await createTuner().search({
			algorithm: 'linear-regression',
			trainingData: data(trainingFeatures, trainingTargets),
			validationData: data([2.5, 6], [6, 13]),
			searchSpace: { learningRate: { kind: 'categorical', values: [0.03] } },
			baseOptions: { tol: 0 },
			scoring: 'r2',
			strategy: { kind: 'hyperband', maxResource: 9, eta: 3, cooldownMs: 0 },
			maxWorkers: 2
		}).result;
		const direct = (
			await createTrainingClient().train({
				algorithm: 'linear-regression',
				options: { solver: 'sgd', learningRate: 0.03, tol: 0, maxIter: 9 },
				data: data(trainingFeatures, trainingTargets)
			}).result
		).model;
		expect(tuned.bestModel).toBeInstanceOf(LinearRegression);
		const resumed = tensorValues(tuned.bestModel.predict([[2.5], [6]]));
		const uninterrupted = tensorValues(direct.predict([[2.5], [6]]));
		resumed.forEach((prediction, index) =>
			expect(prediction).toBeCloseTo(uninterrupted[index]!, 10)
		);
	});

	it('resumes Adam LinearRegression to the same maximum-resource state', async () => {
		const trainingFeatures = [0, 1, 2, 3, 4, 5];
		const trainingTargets = [1, 3, 5, 7, 9, 11];
		const tuned = await createTuner().search({
			algorithm: 'linear-regression',
			trainingData: data(trainingFeatures, trainingTargets),
			validationData: data([2.5, 6], [6, 13]),
			searchSpace: { solver: { kind: 'categorical', values: ['adam'] } },
			baseOptions: { tol: 0 },
			scoring: 'r2',
			strategy: { kind: 'hyperband', maxResource: 3, eta: 3, cooldownMs: 0 },
			maxWorkers: 2
		}).result;
		const direct = (
			await createTrainingClient().train({
				algorithm: 'linear-regression',
				options: { solver: 'adam', tol: 0, maxIter: 3 },
				data: data(trainingFeatures, trainingTargets)
			}).result
		).model;
		const resumed = tensorValues(tuned.bestModel.predict([[2.5], [6]]));
		const uninterrupted = tensorValues(direct.predict([[2.5], [6]]));
		resumed.forEach((prediction, index) =>
			expect(prediction).toBeCloseTo(uninterrupted[index]!, 10)
		);
	});

	it('lets Hyperband compare iterative solver choices and reports trial duration', async () => {
		const tuned = await createTuner().search({
			algorithm: 'linear-regression',
			trainingData: data([0, 1, 2, 3, 4, 5], [1, 3, 5, 7, 9, 11]),
			validationData: data([2.5, 6], [6, 13]),
			searchSpace: { solver: { kind: 'categorical', values: ['sgd', 'adam'] } },
			baseOptions: { tol: 0 },
			scoring: 'r2',
			strategy: {
				kind: 'hyperband',
				maxResource: 3,
				eta: 3,
				randomState: 7,
				cooldownMs: 0
			},
			maxWorkers: 2
		}).result;
		const solvers = new Set(tuned.trials.map((trial) => trial.params.solver));
		expect(solvers).toEqual(new Set(['sgd', 'adam']));
		expect(tuned.trials.every((trial) => Number.isFinite(trial.durationMs))).toBe(true);
		expect(tuned.bestModel.getParams()).not.toHaveProperty('optimizerState');
	});

	it('resumes SGD and Adam PolynomialRegression checkpoints to the direct-fit state', async () => {
		const trainingFeatures = [0, 1, 2, 3, 4, 5];
		const trainingTargets = [1, 2, 5, 10, 17, 26];
		for (const solver of ['sgd', 'adam'] as const) {
			const tuned = await createTuner().search({
				algorithm: 'polynomial-regression',
				trainingData: data(trainingFeatures, trainingTargets),
				validationData: data([2.5, 4.5], [7.25, 21.25]),
				searchSpace: { solver: { kind: 'categorical', values: [solver] } },
				baseOptions: { degree: 2, tol: 0 },
				scoring: 'r2',
				strategy: { kind: 'hyperband', maxResource: 3, eta: 3, cooldownMs: 0 },
				maxWorkers: 2
			}).result;
			const direct = (
				await createTrainingClient().train({
					algorithm: 'polynomial-regression',
					options: { solver, degree: 2, tol: 0, maxIter: 3 },
					data: data(trainingFeatures, trainingTargets)
				}).result
			).model;
			const resumed = tensorValues(tuned.bestModel.predict([[2.5], [4.5]]));
			const uninterrupted = tensorValues(direct.predict([[2.5], [4.5]]));
			resumed.forEach((prediction, index) =>
				expect(prediction).toBeCloseTo(uninterrupted[index]!, 10)
			);
		}
	});

	it('resumes logistic SGD, L-BFGS, and coordinate-descent checkpoints exactly', async () => {
		const trainingFeatures = [0, 0.5, 1, 1.5, 4, 4.5, 5, 5.5];
		const trainingLabels = [0, 0, 0, 0, 1, 1, 1, 1];
		for (const solver of ['sgd', 'lbfgs', 'coordinate_descent'] as const) {
			const penalty =
				solver === 'lbfgs' ? 'l2' : solver === 'coordinate_descent' ? 'elasticnet' : 'l1';
			const search = createTuner().search({
				algorithm: 'logistic-regression',
				trainingData: data(trainingFeatures, trainingLabels),
				validationData: data([0.25, 5.25], [0, 1]),
				searchSpace: { solver: { kind: 'categorical', values: [solver] } },
				baseOptions: { penalty, maxIter: 3, tol: 0 },
				classLabels: ['negative', 'positive'],
				scoring: 'accuracy',
				strategy: { kind: 'hyperband', maxResource: 3, eta: 3, cooldownMs: 0 },
				maxWorkers: 2
			});
			const [tuned, events] = await Promise.all([search.result, collect(search.events)]);
			const direct = (
				await createTrainingClient().train({
					algorithm: 'logistic-regression',
					options: { solver, penalty, maxIter: 3, nIterations: 3, tol: 0 },
					classLabels: ['negative', 'positive'],
					data: data(trainingFeatures, trainingLabels)
				}).result
			).model;
			const resumed = tensorValues(tuned.bestModel.predictProbability([[0.25], [5.25]]));
			const uninterrupted = tensorValues(direct.predictProbability([[0.25], [5.25]]));
			resumed.forEach((probability, index) =>
				expect(probability).toBeCloseTo(uninterrupted[index]!, 10)
			);
			for (const trial of tuned.trials) expect(Number.isFinite(trial.durationMs)).toBe(true);
			expect(events.some((event) => event.type === 'tuning-progress')).toBe(true);
		}
	});

	it('resumes MLP SGD checkpoints to the same maximum-resource state', async () => {
		const trainingFeatures = [0, 0.5, 1, 1.5, 4, 4.5, 5, 5.5];
		const trainingLabels = [0, 0, 0, 0, 1, 1, 1, 1];
		const tuned = await createTuner().search({
			algorithm: 'mlp-classifier',
			trainingData: data(trainingFeatures, trainingLabels),
			validationData: data([0.25, 5.25], [0, 1]),
			searchSpace: { solver: { kind: 'categorical', values: ['sgd'] } },
			baseOptions: { hiddenLayerSizes: [3], randomState: 19, tol: 0 },
			classLabels: ['negative', 'positive'],
			scoring: 'accuracy',
			strategy: { kind: 'hyperband', maxResource: 3, eta: 3, cooldownMs: 0 },
			maxWorkers: 2
		}).result;
		const direct = (
			await createTrainingClient().train({
				algorithm: 'mlp-classifier',
				options: {
					hiddenLayerSizes: [3],
					randomState: 19,
					solver: 'sgd',
					tol: 0,
					maxIter: 3
				},
				classLabels: ['negative', 'positive'],
				data: data(trainingFeatures, trainingLabels)
			}).result
		).model;
		const resumed = tensorValues(tuned.bestModel.predictProba([[0.25], [5.25]]));
		const uninterrupted = tensorValues(direct.predictProba([[0.25], [5.25]]));
		resumed.forEach((probability, index) =>
			expect(probability).toBeCloseTo(uninterrupted[index]!, 10)
		);
	});

	it('resumes MLPClassifier checkpoints with a fixed alpha to the fresh-fit state', async () => {
		const trainingFeatures = [0, 0.5, 1, 1.5, 4, 4.5, 5, 5.5];
		const trainingLabels = [0, 0, 0, 0, 1, 1, 1, 1];
		for (const solver of ['adam', 'sgd'] as const) {
			const baseOptions = { hiddenLayerSizes: [3], randomState: 19, tol: 0, alpha: 0.01 };
			const tuned = await createTuner().search({
				algorithm: 'mlp-classifier',
				trainingData: data(trainingFeatures, trainingLabels),
				validationData: data([0.25, 5.25], [0, 1]),
				searchSpace: { solver: { kind: 'categorical', values: [solver] } },
				baseOptions,
				classLabels: ['negative', 'positive'],
				scoring: 'accuracy',
				strategy: { kind: 'hyperband', maxResource: 3, eta: 3, cooldownMs: 0 },
				maxWorkers: 2
			}).result;
			const direct = (
				await createTrainingClient().train({
					algorithm: 'mlp-classifier',
					options: { ...baseOptions, solver, maxIter: 3 },
					classLabels: ['negative', 'positive'],
					data: data(trainingFeatures, trainingLabels)
				}).result
			).model;
			const resumed = tensorValues(tuned.bestModel.predictProba([[0.25], [5.25]]));
			const fresh = tensorValues(direct.predictProba([[0.25], [5.25]]));
			resumed.forEach((probability, index) =>
				expect(probability).toBeCloseTo(fresh[index]!, 10)
			);
		}
	});

	it('resumes MLPRegressor SGD checkpoints to the same maximum-resource state', async () => {
		const trainingFeatures = [0, 0.5, 1, 1.5, 4, 4.5, 5, 5.5];
		const trainingTargets = trainingFeatures;
		const tuned = await createTuner().search({
			algorithm: 'mlp-regressor',
			trainingData: data(trainingFeatures, trainingTargets),
			validationData: data([0.25, 5.25], [0.25, 5.25]),
			searchSpace: { solver: { kind: 'categorical', values: ['sgd'] } },
			baseOptions: { hiddenLayerSizes: [3], randomState: 19, tol: 0 },
			scoring: 'r2',
			strategy: { kind: 'hyperband', maxResource: 3, eta: 3, cooldownMs: 0 },
			maxWorkers: 2
		}).result;
		const direct = (
			await createTrainingClient().train({
				algorithm: 'mlp-regressor',
				options: {
					hiddenLayerSizes: [3],
					randomState: 19,
					solver: 'sgd',
					tol: 0,
					maxIter: 3
				},
				data: data(trainingFeatures, trainingTargets)
			}).result
		).model;
		const resumed = tensorValues(tuned.bestModel.predict([[0.25], [5.25]]));
		const uninterrupted = tensorValues(direct.predict([[0.25], [5.25]]));
		resumed.forEach((prediction, index) =>
			expect(prediction).toBeCloseTo(uninterrupted[index]!, 10)
		);
	});

	it('rejects a LogisticRegression search space with incompatible solver and penalty values', async () => {
		const run = createTuner().search({
			algorithm: 'logistic-regression',
			trainingData: data([0, 1, 2, 3], [0, 0, 1, 1]),
			validationData: data([0.5, 2.5], [0, 1]),
			searchSpace: {
				solver: { kind: 'categorical', values: ['lbfgs', 'adam'] },
				penalty: { kind: 'categorical', values: ['l1', 'l2'] }
			},
			classLabels: ['negative', 'positive'],
			scoring: 'accuracy',
			strategy: { kind: 'random-search', nTrials: 2 }
		});
		await expect(run.result).rejects.toMatchObject({ code: 'invalid-request' });
	});

	it('rejects an over-budget trial before initializing compute workers', async () => {
		const run = createTuner().search({
			algorithm: 'logistic-regression',
			trainingData: data([0, 1, 2, 3], [0, 0, 1, 1]),
			validationData: data([0.5, 2.5], [0, 1]),
			searchSpace: { learningRate: { kind: 'categorical', values: [0.01] } },
			baseOptions: { solver: 'sgd' },
			scoring: 'accuracy',
			strategy: { kind: 'random-search', nTrials: 1 },
			memoryBudgetBytes: 1
		});
		await expect(run.result).rejects.toMatchObject({ code: 'wasm-out-of-memory' });
		const events = await collect(run.events);
		expect(events.some((event) => event.type === 'tuning-progress')).toBe(false);
		expect(events.at(-1)?.type).toBe('failed');
	});

	it('plans identical memory for the balanced accuracy alias', async () => {
		const run = (scoring: 'balanced-accuracy' | 'recall-macro') =>
			createTuner().search({
				algorithm: 'logistic-regression',
				trainingData: data([0, 1, 2, 3], [0, 0, 1, 1]),
				validationData: data([0.5, 2.5], [0, 1]),
				searchSpace: { learningRate: { kind: 'categorical', values: [0.01] } },
				baseOptions: { solver: 'sgd' },
				scoring,
				strategy: { kind: 'random-search', nTrials: 1 },
				memoryBudgetBytes: 1
			}).result;
		const results = await Promise.allSettled([run('balanced-accuracy'), run('recall-macro')]);
		expect(results[0]).toMatchObject({
			status: 'rejected',
			reason: { code: 'wasm-out-of-memory' }
		});
		expect(results[1]).toMatchObject({
			status: 'rejected',
			reason: { code: 'wasm-out-of-memory' }
		});
		if (results[0]!.status === 'rejected' && results[1]!.status === 'rejected')
			expect(results[0]!.reason.message).toBe(results[1]!.reason.message);
	});

	it('limits active random trials to the configured memory concurrency', async () => {
		const run = createTuner().search({
			algorithm: 'logistic-regression',
			trainingData: data([0, 0.5, 1, 1.5, 4, 4.5, 5, 5.5], [0, 0, 0, 0, 1, 1, 1, 1]),
			validationData: data([0.25, 5.25], [0, 1]),
			searchSpace: {
				learningRate: { kind: 'categorical', values: [0.02, 0.04, 0.06, 0.08] }
			},
			baseOptions: { solver: 'sgd', maxIter: 20, tol: 0 },
			classLabels: ['negative', 'positive'],
			scoring: 'accuracy',
			strategy: { kind: 'random-search', nTrials: 4, randomState: 15 },
			maxWorkers: 4,
			memoryBudgetBytes: 2_600_000
		});
		const eventsPromise = collect(run.events);
		await run.result;
		const activeCounts = (await eventsPromise)
			.filter((event) => event.type === 'tuning-progress')
			.map((event) => (event.type === 'tuning-progress' ? event.activeTrials : 0));
		expect(Math.max(...activeCounts)).toBe(2);
	});

	it('rejects tuning sources that violate their separate row counts', async () => {
		const run = createTuner().search({
			algorithm: 'logistic-regression',
			trainingData: { ...data([0], [0]), sampleCount: 2 },
			validationData: data([1, 2], [1, 1]),
			searchSpace: { learningRate: { kind: 'categorical', values: [0.02] } },
			classLabels: ['negative', 'positive'],
			scoring: 'accuracy',
			strategy: { kind: 'random-search', nTrials: 1 }
		});
		await expect(run.result).rejects.toMatchObject({ code: 'invalid-request' });
	});

	it('shares packed data when cross-origin isolated', async () => {
		if (typeof SharedArrayBuffer === 'undefined') return;
		const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'crossOriginIsolated');
		Object.defineProperty(globalThis, 'crossOriginIsolated', {
			configurable: true,
			value: true
		});
		try {
			const run = createTuner().search({
				algorithm: 'logistic-regression',
				trainingData: data([0, 0.5, 1, 1.5, 4, 4.5, 5, 5.5], [0, 0, 0, 0, 1, 1, 1, 1]),
				validationData: data([0.25, 5.25], [0, 1]),
				searchSpace: { learningRate: { kind: 'categorical', values: [0.04] } },
				baseOptions: { solver: 'sgd', maxIter: 20, tol: 0 },
				classLabels: ['negative', 'positive'],
				scoring: 'accuracy',
				strategy: { kind: 'random-search', nTrials: 1 },
				maxWorkers: 1
			});
			const [result, events] = await Promise.all([run.result, collect(run.events)]);
			expect(result.bestScore).toBe(1);
			expect(
				events.some(
					(event) => event.type === 'warning' && event.code === 'reduced-performance-mode'
				)
			).toBe(false);
		} finally {
			if (descriptor) Object.defineProperty(globalThis, 'crossOriginIsolated', descriptor);
			else Reflect.deleteProperty(globalThis, 'crossOriginIsolated');
		}
	});

	it('rejects SVM fits whose native kernel cache exceeds the memory budget', async () => {
		const run = createTuner().search({
			algorithm: 'support-vector-classifier',
			trainingData: data([-2, -1, 1, 2], [0, 0, 1, 1]),
			validationData: data([-1.5, 1.5], [0, 1]),
			searchSpace: { C: { kind: 'log-uniform', min: 0.1, max: 10 } },
			classLabels: ['negative', 'positive'],
			scoring: 'accuracy',
			strategy: { kind: 'random-search', nTrials: 1 },
			memoryBudgetBytes: 32 * 1024 * 1024
		});
		await expect(run.result).rejects.toMatchObject({ code: 'wasm-out-of-memory' });
	});

	it('rejects a polynomial expansion that exceeds the default memory budget before dispatch', async () => {
		const makePolynomialData = (sampleCount: number, targets: number[]): TrainingData => ({
			sampleCount,
			featureCount: 4,
			targetCount: 1,
			batches: (async function* () {
				yield {
					rowCount: sampleCount,
					features: new Float64Array(sampleCount * 4).fill(0.5),
					targets: new Float64Array(targets)
				};
			})()
		});
		const run = createTuner().search({
			algorithm: 'polynomial-regression',
			trainingData: makePolynomialData(4, [0, 1, 2, 3]),
			validationData: makePolynomialData(2, [0.5, 2.5]),
			searchSpace: { degree: { kind: 'integer', min: 2, max: 80 } },
			scoring: 'mean-squared-error',
			strategy: { kind: 'random-search', nTrials: 1 }
		});
		await expect(run.result).rejects.toMatchObject({ code: 'wasm-out-of-memory' });
	});

	it('cancels active tuning work and closes its observable run', async () => {
		const controller = new AbortController();
		const run = createTuner().search(
			{
				algorithm: 'logistic-regression',
				trainingData: data(
					Array.from({ length: 256 }, (_, index) => index / 32),
					Array.from({ length: 256 }, (_, index) => (index < 128 ? 0 : 1))
				),
				validationData: data([0.25, 7.75], [0, 1]),
				searchSpace: { learningRate: { kind: 'categorical', values: [0.01] } },
				baseOptions: { solver: 'sgd', maxIter: 50_000, tol: 0 },
				classLabels: ['negative', 'positive'],
				scoring: 'accuracy',
				strategy: { kind: 'random-search', nTrials: 40, randomState: 3 },
				maxWorkers: 2
			},
			{ signal: controller.signal }
		);
		const iterator = run.events[Symbol.asyncIterator]();
		let observedActiveTrial = false;
		while (!observedActiveTrial) {
			const next = await iterator.next();
			if (next.done) break;
			observedActiveTrial =
				next.value.type === 'tuning-progress' && next.value.activeTrials > 0;
		}
		expect(observedActiveTrial).toBe(true);
		controller.abort();
		await expect(run.result).rejects.toMatchObject({ name: 'AbortError' });
		const tail: TrainingEvent[] = [];
		while (true) {
			const next = await iterator.next();
			if (next.done) break;
			tail.push(next.value);
		}
		expect(tail.at(-1)?.type).toBe('cancelled');
	});

	describe('multinomial LogisticRegression', () => {
		const threeClass = (start: number, count: number): TrainingData => {
			const features = new Float64Array(count * 2),
				targets = new Float64Array(count);
			for (let row = 0; row < count; row++) {
				const label = (start + row) % 3;
				features[row * 2] =
					Math.cos((label * 2 * Math.PI) / 3) * 2 + (((row * 7) % 5) - 2) * 0.4;
				features[row * 2 + 1] =
					Math.sin((label * 2 * Math.PI) / 3) * 2 + (((row * 11) % 7) - 3) * 0.3;
				targets[row] = label;
			}
			return {
				sampleCount: count,
				featureCount: 2,
				targetCount: 1,
				batches: (async function* () {
					yield { rowCount: count, features, targets };
				})()
			};
		};
		const classLabels = ['A', 'B', 'C'];

		it('hydrates a refit model whose multiClass equals the selected parameter', async () => {
			const result = await createTuner().search({
				algorithm: 'logistic-regression',
				trainingData: threeClass(0, 45),
				validationData: threeClass(0, 15),
				classLabels,
				searchSpace: {
					multiClass: { kind: 'categorical', values: ['ovr', 'multinomial'] }
				},
				baseOptions: { solver: 'lbfgs', penalty: 'l2' },
				scoring: 'accuracy',
				strategy: { kind: 'random-search', nTrials: 6, randomState: 3 }
			}).result;
			expect(result.bestModel).toBeInstanceOf(LogisticRegression);
			expect(result.bestModel.getParams().multiClass).toBe(result.bestParams.multiClass);
			const tried = new Set(result.trials.map((trial) => trial.params.multiClass));
			expect(tried).toEqual(new Set(['ovr', 'multinomial']));
		}, 60_000);

		it('hydrates a fixed multinomial base option with normalised probabilities', async () => {
			const result = await createTuner().search({
				algorithm: 'logistic-regression',
				trainingData: threeClass(0, 45),
				validationData: threeClass(0, 15),
				classLabels,
				searchSpace: { C: { kind: 'categorical', values: [0.5, 1] } },
				baseOptions: { solver: 'lbfgs', penalty: 'l2', multiClass: 'multinomial' },
				scoring: 'log-loss',
				strategy: { kind: 'random-search', nTrials: 2, randomState: 4 }
			}).result;
			expect(result.bestModel.getParams().multiClass).toBe('multinomial');
			const probabilities = result.bestModel.predictProba([
				[1, 1],
				[-2, 0.5]
			]);
			for (let row = 0; row < 2; row++) {
				let total = 0;
				for (let k = 0; k < 3; k++) total += Number(probabilities.get([row, k]));
				expect(Math.abs(total - 1)).toBeLessThan(1e-12);
			}
		}, 60_000);

		it('rejects a multinomial strategy combined with multi-label before any trial', async () => {
			for (const attempt of [
				{
					searchSpace: {
						multiClass: { kind: 'categorical', values: ['ovr', 'multinomial'] },
						multiLabel: { kind: 'categorical', values: [true] }
					},
					baseOptions: { solver: 'sgd', maxIter: 2 }
				},
				{
					searchSpace: {},
					baseOptions: {
						solver: 'sgd',
						maxIter: 2,
						multiClass: 'multinomial',
						multiLabel: true
					}
				}
			]) {
				const run = createTuner().search({
					algorithm: 'logistic-regression',
					trainingData: indicatorData(0, 24),
					validationData: indicatorData(0, 8),
					classLabels,
					scoring: 'accuracy',
					strategy: { kind: 'random-search', nTrials: 2 },
					...attempt
				} as never);
				const events = collect(run.events);
				await expect(run.result).rejects.toMatchObject({ code: 'invalid-request' });
				expect((await events).some((event) => event.type === 'tuning-progress')).toBe(
					false
				);
			}
		});
	});
});
