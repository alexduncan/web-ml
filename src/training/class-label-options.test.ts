import 'fake-indexeddb/auto';
import { describe, expect, it } from 'bun:test';
import { BernoulliNB, GaussianNB, MultinomialNB } from '../models/bayesian';
import { LogisticRegression } from '../models/linear';
import { PCAPipeline } from '../models/dimensionality-reduction';
import { SVC } from '../models/support-vector-machines';
import type { ClassificationLabel } from '../types';
import { rawSource } from '../../test/tabular-fixtures';
import {
	assertClassWeight,
	assertObservedPriors,
	assertOriginalClassOptions,
	assertPriors,
	observedClassAxis,
	ownClassWeight,
	priorCandidates,
	resolvePipelineClassAxis
} from './class-label-options';
import { TrainingError } from './errors';
import { nestedCrossValidate } from './cross-validation';
import { crossValidate } from './cross-validate';
import { holdoutValidate } from './holdout-validate';
import { hydrateTrainingResult } from './hydrate';
import { ArrayDatasetProvider } from './DatasetProvider';
import { createTrainingClient } from './training-client';
import { createTuner } from './TuningClient';
import type { DatasetProvider, TrainingBatch, TrainingData, TrainingRequest } from './types';

function trainingData(features: number[], targets: number[], featureCount = 1): TrainingData {
	return {
		sampleCount: targets.length,
		featureCount,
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

/** A source that records whether anything tried to consume it. */
function spiedData(features: number[], targets: number[], featureCount = 1) {
	const state = { reads: 0 };
	const data: TrainingData = {
		sampleCount: targets.length,
		featureCount,
		targetCount: 1,
		get batches(): AsyncIterable<TrainingBatch> {
			state.reads += 1;
			return (async function* () {
				yield {
					rowCount: targets.length,
					features: new Float64Array(features),
					targets: new Float64Array(targets)
				};
			})();
		}
	};
	return { data, state };
}

function spiedProvider(features: number[], targets: number[], featureCount = 1) {
	const state = { loads: 0 };
	const inner = new ArrayDatasetProvider(
		targets.length,
		featureCount,
		1,
		new Float64Array(features),
		new Float64Array(targets)
	);
	const provider: DatasetProvider = {
		sampleCount: inner.sampleCount,
		featureCount: inner.featureCount,
		targetCount: inner.targetCount,
		load: (...args) => {
			state.loads += 1;
			return inner.load(...args);
		}
	};
	return { provider, state };
}

async function rejection(promise: Promise<unknown>): Promise<unknown> {
	const [outcome] = await Promise.allSettled([promise]);
	if (outcome.status === 'fulfilled') throw new Error('Expected a rejection.');
	return outcome.reason;
}

describe('Naive Bayes prior preflight', () => {
	function expectInvalid(check: () => void, message: string): void {
		const error = (() => {
			try {
				check();
			} catch (caught) {
				return caught;
			}
		})();
		expect(error).toBeInstanceOf(TrainingError);
		expect(error).toMatchObject({ code: 'invalid-request', message });
	}

	it('validates keys on the inferred or declared axis before a fold fit', () => {
		const options = { classPrior: { '0': 1, '1': 1, '7': 1 } };
		const codes = [0, 1, 0, 1];
		const assert = (axis: readonly ClassificationLabel[] | undefined) =>
			assertObservedPriors('multinomial-nb', options, axis, codes, 'training partition');
		expectInvalid(() => assert([0, 1]), 'classPrior key "7" does not match a class label.');
		expect(() => assert([0, 1, 7])).not.toThrow();
		expect(() => assert(undefined)).not.toThrow();
	});

	it('uses the exact prior validation messages in TrainingError', () => {
		const cases: readonly [unknown, string, readonly ClassificationLabel[]][] = [
			[
				new Map(),
				'classPrior must be an array of numbers, a plain record or null.',
				['a', 'b']
			],
			[[1], 'classPrior must contain at least two values.', ['a', 'b']],
			[Array<unknown>(2), 'classPrior must not be sparse.', ['a', 'b']],
			[[NaN, 1], 'classPrior must contain only finite non-negative numbers.', ['a', 'b']],
			[{}, 'classPrior must contain at least one key.', ['a', 'b']],
			[{ '1': 1 }, 'classPrior key "1" matches more than one class label.', [1, '1']],
			[
				[0, 0],
				'classPrior must contain at least one positive value for the observed classes.',
				['a', 'b']
			]
		];
		for (const [value, message, axis] of cases)
			expectInvalid(() => assertPriors(value, 'classPrior', axis), message);
		const assert = (classPrior: unknown, codes = [0, 1]) =>
			assertObservedPriors('multinomial-nb', { classPrior }, ['a', 'b', 'c'], codes, 'fold');
		expectInvalid(
			() => assert([1, 1], [0]),
			'multinomial-nb requires at least two observed classes in the fold.'
		);
		expectInvalid(
			() => assert([1, 1, 1]),
			'classPrior must contain one value for each of the 2 observed classes in the fold.'
		);
		expectInvalid(
			() => assert({ a: 1 }),
			'classPrior has no entry for class label "b" in the fold.'
		);
		expectInvalid(
			() => assert({ a: 0, b: 0, c: 1 }),
			'classPrior must contain at least one positive value for the observed classes in the fold.'
		);
	});

	it('checks both original Gaussian categorical domains before projection, including prefixed input', () => {
		for (const pipeline of [false, true])
			for (const key of ['classPrior', 'priors'] as const) {
				const prefix = pipeline ? 'estimator.' : '';
				const request = {
					algorithm: 'hyperparameter-tuning',
					targetAlgorithm: pipeline ? 'pca-pipeline' : 'gaussian-nb',
					pipelineEstimator: pipeline
						? { algorithm: 'gaussian-nb', classLabels: ['a', 'b'] }
						: undefined,
					classLabels: pipeline ? undefined : ['a', 'b']
				};
				const first = { a: 1, b: 0 };
				const second = { a: 0, b: 1 };
				const domain = (value: unknown) => ({ kind: 'categorical', values: [value] });
				const searchSpace = {
					[`${prefix}classPrior`]: domain(first),
					[`${prefix}priors`]: domain(second)
				};
				const malformed = [
					[
						new Map([['a', 1]]),
						`${key} must be an array of numbers, a plain record or null.`
					],
					[{ c: 1 }, `${key} key "c" does not match a class label.`]
				] as const;
				for (const [value, message] of malformed)
					expectInvalid(
						() =>
							assertOriginalClassOptions({
								...request,
								searchSpace: { ...searchSpace, [`${prefix}${key}`]: domain(value) }
							}),
						message
					);
				expect(priorCandidates({ ...request, searchSpace })?.candidates).toEqual([
					{},
					{ classPrior: first },
					{ priors: second }
				]);
			}
	});
});

// Overlapping one-feature classes, so a class weight moves the boundary.
const OVERLAP_X = [-3, -2, -1, 0, 1, 2, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5];
const OVERLAP_CODES = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1];

function swapped(codes: readonly number[]): number[] {
	return codes.map((code) => 1 - code);
}

async function trainLogistic(
	classLabels: readonly ClassificationLabel[],
	codes: readonly number[],
	classWeight: unknown
): Promise<LogisticRegression> {
	const run = createTrainingClient().train({
		algorithm: 'logistic-regression',
		classLabels,
		options: {
			solver: 'sgd',
			learningRate: 0.1,
			maxIter: 60,
			tol: 0,
			...(classWeight === undefined ? {} : { classWeight })
		} as never,
		data: trainingData(OVERLAP_X, [...codes])
	});
	return (await run.result).model;
}

describe('class-weight records', () => {
	it('rejects an unknown tree class weight on all entry points before fitting', async () => {
		const makeProvider = () => spiedProvider(OVERLAP_X, OVERLAP_CODES);
		const direct = spiedData(OVERLAP_X, OVERLAP_CODES);
		const cv = makeProvider();
		const holdout = makeProvider();
		const tuner = spiedData(OVERLAP_X, OVERLAP_CODES);
		const nested = makeProvider();
		const labels = ['a', 'b'];
		const options = { classWeight: { missing: 2 } };
		const common = { algorithm: 'decision-tree-classifier' as const, classLabels: labels };
		const searchSpace = { maxDepth: { kind: 'categorical' as const, values: [2] } };
		const strategy = { kind: 'random-search' as const, nTrials: 1 };
		const operations = [
			createTrainingClient().train({ ...common, options, data: direct.data }).result,
			crossValidate({ ...common, options, data: cv.provider, folds: 3, scoring: 'accuracy' })
				.result,
			holdoutValidate({ ...common, options, data: holdout.provider, testRatio: 0.25 }).result,
			createTuner().search({
				...common,
				baseOptions: options,
				trainingData: tuner.data,
				validationData: trainingData([0, 1], [0, 1]),
				searchSpace,
				scoring: 'accuracy',
				strategy
			}).result,
			nestedCrossValidate({
				...common,
				baseOptions: options,
				data: nested.provider,
				outerFolds: 3,
				innerFolds: 2,
				searchSpace,
				scoring: 'accuracy',
				strategy
			}).result
		];
		for (const outcome of await Promise.allSettled(operations)) {
			expect(outcome.status).toBe('rejected');
			if (outcome.status === 'rejected')
				expect(outcome.reason).toMatchObject({
					code: 'invalid-request',
					message: 'classWeight contains unknown class label missing.'
				});
		}
		expect([
			direct.state.reads,
			cv.state.loads,
			holdout.state.loads,
			tuner.state.reads,
			nested.state.loads
		]).toEqual([0, 0, 0, 0, 0]);
	});

	it('validates every tree weight in tuning domains before fitting', async () => {
		for (const route of ['facade', 'direct', 'nested'] as const) {
			const { data, state } = spiedData(OVERLAP_X, OVERLAP_CODES);
			const { provider, state: providerState } = spiedProvider(OVERLAP_X, OVERLAP_CODES);
			const common = {
				classLabels: ['a', 'b'],
				searchSpace: {
					classWeight: {
						kind: 'categorical' as const,
						values: ['balanced', { missing: 2 }]
					}
				},
				scoring: 'accuracy' as const,
				strategy: { kind: 'random-search' as const, nTrials: 1 }
			};
			const result =
				route === 'facade'
					? createTuner().search({
							...common,
							algorithm: 'decision-tree-classifier',
							trainingData: data,
							validationData: trainingData([0, 1], [0, 1])
						}).result
					: route === 'direct'
						? createTrainingClient().train({
								...common,
								algorithm: 'hyperparameter-tuning',
								targetAlgorithm: 'decision-tree-classifier',
								trainingSampleCount: 10,
								validationSampleCount: 2,
								data
							}).result
						: nestedCrossValidate({
								...common,
								algorithm: 'decision-tree-classifier',
								data: provider,
								outerFolds: 3,
								innerFolds: 2
							}).result;
			const error = await rejection(result);
			expect(error).toMatchObject({
				code: 'invalid-request',
				message: 'classWeight contains unknown class label missing.'
			});
			expect(state.reads).toBe(0);
			expect(providerState.loads).toBe(0);
		}
	});

	it('accepts a tuning domain containing null, balanced and a declared tree class weight', async () => {
		const common = {
			classLabels: ['a', 'b'],
			searchSpace: {
				classWeight: { kind: 'categorical' as const, values: [null, 'balanced', { a: 2 }] }
			},
			scoring: 'accuracy' as const,
			strategy: { kind: 'random-search' as const, nTrials: 1, randomState: 1 }
		};
		const facade = createTuner().search({
			...common,
			algorithm: 'decision-tree-classifier',
			trainingData: trainingData(OVERLAP_X, OVERLAP_CODES),
			validationData: trainingData([0, 1], [0, 1])
		});
		const direct = createTrainingClient().train({
			...common,
			algorithm: 'hyperparameter-tuning',
			targetAlgorithm: 'decision-tree-classifier',
			trainingSampleCount: 10,
			validationSampleCount: 2,
			data: trainingData(OVERLAP_X, OVERLAP_CODES)
		});
		const nested = nestedCrossValidate({
			...common,
			algorithm: 'decision-tree-classifier',
			data: new ArrayDatasetProvider(
				12,
				1,
				1,
				new Float64Array(OVERLAP_X),
				new Float64Array(OVERLAP_CODES)
			),
			outerFolds: 3,
			innerFolds: 2
		});
		const results = await Promise.all([facade.result, direct.result, nested.result]);
		expect(results).toHaveLength(3);
	});

	const labelSets: readonly (readonly [ClassificationLabel, ClassificationLabel])[] = [
		[10, 2],
		['blue', 'red'],
		[true, false]
	];

	for (const [first, second] of labelSets) {
		it(`applies a weight keyed by the original ${typeof first} label in either request order`, async () => {
			const weight = { [String(first)]: 6 };
			const forward = await trainLogistic([first, second], OVERLAP_CODES, weight);
			const reversed = await trainLogistic([second, first], swapped(OVERLAP_CODES), weight);
			const plain = await trainLogistic([first, second], OVERLAP_CODES, undefined);
			const slope = (model: LogisticRegression) => Number(model.coef_!.get([0]));
			const intercept = (model: LogisticRegression) => Number(model.intercept_!.get([0]));
			// Reversing the axis mirrors the positive class, so the same weight yields the negated fit.
			expect(slope(reversed)).toBeCloseTo(-slope(forward), 6);
			expect(intercept(reversed)).toBeCloseTo(-intercept(forward), 6);
			// An unlisted class has weight one, and the listed class shifts the boundary.
			expect(Math.abs(intercept(forward) - intercept(plain))).toBeGreaterThan(1e-3);
			expect(forward.classes_).toEqual([first, second]);
			expect(reversed.classes_).toEqual([second, first]);
		});
	}

	it('applies own entries named constructor, toString and __proto__ after worker transport', async () => {
		const names = ['constructor', 'toString', '__proto__'] as const;
		for (const name of names) {
			const other = name === 'constructor' ? 'toString' : 'constructor';
			const record = Object.create(null) as Record<string, number>;
			Object.defineProperty(record, name, {
				value: 6,
				enumerable: true,
				configurable: true,
				writable: true
			});
			const plainRecord = JSON.parse(`{"${name}":6}`) as Record<string, number>;
			const nullPrototype = await trainLogistic([name, other], OVERLAP_CODES, record);
			const ordinary = await trainLogistic([name, other], OVERLAP_CODES, plainRecord);
			const mirrored = await trainLogistic(
				[other, name],
				swapped(OVERLAP_CODES),
				plainRecord
			);
			const plain = await trainLogistic([name, other], OVERLAP_CODES, undefined);
			const intercept = (model: LogisticRegression) => Number(model.intercept_!.get([0]));
			expect(intercept(nullPrototype)).toBeCloseTo(intercept(ordinary), 9);
			expect(intercept(mirrored)).toBeCloseTo(-intercept(ordinary), 6);
			expect(Math.abs(intercept(ordinary) - intercept(plain))).toBeGreaterThan(1e-3);
		}
		expect(ownClassWeight({}, 'constructor')).toBeUndefined();
		expect(ownClassWeight({ constructor: 3 } as Record<string, number>, 'constructor')).toBe(3);
	});

	it('applies a weight to the positive indicator of its multi-label output only', async () => {
		const features = [-2, -1, 1, 2, 0, 3];
		const targets = [1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 1];
		const train = async (classWeight: unknown) =>
			(
				await createTrainingClient().train({
					algorithm: 'logistic-regression',
					classLabels: ['left', 'right'],
					options: {
						multiLabel: true,
						solver: 'sgd',
						learningRate: 0.1,
						maxIter: 40,
						tol: 0,
						...(classWeight === undefined ? {} : { classWeight })
					} as never,
					data: {
						sampleCount: 6,
						featureCount: 1,
						targetCount: 2,
						batches: (async function* () {
							yield {
								rowCount: 6,
								features: new Float64Array(features),
								targets: new Float64Array(targets)
							};
						})()
					}
				}).result
			).model;
		const plain = await train(undefined);
		const weighted = await train({ left: 5 });
		const bias = (model: LogisticRegression, output: number) =>
			Number(model.intercept_!.get([output]));
		expect(Math.abs(bias(weighted, 0) - bias(plain, 0))).toBeGreaterThan(1e-3);
		expect(bias(weighted, 1)).toBeCloseTo(bias(plain, 1), 9);
	});

	it('accepts SVC weights for declared labels the fitting rows omit and applies the rest by label', async () => {
		const trainSvc = async (
			labels: readonly ClassificationLabel[],
			codes: number[],
			weight: unknown
		) =>
			(
				await createTrainingClient().train({
					algorithm: 'support-vector-classifier',
					classLabels: labels,
					options: {
						kernel: 'linear',
						C: 1,
						...(weight === undefined ? {} : { classWeight: weight })
					} as never,
					data: trainingData(OVERLAP_X, codes)
				}).result
			).model;
		const grid = Array.from({ length: 41 }, (_, i) => -4 + i * 0.25).map((x) => [x]);
		const labelsFor = (axis: readonly ClassificationLabel[], model: SVC) =>
			model.predict(grid).map(String);
		const weight = { false: 25 };
		const forward = await trainSvc([false, true], OVERLAP_CODES, weight);
		const reversed = await trainSvc([true, false], swapped(OVERLAP_CODES), weight);
		const plain = await trainSvc([false, true], OVERLAP_CODES, undefined);
		expect(labelsFor([false, true], reversed)).toEqual(labelsFor([false, true], forward));
		expect(labelsFor([false, true], forward)).not.toEqual(labelsFor([false, true], plain));
		// A declared class that never appears in the fitting rows is still a legal key.
		const withAbsent = await trainSvc(['a', 'b', 'c'], OVERLAP_CODES, { c: 3, a: 2 });
		expect(withAbsent.classes_).toEqual(['a', 'b']);
		for (const model of [forward, reversed, plain, withAbsent]) model.dispose();
	});

	it('applies SVC weights keyed by numeric labels and by own constructor, toString and __proto__ entries', async () => {
		const trainSvc = async (
			labels: readonly ClassificationLabel[],
			codes: number[],
			weight: unknown
		) => {
			const model = (
				await createTrainingClient().train({
					algorithm: 'support-vector-classifier',
					classLabels: labels,
					options: {
						kernel: 'linear',
						C: 1,
						...(weight === undefined ? {} : { classWeight: weight })
					} as never,
					data: trainingData(OVERLAP_X, codes)
				}).result
			).model;
			return model;
		};
		const grid = Array.from({ length: 41 }, (_, i) => -4 + i * 0.25).map((x) => [x]);
		const predictions = (model: SVC) => model.predict(grid).map(String);
		const models: SVC[] = [];
		const keep = (model: SVC) => (models.push(model), model);
		// Numeric label 10 is keyed by the string '10' and reversing the axis changes nothing.
		const numeric = keep(await trainSvc([10, 2], OVERLAP_CODES, { '10': 25 }));
		const numericReversed = keep(await trainSvc([2, 10], swapped(OVERLAP_CODES), { '10': 25 }));
		const numericPlain = keep(await trainSvc([10, 2], OVERLAP_CODES, undefined));
		expect(predictions(numericReversed)).toEqual(predictions(numeric));
		expect(predictions(numeric)).not.toEqual(predictions(numericPlain));
		for (const name of ['constructor', 'toString', '__proto__'] as const) {
			const other = name === 'constructor' ? 'toString' : 'constructor';
			const record = Object.create(null) as Record<string, number>;
			Object.defineProperty(record, name, {
				value: 25,
				enumerable: true,
				configurable: true,
				writable: true
			});
			const ordinary = JSON.parse(`{"${name}":25}`) as Record<string, number>;
			const viaNull = keep(await trainSvc([name, other], OVERLAP_CODES, record));
			const viaPlain = keep(await trainSvc([name, other], OVERLAP_CODES, ordinary));
			const mirrored = keep(await trainSvc([other, name], swapped(OVERLAP_CODES), ordinary));
			const plain = keep(await trainSvc([name, other], OVERLAP_CODES, undefined));
			expect([name, predictions(viaNull)]).toEqual([name, predictions(viaPlain)]);
			expect([name, predictions(mirrored)]).toEqual([name, predictions(viaPlain)]);
			expect([name, predictions(viaPlain)]).not.toEqual([name, predictions(plain)]);
		}
		for (const model of models) model.dispose();
	}, 30000);

	it('rejects a class-instance, custom-prototype or Map weight hidden in a tuning domain', async () => {
		class Weights {
			a = 2;
		}
		const custom = Object.create({ inherited: 1 }) as Record<string, number>;
		custom.a = 2;
		for (const hidden of [new Weights(), custom, new Map([['a', 2]])])
			for (const route of ['facade', 'direct'] as const) {
				const { data, state } = spiedData(OVERLAP_X, OVERLAP_CODES);
				const base = {
					classLabels: ['a', 'b'],
					searchSpace: {
						classWeight: { kind: 'categorical', values: [{ a: 2 }, hidden] }
					},
					baseOptions: { solver: 'sgd', maxIter: 2 },
					scoring: 'accuracy',
					strategy: { kind: 'random-search', nTrials: 1 }
				};
				const reason =
					route === 'facade'
						? await rejection(
								createTuner().search({
									...base,
									algorithm: 'logistic-regression',
									trainingData: data,
									validationData: trainingData([0, 1], [0, 1])
								} as never).result
							)
						: await rejection(
								createTrainingClient().train({
									...base,
									algorithm: 'hyperparameter-tuning',
									targetAlgorithm: 'logistic-regression',
									trainingSampleCount: 10,
									validationSampleCount: 2,
									data
								} as never).result
							);
				expect([route, reason]).toEqual([
					route,
					expect.objectContaining({ code: 'invalid-request' })
				]);
				expect(state.reads).toBe(0);
			}
	});

	it('rejects unsupported representations and weights with invalid-request before reading data', async () => {
		class Weights {
			a = 2;
		}
		const customPrototype = Object.create({ inherited: 1 }) as Record<string, number>;
		customPrototype.a = 2;
		const invalidWeights: readonly unknown[] = [
			[1, 2],
			new Map([['a', 2]]),
			new Weights(),
			customPrototype,
			{ unknown: 2 },
			{ a: 0 },
			{ a: -1 },
			{ a: Number.NaN },
			{ a: Number.POSITIVE_INFINITY },
			{ a: '2' }
		];
		for (const algorithm of ['logistic-regression', 'support-vector-classifier'] as const) {
			for (const classWeight of invalidWeights) {
				const { data, state } = spiedData(OVERLAP_X, OVERLAP_CODES);
				const error = await rejection(
					createTrainingClient().train({
						algorithm,
						classLabels: ['a', 'b'],
						options: { classWeight } as never,
						data
					} as TrainingRequest).result
				);
				expect(error).toMatchObject({ code: 'invalid-request' });
				expect(state.reads).toBe(0);
			}
		}
		// Empty records are legal: every class keeps weight one.
		const model = await trainLogistic(['a', 'b'], OVERLAP_CODES, {});
		expect(model.classes_).toEqual(['a', 'b']);
		// Models outside the two supported families still reject the option.
		const { data, state } = spiedData(OVERLAP_X, OVERLAP_CODES);
		const unsupported = await rejection(
			createTrainingClient().train({
				algorithm: 'gaussian-nb',
				classLabels: ['a', 'b'],
				options: { classWeight: { a: 2 } } as never,
				data
			} as TrainingRequest).result
		);
		expect(unsupported).toMatchObject({ code: 'invalid-request' });
		expect(state.reads).toBe(0);
	});

	it('rejects a stringification collision and an invalid prototype hidden in a tuning domain', async () => {
		const collision = await rejection(
			createTrainingClient().train({
				algorithm: 'logistic-regression',
				classLabels: [1, '1'],
				options: { classWeight: { '1': 2 } },
				data: trainingData(OVERLAP_X, OVERLAP_CODES)
			}).result
		);
		expect(collision).toMatchObject({ code: 'invalid-request' });
		expect(() => assertClassWeight({ '1': 2 }, [1, '1'])).toThrow('more than one');
		expect(() => assertClassWeight({ '1': 2 }, [1, 'one'])).not.toThrow();
		for (const route of ['facade', 'direct'] as const) {
			const { data, state } = spiedData(OVERLAP_X, OVERLAP_CODES);
			const searchSpace = {
				classWeight: {
					kind: 'categorical',
					values: [{ a: 2 }, new Map([['a', 2]])]
				}
			};
			const base = {
				classLabels: ['a', 'b'],
				searchSpace,
				baseOptions: { solver: 'sgd', maxIter: 2 },
				scoring: 'accuracy',
				strategy: { kind: 'random-search', nTrials: 1 }
			};
			const reason =
				route === 'facade'
					? await rejection(
							createTuner().search({
								...base,
								algorithm: 'logistic-regression',
								trainingData: data,
								validationData: trainingData([0, 1], [0, 1])
							} as never).result
						)
					: await rejection(
							createTrainingClient().train({
								...base,
								algorithm: 'hyperparameter-tuning',
								targetAlgorithm: 'logistic-regression',
								trainingSampleCount: 10,
								validationSampleCount: 2,
								data: trainingData(
									[...OVERLAP_X.slice(0, 10), 0, 1],
									[...OVERLAP_CODES.slice(0, 10), 0, 1]
								)
							} as never).result
						);
			expect(reason).toMatchObject({ code: 'invalid-request' });
			expect(state.reads).toBe(0);
		}
	});

	it('rejects weight keys outside a declared vocabulary in both CV APIs once labels are known', async () => {
		const fixed = await rejection(
			crossValidate({
				algorithm: 'logistic-regression',
				data: new ArrayDatasetProvider(
					12,
					1,
					1,
					new Float64Array(OVERLAP_X),
					new Float64Array(OVERLAP_CODES)
				),
				folds: 3,
				scoring: 'accuracy',
				classLabels: ['a', 'b'],
				options: { classWeight: { missing: 2 } }
			}).result
		);
		expect(fixed).toMatchObject({ code: 'invalid-request' });
		const { provider, state } = spiedProvider(OVERLAP_X, OVERLAP_CODES);
		const nested = await rejection(
			nestedCrossValidate({
				algorithm: 'logistic-regression',
				data: provider,
				outerFolds: 3,
				innerFolds: 2,
				classLabels: ['a', 'b'],
				searchSpace: { C: { kind: 'categorical', values: [1] } },
				baseOptions: { classWeight: new Map([['a', 2]]) as never },
				scoring: 'accuracy',
				strategy: { kind: 'random-search', nTrials: 1 }
			}).result
		);
		expect(nested).toMatchObject({ code: 'invalid-request' });
		expect(state.loads).toBe(0);
	});
});

describe('metadata-only class options in cross-validation', () => {
	const sparse = new Array<number>(2);
	sparse[0] = 0.5;
	const nestedBase = {
		outerFolds: 3,
		innerFolds: 2,
		scoring: 'accuracy' as const,
		strategy: { kind: 'random-search' as const, nTrials: 1 }
	};

	it('rejects a declared-axis unknown weight key or a sparse prior before any source read', async () => {
		for (const [algorithm, options] of [
			['logistic-regression', { classWeight: { missing: 2 } }],
			['support-vector-classifier', { classWeight: { missing: 2 } }],
			['gaussian-nb', { priors: sparse }],
			['multinomial-nb', { classPrior: sparse }],
			['bernoulli-nb', { classPrior: sparse }]
		] as const) {
			const fixedSource = spiedProvider(OVERLAP_X, OVERLAP_CODES);
			const fixed = await rejection(
				crossValidate({
					algorithm,
					data: fixedSource.provider,
					folds: 3,
					scoring: 'accuracy',
					classLabels: ['a', 'b'],
					options
				} as never).result
			);
			expect([algorithm, fixed]).toEqual([
				algorithm,
				expect.objectContaining({ code: 'invalid-request' })
			]);
			expect(fixedSource.state.loads).toBe(0);
			const nestedSource = spiedProvider(OVERLAP_X, OVERLAP_CODES);
			const run = nestedCrossValidate({
				...nestedBase,
				algorithm,
				data: nestedSource.provider,
				classLabels: ['a', 'b'],
				searchSpace: { tol: { kind: 'categorical', values: [1e-4] } },
				baseOptions: options
			} as never);
			const events: string[] = [];
			const reading = (async () => {
				for await (const event of run.events) events.push(event.type);
			})();
			const nested = await rejection(run.result);
			await reading;
			expect([algorithm, nested]).toEqual([
				algorithm,
				expect.objectContaining({ code: 'invalid-request' })
			]);
			expect(nestedSource.state.loads).toBe(0);
			expect(events).not.toContain('outer-fold-start');
		}
		// A declared-axis conflict hidden in a searched domain value is rejected as well.
		const hidden = spiedProvider(OVERLAP_X, OVERLAP_CODES);
		const domain = await rejection(
			nestedCrossValidate({
				...nestedBase,
				algorithm: 'logistic-regression',
				data: hidden.provider,
				classLabels: ['a', 'b'],
				searchSpace: { classWeight: { kind: 'categorical', values: [{ a: 2 }, { z: 2 }] } }
			} as never).result
		);
		expect(domain).toMatchObject({ code: 'invalid-request' });
		expect(hidden.state.loads).toBe(0);
	});

	it('checks every outer complement observed prior axis before the first outer search starts', async () => {
		// Two observed classes in every complement, so a three-value prior can never fit any fold.
		const { provider, state } = spiedProvider(OVERLAP_X, OVERLAP_CODES);
		const run = nestedCrossValidate({
			...nestedBase,
			algorithm: 'gaussian-nb',
			data: provider,
			classLabels: ['a', 'b'],
			searchSpace: {
				priors: {
					kind: 'categorical',
					values: [
						[0.5, 0.5],
						[0.2, 0.3, 0.5]
					]
				}
			},
			baseOptions: {}
		} as never);
		const events: string[] = [];
		const reading = (async () => {
			for await (const event of run.events) events.push(event.type);
		})();
		const error = await rejection(run.result);
		await reading;
		expect(error).toMatchObject({ code: 'invalid-request' });
		expect(String((error as Error).message)).toContain('outer fold 0');
		expect(state.loads).toBe(1);
		expect(events).not.toContain('outer-fold-start');
		expect(events).not.toContain('inner-progress');
	});

	it('rejects a non-array classLabels beside an embedded axis with invalid-request', async () => {
		const { provider, state } = spiedProvider(OVERLAP_X, OVERLAP_CODES, 1);
		for (const classLabels of ['AB', { length: 2 }, 7]) {
			const error = await rejection(
				nestedCrossValidate({
					...nestedBase,
					algorithm: 'pca-pipeline',
					pipelineEstimator: {
						algorithm: 'logistic-regression',
						classLabels: ['A', 'B'],
						options: {}
					},
					data: provider,
					classLabels,
					searchSpace: { 'pca.nComponents': { kind: 'categorical', values: [1] } }
				} as never).result
			);
			expect(error).toMatchObject({ code: 'invalid-request' });
		}
		expect(state.loads).toBe(0);
		expect(() => resolvePipelineClassAxis('AB' as never, ['A', 'B'])).toThrow('array');
	});
});

describe('Naive Bayes class axis and priors', () => {
	const mixed: ClassificationLabel[] = ['10', 2, true, '2', 10, false];
	const expected: ClassificationLabel[] = [false, true, 2, 10, '10', '2'];

	function rows(): { features: number[][]; codes: number[]; labels: ClassificationLabel[] } {
		const features: number[][] = [];
		const codes: number[] = [];
		const labels: ClassificationLabel[] = [];
		for (let code = 0; code < mixed.length; code += 1)
			for (let copy = 0; copy < 2; copy += 1) {
				features.push([code + copy * 0.25, (code * 3 + copy) % 4]);
				codes.push(code);
				labels.push(mixed[code]!);
			}
		return { features, codes, labels };
	}

	it('orders mixed and homogeneous observed labels identically on direct and worker fits', async () => {
		const { features, codes, labels } = rows();
		for (const [Model, algorithm] of [
			[GaussianNB, 'gaussian-nb'],
			[MultinomialNB, 'multinomial-nb'],
			[BernoulliNB, 'bernoulli-nb']
		] as const) {
			const direct = new Model().fitInternal(features, labels);
			const worker = (
				await createTrainingClient().train({
					algorithm,
					classLabels: mixed,
					data: trainingData(features.flat(), codes, 2)
				} as never).result
			).model as GaussianNB;
			expect(direct.classes_).toEqual(expected);
			expect(worker.classes_).toEqual(expected);
		}
		expect(new GaussianNB().fitInternal([[1], [2], [3], [4]], [10, 2, 10, 2]).classes_).toEqual(
			[2, 10]
		);
		expect(
			new GaussianNB().fitInternal([[1], [2], [3], [4]], ['a', 'B', 'a', 'B']).classes_
		).toEqual(['B', 'a']);
	});

	it('applies explicit priors on the observed axis without rescaling and orders [10, 2] as [2, 10]', async () => {
		const features = [0, 0.2, 0.4, 3, 3.2, 3.4];
		const codes = [0, 0, 0, 1, 1, 1];
		const fit = async (priors: number[]) =>
			(
				await createTrainingClient().train({
					algorithm: 'gaussian-nb',
					classLabels: [10, 2],
					options: { priors },
					data: trainingData(features, codes)
				}).result
			).model;
		const probabilities = await fit([0.8, 0.2]);
		expect(probabilities.classes_).toEqual([2, 10]);
		expect(Array.from(probabilities.classPrior_!.toArray() as number[])).toEqual([0.8, 0.2]);
		const unscaled = await fit([2, 8]);
		expect(Array.from(unscaled.classPrior_!.toArray() as number[])).toEqual([2, 8]);
		// An unlisted extreme prior makes the first sorted class win at an ambiguous point.
		const biased = await fit([0.999999, 0.000001]);
		expect(biased.predict([[1.7]])).toEqual([2]);
		const flipped = await fit([0.000001, 0.999999]);
		expect(flipped.predict([[1.7]])).toEqual([10]);
	});

	it('applies [2, 8] unrescaled in observed order for all three Naive Bayes estimators', async () => {
		const features = [0, 1, 2, 5, 6, 7];
		const codes = [0, 0, 0, 1, 1, 1];
		for (const [algorithm, key] of [
			['gaussian-nb', 'priors'],
			['multinomial-nb', 'classPrior'],
			['bernoulli-nb', 'classPrior']
		] as const) {
			const model = (
				await createTrainingClient().train({
					algorithm,
					classLabels: [10, 2],
					options: { [key]: [2, 8] },
					data: trainingData(features, codes)
				} as never).result
			).model as GaussianNB | MultinomialNB | BernoulliNB;
			// Declared order is [10, 2]; the observed axis is [2, 10], so 2 belongs to class 2.
			expect([algorithm, model.classes_]).toEqual([algorithm, [2, 10]]);
			if (model instanceof GaussianNB)
				expect(Array.from(model.classPrior_!.toArray() as number[])).toEqual([2, 8]);
			else {
				const logs = (model.toJSON() as { classLogPrior: number[] }).classLogPrior;
				expect(logs[0]).toBeCloseTo(Math.log(2), 9);
				expect(logs[1]).toBeCloseTo(Math.log(8), 9);
			}
		}
	});

	it('rejects malformed, sparse, negative, non-finite and wrong-length priors before fitting', async () => {
		const sparse = new Array<number>(2);
		sparse[0] = 0.5;
		const invalidPriors: readonly unknown[] = [
			[0.5, Number.NaN],
			[0.5, -0.1],
			[0.5, Number.POSITIVE_INFINITY],
			['0.5', 0.5],
			sparse,
			[1],
			[0.2, 0.3, 0.5],
			{ 0: 0.5, 1: 0.5, length: 2 }
		];
		for (const [algorithm, key] of [
			['gaussian-nb', 'priors'],
			['multinomial-nb', 'classPrior'],
			['bernoulli-nb', 'classPrior']
		] as const)
			for (const value of invalidPriors) {
				const error = await rejection(
					createTrainingClient().train({
						algorithm,
						classLabels: ['a', 'b'],
						options: { [key]: value },
						data: trainingData([0, 1, 2, 3], [0, 1, 0, 1])
					} as never).result
				);
				expect(error).toMatchObject({ code: 'invalid-request' });
			}
		expect(() => assertPriors([0.5, 0.5], 'priors')).not.toThrow();
		expect(() =>
			assertObservedPriors(
				'gaussian-nb',
				{ priors: [0.5, 0.5] },
				['a', 'b', 'c'],
				[0, 2],
				'fold'
			)
		).not.toThrow();
		expect(() =>
			assertObservedPriors(
				'gaussian-nb',
				{ priors: [0.5, 0.5] },
				['a', 'b', 'c'],
				[0, 1, 2],
				'fold'
			)
		).toThrow('observed classes');
		expect(observedClassAxis([10, 2, '2'], [0, 1, 2, 2])).toEqual([2, 10, '2']);
	});

	it('rejects a per-fold priors mismatch in a PCA pipeline search before any candidate runs', async () => {
		// Fold 0 holds out every class-2 row, so its training complement observes two classes.
		const targets = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2];
		const features = targets.flatMap((code, row) => [
			code * 3 + (row % 3) * 0.2,
			code + (row % 2) * 0.3
		]);
		const assignments = Uint32Array.from(targets, (code, row) =>
			code === 2 || row % 2 === 0 ? 0 : 1
		);
		const cases = [
			[
				{ priors: [1 / 3, 1 / 3, 1 / 3] },
				'priors must contain one value for each of the 2 observed classes'
			],
			[
				{ classPrior: { a: 0, b: 0, c: 1 } },
				'classPrior must contain at least one positive value for the observed classes'
			],
			[{ classPrior: { a: 1, c: 1 } }, 'classPrior has no entry for class label "b"']
		] as const;
		for (const [options, message] of cases) {
			const run = createTuner().search({
				algorithm: 'pca-pipeline',
				pipelineEstimator: {
					algorithm: 'gaussian-nb',
					classLabels: ['a', 'b', 'c'],
					options
				},
				trainingData: trainingData(features, targets, 2),
				innerFoldAssignments: assignments,
				innerFoldCount: 2,
				searchSpace: { 'pca.nComponents': { kind: 'categorical', values: [1] } },
				scoring: 'accuracy',
				strategy: { kind: 'random-search', nTrials: 1 }
			});
			const events: string[] = [];
			const reading = (async () => {
				for await (const event of run.events) events.push(event.type);
			})();
			expect(await rejection(run.result)).toMatchObject({
				code: 'invalid-request',
				message: `${message} in the training complement of inner fold 0.`
			});
			await reading;
			expect(events).not.toContain('tuning-progress');
		}
	});

	it('searches array and record prior domains and applies Gaussian primary precedence', async () => {
		const common = {
			classLabels: ['a', 'b'],
			scoring: 'accuracy' as const,
			strategy: { kind: 'random-search' as const, nTrials: 2, randomState: 1 }
		};
		const data = () => ({
			trainingData: trainingData([0, 1, 0, 1, 1, 0, 1, 0], [0, 0, 1, 1], 2),
			validationData: trainingData([1, 0, 0, 1], [0, 1], 2)
		});
		const search = createTuner().search({
			...common,
			...data(),
			algorithm: 'multinomial-nb',
			searchSpace: {
				classPrior: { kind: 'categorical', values: [{ a: 0.5, b: 0.5 }, [0.9, 0.1]] }
			}
		});
		const result = await search.result;
		expect(result.bestModel).toBeInstanceOf(MultinomialNB);
		const gaussian = await createTuner().search({
			...common,
			...data(),
			algorithm: 'gaussian-nb',
			searchSpace: {
				classPrior: { kind: 'categorical', values: [{ a: 0.25, b: 0.75 }] },
				priors: { kind: 'categorical', values: [{ a: 0.8, b: 0.2 }] }
			}
		}).result;
		expect(gaussian.bestModel.classPrior_!.toArray()).toEqual([0.25, 0.75]);
	});

	it('rejects unknown label keys in each tuning prior domain before a trial', async () => {
		for (const [algorithm, key] of [
			['multinomial-nb', 'classPrior'],
			['gaussian-nb', 'classPrior'],
			['gaussian-nb', 'priors']
		] as const) {
			const { data, state } = spiedData(
				OVERLAP_X.map((value) => value + 6),
				OVERLAP_CODES
			);
			const run = createTuner().search({
				algorithm,
				trainingData: data,
				validationData: trainingData([1, 8], [0, 1]),
				classLabels: ['a', 'b'],
				searchSpace: { [key]: { kind: 'categorical', values: [{ z: 1 }] } },
				scoring: 'accuracy',
				strategy: { kind: 'random-search', nTrials: 1 }
			});
			const events: string[] = [];
			const reading = (async () => {
				for await (const event of run.events) events.push(event.type);
			})();
			expect(await rejection(run.result)).toMatchObject({
				code: 'invalid-request',
				message: `${key} key "z" does not match a class label.`
			});
			await reading;
			expect(events).not.toContain('tuning-progress');
			expect(state.reads).toBe(0);
		}
	});

	it('restores a stored class axis and its predictions without reordering', () => {
		const fitted = new GaussianNB().fitInternal([[0], [0.2], [3], [3.2]], ['b', 'b', 'a', 'a']);
		const state = fitted.toJSON();
		// A legacy axis may order labels differently from the portable comparator.
		const legacy = {
			...state,
			classes: [...(state.classes as ClassificationLabel[])].reverse(),
			theta: [...(state.theta as number[][])].reverse(),
			variance: [...(state.variance as number[][])].reverse(),
			classPriors: [...(state.classPriors as number[])].reverse()
		};
		const restored = GaussianNB.fromJSON(legacy);
		expect(restored.classes_).toEqual(['b', 'a']);
		expect(restored.predict([[0.1], [3.1]])).toEqual(fitted.predict([[0.1], [3.1]]));
	});
});

describe('binary logistic cutoff identity', () => {
	it('uses classes_[1] at equality for a reversed axis, through the worker and after hydration', async () => {
		// Identical features with balanced classes leave the weight at zero, so p is exactly 0.5.
		const run = createTrainingClient().train({
			algorithm: 'logistic-regression',
			classLabels: ['b', 'a'],
			options: { solver: 'sgd', maxIter: 5, tol: 0, learningRate: 0.1, threshold: 0.5 },
			data: trainingData([1, 1, 1, 1], [0, 1, 0, 1])
		});
		const model = (await run.result).model;
		expect(Number(model.predictProbability([[1]]).get([0]))).toBe(0.5);
		expect(model.predict([[1]])).toEqual(['a']);
		const restored = LogisticRegression.fromJSON(model.toJSON());
		expect(restored.predict([[1]])).toEqual(['a']);
		const hydrated = await hydrateTrainingResult(
			{
				algorithm: 'logistic-regression',
				classLabels: ['b', 'a'],
				options: { threshold: 0.5 },
				data: trainingData([1], [0])
			} as TrainingRequest as never,
			{
				algorithm: 'logistic-regression',
				coefficients: { data: new Float64Array([0]), shape: [1] },
				intercept: 0,
				history: [],
				iterations: 0
			} as never
		);
		expect((hydrated as LogisticRegression).predict([[3]])).toEqual(['a']);
	});

	it('keeps an explicitly chosen first-label automatic cutoff and old zero-weight state', async () => {
		const features = [0, 0.5, 1, 1.5, 4, 4.5, 5, 5.5];
		const codes = [0, 0, 0, 0, 1, 1, 1, 1];
		const result = await createTuner().search({
			algorithm: 'logistic-regression',
			trainingData: trainingData(features, codes),
			validationData: trainingData([0.25, 5.25], [0, 1]),
			classLabels: ['B', 'A'],
			searchSpace: { learningRate: { kind: 'categorical', values: [0.05] } },
			baseOptions: { solver: 'sgd', maxIter: 80, tol: 0 },
			scoring: 'accuracy',
			thresholdTuning: { positiveLabel: 'B' },
			strategy: { kind: 'random-search', nTrials: 1, randomState: 3 }
		}).result;
		expect(result.decisionThresholdPositiveLabel).toBe('B');
		const legacy = LogisticRegression.fromJSON({
			params: { classWeight: { '0': 0, '1': 1 } },
			classes: [0, 1],
			weights: [1],
			bias: 0,
			biases: [0]
		});
		expect(legacy.classWeight).toEqual({ '0': 0, '1': 1 });
		expect(legacy.predict([[2]])).toEqual([1]);
	});
});

describe('PCA classifier axis', () => {
	const features = [0, 0, 0.5, 0.5, 1, 1, 1.5, 1.5, 4, 4, 4.5, 4.5, 5, 5, 5.5, 5.5];
	const validationFeatures = [0.25, 0.25, 5.25, 5.25];
	// Codes are expressed against the given axis so that the same names stay with the same rows.
	function codesFor(axis: readonly ClassificationLabel[]): number[] {
		return ['A', 'A', 'A', 'A', 'B', 'B', 'B', 'B'].map((label) => axis.indexOf(label));
	}
	const names = (axis: readonly ClassificationLabel[]) => [axis.indexOf('A'), axis.indexOf('B')];

	function facadeRun(options: {
		outer?: ClassificationLabel[];
		embedded?: ClassificationLabel[];
		axis: ClassificationLabel[];
		positive?: ClassificationLabel;
		spy?: ReturnType<typeof spiedData>;
	}) {
		const [a, b] = names(options.axis);
		return createTuner().search({
			algorithm: 'pca-pipeline',
			pipelineEstimator: {
				algorithm: 'logistic-regression',
				options: { solver: 'sgd', learningRate: 0.1, maxIter: 120, tol: 0 },
				...(options.embedded ? { classLabels: options.embedded } : {})
			},
			trainingData: options.spy?.data ?? trainingData(features, codesFor(options.axis), 2),
			validationData: trainingData(validationFeatures, [a!, b!], 2),
			...(options.outer ? { classLabels: options.outer } : {}),
			searchSpace: { 'pca.nComponents': { kind: 'categorical', values: [1] } },
			scoring: 'accuracy',
			thresholdTuning:
				options.positive === undefined ? {} : { positiveLabel: options.positive },
			strategy: { kind: 'random-search', nTrials: 1, randomState: 1 }
		});
	}

	it('rejects conflicting outer and embedded declarations before reading any source', async () => {
		const spy = spiedData(features, codesFor(['A', 'B']), 2);
		const facade = await rejection(
			facadeRun({ outer: ['A', 'B'], embedded: ['B', 'A'], axis: ['A', 'B'], spy }).result
		);
		expect(facade).toMatchObject({ code: 'invalid-request' });
		expect(spy.state.reads).toBe(0);
		for (const embedded of [['A'], ['A', 'B', 'C'], ['A', 1 as ClassificationLabel]]) {
			const mismatch = await rejection(
				facadeRun({ outer: ['A', 'B'], embedded, axis: ['A', 'B'] }).result
			);
			expect(mismatch).toMatchObject({ code: 'invalid-request' });
		}
		const direct = spiedData(features, codesFor(['A', 'B']), 2);
		const reason = await rejection(
			createTrainingClient().train({
				algorithm: 'hyperparameter-tuning',
				targetAlgorithm: 'pca-pipeline',
				pipelineEstimator: {
					algorithm: 'logistic-regression',
					classLabels: ['B', 'A'],
					options: {}
				},
				trainingSampleCount: 8,
				validationSampleCount: 0,
				classLabels: ['A', 'B'],
				searchSpace: { 'pca.nComponents': { kind: 'categorical', values: [1] } },
				scoring: 'accuracy',
				strategy: { kind: 'random-search', nTrials: 1 },
				data: direct.data
			} as never).result
		);
		expect(reason).toMatchObject({ code: 'invalid-request' });
		expect(direct.state.reads).toBe(0);
		const { provider, state } = spiedProvider(features, codesFor(['A', 'B']), 2);
		const nested = await rejection(
			nestedCrossValidate({
				algorithm: 'pca-pipeline',
				pipelineEstimator: {
					algorithm: 'logistic-regression',
					classLabels: ['B', 'A'],
					options: {}
				},
				data: provider,
				outerFolds: 2,
				innerFolds: 2,
				classLabels: ['A', 'B'],
				searchSpace: { 'pca.nComponents': { kind: 'categorical', values: [1] } },
				scoring: 'accuracy',
				strategy: { kind: 'random-search', nTrials: 1 }
			}).result
		);
		expect(nested).toMatchObject({ code: 'invalid-request' });
		expect(state.loads).toBe(0);
		expect(() => resolvePipelineClassAxis(['A', 'B'], ['A', 'B'])).not.toThrow();
	});

	it('selects and hydrates the same positive label, score and predictions for every declaration style', async () => {
		const reversed: ClassificationLabel[] = ['B', 'A'];
		const outcomes = [] as {
			positive: unknown;
			score: number;
			predicted: unknown[];
			weights: number[];
		}[];
		for (const declaration of [
			{ outer: reversed, embedded: reversed },
			{ outer: reversed },
			{ embedded: reversed }
		]) {
			const result = await facadeRun({ ...declaration, axis: reversed }).result;
			const pipeline = result.bestModel;
			expect(pipeline).toBeInstanceOf(PCAPipeline);
			outcomes.push({
				positive: result.decisionThresholdPositiveLabel,
				score: result.bestScore,
				predicted: pipeline.predict([
					[0.1, 0.1],
					[5.4, 5.4]
				]),
				weights: Array.from(
					(pipeline.estimator as LogisticRegression).coef_!.toArray() as number[]
				)
			});
			expect((pipeline.estimator as LogisticRegression).classes_).toEqual(reversed);
		}
		for (const outcome of outcomes) {
			// The second label of the resolved axis is the default positive label.
			expect(outcome.positive).toBe('A');
			expect(outcome.predicted).toEqual(['A', 'B']);
			expect(outcome.score).toBe(1);
			expect(outcome.weights[0]).toBeCloseTo(outcomes[0]!.weights[0]!, 9);
		}
		// A forward declaration agrees on predictions by name, with the positive label flipped.
		const forward = await facadeRun({ outer: ['A', 'B'], axis: ['A', 'B'] }).result;
		expect(forward.decisionThresholdPositiveLabel).toBe('B');
		expect(
			forward.bestModel.predict([
				[0.1, 0.1],
				[5.4, 5.4]
			])
		).toEqual(['A', 'B']);
		const explicit = await facadeRun({ outer: reversed, axis: reversed, positive: 'B' }).result;
		expect(explicit.decisionThresholdPositiveLabel).toBe('B');
	});

	it('keeps the existing failure when both declarations are omitted for binary threshold tuning', async () => {
		const reason = await rejection(
			facadeRun({ axis: ['A', 'B'] }).result.then(() => undefined)
		);
		expect(reason).toMatchObject({ code: 'invalid-request' });
	});

	it('resolves a one-sided axis in nested CV and keeps the inferred integer axis otherwise', async () => {
		const rowsFeatures = new Float64Array(
			Array.from({ length: 24 }, (_, row) => [
				row < 12 ? row * 0.2 : 4 + (row - 12) * 0.2,
				0
			]).flat()
		);
		const base = {
			algorithm: 'pca-pipeline' as const,
			features: rowsFeatures,
			sampleCount: 24,
			featureCount: 2,
			targetCount: 1,
			outerFolds: 2,
			innerFolds: 2,
			searchSpace: { 'pca.nComponents': { kind: 'categorical' as const, values: [1] } },
			scoring: 'accuracy' as const,
			includeMetrics: true,
			strategy: { kind: 'random-search' as const, nTrials: 1, randomState: 2 },
			randomState: 4
		};
		const codes = (axis: readonly ClassificationLabel[]) =>
			new Float64Array(
				Array.from({ length: 24 }, (_, row) => axis.indexOf(row < 12 ? 'A' : 'B'))
			);
		const reversed: ClassificationLabel[] = ['B', 'A'];
		const outer = await nestedCrossValidate({
			...base,
			targets: codes(reversed),
			classLabels: reversed,
			pipelineEstimator: {
				algorithm: 'logistic-regression',
				options: { solver: 'sgd', maxIter: 60 }
			}
		}).result;
		const embedded = await nestedCrossValidate({
			...base,
			targets: codes(reversed),
			pipelineEstimator: {
				algorithm: 'logistic-regression',
				classLabels: reversed,
				options: { solver: 'sgd', maxIter: 60 }
			}
		}).result;
		if (outer.metrics?.task !== 'binary' || embedded.metrics?.task !== 'binary')
			throw new Error('Expected binary metrics.');
		expect(outer.metrics.positiveLabel).toBe('A');
		expect(embedded.metrics.positiveLabel).toBe('A');
		const inferred = await nestedCrossValidate({
			...base,
			targets: new Float64Array(Array.from({ length: 24 }, (_, row) => (row < 12 ? 0 : 1))),
			pipelineEstimator: {
				algorithm: 'logistic-regression',
				options: { solver: 'sgd', maxIter: 60 }
			}
		}).result;
		if (inferred.metrics?.task !== 'binary') throw new Error('Expected binary metrics.');
		expect(inferred.metrics.positiveLabel).toBe(1);
	});
	describe('conflicting axes with valid holdouts and enabled preprocessing', () => {
		const rows = Array.from({ length: 10 }, (_, row) => [row * 0.5, (row % 3) * 0.25]);
		const labels = (axis: readonly ClassificationLabel[]) =>
			Array.from({ length: 10 }, (_, row) => (row % 2 === 0 ? 0 : 1)).map((code) =>
				axis.length > code ? code : 0
			);
		const pairs: readonly (readonly [ClassificationLabel[], ClassificationLabel[]])[] = [
			[
				[1, 2],
				['1', '2']
			],
			[
				['A', 'B'],
				['B', 'A']
			],
			[
				['1', '2'],
				[1, 2]
			]
		];

		for (const [outer, embedded] of pairs)
			for (const preprocessing of [false, true])
				it(`rejects outer ${JSON.stringify(outer)} against embedded ${JSON.stringify(embedded)} ${preprocessing ? 'with' : 'without'} preprocessing`, async () => {
					const columns = [
						{ name: 'x', kind: 'numeric' as const },
						{ name: 'y', kind: 'numeric' as const }
					];
					const code = labels(outer);
					const make = () => rawSource(rows, columns, code);
					const estimator = {
						algorithm: 'logistic-regression' as const,
						classLabels: embedded,
						options: {}
					};
					const common = {
						classLabels: outer,
						searchSpace: { 'pca.nComponents': { kind: 'categorical', values: [1] } },
						scoring: 'accuracy',
						strategy: { kind: 'random-search', nTrials: 1 }
					};
					const outcomes: unknown[] = [];
					const sources: number[] = [];
					const facadeTraining = make();
					const facadeHoldout = make();
					outcomes.push(
						await rejection(
							createTuner().search({
								...common,
								algorithm: 'pca-pipeline',
								pipelineEstimator: estimator,
								trainingData: facadeTraining.make(),
								validationData: facadeHoldout.make(),
								...(preprocessing ? { preprocessing: { columns } } : {})
							} as never).result
						)
					);
					sources.push(facadeTraining.reads.count + facadeHoldout.reads.count);
					const direct = make();
					outcomes.push(
						await rejection(
							createTrainingClient().train({
								...common,
								algorithm: 'hyperparameter-tuning',
								targetAlgorithm: 'pca-pipeline',
								pipelineEstimator: estimator,
								trainingSampleCount: 8,
								validationSampleCount: 2,
								data: direct.make('provider'),
								...(preprocessing
									? { preprocessing: { columns: direct.columns } }
									: {})
							} as never).result
						)
					);
					sources.push(direct.reads.count);
					const nested = make();
					outcomes.push(
						await rejection(
							nestedCrossValidate({
								...common,
								algorithm: 'pca-pipeline',
								pipelineEstimator: estimator,
								data: nested.make('provider'),
								outerFolds: 2,
								innerFolds: 2,
								...(preprocessing
									? { preprocessing: { columns: nested.columns } }
									: {})
							} as never).result
						)
					);
					sources.push(nested.reads.count);
					for (const error of outcomes) {
						expect(error).toMatchObject({ code: 'invalid-request' });
						expect(String((error as Error).message)).toContain('classLabels conflict');
					}
					expect(sources).toEqual([0, 0, 0]);
				});
	});
});
