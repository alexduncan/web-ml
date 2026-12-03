import 'fake-indexeddb/auto';
import { afterEach, describe, expect, spyOn, test } from 'bun:test';
import { fakeLockManager } from '../../test/training-harness';
import { LogisticRegression } from '../models/linear';
import { PCAPipeline } from '../models/dimensionality-reduction';
import { MultinomialNB } from '../models/bayesian';
import { rawSource, referenceEncoding } from '../../test/tabular-fixtures';
import { createTrainingClient } from './training-client';
import { createTrainingEngine } from './training-engine';
import { crossValidate } from './cross-validate';
import { nestedCrossValidate } from './cross-validation';
import { holdoutValidate } from './holdout-validate';
import { createTuner } from './TuningClient';
import type { DatasetProvider } from './types';
import { hydrateTrainingResult } from './hydrate';
import { TrainingStateCache } from './TrainingStateCache';
import { attachTrainingClient } from './training-orchestrator-runtime';
import type { TrainingOrchestratorEndpoint } from './training-orchestrator-runtime';
import { ORCHESTRATOR_PROTOCOL_VERSION } from './orchestrator-protocol';
import { FittedTabularPreprocessor, type TabularRows } from './tabular-preprocessing';
import type { TrainingRequest, TrainingData } from './types';

const columns = [
	{ name: 'age', kind: 'numeric' as const },
	{
		name: 'colour',
		kind: 'categorical' as const,
		// Shuffled order, an unused entry and a category only held-out rows use.
		categories: ['green', 'unused', 'blue', 'red', 'purple']
	}
];
const rows: TabularRows = [
	[21, 'blue'],
	[35, 'red'],
	[null, 'blue'],
	[48, 'green'],
	[52, 'red'],
	[29, null],
	[44, 'green'],
	[61, 'red'],
	[33, 'blue'],
	[57, 'green'],
	[26, 'blue'],
	[40, 'red']
];
const targets = [0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1];
const options = { solver: 'adam' as const, maxIter: 150, tol: 0 };

function dense(matrix: number[][], labels: number[]): TrainingData {
	return {
		sampleCount: matrix.length,
		featureCount: matrix[0]!.length,
		targetCount: 1,
		batches: (async function* () {
			yield {
				rowCount: matrix.length,
				features: Float64Array.from(matrix.flat()),
				targets: Float64Array.from(labels)
			};
		})()
	};
}

function coefficients(model: LogisticRegression): number[] {
	return [...(model.coef_!.toArray() as number[]), Number(model.intercept_!.get([0]))];
}

function codeOf(error: unknown): unknown {
	return (error as { code?: unknown }).code;
}

async function rejection(promise: Promise<unknown>): Promise<unknown> {
	const [outcome] = await Promise.allSettled([promise]);
	if (outcome.status === 'fulfilled') throw new Error('Expected a rejection.');
	return outcome.reason;
}

afterEach(() => {
	Object.defineProperty(globalThis, 'crossOriginIsolated', {
		value: true,
		configurable: true,
		writable: true
	});
});

describe('ordinary training with tabular preprocessing', () => {
	const reference = referenceEncoding(rows, rows, columns);

	test('resolves ordinal tree source columns after datetime and grouped one-hot outputs', async () => {
		const schema = [
			{ name: 'when', kind: 'datetime' as const },
			{ name: 'colour', kind: 'categorical' as const },
			{ name: 'size', kind: 'categorical' as const }
		];
		const values: TabularRows = targets.map((_, i) => [
			1704067200000,
			i < 6 ? 'blue' : 'red',
			i % 2 ? 'S' : 'L'
		]);
		const source = rawSource(
			values,
			schema,
			targets.map((_, i) => i % 2)
		);
		const preprocessing = {
			columns: source.columns,
			columnOptions: {
				colour: {
					kind: 'categorical' as const,
					encoding: { kind: 'one-hot' as const, maxCategories: 2 }
				},
				size: {
					kind: 'categorical' as const,
					encoding: { kind: 'ordinal' as const, order: ['S', 'L'], unknownValue: -1 },
					missingIndicator: true
				}
			}
		};
		const result = await createTrainingClient().train({
			algorithm: 'decision-tree-classifier',
			classLabels: [0, 1],
			data: source.make(),
			preprocessing,
			options: { categoricalFeatures: { sourceColumns: ['size'] } }
		}).result;
		const index = result.outputColumns!.findIndex(
			(column) => column.source === 'size' && column.role === 'value'
		);
		expect(index).toBeGreaterThan(1);
		expect(Array.from(result.model.categoricalFeatures_)).toEqual([index]);
		expect(result.model.tree_.categorical[0]).toBe(1);
		const unknown = result.preprocessor!.transform([[1704067200000, 'blue', 'unseen']]);
		const nonmember = result.preprocessor!.transform([[1704067200000, 'blue', 'S']]);
		const unknownData = Array.from(unknown.data);
		const otherData = Array.from(nonmember.data);
		otherData[index] = 42;
		expect(result.model.apply([unknownData])).toEqual(result.model.apply([otherData]));
		expect(unknownData[index]).toBe(-1);
		const strictPreprocessing = {
			...preprocessing,
			columnOptions: {
				...preprocessing.columnOptions,
				size: {
					kind: 'categorical' as const,
					encoding: { kind: 'ordinal' as const, order: ['S', 'L'] }
				}
			}
		};
		const strict = await createTrainingClient().train({
			algorithm: 'decision-tree-classifier',
			classLabels: [0, 1],
			data: source.make(),
			preprocessing: strictPreprocessing,
			options: { categoricalFeatures: { sourceColumns: ['size'] } }
		}).result;
		expect(() => strict.preprocessor!.transform([[1704067200000, 'blue', 'unseen']])).toThrow();
	});

	test('resolves the fitted ordinal output across folds, holdout and tuning', async () => {
		const schema = [
			{ name: 'when', kind: 'datetime' as const },
			{ name: 'colour', kind: 'categorical' as const },
			{ name: 'size', kind: 'categorical' as const }
		];
		const labels = Array.from({ length: 24 }, (_, i) => i % 2);
		const cells: TabularRows = labels.map((_, i) => [
			1704067200000 + i * 86400000,
			i === 7 ? 'rare' : i % 2 ? 'blue' : 'red',
			i % 2 ? 'S' : 'L'
		]);
		const source = rawSource(cells, schema, labels);
		const preprocessing = {
			columns: source.columns,
			columnOptions: {
				colour: {
					kind: 'categorical' as const,
					encoding: { kind: 'one-hot' as const, minFrequency: 2 }
				},
				size: {
					kind: 'categorical' as const,
					encoding: { kind: 'ordinal' as const, order: ['S', 'L'], unknownValue: -1 }
				}
			}
		};
		const options = { categoricalFeatures: { sourceColumns: ['size'] } };
		const check = (
			model: { categoricalFeatures_: Uint32Array },
			columns: readonly { source: string; role: string }[]
		) => {
			const index = columns.findIndex(
				(column) => column.source === 'size' && column.role === 'value'
			);
			expect(Array.from(model.categoricalFeatures_)).toEqual([index]);
		};
		let seen = 0;
		const foldIndices: number[] = [];
		const fixed = await crossValidate(
			{
				algorithm: 'decision-tree-classifier',
				data: source.make('provider') as DatasetProvider,
				folds: 3,
				scoring: 'accuracy',
				classLabels: [0, 1],
				options,
				preprocessing,
				refit: true,
				randomState: 5
			},
			{
				onModel: (model, context) => {
					check(model, context.preprocessing!.outputColumns);
					if (context.kind === 'fold') foldIndices.push(model.categoricalFeatures_[0]!);
					seen++;
				}
			}
		).result;
		expect(seen).toBe(4);
		expect(new Set(foldIndices).size).toBeGreaterThan(1);
		check(fixed.refit!.model, fixed.refit!.outputColumns!);
		const holdout = await holdoutValidate({
			algorithm: 'decision-tree-classifier',
			data: source.make('provider') as DatasetProvider,
			testRatio: 0.25,
			classLabels: [0, 1],
			options,
			preprocessing,
			returnFit: true,
			randomState: 5
		}).result;
		check(holdout.fit!.model, holdout.fit!.outputColumns!);
		const tuning = {
			algorithm: 'decision-tree-classifier' as const,
			searchSpace: { maxDepth: { kind: 'categorical' as const, values: [2] } },
			baseOptions: options,
			classLabels: [0, 1],
			scoring: 'accuracy' as const,
			strategy: { kind: 'random-search' as const, nTrials: 1 },
			preprocessing
		};
		const nested = await nestedCrossValidate(
			{
				...tuning,
				data: source.make('provider') as DatasetProvider,
				outerFolds: 3,
				innerFolds: 2,
				randomState: 5,
				refit: true
			},
			{
				onModel: (model, context) => {
					check(model, context.preprocessing!.outputColumns);
				}
			}
		).result;
		check(nested.refit!.model, nested.refit!.outputColumns!);
		const held = rawSource(cells.slice(0, 6), schema, labels.slice(0, 6));
		const tuned = await createTuner().search({
			...tuning,
			trainingData: source.make() as TrainingData,
			validationData: held.make() as TrainingData
		}).result;
		check(tuned.bestModel, tuned.outputColumns!);
		const inner = await createTuner().search({
			...tuning,
			trainingData: source.make() as TrainingData,
			innerFoldAssignments: Uint32Array.from(labels, (_, i) => i % 3),
			innerFoldCount: 3
		}).result;
		check(inner.bestModel, inner.outputColumns!);
	}, 30000);

	test('rejects invalid tree source columns before reading data', async () => {
		const schema = [
			{ name: 'numeric', kind: 'numeric' as const },
			{ name: 'cat', kind: 'categorical' as const }
		];
		const samples: TabularRows = [
			[1, 'a'],
			[2, 'b'],
			[3, 'a'],
			[4, 'b']
		];
		for (const variant of [
			'missing',
			'numeric',
			'onehot',
			'scaled',
			'large',
			'unknown0',
			'unknown3',
			'unknown255',
			'no-preprocessing'
		] as const) {
			const source = rawSource(samples, schema, [0, 1, 0, 1]);
			const name =
				variant === 'missing' ? 'missing' : variant === 'numeric' ? 'numeric' : 'cat';
			const order =
				variant === 'large' ? Array.from({ length: 257 }, (_, i) => String(i)) : ['a', 'b'];
			const unknownValue =
				variant === 'unknown0'
					? 0
					: variant === 'unknown3'
						? 3
						: variant === 'unknown255'
							? 255
							: -1;
			const preprocessing = {
				columns: source.columns,
				columnOptions: {
					cat: {
						kind: 'categorical' as const,
						scaling: variant === 'scaled' ? ('standard' as const) : ('none' as const),
						encoding:
							variant === 'onehot'
								? { kind: 'one-hot' as const }
								: { kind: 'ordinal' as const, order, unknownValue }
					}
				}
			};
			const error = await rejection(
				createTrainingClient().train({
					algorithm: 'decision-tree-classifier',
					classLabels: [0, 1],
					data: source.make(),
					...(variant === 'no-preprocessing' ? {} : { preprocessing }),
					options: { categoricalFeatures: { sourceColumns: [name] } }
				}).result
			);
			expect(codeOf(error)).toBe('invalid-request');
			expect(source.reads.count).toBe(0);
		}
	});

	test('trains and restores mixed datetime inputs and rejects invalid validation instants', async () => {
		const schema = [
			{ name: 'x', kind: 'numeric' },
			{ name: 'c', kind: 'categorical' },
			{ name: 'when', kind: 'datetime' }
		] as const;
		const cells: TabularRows = targets.map((_, i) => [
			i,
			i % 2 ? 'a' : 'b',
			i === 0 ? null : 1704067200000 + i * 86400000
		]);
		const source = rawSource(cells, schema, targets);
		const key = `datetime-${crypto.randomUUID()}`;
		const client = createTrainingClient();
		const result = await client.train(
			{
				algorithm: 'logistic-regression',
				options: { solver: 'sgd', maxIter: 3, tol: 0 },
				preprocessing: { columns: source.columns },
				data: source.make('provider')
			},
			{ cacheKey: key }
		).result;
		const names = result.outputColumns!.filter((column) => column.role === 'datetime');
		expect(names.map((column) => column.role === 'datetime' && column.output)).toEqual([
			'month-sin',
			'month-cos',
			'day-of-week-sin',
			'day-of-week-cos',
			'elapsed-days'
		]);
		result.outputColumns!.forEach((column, index) => {
			if (column.role === 'datetime')
				expect(result.featureNamesOut![index]).toBe(
					JSON.stringify([column.source, { datetime: column.output }])
				);
		});
		expect(result.featureNamesOut!.length).toBe(result.model.coef_!.shape.at(-1));
		const cached = await client.checkTrainingState(key);
		if (cached === false || cached.status !== 'completed')
			throw new Error('Expected completion');
		expect(cached.outputColumns).toEqual(result.outputColumns);
		expect(cached.featureNamesOut!.length).toBe(
			(cached.model as LogisticRegression).coef_!.shape.at(-1)
		);
		const stored = await new TrainingStateCache().get(key);
		if (
			stored?.status !== 'completed' ||
			stored.result.algorithm === 'hyperparameter-tuning' ||
			stored.result.preprocessorState?.version !== 2
		)
			throw new Error('Expected fitted record');
		const state = stored.result.preprocessorState;
		const badColumns = state.columns.map((column) =>
			column.kind === 'datetime' ? { ...column, timeZone: 'Mars/Olympus' } : column
		);
		await new TrainingStateCache().markCompleted(`${key}-bad`, stored.request, {
			...stored.result,
			preprocessorState: { ...state, columns: badColumns }
		});
		expect(codeOf(await rejection(client.checkTrainingState(`${key}-bad`)))).toBe(
			'numerical-failure'
		);
		const bad = rawSource([[1, 'a', 0]], source.columns, [0]);
		bad.features[2] = 253402214400000;
		const error = await rejection(
			client.train({
				algorithm: 'logistic-regression',
				options: { solver: 'sgd', maxIter: 3 },
				preprocessing: { columns: source.columns },
				data: source.make(),
				validation: { data: bad.make() }
			}).result
		);
		expect(codeOf(error)).toBe('invalid-request');
		expect((error as Error).message).toContain('when');
		expect((error as Error).message).toContain('validation');
	});
	test('validates PCA components against datetime-expanded width', async () => {
		const schema = [{ name: 'when', kind: 'datetime' }] as const;
		const cells = targets.map((_, i) => [Date.UTC(2020 + (i % 3), 0, i + 1)]);
		for (const nComponents of [2, 3]) {
			const source = rawSource(cells, schema, targets);
			const run = createTrainingClient().train({
				algorithm: 'pca-pipeline',
				pcaOptions: { nComponents },
				estimator: {
					algorithm: 'logistic-regression',
					options: { solver: 'sgd', maxIter: 3 }
				},
				preprocessing: {
					columns: source.columns,
					datetime: { features: ['year', 'elapsed-days'] }
				},
				data: source.make()
			});
			if (nComponents === 2) expect((await run.result).featureNamesOut).toHaveLength(2);
			else expect(codeOf(await rejection(run.result))).toBe('invalid-request');
		}
	});

	test('propagates configured unknown-category errors from validation', async () => {
		for (const mode of ['error', 'ignore', 'ordinal'] as const) {
			const source = rawSource(rows, columns, targets);
			const validation = rawSource([[30, 'never-seen']], columns, [0]);
			const columnOptions =
				mode === 'ordinal'
					? {
							colour: {
								kind: 'categorical' as const,
								encoding: {
									kind: 'ordinal' as const,
									order: ['green', 'unused', 'blue', 'red', 'purple']
								}
							}
						}
					: {
							colour: {
								kind: 'categorical' as const,
								encoding: { kind: 'one-hot' as const, unknown: mode }
							}
						};
			const run = createTrainingClient().train({
				algorithm: 'logistic-regression',
				options,
				data: source.make(),
				validation: { data: validation.make() },
				preprocessing: { columns: source.columns, columnOptions }
			});
			if (mode === 'ignore') {
				const result = await run.result;
				expect(result.outputColumns).toEqual(result.preprocessor!.outputColumns);
			} else {
				const error = await rejection(run.result);
				expect(codeOf(error)).toBe('invalid-request');
				expect((error as Error).message).toContain('colour');
				expect((error as Error).message).toContain('validation');
			}
		}
	});

	test('trains classifiers and PCA pipelines with grouped, ordinal and indicator columns', async () => {
		const schema = [
			{ name: 'x', kind: 'numeric' as const },
			{ name: 'colour', kind: 'categorical' as const },
			{ name: 'size', kind: 'categorical' as const, categories: ['S', 'M', 'L'] }
		];
		const examples: TabularRows = Array.from({ length: 12 }, (_, index) => [
			index === 0 ? null : index,
			index < 6 ? 'blue' : index < 10 ? 'red' : 'green',
			['S', 'M', 'L'][index % 3]!
		]);
		for (const algorithm of ['logistic-regression', 'pca-pipeline'] as const) {
			const source = rawSource(examples, schema, targets);
			const preprocessing = {
				columns: source.columns,
				numeric: { missingIndicator: true, scaling: 'min-max' as const },
				columnOptions: {
					colour: {
						kind: 'categorical' as const,
						encoding: { kind: 'one-hot' as const, maxCategories: 2 }
					},
					size: {
						kind: 'categorical' as const,
						encoding: { kind: 'ordinal' as const, order: ['S', 'M', 'L'] },
						missingIndicator: true
					}
				}
			};
			const model =
				algorithm === 'logistic-regression'
					? { algorithm, options }
					: {
							algorithm,
							pcaOptions: { nComponents: 2 },
							estimator: { algorithm: 'logistic-regression' as const, options }
						};
			const result = await createTrainingClient().train({
				...model,
				data: source.make(),
				preprocessing
			}).result;
			expect(result.featureNamesOut).toHaveLength(6);
			expect(result.outputColumns).toHaveLength(6);
			expect(result.outputColumns).toEqual(result.preprocessor!.outputColumns);
		}
	});

	test('matches hand-prepared finite data for every source kind and reports the mapping', async () => {
		const expected = await createTrainingClient().train({
			algorithm: 'logistic-regression',
			options,
			data: dense(reference.matrix, targets)
		}).result;
		for (const kind of ['batches', 'provider'] as const) {
			const source = rawSource(rows, columns, targets);
			const run = await createTrainingClient().train({
				algorithm: 'logistic-regression',
				options,
				preprocessing: { columns: source.columns },
				data: source.make(kind)
			}).result;
			const actual = coefficients(run.model);
			coefficients(expected.model).forEach((value, index) =>
				expect(actual[index]!).toBeCloseTo(value, 9)
			);
			expect(run.featureNamesOut).toEqual(reference.names);
			expect(run.outputColumns).toEqual(run.preprocessor!.outputColumns);
			expect(run.preprocessor).toBeInstanceOf(FittedTabularPreprocessor);
			// Synchronous inference from raw rows through the returned transformer.
			const encoded = run.preprocessor!.transform(rows);
			Array.from(encoded.data).forEach((value, index) =>
				expect(value).toBeCloseTo(reference.matrix.flat()[index]!, 9)
			);
			expect(run.model.predict(encoded)).toEqual(expected.model.predict(reference.matrix));
			expect(source.reads.count).toBe(1);
		}
	});

	test('learns nothing from validation rows, however extreme or unseen', async () => {
		const benign: TabularRows = [
			[30, 'blue'],
			[50, 'red']
		];
		const hostile: TabularRows = [
			[1e300, 'blue'],
			[-1e300, 'purple'],
			[45, 'unseen-literal'],
			[null, null]
		];
		const hostileTargets = [1, 0, 1, 0];
		const outcomes = [];
		for (const [held, heldTargets, kind] of [
			[benign, [0, 1], 'batches'],
			[hostile, hostileTargets, 'batches'],
			[hostile, hostileTargets, 'provider']
		] as const) {
			const source = rawSource(rows, columns, targets);
			const validation = rawSource(held, columns, heldTargets);
			const run = await createTrainingClient().train({
				algorithm: 'logistic-regression',
				options,
				preprocessing: { columns: source.columns },
				data: source.make(kind === 'provider' ? 'provider' : 'batches'),
				validation: { data: validation.make(kind) }
			}).result;
			outcomes.push({ run, held, heldTargets });
		}
		const states = outcomes.map(({ run }) => JSON.stringify(run.preprocessor!.toJSON()));
		expect(states[1]).toBe(states[0]!);
		expect(states[2]).toBe(states[0]!);
		expect(outcomes[1]!.run.featureNamesOut).toEqual(reference.names);
		const [, hostileRun] = outcomes;
		const manual = referenceEncoding(rows, hostile, columns);
		// 'purple' and the unknown literal are all-zero blocks; missing cells take the training mode.
		expect(manual.matrix[1]!.slice(1)).toEqual([0, 0, 0]);
		expect(manual.matrix[2]!.slice(1)).toEqual([0, 0, 0]);
		const predicted = hostileRun!.run.model.predict(manual.matrix);
		const accuracy =
			predicted.filter((label, index) => label === hostileTargets[index]).length /
			hostileTargets.length;
		expect(hostileRun!.run.metrics?.task).toBe('binary');
		if (hostileRun!.run.metrics?.task === 'binary')
			expect(hostileRun!.run.metrics.accuracy).toBeCloseTo(accuracy);
		expect(outcomes[2]!.run.metrics).toEqual(hostileRun!.run.metrics);
	});

	test('isolates every imputation, grouping and scaling choice from validation values', async () => {
		const configurations = [
			{
				numeric: { imputation: { strategy: 'mean' }, scaling: 'none' },
				categorical: {
					imputation: { strategy: 'most-frequent' },
					encoding: { kind: 'one-hot', minFrequency: 4 }
				}
			},
			{
				numeric: { imputation: { strategy: 'median' }, scaling: 'standard' },
				categorical: {
					imputation: { strategy: 'constant', fillValue: 'purple' },
					encoding: { kind: 'one-hot', maxCategories: 2 }
				}
			},
			{
				numeric: { imputation: { strategy: 'most-frequent' }, scaling: 'min-max' },
				categorical: { encoding: { kind: 'one-hot', minFrequency: 0.3 } }
			},
			{
				numeric: { imputation: { strategy: 'constant', fillValue: 13 }, scaling: 'none' },
				columnOptions: {
					colour: {
						kind: 'categorical',
						encoding: {
							kind: 'ordinal',
							order: ['green', 'unused', 'blue', 'red', 'purple']
						},
						scaling: 'none'
					}
				}
			},
			{
				numeric: { imputation: { strategy: 'mean' } },
				columnOptions: {
					colour: {
						kind: 'categorical',
						encoding: {
							kind: 'ordinal',
							order: ['green', 'unused', 'blue', 'red', 'purple']
						},
						scaling: 'standard'
					}
				}
			},
			{
				numeric: { imputation: { strategy: 'median' } },
				columnOptions: {
					colour: {
						kind: 'categorical',
						imputation: { strategy: 'constant', fillValue: 'purple' },
						encoding: {
							kind: 'ordinal',
							order: ['green', 'unused', 'blue', 'red', 'purple']
						},
						scaling: 'min-max'
					}
				}
			}
		] as const;
		const validations: readonly TabularRows[] = [
			[
				[30, 'blue'],
				[50, 'red'],
				[null, null],
				[35, 'green']
			],
			[
				[1000, 'purple'],
				[-500, 'unused'],
				[900, 'purple'],
				[800, 'purple']
			]
		];
		for (const config of configurations) {
			const snapshots = [];
			for (const held of validations) {
				const source = rawSource(rows, columns, targets);
				const validation = rawSource(held, columns, [0, 1, 0, 1]);
				const result = await createTrainingClient().train({
					algorithm: 'logistic-regression',
					options: { solver: 'sgd', maxIter: 3, tol: 0 },
					data: source.make(),
					validation: { data: validation.make() },
					preprocessing: { columns: source.columns, ...config }
				}).result;
				snapshots.push(result.preprocessor!.toJSON());
			}
			expect(snapshots[1]).toEqual(snapshots[0]);
		}
	});

	test('encoded PCA components may exceed the raw width and match manual one-hot encoding', async () => {
		const categorical = [{ name: 'c', kind: 'categorical' as const }];
		const cells: TabularRows = ['a', 'b', 'c', 'a', 'b', 'c', 'a', 'b', 'c', 'a', 'b', 'c'].map(
			(value) => [value]
		);
		const labels = [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1];
		const manual = referenceEncoding(cells, cells, categorical);
		const request = {
			algorithm: 'pca-pipeline' as const,
			pcaOptions: { nComponents: 2 },
			estimator: {
				algorithm: 'logistic-regression' as const,
				options: { solver: 'adam' as const, maxIter: 80, tol: 0 }
			}
		};
		const expected = await createTrainingClient().train({
			...request,
			data: dense(manual.matrix, labels)
		}).result;
		const source = rawSource(cells, categorical, labels);
		const actual = await createTrainingClient().train({
			...request,
			preprocessing: { columns: source.columns },
			data: source.make()
		}).result;
		expect(actual.model).toBeInstanceOf(PCAPipeline);
		expect(actual.featureNamesOut).toHaveLength(3);
		const left = expected.model.estimator as LogisticRegression;
		const right = actual.model.estimator as LogisticRegression;
		coefficients(left).forEach((value, index) =>
			expect(coefficients(right)[index]!).toBeCloseTo(value, 8)
		);
		expect(actual.model.pca.transform(manual.matrix).shape).toEqual([12, 2]);
		const probe = actual.preprocessor!.transform([['b'], ['c']]);
		expect(actual.model.predict(probe)).toEqual(
			expected.model.predict([
				[0, 1, 0],
				[0, 0, 1]
			])
		);
	});
});

describe('placement and admission of the preprocessing option', () => {
	test('rejects an embedded schema before reading any source', async () => {
		const attempts: Record<string, unknown>[] = [
			{ algorithm: 'logistic-regression', preprocessing: { columns } },
			{ algorithm: 'logistic-regression', preprocessing: undefined },
			{ algorithm: 'logistic-regression', preprocessing: { columns }, options: {} }
		];
		for (const estimator of attempts)
			for (const outer of [true, false]) {
				const source = rawSource(rows, columns, targets);
				const error = await rejection(
					createTrainingClient().train({
						algorithm: 'pca-pipeline',
						estimator,
						...(outer ? { preprocessing: { columns: source.columns } } : {}),
						data: source.make()
					} as never).result
				);
				expect(codeOf(error)).toBe('invalid-request');
				expect(source.reads.count).toBe(0);
			}
	});

	test('rejects malformed metadata sent straight to the orchestrator before input is accepted', async () => {
		const malformed: Record<string, unknown>[] = [
			{
				algorithm: 'logistic-regression',
				data: { kind: 'batches', sampleCount: 2, featureCount: 3, targetCount: 1 },
				preprocessing: { columns }
			},
			{
				algorithm: 'logistic-regression',
				data: { kind: 'batches', sampleCount: 2, featureCount: 2, targetCount: 1 },
				preprocessing: { columns: [columns[0], columns[0]] }
			},
			{
				algorithm: 'pca-pipeline',
				data: { kind: 'batches', sampleCount: 4, featureCount: 2, targetCount: 1 },
				estimator: { algorithm: 'logistic-regression', preprocessing: { columns } },
				preprocessing: { columns }
			},
			{
				algorithm: 'logistic-regression',
				data: { kind: 'batches', sampleCount: 2, featureCount: 2, targetCount: 1 },
				preprocessing: { columns, standardize: 'yes' }
			}
		];
		for (const [index, request] of malformed.entries()) {
			let releasePage!: () => void;
			const clientLock = `web-ml:client:malformed:${index}`;
			const pageLock = fakeLockManager.view('malformed-page').request(
				clientLock,
				{ mode: 'exclusive', signal: new AbortController().signal },
				() =>
					new Promise<void>((resolve) => {
						releasePage = resolve;
					})
			);
			await Promise.resolve();
			const channel = new MessageChannel();
			attachTrainingClient(
				channel.port1 as unknown as TrainingOrchestratorEndpoint,
				'dedicated'
			);
			const incoming: { type: string; code?: string }[] = [];
			let wake: (() => void) | undefined;
			channel.port2.onmessage = (event) => {
				incoming.push(event.data as { type: string; code?: string });
				wake?.();
			};
			const waitFor = async (type: string) => {
				while (!incoming.some((item) => item.type === type))
					await new Promise<void>((resolve) => {
						wake = resolve;
					});
				return incoming.find((item) => item.type === type)!;
			};
			await waitFor('ready');
			channel.port2.postMessage({
				type: 'run-start',
				clientLock,
				version: ORCHESTRATOR_PROTOCOL_VERSION,
				runId: 500 + index,
				request
			});
			expect((await waitFor('failure')).code).toBe('invalid-request');
			expect(incoming.some((item) => item.type === 'run-input-ready')).toBe(false);
			channel.port2.postMessage({
				type: 'disconnect',
				version: ORCHESTRATOR_PROTOCOL_VERSION
			});
			channel.port1.close();
			channel.port2.close();
			releasePage();
			await pageLock;
		}
		expect(ORCHESTRATOR_PROTOCOL_VERSION).toBe(8);
	});
});

describe('finite-feature guarantees', () => {
	const unit = [{ name: 'x', kind: 'numeric' as const }];

	test('a standardised overflow in validation fails before prediction, frees the lock and caches nothing', async () => {
		const predict = spyOn(LogisticRegression.prototype, 'predictProbability');
		const predictLabels = spyOn(LogisticRegression.prototype, 'predict');
		try {
			const client = createTrainingClient();
			const key = `overflow-${crypto.randomUUID()}`;
			const training = rawSource([[0], [1]], unit, [0, 1]);
			const held = rawSource([[Number.MAX_VALUE]], unit, [1]);
			const run = client.train(
				{
					algorithm: 'logistic-regression',
					options: { solver: 'sgd', maxIter: 3, tol: 0 },
					preprocessing: { columns: training.columns, standardize: true },
					data: training.make(),
					validation: { data: held.make() }
				},
				{ cacheKey: key }
			);
			const [result, timing] = await Promise.allSettled([run.result, run.trainingMetrics]);
			expect(result).toMatchObject({
				status: 'rejected',
				reason: { code: 'numerical-failure' }
			});
			expect(timing.status).toBe('rejected');
			expect(predict).not.toHaveBeenCalled();
			expect(predictLabels).not.toHaveBeenCalled();
			const state = await client.checkTrainingState(key);
			expect(state === false || state.status === 'incomplete').toBe(true);
			// The exclusive lock was released: another run completes straight away.
			const again = rawSource([[0], [1]], unit, [0, 1]);
			const next = await createTrainingClient().train({
				algorithm: 'logistic-regression',
				options: { solver: 'sgd', maxIter: 3, tol: 0 },
				preprocessing: { columns: again.columns, standardize: true },
				data: again.make()
			}).result;
			expect(next.featureNamesOut).toEqual(['["x"]']);
			// The finite control passes through the same state.
			const control = rawSource([[0], [1]], unit, [0, 1]);
			const ok = rawSource([[1]], unit, [1]);
			const controlled = await createTrainingClient().train({
				algorithm: 'logistic-regression',
				options: { solver: 'sgd', maxIter: 3, tol: 0 },
				preprocessing: { columns: control.columns, standardize: true },
				data: control.make(),
				validation: { data: ok.make() }
			}).result;
			expect(controlled.metrics).toBeDefined();
		} finally {
			predict.mockRestore();
			predictLabels.mockRestore();
		}
	});

	test('rejects unfilled loans, malformed raw data, non-finite targets and unsupported values', async () => {
		const training = rawSource(rows, columns, targets);
		const base = (data: TrainingRequest['data']) =>
			({
				algorithm: 'logistic-regression',
				options: { solver: 'sgd', maxIter: 2, tol: 0 },
				preprocessing: { columns: training.columns },
				data
			}) as TrainingRequest;
		const lazyProvider = (fill: (features: Float64Array, targets?: Float64Array) => void) => ({
			sampleCount: rows.length,
			featureCount: 2,
			targetCount: 1,
			load: async (features: Float64Array, labels?: Float64Array) => fill(features, labels)
		});
		const withFeature = (mutate: (features: Float64Array, labels: Float64Array) => void) =>
			lazyProvider((features, labels) => {
				features.set(training.features);
				labels!.set(targets);
				mutate(features, labels!);
			});
		const cases: Record<string, TrainingRequest['data']> = {
			'provider that writes nothing': lazyProvider(() => undefined),
			'provider that leaves one cell': withFeature((features) => {
				features[7] = Number.POSITIVE_INFINITY;
			}),
			'infinite feature': withFeature((features) => {
				features[3] = Number.NEGATIVE_INFINITY;
			}),
			'non-finite target': withFeature((_features, labels) => {
				labels[2] = Number.NaN;
			}),
			'target never written': lazyProvider((features) => features.set(training.features))
		};
		for (const [name, data] of Object.entries(cases)) {
			const error = await rejection(createTrainingClient().train(base(data)).result);
			expect([name, codeOf(error)]).toEqual([name, 'invalid-request']);
		}
		// A negative transformed value is not a valid MultinomialNB count.
		const counts = rawSource(
			[[1], [3], [5], [2]],
			[{ name: 'x', kind: 'numeric' }],
			[0, 1, 1, 0]
		);
		const nb = await rejection(
			createTrainingClient().train({
				algorithm: 'multinomial-nb',
				classLabels: ['a', 'b'],
				preprocessing: { columns: counts.columns, standardize: true },
				data: counts.make()
			}).result
		);
		expect(codeOf(nb)).toBe('invalid-request');
		const fine = await createTrainingClient().train({
			algorithm: 'multinomial-nb',
			classLabels: ['a', 'b'],
			preprocessing: { columns: counts.columns },
			data: rawSource(
				[[1], [3], [5], [2]],
				[{ name: 'x', kind: 'numeric' }],
				[0, 1, 1, 0]
			).make()
		}).result;
		expect(fine.model).toBeInstanceOf(MultinomialNB);
		// Dense requests keep rejecting NaN.
		const nan = await rejection(
			createTrainingClient().train({
				algorithm: 'logistic-regression',
				data: dense([[Number.NaN], [1]], [0, 1])
			}).result
		);
		expect(codeOf(nan)).toBe('invalid-request');
	});

	test('reports environment and allocation limits with the existing codes', async () => {
		const source = () => rawSource(rows, columns, targets);
		const request = (raw: ReturnType<typeof source>): TrainingRequest => ({
			algorithm: 'logistic-regression',
			options: { solver: 'sgd', maxIter: 2, tol: 0 },
			preprocessing: { columns: raw.columns },
			data: raw.make()
		});
		Object.defineProperty(globalThis, 'crossOriginIsolated', {
			value: false,
			configurable: true
		});
		const unsupported = await rejection(createTrainingEngine().train(request(source())).result);
		expect(codeOf(unsupported)).toBe('environment-not-supported');
		Object.defineProperty(globalThis, 'crossOriginIsolated', {
			value: true,
			configurable: true
		});
		// The raw rows (12 x 2 doubles) fit, but the 12 x 4 encoded matrix does not.
		const Original = globalThis.SharedArrayBuffer;
		class Limited extends Original {
			constructor(length: number) {
				if (length > 300) throw new RangeError('Array buffer allocation failed');
				super(length);
			}
		}
		globalThis.SharedArrayBuffer = Limited as typeof SharedArrayBuffer;
		try {
			const oom = await rejection(createTrainingEngine().train(request(source())).result);
			expect(codeOf(oom)).toBe('wasm-out-of-memory');
		} finally {
			globalThis.SharedArrayBuffer = Original;
		}
		const dense12 = await createTrainingEngine().train({
			algorithm: 'logistic-regression',
			options: { solver: 'sgd', maxIter: 2, tol: 0 },
			data: dense(referenceEncoding(rows, rows, columns).matrix, targets)
		}).result;
		expect(dense12.algorithm).toBe('logistic-regression');
	});
});

describe('portable fitted state and the completed-result cache', () => {
	test('live, cached and directly hydrated transformers agree without another source read', async () => {
		const key = `tabular-${crypto.randomUUID()}`;
		const source = rawSource(rows, columns, targets);
		const request = {
			algorithm: 'logistic-regression' as const,
			options,
			preprocessing: { columns: source.columns, standardize: true }
		};
		const live = await createTrainingClient().train(
			{ ...request, data: source.make() },
			{ cacheKey: key }
		).result;
		const probe: TabularRows = [
			[null, 'blue'],
			[40, 'purple'],
			[33, 'never-seen'],
			[50, null]
		];
		const reads = source.reads.count;
		const state = await createTrainingClient().checkTrainingState(key);
		if (state === false || state.status !== 'completed')
			throw new Error('Expected completion.');
		expect(source.reads.count).toBe(reads);
		expect(state.featureNamesOut).toEqual(live.featureNamesOut!);
		expect(state.outputColumns).toEqual(live.outputColumns!);
		expect(Array.from(state.preprocessor!.transform(probe).data)).toEqual(
			Array.from(live.preprocessor!.transform(probe).data)
		);
		const hydrated = (await hydrateTrainingResult(
			{ ...request, data: source.make() } as TrainingRequest as never,
			state.result
		)) as LogisticRegression;
		if (state.result.algorithm === 'hyperparameter-tuning') throw new Error('Unexpected.');
		const fromResult = FittedTabularPreprocessor.fromJSON(state.result.preprocessorState);
		expect(fromResult.featureNamesOut).toEqual(live.featureNamesOut!);
		const encoded = live.preprocessor!.transform(probe);
		for (const model of [live.model, state.model as LogisticRegression, hydrated])
			expect(model.predict(fromResult.transform(probe))).toEqual(live.model.predict(encoded));
		// The record keeps the full transport dictionary; the snapshot keeps only learnt categories.
		const record = await new TrainingStateCache().get(key);
		if (record?.status !== 'completed') throw new Error('Expected a stored record.');
		const stored = record.request.preprocessing!.columns[1]!;
		expect(stored.kind === 'categorical' && stored.categories).toEqual(columns[1]!.categories);
		const learnt = state.result.preprocessorState!.columns[1]!;
		expect(
			learnt.kind === 'categorical' &&
				'encoding' in learnt &&
				learnt.encoding.kind === 'one-hot' &&
				learnt.encoding.categories
		).toEqual(['blue', 'green', 'red']);
	});

	test('a PCA pipeline stores the state once on its outer result', async () => {
		const key = `tabular-pipeline-${crypto.randomUUID()}`;
		const categorical = [{ name: 'c', kind: 'categorical' as const }];
		const cells: TabularRows = ['a', 'b', 'c', 'a', 'b', 'c'].map((value) => [value]);
		const source = rawSource(cells, categorical, [0, 0, 1, 0, 0, 1]);
		const client = createTrainingClient();
		await client.train(
			{
				algorithm: 'pca-pipeline',
				pcaOptions: { nComponents: 2 },
				estimator: {
					algorithm: 'logistic-regression',
					options: { solver: 'sgd', maxIter: 3 }
				},
				preprocessing: { columns: source.columns },
				data: source.make()
			},
			{ cacheKey: key }
		).result;
		const state = await createTrainingClient().checkTrainingState(key);
		if (state === false || state.status !== 'completed')
			throw new Error('Expected completion.');
		if (state.result.algorithm !== 'pca-pipeline') throw new Error('Expected a pipeline.');
		expect(state.result.preprocessorState).toBeDefined();
		expect(state.result.pca.preprocessorState).toBeUndefined();
		expect(state.result.estimator.preprocessorState).toBeUndefined();
		expect(state.featureNamesOut).toEqual(['["c","a"]', '["c","b"]', '["c","c"]']);
	});

	test('dense and pre-field records resolve without the new fields; malformed snapshots fail', async () => {
		const client = createTrainingClient();
		const denseKey = `dense-${crypto.randomUUID()}`;
		await client.train(
			{
				algorithm: 'logistic-regression',
				options: { solver: 'sgd', maxIter: 3 },
				data: dense([[0], [1]], [0, 1])
			},
			{ cacheKey: denseKey }
		).result;
		const denseState = await createTrainingClient().checkTrainingState(denseKey);
		if (denseState === false || denseState.status !== 'completed')
			throw new Error('Expected completion.');
		expect('preprocessor' in denseState).toBe(false);
		expect('featureNamesOut' in denseState).toBe(false);
		expect('outputColumns' in denseState).toBe(false);
		const legacyKey = `legacy-${crypto.randomUUID()}`;
		const legacyResult = {
			algorithm: 'linear-regression' as const,
			coefficients: { data: new Float64Array([2]), shape: [1] },
			intercept: 1,
			history: [],
			iterations: 1
		};
		const metadata = {
			algorithm: 'linear-regression' as const,
			data: { sampleCount: 2, featureCount: 1, targetCount: 1 }
		};
		await new TrainingStateCache().markCompleted(legacyKey, metadata, legacyResult);
		const legacy = await client.checkTrainingState(legacyKey);
		if (legacy === false || legacy.status !== 'completed')
			throw new Error('Expected completion.');
		expect('preprocessor' in legacy).toBe(false);
		const badKey = `bad-${crypto.randomUUID()}`;
		await new TrainingStateCache().markCompleted(badKey, metadata, {
			...legacyResult,
			preprocessorState: { version: 3, standardize: false, columns: [] }
		} as never);
		expect(codeOf(await rejection(client.checkTrainingState(badKey)))).toBe(
			'numerical-failure'
		);
	});

	test('an incomplete record restarts from fresh raw sources', async () => {
		const key = `incomplete-${crypto.randomUUID()}`;
		await new TrainingStateCache().markIncomplete(key);
		const client = createTrainingClient();
		const state = await client.checkTrainingState(key);
		if (state === false || state.status !== 'incomplete')
			throw new Error('Expected incomplete.');
		const source = rawSource(rows, columns, targets);
		const run = await state.resume({
			algorithm: 'logistic-regression',
			options: { solver: 'sgd', maxIter: 3 },
			preprocessing: { columns: source.columns },
			data: source.make()
		}).result;
		expect(run.preprocessor).toBeDefined();
	});
});

describe('shared transformed matrix and cancellation', () => {
	const bigRows: TabularRows = Array.from({ length: 3000 }, (_, row) => [
		(row * 7) % 101,
		['north', 'south', 'east'][row % 3]!
	]);
	const bigTargets = bigRows.map((_, row) => (row % 3 === 0 ? 1 : 0));
	const bigColumns = [
		{ name: 'x', kind: 'numeric' as const },
		{ name: 'dir', kind: 'categorical' as const }
	];

	/** Record every message the engine posts to a compute worker. */
	function spyOnComputeWorkers() {
		const Previous = globalThis.Worker;
		const messages: { message: unknown; transfer: Transferable[] }[] = [];
		const Spied = function (this: unknown, url: string | URL, options?: WorkerOptions) {
			const worker = new Previous(url, options);
			const post = worker.postMessage.bind(worker) as (
				message: unknown,
				transfer?: Transferable[]
			) => void;
			worker.postMessage = ((message: unknown, transfer?: Transferable[]) => {
				messages.push({ message, transfer: transfer ?? [] });
				post(message, transfer);
			}) as typeof worker.postMessage;
			return worker;
		} as unknown as typeof Worker;
		globalThis.Worker = Spied;
		return {
			messages,
			restore: () => {
				globalThis.Worker = Previous;
			}
		};
	}

	function typedArrays(value: unknown, found: ArrayBufferView[] = [], seen = new Set<object>()) {
		if (ArrayBuffer.isView(value)) found.push(value);
		else if (value && typeof value === 'object' && !seen.has(value)) {
			seen.add(value);
			for (const child of Object.values(value)) typedArrays(child, found, seen);
		}
		return found;
	}

	test('compute tasks reference shared encoded features and no matrix returns to the page', async () => {
		const spy = spyOnComputeWorkers();
		const key = `shared-${crypto.randomUUID()}`;
		try {
			const source = rawSource(bigRows, bigColumns, bigTargets);
			const run = await createTrainingClient().train(
				{
					algorithm: 'logistic-regression',
					options: { solver: 'adam', maxIter: 6, tol: 0 },
					preprocessing: { columns: source.columns, standardize: true },
					data: source.make()
				},
				{ cacheKey: key }
			).result;
			expect(run.featureNamesOut).toHaveLength(4);
			const executes = spy.messages.filter(
				({ message }) => (message as { type?: string }).type === 'execute'
			);
			// Several shards over several iterations means several tasks that all share one matrix.
			expect(executes.length).toBeGreaterThan(6);
			let sharedMatrixViews = 0;
			for (const { message, transfer } of executes) {
				for (const view of typedArrays(message)) {
					if (view.byteLength >= 8 * 1024) {
						expect(view.buffer instanceof SharedArrayBuffer).toBe(true);
						sharedMatrixViews += 1;
					}
				}
				expect(transfer).toHaveLength(0);
			}
			expect(sharedMatrixViews).toBeGreaterThan(0);
			const state = await createTrainingClient().checkTrainingState(key);
			if (state === false || state.status !== 'completed')
				throw new Error('Expected completion.');
			for (const view of typedArrays(state.result))
				expect(view.byteLength).toBeLessThan(1024);
			const stored = await new TrainingStateCache().get(key);
			if (stored?.status !== 'completed') throw new Error('Expected a stored record.');
			for (const view of typedArrays(stored)) expect(view.byteLength).toBeLessThan(1024);
		} finally {
			spy.restore();
		}
	});

	test('cancels an iterative run and lets the next run take the lock', async () => {
		const controller = new AbortController();
		const source = rawSource(bigRows, bigColumns, bigTargets);
		const run = createTrainingClient().train(
			{
				algorithm: 'logistic-regression',
				options: { solver: 'adam', maxIter: 5000, tol: 0 },
				preprocessing: { columns: source.columns },
				data: source.make()
			},
			{ signal: controller.signal }
		);
		let aborted = false;
		const watching = (async () => {
			for await (const event of run.events)
				if (!aborted && event.type === 'progress' && event.phase === 'training') {
					aborted = true;
					controller.abort();
				}
		})();
		const [result] = await Promise.allSettled([run.result]);
		await watching;
		expect(aborted).toBe(true);
		expect(result.status).toBe('rejected');
		expect(
			String(
				(result as PromiseRejectedResult).reason?.name ??
					(result as PromiseRejectedResult).reason
			)
		).toBe('AbortError');
		const after = rawSource(rows, columns, targets);
		const next = await createTrainingClient().train({
			algorithm: 'logistic-regression',
			options: { solver: 'sgd', maxIter: 2, tol: 0 },
			preprocessing: { columns: after.columns },
			data: after.make()
		}).result;
		expect(next.preprocessor).toBeDefined();
	});
});
