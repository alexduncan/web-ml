import 'fake-indexeddb/auto';
import { describe, expect, spyOn, test } from 'bun:test';
import { LogisticRegression } from '../models/linear';
import { SVC } from '../models/support-vector-machines';
import {
	rawSource,
	recordComputeDispatch,
	recordTrainCalls,
	referenceEncoding
} from '../../test/tabular-fixtures';
import { crossValidate } from './cross-validate';
import { createFoldAssignments, nestedCrossValidate } from './cross-validation';
import type { CrossValidationEvent } from './cross-validate';
import { createTrainingClient } from './training-client';
import {
	fitTabularPreprocessor,
	FittedTabularPreprocessor,
	type FittedTabularPreprocessorState,
	type TabularRows
} from './tabular-preprocessing';
import type { DatasetProvider, TrainingData } from './types';
import type { NumericTensor } from '../types';
import type { FittedModelContext } from './fitted-model-hook';

const rowCount = 18;
// 'c' occurs once (row 8), so the fold that holds it out never observes it.
const columns = [
	{ name: 'x', kind: 'numeric' as const },
	{ name: 'colour', kind: 'categorical' as const, categories: ['b', 'zzz', 'a', 'c'] }
];
const rows: TabularRows = Array.from({ length: rowCount }, (_, row) => [
	row % 5 === 4 ? null : row * 1.5 + (row % 3),
	row === 8 ? 'c' : row % 2 === 0 ? 'a' : 'b'
]);
const targets = Array.from({ length: rowCount }, (_, row) => (row >> 1) % 2);
const options = { solver: 'sgd' as const, learningRate: 0.05, maxIter: 40, tol: 0 };

function denseData(matrix: number[][], labels: number[]): TrainingData {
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

async function rejection(promise: Promise<unknown>): Promise<unknown> {
	const [outcome] = await Promise.allSettled([promise]);
	if (outcome.status === 'fulfilled') throw new Error('Expected a rejection.');
	return outcome.reason;
}

const codeOf = (error: unknown) => (error as { code?: unknown }).code;

async function manualFold(
	fitRows: TabularRows,
	fitTargets: number[],
	holdRows: TabularRows,
	holdTargets: number[],
	standardize = false
) {
	const fitMatrix = referenceEncoding(fitRows, fitRows, columns, standardize);
	const model = (
		await createTrainingClient().train({
			algorithm: 'logistic-regression',
			options,
			data: denseData(fitMatrix.matrix, fitTargets)
		}).result
	).model;
	const held = referenceEncoding(fitRows, holdRows, columns, standardize).matrix;
	const predicted = model.predict(held);
	const correct = predicted.filter((value, index) => value === holdTargets[index]).length;
	return { names: fitMatrix.names, accuracy: correct / holdTargets.length, predicted };
}

function split(assignments: Uint32Array, fold: number) {
	const train: number[] = [];
	const hold: number[] = [];
	assignments.forEach((value, row) => (value === fold ? hold : train).push(row));
	return { train, hold };
}

/** What a recording client saw for one fold, taken before the caller could dispose the model. */
interface FoldRecord {
	state: FittedTabularPreprocessorState;
	transformed: number[];
	predicted: unknown[];
}

/**
 * Inspect one training result against the fold's held-out rows.
 *
 * @param rowsOf - Raw cells of the whole dataset.
 * @param holdRows - Source indices held out by the fold this call belongs to.
 * @returns A recorder callback that fills `records` in call order.
 */
function recordFolds(
	records: FoldRecord[],
	holds: (index: number) => number[],
	cells: TabularRows
) {
	return (index: number, result: unknown) => {
		const fitted = result as {
			preprocessor?: FittedTabularPreprocessor;
			model?: LogisticRegression;
			bestModel?: LogisticRegression;
		};
		const model = fitted.model ?? fitted.bestModel!;
		const transformed = fitted.preprocessor!.transform(holds(index).map((row) => cells[row]!));
		records[index] = {
			state: fitted.preprocessor!.toJSON(),
			transformed: Array.from(transformed.data),
			predicted: model.predict(transformed)
		};
	};
}

/** The manual complement fit's state, held-out matrix and predictions for one fold. */
async function manualRecord(
	cells: TabularRows,
	labels: number[],
	train: number[],
	hold: number[]
): Promise<FoldRecord> {
	const source = rawSource(
		train.map((row) => cells[row]!),
		columns,
		train.map((row) => labels[row]!)
	);
	const fit = FittedTabularPreprocessor.fromJSON(
		fitState(source.features, train.length, source.columns)
	);
	const fitRows = train.map((row) => cells[row]!);
	const holdRows = hold.map((row) => cells[row]!);
	const matrix = referenceEncoding(fitRows, holdRows, columns).matrix;
	const manual = await manualFold(
		fitRows,
		train.map((row) => labels[row]!),
		holdRows,
		hold.map((row) => labels[row]!)
	);
	void fit;
	return { state: fit.toJSON(), transformed: matrix.flat(), predicted: manual.predicted };
}

function fitState(
	codes: Float64Array,
	count: number,
	schema: ReturnType<typeof rawSource>['columns']
): FittedTabularPreprocessorState {
	return fitTabularPreprocessor(codes, count, { columns: schema }).toJSON();
}

function expectRecordsMatch(actual: FoldRecord | undefined, expected: FoldRecord): void {
	expect(actual).toBeDefined();
	expect(actual!.state).toEqual(expected.state);
	expect(actual!.transformed).toHaveLength(expected.transformed.length);
	actual!.transformed.forEach((value, index) =>
		expect(value).toBeCloseTo(expected.transformed[index]!, 12)
	);
	expect(actual!.predicted).toEqual(expected.predicted);
}

describe('fixed cross-validation with tabular preprocessing', () => {
	test('uses only training-fold datetime references and reports fold mappings', async () => {
		const schema = [
			{ name: 'x', kind: 'numeric' },
			{ name: 'c', kind: 'categorical' },
			{ name: 'when', kind: 'datetime' }
		] as const;
		const days = [0, 10, 10, 10, 10, 10, 10, 11, 12, 13, 14, 15];
		const labels = days.map((_, i) => i % 2);
		const source = rawSource(
			days.map((day, i) => [i, i % 2 ? 'a' : 'b', day * 86400000]),
			schema,
			labels
		);
		const seen: { names: readonly string[]; columns: unknown; negative: number[] }[] = [];
		let refitMapping: unknown;
		const result = await crossValidate(
			{
				algorithm: 'logistic-regression',
				data: source.make('provider') as DatasetProvider,
				folds: 3,
				scoring: 'accuracy',
				options,
				randomState: 5,
				refit: true,
				preprocessing: { columns: source.columns, datetime: { features: ['elapsed-days'] } }
			},
			{
				onModel: (model, context) => {
					const p = context.preprocessing!;
					const index = p.outputColumns.findIndex(
						(entry) => entry.role === 'datetime' && entry.output === 'elapsed-days'
					);
					expect(index).toBeGreaterThanOrEqual(0);
					expect(p.featureNamesOut.length).toBe(model.coef_!.shape.at(-1));
					if (context.kind !== 'fold') {
						refitMapping = p.outputColumns;
						return;
					}
					const width = p.featureNamesOut.length;
					const training = Array.from(p.trainingFeatures.data, Number).filter(
						(_, i) => i % width === index
					);
					const validation = Array.from(p.validationFeatures!.data, Number).filter(
						(_, i) => i % width === index
					);
					expect(Math.min(...training)).toBe(0);
					expect(training.every((value) => value >= 0)).toBe(true);
					seen.push({
						names: p.featureNamesOut,
						columns: p.outputColumns,
						negative: validation.filter((value) => value < 0)
					});
				}
			}
		).result;
		expect(seen.flatMap((item) => item.negative)).toEqual([-10]);
		result.folds.forEach((fold, i) => {
			expect(fold.featureNamesOut).toEqual(seen[i]!.names);
			expect(fold.outputColumns).toEqual(seen[i]!.columns);
		});
		expect(result.refit!.featureNamesOut!.length).toBe(
			(result.refit!.model as LogisticRegression).coef_!.shape.at(-1)
		);
		expect(result.refit!.outputColumns).toEqual(refitMapping);
	});
	test('rejects out-of-range datetime codes with fold context', async () => {
		const source = rawSource(
			Array.from({ length: 12 }, (_, i) => [i * 86400000]),
			[{ name: 'when', kind: 'datetime' }],
			Array.from({ length: 12 }, (_, i) => i % 2)
		);
		const assignments = createFoldAssignments(
			12,
			3,
			5,
			Array.from({ length: 12 }, (_, i) => i % 2)
		);
		source.features[assignments.findIndex((fold) => fold === 0)] = 253402214400000;
		const error = await rejection(
			crossValidate({
				algorithm: 'logistic-regression',
				data: source.make('provider') as DatasetProvider,
				folds: 3,
				scoring: 'accuracy',
				options,
				randomState: 5,
				preprocessing: { columns: source.columns }
			}).result
		);
		expect(codeOf(error)).toBe('invalid-request');
		expect((error as Error).message).toContain('when');
		expect((error as Error).message).toContain('fold');
	});
	test('reports unseen validation categories and accepts ignored categories', async () => {
		const assignments = createFoldAssignments(rowCount, 3, 5, targets);
		const special = assignments.findIndex((fold) => fold === 0);
		for (const mode of ['error', 'ignore', 'ordinal'] as const) {
			const cells = rows.map(
				(row, index) =>
					[
						row[0]!,
						index === special
							? mode === 'ordinal'
								? 'not-in-dictionary'
								: 'c'
							: index % 2
								? 'a'
								: 'b'
					] as const
			);
			const source = rawSource(cells, columns, targets);
			const encoding =
				mode === 'ordinal'
					? { kind: 'ordinal' as const, order: ['b', 'zzz', 'a', 'c'] }
					: { kind: 'one-hot' as const, unknown: mode };
			const run = crossValidate({
				algorithm: 'logistic-regression',
				data: source.make('provider') as DatasetProvider,
				folds: 3,
				scoring: 'accuracy',
				options,
				randomState: 5,
				preprocessing: {
					columns: source.columns,
					columnOptions: { colour: { kind: 'categorical', encoding } }
				}
			});
			if (mode === 'ignore') {
				const result = await run.result;
				expect(
					result.folds[0]!.outputColumns!.some(
						(column) => column.role === 'category' && column.category === 'c'
					)
				).toBe(false);
			} else {
				const error = await rejection(run.result);
				expect(codeOf(error)).toBe('invalid-request');
				expect((error as Error).message).toContain('colour');
				expect((error as Error).message).toContain('fold');
			}
		}
	}, 30000);
	test('fits median and min-max scaling only on each fold complement', async () => {
		const assignments = createFoldAssignments(rowCount, 3, 5, targets);
		const { hold } = split(assignments, 1);
		const changed = rows.map((row, index) =>
			hold.includes(index) && typeof row[0] === 'number' ? [row[0] + 1000, row[1]] : row
		) as TabularRows;
		const snapshots: FittedTabularPreprocessorState[][] = [];
		for (const cells of [rows, changed]) {
			const source = rawSource(cells, columns, targets),
				records: FoldRecord[] = [];
			const recorder = recordTrainCalls(
				recordFolds(records, (fold) => split(assignments, fold).hold, cells)
			);
			try {
				await crossValidate({
					algorithm: 'logistic-regression',
					data: source.make('provider') as DatasetProvider,
					folds: 3,
					scoring: 'accuracy',
					options,
					randomState: 5,
					preprocessing: {
						columns: source.columns,
						numeric: { imputation: { strategy: 'median' }, scaling: 'min-max' }
					}
				}).result;
			} finally {
				recorder.restore();
			}
			snapshots.push(records.map((record) => record.state));
		}
		expect(snapshots[1]![1]).toEqual(snapshots[0]![1]);
		expect(snapshots[1]![0]).not.toEqual(snapshots[0]![0]);
	}, 30000);
	test('learns each fold from its complement, with its own mapping and the held-out score', async () => {
		const source = rawSource(rows, columns, targets);
		const assignments = createFoldAssignments(rowCount, 3, 5, targets);
		const events: CrossValidationEvent[] = [];
		const run = crossValidate({
			algorithm: 'logistic-regression',
			data: source.make('provider') as DatasetProvider,
			folds: 3,
			scoring: 'accuracy',
			classLabels: ['no', 'yes'],
			options,
			randomState: 5,
			preprocessing: { columns: source.columns }
		});
		const watching = (async () => {
			for await (const event of run.events) events.push(event);
		})();
		const result = await run.result;
		await watching;
		expect(source.reads.count).toBe(1);
		let widths = new Set<number>();
		for (const fold of result.folds) {
			const { train, hold } = split(assignments, fold.foldIndex);
			expect(Array.from(fold.validationIndices)).toEqual(hold);
			const manual = await manualFold(
				train.map((row) => rows[row]!),
				train.map((row) => targets[row]!),
				hold.map((row) => rows[row]!),
				hold.map((row) => targets[row]!)
			);
			expect(fold.featureNamesOut).toEqual(manual.names);
			expect(fold.outputColumns).toHaveLength(manual.names.length);
			expect(fold.score).toBeCloseTo(manual.accuracy, 12);
			widths = widths.add(manual.names.length);
		}
		// The fold holding out the single 'c' row has a narrower axis than the others.
		expect(widths.size).toBe(2);
		expect(events.filter((event) => event.type === 'fold-start')).toHaveLength(3);
	}, 30000);

	test('each recorded fold equals the manual complement fit, held-out matrix and predictions', async () => {
		const assignments = createFoldAssignments(rowCount, 3, 5, targets);
		const source = rawSource(rows, columns, targets);
		const records: FoldRecord[] = [];
		const recorder = recordTrainCalls(
			recordFolds(records, (fold) => split(assignments, fold).hold, rows)
		);
		try {
			await crossValidate({
				algorithm: 'logistic-regression',
				data: source.make('provider') as DatasetProvider,
				folds: 3,
				scoring: 'accuracy',
				options,
				randomState: 5,
				preprocessing: { columns: source.columns }
			}).result;
		} finally {
			recorder.restore();
		}
		expect(recorder.calls.train).toBe(3);
		for (let fold = 0; fold < 3; fold += 1) {
			const { train, hold } = split(assignments, fold);
			expectRecordsMatch(records[fold], await manualRecord(rows, targets, train, hold));
		}
	}, 30000);

	test('changing an outer holdout leaves that fold fitted state identical', async () => {
		const assignments = createFoldAssignments(rowCount, 3, 5, targets);
		const { hold } = split(assignments, 1);
		const changed = rows.map((row, index) =>
			hold.includes(index) && typeof row[0] === 'number' ? [row[0] + 1000, row[1]] : row
		) as TabularRows;
		const states: FittedTabularPreprocessorState[][] = [];
		for (const cells of [rows, changed]) {
			const source = rawSource(cells, columns, targets);
			const records: FoldRecord[] = [];
			const recorder = recordTrainCalls(
				recordFolds(records, (fold) => split(assignments, fold).hold, cells)
			);
			try {
				await crossValidate({
					algorithm: 'logistic-regression',
					data: source.make('provider') as DatasetProvider,
					folds: 3,
					scoring: 'accuracy',
					options,
					randomState: 5,
					preprocessing: { columns: source.columns, standardize: true }
				}).result;
			} finally {
				recorder.restore();
			}
			states.push(records.map((record) => record.state));
		}
		expect(states[1]![1]).toEqual(states[0]![1]!);
		// The other folds learn from the changed rows, so their statistics move.
		expect(states[1]![0]).not.toEqual(states[0]![0]!);
		expect(states[1]![2]).not.toEqual(states[0]![2]!);
	}, 30000);

	test('applies a standardising transform fitted on the complement only', async () => {
		const source = rawSource(rows, columns, targets);
		const assignments = createFoldAssignments(rowCount, 3, 5, targets);
		const result = await crossValidate({
			algorithm: 'logistic-regression',
			data: source.make('provider') as DatasetProvider,
			folds: 3,
			scoring: 'accuracy',
			options,
			randomState: 5,
			preprocessing: { columns: source.columns, standardize: true }
		}).result;
		for (const fold of result.folds) {
			const { train, hold } = split(assignments, fold.foldIndex);
			const manual = await manualFold(
				train.map((row) => rows[row]!),
				train.map((row) => targets[row]!),
				hold.map((row) => rows[row]!),
				hold.map((row) => targets[row]!),
				true
			);
			expect(fold.score).toBeCloseTo(manual.accuracy, 12);
		}
		// Changing one holdout's values cannot change its own fit: only the other folds' fits move.
		const { hold } = split(assignments, 1);
		const changed = rows.map((row, index) =>
			hold.includes(index) && typeof row[0] === 'number' ? [row[0] + 1000, row[1]] : row
		) as TabularRows;
		const source2 = rawSource(changed, columns, targets);
		const result2 = await crossValidate({
			algorithm: 'logistic-regression',
			data: source2.make('provider') as DatasetProvider,
			folds: 3,
			scoring: 'accuracy',
			options,
			randomState: 5,
			preprocessing: { columns: source2.columns, standardize: true }
		}).result;
		const { train, hold: same } = split(assignments, 1);
		const manual = await manualFold(
			train.map((row) => changed[row]!),
			train.map((row) => targets[row]!),
			same.map((row) => changed[row]!),
			same.map((row) => targets[row]!),
			true
		);
		expect(result2.folds[1]!.featureNamesOut).toEqual(result.folds[1]!.featureNamesOut!);
		expect(result2.folds[1]!.score).toBeCloseTo(manual.accuracy, 12);
	}, 30000);

	test('rejects an all-missing training column and unwritten provider cells', async () => {
		// Only fold 0's rows observe x, so fold 0's training complement has no observed value.
		const firstSplit = createFoldAssignments(rowCount, 2, 1, targets);
		const missing: TabularRows = rows.map((row, index) => [
			firstSplit[index] === 0 ? (row[0] ?? 1) : null,
			row[1]
		]);
		const first = rawSource(missing, columns, targets);
		const run = crossValidate({
			algorithm: 'logistic-regression',
			data: first.make('provider') as DatasetProvider,
			folds: 2,
			scoring: 'accuracy',
			options,
			randomState: 1,
			preprocessing: { columns: first.columns }
		});
		const failed = await rejection(run.result);
		expect(codeOf(failed)).toBe('invalid-request');
		const lazy: DatasetProvider = {
			sampleCount: rowCount,
			featureCount: 2,
			targetCount: 1,
			load: async (_features, labels) => {
				labels?.set(targets);
			}
		};
		const unwritten = await rejection(
			crossValidate({
				algorithm: 'logistic-regression',
				data: lazy,
				folds: 2,
				scoring: 'accuracy',
				options,
				preprocessing: { columns: first.columns }
			}).result
		);
		expect(codeOf(unwritten)).toBe('invalid-request');
		// Metadata problems are found before the provider is loaded.
		const probe = rawSource(rows, columns, targets);
		const bad = await rejection(
			crossValidate({
				algorithm: 'logistic-regression',
				data: probe.make('provider') as DatasetProvider,
				folds: 2,
				scoring: 'accuracy',
				options,
				preprocessing: { columns: [first.columns[0]!] }
			}).result
		);
		expect(codeOf(bad)).toBe('invalid-request');
		expect(probe.reads.count).toBe(0);
	});

	test('the optional refit owns its transformer and agrees with a direct full-data fit', async () => {
		const source = rawSource(rows, columns, targets);
		const result = await crossValidate({
			algorithm: 'logistic-regression',
			data: source.make('provider') as DatasetProvider,
			folds: 3,
			scoring: 'accuracy',
			options,
			randomState: 5,
			refit: true,
			preprocessing: { columns: source.columns }
		}).result;
		const direct = await createTrainingClient().train({
			algorithm: 'logistic-regression',
			options,
			preprocessing: { columns: source.columns },
			data: rawSource(rows, columns, targets).make()
		}).result;
		expect(result.refit!.preprocessor).toBeInstanceOf(FittedTabularPreprocessor);
		expect(result.refit!.featureNamesOut).toEqual(direct.featureNamesOut!);
		expect(result.refit!.outputColumns).toEqual(direct.outputColumns!);
		expect(JSON.stringify(result.refit!.preprocessor!.toJSON())).toBe(
			JSON.stringify(direct.preprocessor!.toJSON())
		);
		const probe: TabularRows = [
			[10, 'a'],
			[null, 'c'],
			[30, 'never-seen']
		];
		expect(
			(result.refit!.model as LogisticRegression).predict(
				result.refit!.preprocessor!.transform(probe)
			)
		).toEqual(direct.model.predict(direct.preprocessor!.transform(probe)));
		const without = await crossValidate({
			algorithm: 'logistic-regression',
			data: rawSource(rows, columns, targets).make('provider') as DatasetProvider,
			folds: 3,
			scoring: 'accuracy',
			options,
			randomState: 5,
			preprocessing: { columns: source.columns }
		}).result;
		expect(without.refit).toBeUndefined();
		// Partition bytes do not depend on preprocessing.
		expect(result.folds.map((fold) => Array.from(fold.validationIndices))).toEqual(
			without.folds.map((fold) => Array.from(fold.validationIndices))
		);
		// Dense inputs carry no mapping anywhere.
		const matrix = referenceEncoding(rows, rows, columns).matrix;
		const dense = await crossValidate({
			algorithm: 'logistic-regression',
			data: {
				sampleCount: rowCount,
				featureCount: matrix[0]!.length,
				targetCount: 1,
				load: async (features, labels) => {
					features.set(matrix.flat());
					labels?.set(targets);
				}
			},
			folds: 3,
			scoring: 'accuracy',
			options,
			randomState: 5,
			refit: true
		}).result;
		// A dense run with the same seed returns the same partition bytes as both opt-in runs.
		expect(dense.folds.map((fold) => Array.from(fold.validationIndices))).toEqual(
			result.folds.map((fold) => Array.from(fold.validationIndices))
		);
		expect(dense.folds.every((fold) => !('featureNamesOut' in fold))).toBe(true);
		expect(dense.folds.every((fold) => !('outputColumns' in fold))).toBe(true);
		expect('preprocessor' in dense.refit!).toBe(false);
		expect('featureNamesOut' in dense.refit!).toBe(false);
		dense.refit!.model;
	}, 30000);

	test('an outer-holdout overflow fails before prediction, disposes the model and stops the run', async () => {
		const unit = [{ name: 'x', kind: 'numeric' as const }];
		const count = 12;
		const labels = Array.from({ length: count }, (_, row) => row % 2);
		const assignments = createFoldAssignments(count, 3, 7, labels);
		const first = split(assignments, 0);
		// The first holdout holds the extreme value; its complement has equal class counts.
		const values: TabularRows = Array.from({ length: count }, (_, row) => [row % 2]);
		const extreme = first.hold[0]!;
		values[extreme] = [Number.MAX_VALUE];
		const complement = first.train.map((row) => labels[row]!);
		expect(complement.filter((value) => value === 0).length).toBe(
			complement.filter((value) => value === 1).length
		);
		const source = rawSource(values, unit, labels);
		const predict = spyOn(SVC.prototype, 'predict');
		const dispose = spyOn(SVC.prototype, 'dispose');
		try {
			const events: CrossValidationEvent[] = [];
			const run = crossValidate({
				algorithm: 'support-vector-classifier',
				data: source.make('provider') as DatasetProvider,
				folds: 3,
				scoring: 'accuracy',
				options: { kernel: 'linear' },
				randomState: 7,
				preprocessing: { columns: source.columns, standardize: true }
			});
			const watching = (async () => {
				for await (const event of run.events) events.push(event);
			})();
			expect(codeOf(await rejection(run.result))).toBe('numerical-failure');
			await watching;
			expect(predict).not.toHaveBeenCalled();
			expect(dispose).toHaveBeenCalled();
			expect(events.filter((event) => event.type === 'fold-start')).toHaveLength(1);
		} finally {
			predict.mockRestore();
			dispose.mockRestore();
		}
	}, 30000);

	test('stops between folds when the caller cancels', async () => {
		const source = rawSource(rows, columns, targets);
		const controller = new AbortController();
		const run = crossValidate(
			{
				algorithm: 'logistic-regression',
				data: source.make('provider') as DatasetProvider,
				folds: 3,
				scoring: 'accuracy',
				options,
				randomState: 5,
				preprocessing: { columns: source.columns }
			},
			{ signal: controller.signal }
		);
		const seen: string[] = [];
		const watching = (async () => {
			for await (const event of run.events) {
				seen.push(event.type);
				if (event.type === 'fold-complete') controller.abort();
			}
		})();
		expect(((await rejection(run.result)) as Error).name).toBe('AbortError');
		await watching;
		expect(seen.filter((type) => type === 'fold-start').length).toBeLessThan(3);
		expect(seen).not.toContain('refit-start');
		expect(source.reads.count).toBe(1);
	}, 30000);
});

describe('nested cross-validation with tabular preprocessing', () => {
	const nestedBase = {
		algorithm: 'logistic-regression' as const,
		outerFolds: 3,
		innerFolds: 2,
		searchSpace: { learningRate: { kind: 'categorical' as const, values: [0.05] } },
		baseOptions: { solver: 'sgd' as const, maxIter: 40, tol: 0 },
		scoring: 'accuracy' as const,
		strategy: { kind: 'random-search' as const, nTrials: 1, randomState: 2 },
		randomState: 5
	};

	test('exposes datetime output mappings on folds, hooks and refit', async () => {
		const schema = [
			{ name: 'x', kind: 'numeric' },
			{ name: 'c', kind: 'categorical' },
			{ name: 'when', kind: 'datetime' }
		] as const;
		const source = rawSource(
			targets.map((_, i) => [
				i,
				i % 2 ? 'a' : 'b',
				i === 0 ? null : 1704067200000 + i * 86400000
			]),
			schema,
			targets
		);
		const seen: { names: readonly string[]; columns: unknown }[] = [];
		let refitMapping: unknown;
		const result = await nestedCrossValidate(
			{
				...nestedBase,
				data: source.make('provider') as DatasetProvider,
				preprocessing: { columns: source.columns },
				refit: true
			},
			{
				onModel: (model, context) => {
					const p = context.preprocessing!;
					expect(
						p.outputColumns.filter((column) => column.role === 'datetime')
					).toHaveLength(5);
					expect(p.featureNamesOut.length).toBe(
						(model as LogisticRegression).coef_!.shape.at(-1)
					);
					if (context.kind === 'fold')
						seen.push({ names: p.featureNamesOut, columns: p.outputColumns });
					else refitMapping = p.outputColumns;
				}
			}
		).result;
		result.folds.forEach((fold, i) => {
			expect(fold.featureNamesOut).toEqual(seen[i]!.names);
			expect(fold.outputColumns).toEqual(seen[i]!.columns);
		});
		expect(result.refit!.featureNamesOut!.length).toBe(
			(result.refit!.model as LogisticRegression).coef_!.shape.at(-1)
		);
		expect(result.refit!.outputColumns).toEqual(refitMapping);
	});

	test('propagates unknown outer-holdout categories and allows ignore', async () => {
		const assignments = createFoldAssignments(rowCount, 3, 5, targets);
		const special = assignments.findIndex((fold) => fold === 0);
		const cells = rows.map(
			(row, index) => [row[0]!, index === special ? 'c' : index % 2 ? 'a' : 'b'] as const
		);
		for (const unknown of ['error', 'ignore'] as const) {
			const source = rawSource(cells, columns, targets);
			const run = nestedCrossValidate({
				...nestedBase,
				data: source.make('provider') as DatasetProvider,
				preprocessing: {
					columns: source.columns,
					categorical: { encoding: { kind: 'one-hot', unknown } }
				}
			});
			if (unknown === 'ignore')
				expect(
					(await run.result).folds[0]!.outputColumns!.some(
						(column) => column.role === 'category' && column.category === 'c'
					)
				).toBe(false);
			else {
				const error = await rejection(run.result);
				expect(codeOf(error)).toBe('invalid-request');
				expect((error as Error).message).toContain('colour');
				expect((error as Error).message).toContain('fold');
			}
		}
	}, 30000);

	test('scores each outer holdout with the winner learnt on its outer-training rows only', async () => {
		const source = rawSource(rows, columns, targets);
		const assignments = createFoldAssignments(rowCount, 3, 5, targets);
		const run = nestedCrossValidate({
			...nestedBase,
			data: source.make('provider') as DatasetProvider,
			preprocessing: { columns: source.columns },
			includeMetrics: true
		});
		const result = await run.result;
		let correct = 0;
		for (const fold of result.folds) {
			const { train, hold } = split(assignments, fold.foldIndex);
			expect(Array.from(fold.validationIndices)).toEqual(hold);
			const manual = await manualFold(
				train.map((row) => rows[row]!),
				train.map((row) => targets[row]!),
				hold.map((row) => rows[row]!),
				hold.map((row) => targets[row]!)
			);
			expect(fold.featureNamesOut).toEqual(manual.names);
			expect(fold.outputColumns).toHaveLength(manual.names.length);
			expect(fold.score).toBeCloseTo(manual.accuracy, 12);
			correct += Math.round(manual.accuracy * hold.length);
		}
		expect(source.reads.count).toBe(1);
		// Pooled out-of-fold output is in source order and covers every row once.
		if (result.metrics?.task !== 'binary') throw new Error('Expected a binary report.');
		expect(result.metrics.sampleCount).toBe(rowCount);
		expect(result.metrics.accuracy).toBeCloseTo(correct / rowCount, 12);
	}, 60000);

	test('nested refit learns its transformer on all rows and matches a direct fit', async () => {
		const source = rawSource(rows, columns, targets);
		const plain = await nestedCrossValidate({
			...nestedBase,
			data: rawSource(rows, columns, targets).make('provider') as DatasetProvider,
			preprocessing: { columns: source.columns }
		}).result;
		const result = await nestedCrossValidate({
			...nestedBase,
			data: source.make('provider') as DatasetProvider,
			preprocessing: { columns: source.columns },
			refit: true
		}).result;
		expect(result.folds.map((fold) => fold.score)).toEqual(
			plain.folds.map((fold) => fold.score)
		);
		const refit = result.refit!;
		const direct = await createTrainingClient().train({
			algorithm: 'logistic-regression',
			options: { ...nestedBase.baseOptions, ...refit.bestParams },
			preprocessing: { columns: source.columns },
			data: rawSource(rows, columns, targets).make()
		}).result;
		expect(refit.featureNamesOut).toEqual(direct.featureNamesOut!);
		expect(refit.outputColumns).toEqual(direct.outputColumns!);
		expect(JSON.stringify(refit.preprocessor!.toJSON())).toBe(
			JSON.stringify(direct.preprocessor!.toJSON())
		);
		const probe: TabularRows = [
			[10, 'a'],
			[null, 'c'],
			[30, 'never-seen']
		];
		expect(refit.model.predict(refit.preprocessor!.transform(probe))).toEqual(
			direct.model.predict(direct.preprocessor!.transform(probe))
		);
	}, 60000);

	test('each recorded outer fold equals the manual complement fit, held-out matrix and predictions', async () => {
		const assignments = createFoldAssignments(rowCount, 3, 5, targets);
		const source = rawSource(rows, columns, targets);
		const records: FoldRecord[] = [];
		const recorder = recordTrainCalls(
			recordFolds(records, (fold) => split(assignments, fold).hold, rows)
		);
		try {
			await nestedCrossValidate({
				...nestedBase,
				data: source.make('provider') as DatasetProvider,
				preprocessing: { columns: source.columns }
			}).result;
		} finally {
			recorder.restore();
		}
		expect(recorder.calls.train).toBe(3);
		for (let fold = 0; fold < 3; fold += 1) {
			const { train, hold } = split(assignments, fold);
			expectRecordsMatch(records[fold], await manualRecord(rows, targets, train, hold));
		}
	}, 60000);

	test('changing an outer holdout leaves that fold fitted state identical', async () => {
		const assignments = createFoldAssignments(rowCount, 3, 5, targets);
		const { hold } = split(assignments, 1);
		const changed = rows.map((row, index) =>
			hold.includes(index) && typeof row[0] === 'number' ? [row[0] + 1000, row[1]] : row
		) as TabularRows;
		const states: FittedTabularPreprocessorState[][] = [];
		for (const cells of [rows, changed]) {
			const source = rawSource(cells, columns, targets);
			const records: FoldRecord[] = [];
			const recorder = recordTrainCalls(
				recordFolds(records, (fold) => split(assignments, fold).hold, cells)
			);
			try {
				await nestedCrossValidate({
					...nestedBase,
					data: source.make('provider') as DatasetProvider,
					preprocessing: { columns: source.columns, standardize: true }
				}).result;
			} finally {
				recorder.restore();
			}
			states.push(records.map((record) => record.state));
		}
		expect(states[1]![1]).toEqual(states[0]![1]!);
		expect(states[1]![0]).not.toEqual(states[0]![0]!);
		expect(states[1]![2]).not.toEqual(states[0]![2]!);
	}, 120000);

	test('a dense nested run returns the same partitions and omits every mapping', async () => {
		const source = rawSource(rows, columns, targets);
		const opted = await nestedCrossValidate({
			...nestedBase,
			data: source.make('provider') as DatasetProvider,
			preprocessing: { columns: source.columns }
		}).result;
		const matrix = referenceEncoding(rows, rows, columns).matrix;
		const dense = await nestedCrossValidate({
			...nestedBase,
			data: {
				sampleCount: rowCount,
				featureCount: matrix[0]!.length,
				targetCount: 1,
				load: async (features, labels) => {
					features.set(matrix.flat());
					labels?.set(targets);
				}
			}
		}).result;
		expect(dense.folds.map((fold) => Array.from(fold.validationIndices))).toEqual(
			opted.folds.map((fold) => Array.from(fold.validationIndices))
		);
		expect(opted.folds.every((fold) => fold.featureNamesOut !== undefined)).toBe(true);
		expect(dense.folds.every((fold) => !('featureNamesOut' in fold))).toBe(true);
		expect(dense.folds.every((fold) => !('outputColumns' in fold))).toBe(true);
	}, 60000);

	test('a nested PCA pipeline matches one manual encoding before each PCA fit', async () => {
		const single = [{ name: 'g', kind: 'categorical' as const }];
		const cells: TabularRows = Array.from({ length: 24 }, (_, row) => [
			['p', 'q', 'r'][row % 3]!
		]);
		const labels = Array.from({ length: 24 }, (_, row) => (row >> 1) % 2);
		const pipeline = {
			algorithm: 'pca-pipeline' as const,
			pipelineEstimator: {
				algorithm: 'logistic-regression' as const,
				options: { solver: 'sgd' as const, learningRate: 0.1, maxIter: 20, tol: 0 }
			},
			outerFolds: 2,
			innerFolds: 2,
			searchSpace: { 'pca.nComponents': { kind: 'categorical' as const, values: [2] } },
			baseOptions: { pcaOptions: { center: true } },
			scoring: 'accuracy' as const,
			strategy: { kind: 'random-search' as const, nTrials: 1, randomState: 1 },
			randomState: 3
		};
		const source = rawSource(cells, single, labels);
		const opted = await nestedCrossValidate({
			...pipeline,
			data: source.make('provider') as DatasetProvider,
			preprocessing: { columns: source.columns }
		}).result;
		const matrix = referenceEncoding(cells, cells, single).matrix;
		const manual = await nestedCrossValidate({
			...pipeline,
			data: {
				sampleCount: 24,
				featureCount: 3,
				targetCount: 1,
				load: async (features, targetValues) => {
					features.set(matrix.flat());
					targetValues?.set(labels);
				}
			}
		}).result;
		expect(opted.folds.map((fold) => Array.from(fold.validationIndices))).toEqual(
			manual.folds.map((fold) => Array.from(fold.validationIndices))
		);
		expect(opted.meanScore).toBeCloseTo(manual.meanScore, 12);
		expect(opted.folds.every((fold) => fold.featureNamesOut?.length === 3)).toBe(true);
	}, 60000);

	test('rejects an embedded schema before loading the provider or starting a search', async () => {
		const source = rawSource(rows, columns, targets);
		for (const value of [{ columns: source.columns }, undefined]) {
			const error = await rejection(
				nestedCrossValidate({
					...nestedBase,
					algorithm: 'pca-pipeline',
					pipelineEstimator: {
						algorithm: 'logistic-regression',
						preprocessing: value
					} as never,
					searchSpace: { 'pca.nComponents': { kind: 'categorical', values: [1] } },
					baseOptions: undefined,
					data: source.make('provider') as DatasetProvider,
					preprocessing: { columns: source.columns }
				} as never).result
			);
			expect(codeOf(error)).toBe('invalid-request');
		}
		expect(source.reads.count).toBe(0);
	});

	test('fold-dependent component domains end the run before candidates are dispatched', async () => {
		// One row holds the rare category, so some fit always lacks it and has the narrower axis.
		const wide = [
			{ name: 'x', kind: 'numeric' as const },
			{ name: 'g', kind: 'categorical' as const, categories: ['p', 'q', 'rare'] }
		];
		const cells: TabularRows = Array.from({ length: 24 }, (_, row) => [
			row * 0.5,
			row === 9 ? 'rare' : row % 2 === 0 ? 'p' : 'q'
		]);
		const labels = Array.from({ length: 24 }, (_, row) => (row >> 1) % 2);
		const attempt = (values: number[]) => {
			const source = rawSource(cells, wide, labels);
			return nestedCrossValidate({
				algorithm: 'pca-pipeline',
				pipelineEstimator: {
					algorithm: 'logistic-regression',
					options: { solver: 'sgd', learningRate: 0.1, maxIter: 10, tol: 0 }
				},
				data: source.make('provider') as DatasetProvider,
				preprocessing: { columns: source.columns },
				outerFolds: 2,
				innerFolds: 2,
				searchSpace: { 'pca.nComponents': { kind: 'categorical', values } },
				scoring: 'accuracy',
				strategy: { kind: 'random-search', nTrials: 1, randomState: 1 },
				randomState: 2
			});
		};
		const dispatch = recordComputeDispatch();
		try {
			for (const values of [[3, 4], [4]]) {
				const run = attempt(values);
				const innerEvents: string[] = [];
				const watching = (async () => {
					for await (const event of run.events)
						if (event.type === 'inner-progress') innerEvents.push(event.event.type);
				})();
				const error = await rejection(run.result);
				await watching;
				expect([values, codeOf(error)]).toEqual([values, 'invalid-request']);
				expect(innerEvents).not.toContain('tuning-progress');
				// No worker was started and no candidate or PCA task was dispatched.
				expect(dispatch.log).toEqual({ workers: 0, executes: 0 });
			}
		} finally {
			dispatch.restore();
		}
		const control = recordComputeDispatch();
		try {
			const feasible = await attempt([1]).result;
			expect(feasible.folds).toHaveLength(2);
			// Control: the recorder sees the dispatch that the infeasible domains never reach.
			expect(control.log.executes).toBeGreaterThan(0);
		} finally {
			control.restore();
		}
	}, 60000);

	test('an outer-holdout overflow stops the run before the next fold starts', async () => {
		const unit = [{ name: 'x', kind: 'numeric' as const }];
		const count = 24;
		const labels = Array.from({ length: count }, (_, row) => row % 2);
		const assignments = createFoldAssignments(count, 2, 3, labels);
		const first = split(assignments, 0);
		const values: TabularRows = Array.from({ length: count }, (_, row) => [row % 2]);
		values[first.hold[0]!] = [Number.MAX_VALUE];
		const source = rawSource(values, unit, labels);
		// Inner searches predict too, so watch the magnitude of what reaches prediction instead.
		let largest = 0;
		const watch = (input: unknown) => {
			const values = (input as { toArray?: () => unknown }).toArray?.() ?? input;
			for (const value of [values].flat(3) as number[])
				if (typeof value === 'number') largest = Math.max(largest, Math.abs(value));
		};
		const originalPredict = LogisticRegression.prototype.predict;
		const originalProba = LogisticRegression.prototype.predictProba;
		const predict = spyOn(LogisticRegression.prototype, 'predict').mockImplementation(function (
			this: LogisticRegression,
			input
		) {
			watch(input);
			return originalPredict.call(this, input);
		});
		const proba = spyOn(LogisticRegression.prototype, 'predictProba').mockImplementation(
			function (this: LogisticRegression, input) {
				watch(input);
				return originalProba.call(this, input);
			}
		);
		try {
			const run = nestedCrossValidate({
				...nestedBase,
				outerFolds: 2,
				randomState: 3,
				data: source.make('provider') as DatasetProvider,
				preprocessing: { columns: source.columns, standardize: true }
			});
			const starts: number[] = [];
			const watching = (async () => {
				for await (const event of run.events)
					if (event.type === 'outer-fold-start') starts.push(event.foldIndex);
			})();
			expect(codeOf(await rejection(run.result))).toBe('numerical-failure');
			await watching;
			expect(starts).toEqual([0]);
			expect(predict.mock.calls.length + proba.mock.calls.length).toBeGreaterThan(0);
			expect(largest).toBeLessThan(1e100);
		} finally {
			predict.mockRestore();
			proba.mockRestore();
		}
	}, 60000);
});

/** Independent ordinary least squares through the normal equations, with Gauss-Jordan pivoting. */
function olsPredict(train: number[][], y: number[], hold: number[][]): number[] {
	const width = train[0]!.length;
	const system = Array.from({ length: width }, (_, i) => [
		...Array.from({ length: width }, (_, j) =>
			train.reduce((sum, row) => sum + row[i]! * row[j]!, 0)
		),
		train.reduce((sum, row, index) => sum + row[i]! * y[index]!, 0)
	]);
	for (let column = 0; column < width; column += 1) {
		let pivot = column;
		for (let row = column + 1; row < width; row += 1)
			if (Math.abs(system[row]![column]!) > Math.abs(system[pivot]![column]!)) pivot = row;
		[system[column], system[pivot]] = [system[pivot]!, system[column]!];
		for (let row = 0; row < width; row += 1) {
			if (row === column) continue;
			const factor = system[row]![column]! / system[column]![column]!;
			for (let k = column; k <= width; k += 1)
				system[row]![k]! -= factor * system[column]![k]!;
		}
	}
	const beta = system.map((row, index) => row[width]! / row[index]!);
	return hold.map((row) => row.reduce((sum, value, index) => sum + value * beta[index]!, 0));
}

function r2Of(actual: number[], predicted: number[]): number {
	const mean = actual.reduce((a, b) => a + b, 0) / actual.length;
	const residual = actual.reduce((sum, value, i) => sum + (value - predicted[i]!) ** 2, 0);
	const total = actual.reduce((sum, value) => sum + (value - mean) ** 2, 0);
	return 1 - residual / total;
}

describe('nested adjusted R-squared uses the fitted predictor count', () => {
	const design = [
		{ name: 'x', kind: 'numeric' as const },
		{ name: 'constant', kind: 'numeric' as const },
		{ name: 'g', kind: 'categorical' as const, categories: ['A', 'B'] }
	];
	const count = 15;
	const assignments = createFoldAssignments(count, 3, 11);
	const holdRows = (fold: number) => split(assignments, fold).hold;
	const targetsOf = (cells: TabularRows) => cells.map((row) => (row[0] as number) ** 2);
	const search = (cells: TabularRows) => {
		const source = rawSource(cells, design, targetsOf(cells));
		return nestedCrossValidate({
			algorithm: 'linear-regression',
			data: source.make('provider') as DatasetProvider,
			preprocessing: { columns: source.columns },
			outerFolds: 3,
			innerFolds: 2,
			searchSpace: { fitIntercept: { kind: 'categorical', values: [true] } },
			baseOptions: { solver: 'ols', penalty: 'none' },
			scoring: 'r2',
			includeMetrics: true,
			strategy: { kind: 'random-search', nTrials: 1 },
			randomState: 11
		});
	};

	test('unequal counts give per-fold and pooled availability from each fit', async () => {
		const bRow = holdRows(0)[0]!;
		const cells: TabularRows = Array.from({ length: count }, (_, row) => [
			row + 1,
			5,
			row === bRow ? 'B' : 'A'
		]);
		const result = await search(cells).result;
		const [held, ...others] = result.folds;
		// The fold holding out the only 'B' fits three columns: x, the constant and an all-one indicator.
		if (held?.metrics?.task !== 'regression') throw new Error('Expected a regression report.');
		expect(held.featureNamesOut).toHaveLength(3);
		expect(held.metrics.adjustedR2.available).toBe(true);
		// Independent fit: with no 'B' row in the complement the column space is {1, x}.
		const trainRows = Array.from({ length: count }, (_, row) => row).filter(
			(row) => !holdRows(0).includes(row)
		);
		const holdOut = holdRows(0);
		const predicted = olsPredict(
			trainRows.map((row) => [1, row + 1]),
			trainRows.map((row) => (row + 1) ** 2),
			holdOut.map((row) => [1, row + 1])
		);
		const independent = r2Of(
			holdOut.map((row) => (row + 1) ** 2),
			predicted
		);
		expect(held.metrics.r2).toBeCloseTo(independent, 6);
		// Three fitted columns and five held-out rows leave 5 - 3 - 1 = 1 degree of freedom.
		expect(held.metrics.adjustedR2.available).toBe(true);
		if (held.metrics.adjustedR2.available)
			expect(held.metrics.adjustedR2.value).toBeCloseTo(1 - 4 * (1 - independent), 6);
		for (const fold of others) {
			expect(fold.featureNamesOut).toHaveLength(4);
			if (fold.metrics?.task !== 'regression')
				throw new Error('Expected a regression report.');
			expect(fold.metrics.adjustedR2).toEqual({
				available: false,
				reason: 'insufficient-degrees-of-freedom'
			});
		}
		if (result.metrics?.task !== 'regression') throw new Error('Expected a pooled report.');
		expect(result.metrics.adjustedR2).toEqual({ available: false, reason: 'not-applicable' });
	}, 60000);

	test('equal counts pool over all rows with that count', async () => {
		const first = holdRows(0)[0]!;
		const second = holdRows(1)[0]!;
		const cells: TabularRows = Array.from({ length: count }, (_, row) => [
			row + 1,
			5,
			row === first || row === second ? 'B' : 'A'
		]);
		const result = await search(cells).result;
		for (const fold of result.folds) expect(fold.featureNamesOut).toHaveLength(4);
		if (result.metrics?.task !== 'regression') throw new Error('Expected a pooled report.');
		expect(result.metrics.adjustedR2.available).toBe(true);
		// Independent pooled predictions: each fold fits {1, x, indicator of B} on its complement.
		const all = Array.from({ length: count }, (_, row) => row);
		const pooledPredicted = new Array<number>(count).fill(0);
		for (let fold = 0; fold < 3; fold += 1) {
			const hold = holdRows(fold);
			const fit = all.filter((row) => !hold.includes(row));
			const design = (row: number) => [1, row + 1, row === first || row === second ? 1 : 0];
			const predicted = olsPredict(
				fit.map(design),
				fit.map((row) => (row + 1) ** 2),
				hold.map(design)
			);
			hold.forEach((row, index) => (pooledPredicted[row] = predicted[index]!));
		}
		const pooledR2 = r2Of(
			all.map((row) => (row + 1) ** 2),
			pooledPredicted
		);
		expect(result.metrics.r2).toBeCloseTo(pooledR2, 6);
		if (result.metrics.adjustedR2.available)
			expect(result.metrics.adjustedR2.value).toBeCloseTo(
				1 - ((1 - pooledR2) * (count - 1)) / (count - 4 - 1),
				6
			);
	}, 60000);
});

describe('onModel hook with tabular preprocessing', () => {
	const nestedBase = {
		algorithm: 'logistic-regression' as const,
		outerFolds: 3,
		innerFolds: 2,
		searchSpace: { learningRate: { kind: 'categorical' as const, values: [0.05] } },
		baseOptions: { solver: 'sgd' as const, maxIter: 40, tol: 0 },
		scoring: 'accuracy' as const,
		strategy: { kind: 'random-search' as const, nTrials: 1, randomState: 2 },
		randomState: 5
	};
	interface Seen {
		kind: string;
		foldIndex?: number;
		featureNamesOut: readonly string[];
		trainingShape: readonly number[];
		trainingDtype: string;
		training: number[];
		validationShape?: readonly number[];
		validationDtype?: string;
		validation?: number[];
		accuracy?: number;
		retrainedMatches?: boolean;
		disposalsInsideHook: number[];
		tensors: NumericTensor[];
		trainingTargets: number[];
		trainingIndices: number[];
		validationIndices?: number[];
	}
	/** Inspect one hook call; the hook runs with every tensor still undisposed. */
	async function inspect(
		model: {
			predict(x: unknown): unknown[];
		},
		context: FittedModelContext,
		counters: number[][]
	): Promise<Seen> {
		const pre = context.preprocessing;
		if (!pre) throw new Error('Expected preprocessing context.');
		const tensors = [pre.trainingFeatures, pre.validationFeatures].filter(
			(t): t is NumericTensor => t !== undefined
		);
		const counts = tensors.map(() => 0);
		counters.push(counts);
		tensors.forEach((tensor, index) => {
			const dispose = tensor.dispose.bind(tensor);
			tensor.dispose = () => {
				counts[index]! += 1;
				dispose();
			};
		});
		const seen: Seen = {
			kind: context.kind,
			...(context.kind === 'fold' ? { foldIndex: context.foldIndex } : {}),
			featureNamesOut: pre.featureNamesOut,
			trainingShape: pre.trainingFeatures.shape,
			trainingDtype: pre.trainingFeatures.dtype,
			training: Array.from(pre.trainingFeatures.data, Number),
			disposalsInsideHook: [...counts],
			tensors,
			trainingTargets: Array.from(context.trainingIndices, (row) => targets[row]!),
			trainingIndices: Array.from(context.trainingIndices),
			...(context.kind === 'refit'
				? {}
				: { validationIndices: Array.from(context.validationIndices) })
		};
		if (pre.validationFeatures) {
			seen.validationShape = pre.validationFeatures.shape;
			seen.validationDtype = pre.validationFeatures.dtype;
			seen.validation = Array.from(pre.validationFeatures.data, Number);
			if (context.kind !== 'refit') {
				const predicted = model.predict(pre.validationFeatures);
				seen.accuracy =
					predicted.filter(
						(value, i) =>
							value === ['no', 'yes'][targets[context.validationIndices[i]!]!]
					).length / context.validationIndices.length;
				const retrained = (
					await createTrainingClient().train({
						algorithm: 'logistic-regression',
						options,
						classLabels: ['no', 'yes'],
						data: denseData(
							Array.from({ length: pre.trainingFeatures.shape[0]! }, (_, row) =>
								Array.from(
									Array.from(pre.trainingFeatures.data, Number).slice(
										row * pre.featureNamesOut.length,
										(row + 1) * pre.featureNamesOut.length
									)
								)
							),
							seen.trainingTargets
						)
					}).result
				).model;
				seen.retrainedMatches =
					JSON.stringify(retrained.predict(pre.validationFeatures)) ===
					JSON.stringify(predicted);
			}
		}
		return seen;
	}
	function expectContext(
		seen: Seen,
		fitRows: number[],
		holdRows: number[] | undefined,
		fold?: { featureNamesOut?: readonly string[]; score: number }
	) {
		const reference = referenceEncoding(
			fitRows.map((row) => rows[row]!),
			fitRows.map((row) => rows[row]!),
			columns
		);
		expect(seen.featureNamesOut).toEqual(reference.names);
		if (fold) expect(seen.featureNamesOut).toEqual(fold.featureNamesOut!);
		expect(seen.trainingDtype).toBe('float64');
		expect(seen.trainingShape).toEqual([fitRows.length, reference.names.length]);
		const flat = reference.matrix.flat();
		flat.forEach((value, i) => expect(seen.training[i]!).toBeCloseTo(value, 12));
		expect(seen.trainingIndices).toEqual(fitRows);
		if (holdRows) {
			const held = referenceEncoding(
				fitRows.map((row) => rows[row]!),
				holdRows.map((row) => rows[row]!),
				columns
			);
			expect(seen.validationDtype).toBe('float64');
			expect(seen.validationShape).toEqual([holdRows.length, reference.names.length]);
			held.matrix
				.flat()
				.forEach((value, i) => expect(seen.validation![i]!).toBeCloseTo(value, 12));
			expect(seen.accuracy).toBeCloseTo(fold!.score, 12);
			expect(seen.retrainedMatches).toBe(true);
		} else {
			expect(seen.validationShape).toBeUndefined();
		}
		// Exactly one disposal per tensor, and none while the hook was still running.
		expect(seen.disposalsInsideHook.every((count) => count === 0)).toBe(true);
	}

	test('fixed CV hands fold and refit hooks owned float64 tensors rebuilt from the frozen transformer', async () => {
		const source = rawSource(rows, columns, targets);
		const assignments = createFoldAssignments(rowCount, 3, 5, targets);
		const seen: Seen[] = [];
		const counters: number[][] = [];
		const result = await crossValidate(
			{
				algorithm: 'logistic-regression',
				data: source.make('provider') as DatasetProvider,
				folds: 3,
				scoring: 'accuracy',
				classLabels: ['no', 'yes'],
				options,
				randomState: 5,
				refit: true,
				preprocessing: { columns: source.columns }
			},
			{
				onModel: async (model, context) => {
					seen.push(await inspect(model, context, counters));
				}
			}
		).result;
		expect(seen.map((entry) => entry.kind)).toEqual(['fold', 'fold', 'fold', 'refit']);
		result.folds.forEach((fold, index) => {
			const { train, hold } = split(assignments, fold.foldIndex);
			expectContext(seen[index]!, train, hold, fold);
		});
		expectContext(
			seen[3]!,
			Array.from({ length: rowCount }, (_, row) => row),
			undefined
		);
		expect(seen[3]!.featureNamesOut).toEqual(result.refit!.featureNamesOut!);
		expect(counters.flat().every((count) => count === 1)).toBe(true);
		expect(counters.map((c) => c.length)).toEqual([2, 2, 2, 1]);
	}, 60000);

	test('nested CV hands outer-fold and refit hooks the same tensors', async () => {
		const source = rawSource(rows, columns, targets);
		const assignments = createFoldAssignments(rowCount, 3, 5, targets);
		const seen: Seen[] = [];
		const counters: number[][] = [];
		const result = await nestedCrossValidate(
			{
				...nestedBase,
				data: source.make('provider') as DatasetProvider,
				classLabels: ['no', 'yes'],
				preprocessing: { columns: source.columns },
				refit: true
			},
			{
				onModel: async (model, context) => {
					seen.push(await inspect(model as never, context, counters));
				}
			}
		).result;
		expect(seen.map((entry) => entry.kind)).toEqual(['fold', 'fold', 'fold', 'refit']);
		result.folds.forEach((fold, index) => {
			const { train, hold } = split(assignments, fold.foldIndex);
			expectContext(seen[index]!, train, hold, fold);
		});
		expectContext(
			seen[3]!,
			Array.from({ length: rowCount }, (_, row) => row),
			undefined
		);
		expect(seen[3]!.featureNamesOut).toEqual(result.refit!.featureNamesOut!);
		expect(counters.flat().every((count) => count === 1)).toBe(true);
	}, 60000);

	test('disposes both tensors once when the run is aborted during a pending hook', async () => {
		const source = rawSource(rows, columns, targets);
		const controller = new AbortController();
		const counts: number[] = [];
		let started!: () => void;
		const entered = new Promise<void>((resolve) => {
			started = resolve;
		});
		const run = crossValidate(
			{
				algorithm: 'logistic-regression',
				data: source.make('provider') as DatasetProvider,
				folds: 3,
				scoring: 'accuracy',
				classLabels: ['no', 'yes'],
				options,
				randomState: 5,
				preprocessing: { columns: source.columns }
			},
			{
				signal: controller.signal,
				onModel: (_model, context) => {
					const pre = context.preprocessing!;
					for (const tensor of [pre.trainingFeatures, pre.validationFeatures!]) {
						counts.push(0);
						const index = counts.length - 1;
						const dispose = tensor.dispose.bind(tensor);
						tensor.dispose = () => {
							counts[index]! += 1;
							dispose();
						};
					}
					started();
					return new Promise<void>(() => undefined);
				}
			}
		);
		await entered;
		controller.abort();
		await expect(run.result).rejects.toMatchObject({ name: 'AbortError' });
		expect(counts).toEqual([1, 1]);
	}, 60000);
});
