import { beforeAll, describe, expect, test } from 'bun:test';
import { add, array, matvec, reshape } from 'numpy-ts/core';
import {
	executeLinearTypeScriptTask,
	executeLinearWorkerTask
} from '../../training/worker-compute';
import type { WorkerTask } from '../../training/worker-protocol';
import {
	initializeLinearRegressionWasm,
	executeLinearRegressionWasmTask,
	linearRegressionWasmMemoryBytes
} from './linear-regression-wasm';

describe('LinearRegression WASM backend', () => {
	beforeAll(async () => {
		await initializeLinearRegressionWasm(
			new URL('./wasm/linear-regression.v2.wasm', import.meta.url)
		);
		expect(linearRegressionWasmMemoryBytes()).toBeGreaterThan(0);
	});

	test('matches the TypeScript reference for legacy OLS kernels', () => {
		const statisticsTask = {
			kind: 'linear-ols-statistics' as const,
			features: new Float64Array([1, 0, 0, 1, -1, 1, 2, 1]),
			targets: new Float64Array([2, -1, -3, 5]),
			rows: 4,
			columns: 2
		};
		const referenceStatistics = executeLinearTypeScriptTask(statisticsTask);
		const wasmStatistics = executeLinearRegressionWasmTask(statisticsTask);
		expect(wasmStatistics).toBeInstanceOf(Float64Array);
		expectCloseArray(wasmStatistics!, referenceStatistics);

		const solveTask = {
			kind: 'linear-ols-solve' as const,
			statistics: referenceStatistics,
			rows: 4,
			columns: 2,
			fitIntercept: true,
			regularization: 0,
			unregularizedFeatures: new Uint32Array()
		};
		const referenceSolution = executeLinearTypeScriptTask(solveTask);
		const wasmSolution = executeLinearRegressionWasmTask(solveTask);
		expect(wasmSolution).toBeInstanceOf(Float64Array);
		expectCloseArray(wasmSolution!, referenceSolution, 1e-8);

		const regularizedTask = {
			...solveTask,
			fitIntercept: false,
			regularization: 0.5,
			unregularizedFeatures: new Uint32Array([0])
		};
		expectCloseArray(
			executeLinearRegressionWasmTask(regularizedTask)!,
			executeLinearTypeScriptTask(regularizedTask),
			1e-8
		);
	});

	test('uses the initialized WASM provider for production Linear tasks', () => {
		const task = {
			kind: 'linear-qr-partial' as const,
			features: new Float64Array([1, 0, 0, 1, 1, 1]),
			targets: new Float64Array([2, -1, 1]),
			rows: 3,
			columns: 2,
			fitIntercept: true
		};
		const productionResult = executeLinearWorkerTask(task);
		const wasmResult = executeLinearRegressionWasmTask(task);
		expect(wasmResult).toBeInstanceOf(Float64Array);
		expectCloseArray(productionResult, wasmResult!);
		expect(productionResult.buffer).not.toBe(task.features.buffer);
	});

	test('checks cancellation before dispatching a numerical task', () => {
		expect(() => executeLinearWorkerTask({ kind: 'warmup' }, () => true)).toThrow(
			'__WEB_ML_CANCELLED__'
		);
	});

	test('conforms across least-squares designs, regularization, and intercept modes', () => {
		const cases = [
			{
				name: 'well-conditioned tall design',
				features: new Float64Array([1, 0, 0, 1, 1, 1, 2, -1, -1, 2, 3, 1]),
				targets: new Float64Array([3, -1, 2, 5, -2, 6]),
				rows: 6,
				columns: 2,
				fitIntercept: true,
				regularization: 0,
				unregularizedFeatures: new Uint32Array()
			},
			{
				name: 'collinear and rank-deficient design',
				features: new Float64Array([1, 2, 2, 4, 3, 6, 4, 8, 5, 10, 6, 12]),
				targets: new Float64Array([2, 4, 6, 8, 10, 12]),
				rows: 6,
				columns: 2,
				fitIntercept: true,
				regularization: 0,
				unregularizedFeatures: new Uint32Array()
			},
			{
				name: 'wide design without an intercept',
				features: new Float64Array([1, 0, 2, 0, 1, -1]),
				targets: new Float64Array([3, -2]),
				rows: 2,
				columns: 3,
				fitIntercept: false,
				regularization: 0,
				unregularizedFeatures: new Uint32Array()
			},
			{
				name: 'Ridge with an unpenalized intercept and feature',
				features: new Float64Array([0, 1, 1, 0, 2, 1, 3, -1, -1, 2]),
				targets: new Float64Array([1, 2, 2, 5, -1]),
				rows: 5,
				columns: 2,
				fitIntercept: true,
				regularization: 0.75,
				unregularizedFeatures: new Uint32Array([1])
			}
		];

		for (const design of cases) {
			const partialTask = {
				kind: 'linear-qr-partial' as const,
				features: design.features,
				targets: design.targets,
				rows: design.rows,
				columns: design.columns,
				fitIntercept: design.fitIntercept
			};
			const typeScriptPartial = executeLinearTypeScriptTask(partialTask);
			const wasmPartial = executeLinearRegressionWasmTask(partialTask)!;
			const solve = (partial: Float64Array): WorkerTask => ({
				kind: 'linear-qr-solve',
				partials: [partial],
				rows: design.rows,
				columns: design.columns,
				fitIntercept: design.fitIntercept,
				regularization: design.regularization,
				unregularizedFeatures: design.unregularizedFeatures,
				rankTolerance: Number.EPSILON * Math.max(design.rows, design.columns + 1)
			});
			const typeScriptSolution = executeLinearTypeScriptTask(
				solve(typeScriptPartial) as Extract<WorkerTask, { kind: 'linear-qr-solve' }>
			);
			const wasmSolution = executeLinearWorkerTask(
				solve(wasmPartial) as Extract<WorkerTask, { kind: 'linear-qr-solve' }>
			);
			expect(wasmSolution[design.columns + 2]).toBe(typeScriptSolution[design.columns + 2]);
			expectCloseArray(
				predict(design.features, design.rows, design.columns, wasmSolution),
				predict(design.features, design.rows, design.columns, typeScriptSolution),
				1e-7
			);
			expect(wasmSolution[design.columns + 1]).toBeCloseTo(
				typeScriptSolution[design.columns + 1]!,
				8
			);
		}
	});

	test('matches the TypeScript reference for SGD gradients', () => {
		const task = {
			kind: 'linear-gradient' as const,
			features: new Float64Array([1, 2, 2, -1, 3, 0]),
			targets: new Float64Array([3, 0, 7]),
			rows: 3,
			columns: 2,
			totalRows: 3,
			weights: new Float64Array([0.5, -0.25]),
			bias: 0.75
		};
		const expected = executeLinearTypeScriptTask(task);
		const actual = executeLinearWorkerTask(task);
		expectCloseArray(actual, expected, 1e-10);
	});

	test('applies deterministic proximal optimizer updates in both providers', () => {
		const task = {
			kind: 'optimizer-update' as const,
			state: new Float64Array([1.5, -0.25, 0.75]),
			partials: [
				new Float64Array([0.2, -0.3, 0.5, 2]),
				new Float64Array([0.1, 0.05, -0.25, 3])
			],
			parameterCount: 3,
			learningRate: 0.1,
			lossDivisor: 5,
			l1Rate: 0.05,
			l2Rate: 0.2,
			unregularizedParameters: new Uint32Array([2])
		};
		const expected = executeLinearTypeScriptTask(task);
		const actual = executeLinearWorkerTask(task);
		expectCloseArray(actual, expected, 1e-12);
		expectCloseArray(actual, executeLinearRegressionWasmTask(task)!, 1e-12);
		expect(actual[3]).toBeCloseTo(1, 12);
	});
});

/**
 * Compute predictions with numpy-ts to check provider outputs independently.
 *
 * @param features - Row-major feature values.
 * @param rows - Number of feature rows.
 * @param columns - Number of feature columns.
 * @param solution - Packed coefficients, intercept, loss, and rank.
 * @returns A copied vector of predictions.
 * @throws {Error} If the feature or solution shapes do not match.
 * @example
 * ```ts
 * const values = predict(new Float64Array([1, 2]), 1, 2, solution);
 * ```
 */
function predict(
	features: Float64Array,
	rows: number,
	columns: number,
	solution: Float64Array
): Float64Array {
	if (features.length !== rows * columns || solution.length !== columns + 3)
		throw new Error('Prediction test buffers have inconsistent shapes.');
	const design = reshape(array(features), [rows, columns]);
	const weights = array(solution.subarray(0, columns));
	const predictions = add(matvec(design, weights), solution[columns]!);
	return Float64Array.from(predictions.data as ArrayLike<number>, Number);
}

/**
 * Assert that two numeric buffers differ by no more than a relative tolerance.
 *
 * @param actual - Values returned by the backend under test.
 * @param expected - Values returned by the reference backend.
 * @param tolerance - Relative error allowed per value.
 * @returns Nothing when every element matches within tolerance.
 * @throws {Error} If lengths or values differ beyond tolerance.
 * @example
 * ```ts
 * expectCloseArray(new Float64Array([1]), new Float64Array([1]));
 * ```
 */
function expectCloseArray(actual: Float64Array, expected: Float64Array, tolerance = 1e-10): void {
	expect(actual.length).toBe(expected.length);
	for (let index = 0; index < actual.length; index += 1) {
		expect(Math.abs(actual[index]! - expected[index]!)).toBeLessThanOrEqual(
			tolerance * Math.max(1, Math.abs(expected[index]!))
		);
	}
}
