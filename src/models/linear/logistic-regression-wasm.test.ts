import { beforeAll, describe, expect, test } from 'bun:test';
import {
	executeLogisticRegressionWasmTask,
	initializeLogisticRegressionWasm,
	predictLogisticRegressionWasm
} from './logistic-regression-wasm';

describe('LogisticRegression WASM backend', () => {
	beforeAll(async () => {
		await initializeLogisticRegressionWasm(
			new URL('./wasm/logistic-regression.v1.wasm', import.meta.url)
		);
	});

	test('computes weighted shard gradients and stable binary cross-entropy', () => {
		const partial = executeLogisticRegressionWasmTask({
			kind: 'logistic-gradient',
			features: new Float64Array([0, 1]),
			targets: new Float64Array([0, 1]),
			sampleWeights: new Float64Array([1, 1]),
			normalizers: new Float64Array([2]),
			rows: 2,
			columns: 1,
			outputs: 1,
			weights: new Float64Array([0]),
			biases: new Float64Array([0])
		});
		expect(partial).toBeInstanceOf(Float64Array);
		expect(partial![0]).toBeCloseTo(-0.25, 12);
		expect(partial![1]).toBeCloseTo(0, 12);
		expect(partial![2]).toBeCloseTo(Math.log(2), 12);
	});

	test('reduces shards, applies proximal L1 and L2 updates, and returns copies', () => {
		const updated = executeLogisticRegressionWasmTask({
			kind: 'logistic-update',
			state: new Float64Array([0.05, 0]),
			partials: [new Float64Array([0, 0, 0]), new Float64Array([0, 0, 0])],
			columns: 1,
			outputs: 1,
			learningRate: 0.1,
			l1Rate: 0.2,
			l2Rate: 0.1,
			fitIntercept: true
		});
		expect(updated).toBeInstanceOf(Float64Array);
		expect(updated![0]).toBeCloseTo(0.0295, 12);
		expect(updated![1]).toBeCloseTo(0, 12);
	});

	test('predicts independent sigmoid outputs and rejects invalid dimensions', () => {
		const probabilities = predictLogisticRegressionWasm(
			new Float64Array([0, 1]),
			new Float64Array([1, -1]),
			new Float64Array([0, 0]),
			2,
			1,
			2
		);
		expect(probabilities).toBeInstanceOf(Float64Array);
		expect(probabilities![0]).toBeCloseTo(0.5, 12);
		expect(probabilities![1]).toBeCloseTo(0.5, 12);
		expect(probabilities![2]).toBeCloseTo(1 / (1 + Math.exp(-1)), 12);
		expect(probabilities![3]).toBeCloseTo(1 / (1 + Math.exp(1)), 12);
		expect(() =>
			predictLogisticRegressionWasm(
				new Float64Array([0]),
				new Float64Array([1]),
				new Float64Array([0]),
				2,
				1,
				1
			)
		).toThrow('features buffer does not match its dimensions');
	});
});
