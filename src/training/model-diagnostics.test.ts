import 'fake-indexeddb/auto';
import { describe, expect, test } from 'bun:test';
import { array, type NDArrayCore } from 'numpy-ts/core';
import { accuracyScore, f1Score } from '../metrics/classification';
import { meanSquaredError, r2Score } from '../metrics/regression';
import type { Classifier } from '../types';
import { categoricalTrainingData, loadIris, trainTestSplit } from '../../test/datasets';
import { ArrayDatasetProvider } from './DatasetProvider';
import { createTrainingClient } from './training-client';
import { diagnoseModel } from './model-diagnostics';

function provider(
	features: readonly number[],
	targets: readonly number[],
	columns = 1
): ArrayDatasetProvider {
	return new ArrayDatasetProvider(
		targets.length,
		columns,
		1,
		Float64Array.from(features),
		Float64Array.from(targets)
	);
}
function matrixProvider(X: NDArrayCore, targets: readonly number[]): ArrayDatasetProvider {
	const rows = X.shape[0]!,
		columns = X.shape[1]!;
	return provider(
		Array.from({ length: rows * columns }, (_, i) =>
			Number(X.get([Math.floor(i / columns), i % columns]))
		),
		targets,
		columns
	);
}

describe('diagnoseModel', () => {
	test('matches independently calculated Iris held-out classification metrics', async () => {
		const iris = loadIris();
		const split = trainTestSplit(iris.data.slice('0:100'), iris.targetLabels.slice(0, 100), {
			testSize: 0.2,
			randomState: 42
		});
		const packed = categoricalTrainingData(split.XTrain, split.yTrain);
		const model = (
			await createTrainingClient().train({
				algorithm: 'logistic-regression',
				data: packed.data,
				classLabels: packed.classLabels,
				options: { solver: 'sgd', learningRate: 0.1, maxIter: 100 }
			}).result
		).model;
		const labels = packed.classLabels;
		const predicted = model.predict(split.XTest);
		const expected = new Uint32Array(labels.length ** 2);
		for (let i = 0; i < predicted.length; i++)
			expected[
				labels.indexOf(split.yTest[i]!) * labels.length + labels.indexOf(predicted[i]!)
			]!++;
		const d = await diagnoseModel(
			model,
			matrixProvider(
				split.XTest,
				split.yTest.map((label) => labels.indexOf(label))
			),
			{ classLabels: labels }
		);
		expect(d.confusionMatrix).toEqual(expected);
		expect(d.accuracy).toBeCloseTo(accuracyScore(split.yTest, predicted), 12);
		expect(d.f1).toBeCloseTo(
			f1Score(split.yTest, predicted, { average: 'macro', labels: [...labels] }),
			6
		);
	});
	test('uses held-out label encoding for sorted KNN and SVC classes', async () => {
		const train = () => provider([1, 2, -2, -1], [1, 1, 0, 0]);
		const models = [
			(
				await createTrainingClient().train({
					algorithm: 'k-neighbors-classifier',
					data: train(),
					classLabels: ['z', 'a'],
					options: { nNeighbors: 1 }
				}).result
			).model,
			(
				await createTrainingClient().train({
					algorithm: 'support-vector-classifier',
					data: train(),
					classLabels: ['z', 'a'],
					options: { kernel: 'linear' }
				}).result
			).model
		];
		for (const model of models) {
			try {
				expect(model.classes_).toEqual(['a', 'z']);
				const heldOut = provider([-2, 1, 2, -1, -1, 1], [0, 0, 1, 1, 1, 1]);
				const d = await diagnoseModel(model, heldOut, { classLabels: ['z', 'a'] });
				expect(d.labels).toEqual(['z', 'a']);
				expect([...d.confusionMatrix]).toEqual([1, 1, 2, 2]);
				expect(model.predict([[-2]])).toEqual(['z']);
			} finally {
				if ('dispose' in model) model.dispose();
			}
		}
	});
	test('keeps the validated label order while loading held-out rows', async () => {
		const labels = ['z', 'a'];
		const model: Classifier = {
			classes_: ['a', 'z'],
			predict: () => ['z', 'z'],
			score: () => 0,
			getParams: () => ({}),
			toJSON: () => ({})
		};
		const heldOut = provider([-2, 1], [0, 1]);
		const data = {
			sampleCount: heldOut.sampleCount,
			featureCount: heldOut.featureCount,
			targetCount: heldOut.targetCount,
			async load(features: Float64Array, targets?: Float64Array) {
				await heldOut.load(features, targets);
				labels.reverse();
			}
		};
		const diagnostics = await diagnoseModel(model, data, { classLabels: labels });
		expect(labels).toEqual(['a', 'z']);
		expect(diagnostics.labels).toEqual(['z', 'a']);
		expect([...diagnostics.confusionMatrix]).toEqual([1, 0, 1, 0]);
	});
	test('matches regression metrics', async () => {
		const model = (
			await createTrainingClient().train({
				algorithm: 'linear-regression',
				data: provider([0, 1, 2, 3], [1, 3, 5, 7]),
				options: { solver: 'ols' }
			}).result
		).model;
		const X = array([[4], [5], [6]]),
			targets = [9, 10, 14];
		const prediction = model.predict(X);
		const d = await diagnoseModel(model, provider([4, 5, 6], targets));
		expect(d.residuals).toHaveLength(3);
		expect(d.meanSquaredError).toBeCloseTo(meanSquaredError(targets, prediction), 9);
		expect(d.r2).toBeCloseTo(r2Score(targets, prediction), 9);
		prediction.dispose();
	});
	test('rejects invalid labels, data and cancellation without disposing the model', async () => {
		const model = (
			await createTrainingClient().train({
				algorithm: 'support-vector-classifier',
				data: provider([-2, -1, 1, 2], [0, 0, 1, 1]),
				classLabels: ['z', 'a'],
				options: { kernel: 'linear' }
			}).result
		).model;
		const valid = provider([-2, 1], [0, 1]);
		await expect(diagnoseModel(model, valid, {} as never)).rejects.toThrow('classLabels');
		await expect(diagnoseModel(model, valid, { classLabels: ['z'] })).rejects.toThrow(
			'classLabels'
		);
		await expect(diagnoseModel(model, valid, { classLabels: ['z', 'z'] })).rejects.toThrow(
			'classLabels'
		);
		await expect(diagnoseModel(model, valid, { classLabels: ['z', 'x'] })).rejects.toThrow(
			'model class'
		);
		await expect(
			diagnoseModel(model, provider([-2, 1], [0, 2]), { classLabels: ['z', 'a'] })
		).rejects.toThrow('Target');
		await expect(
			diagnoseModel(model, provider([0, 0], [0], 2), { classLabels: ['z', 'a'] })
		).rejects.toThrow('features');
		await expect(
			diagnoseModel(model, provider([], []), { classLabels: ['z', 'a'] })
		).rejects.toThrow('samples');
		await expect(
			diagnoseModel(
				model,
				new ArrayDatasetProvider(1, 1, 2, new Float64Array([1]), new Float64Array([0, 1])),
				{ classLabels: ['z', 'a'] }
			)
		).rejects.toThrow('one target');
		const controller = new AbortController();
		controller.abort();
		await expect(
			diagnoseModel(model, valid, { classLabels: ['z', 'a'], signal: controller.signal })
		).rejects.toMatchObject({ name: 'AbortError' });
		const invalidPrediction: Classifier = {
			classes_: ['z', 'a'],
			predict: () => ['unknown', 'z'],
			score: () => 0,
			getParams: () => ({}),
			toJSON: () => ({})
		};
		await expect(
			diagnoseModel(invalidPrediction, valid, { classLabels: ['z', 'a'] })
		).rejects.toThrow('predicted label');
		expect(model.predict([[-2]])).toEqual(['z']);
		model.dispose();
	});
	test('rejects fitted multi-label logistic models', async () => {
		const model = (
			await createTrainingClient().train({
				algorithm: 'logistic-regression',
				classLabels: ['left', 'right'],
				options: { multiLabel: true, maxIter: 2 },
				data: new ArrayDatasetProvider(
					4,
					1,
					2,
					new Float64Array([-2, -1, 1, 2]),
					new Float64Array([1, 0, 1, 1, 0, 1, 0, 0])
				)
			}).result
		).model;
		await expect(
			diagnoseModel(model, provider([1], [0]), { classLabels: ['left', 'right'] })
		).rejects.toThrow('Multi-label');
	});
});
