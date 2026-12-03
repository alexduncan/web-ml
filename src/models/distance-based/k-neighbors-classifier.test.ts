import { describe, expect, test } from 'bun:test';
import { createTrainingClient } from '../../training/training-client';
import { KNeighborsClassifier } from './k-neighbors-classifier';
import { loadIris, trainTestSplit } from '../../../test/datasets';

describe('KNeighborsClassifier', () => {
	for (const weights of ['uniform', 'distance'] as const) {
		test(`worker training preserves label identity with ${weights} votes`, async () => {
			const labels = [1, '1', true, 'true', 'constructor', '__proto__'];
			const points = labels.map((_, i) => [i]);
			const run = createTrainingClient().train({
				algorithm: 'k-neighbors-classifier',
				options: { nNeighbors: 1, weights },
				classLabels: labels,
				data: {
					sampleCount: labels.length,
					featureCount: 1,
					targetCount: 1,
					batches: (async function* () {
						yield {
							rowCount: labels.length,
							features: new Float64Array([0, 1, 2, 3, 4, 5]),
							targets: new Float64Array([0, 1, 2, 3, 4, 5])
						};
					})()
				}
			});
			const { model } = await run.result;
			expect(model.predict(points)).toEqual(labels);
			const probabilities = model.predictProba(points);
			expect(probabilities.shape).toEqual([labels.length, labels.length]);
			for (let i = 0; i < labels.length; i++) {
				for (let j = 0; j < labels.length; j++) {
					expect(Number(probabilities.get([i, j]))).toBe(
						model.classes_[j] === labels[i] ? 1 : 0
					);
				}
			}
		});
	}

	test('restores old snapshots with typed vote ties, exact matches and thresholds', () => {
		const state = {
			params: { nNeighbors: 2, metric: 'manhattan', weights: 'uniform' },
			classes: ['1', 1],
			trainPoints: [[0], [3]],
			trainLabels: [1, '1'],
			nFeatures: 1
		};
		const uniform = KNeighborsClassifier.fromJSON(JSON.parse(JSON.stringify(state)));
		expect(uniform.classes_).toEqual(['1', 1]);
		expect(uniform.predict([[1]])).toEqual(['1']);
		expect(Number(uniform.predictProba([[1]]).get([0, 0]))).toBe(0.5);
		expect(Number(uniform.predictProba([[1]]).get([0, 1]))).toBe(0.5);

		const distance = KNeighborsClassifier.fromJSON({
			...state,
			params: { ...state.params, weights: 'distance' }
		});
		expect(distance.predict([[1]])).toEqual([1]);
		expect(Number(distance.predictProba([[1]]).get([0, 0]))).toBeCloseTo(1 / 3, 8);
		expect(Number(distance.predictProba([[1]]).get([0, 1]))).toBeCloseTo(2 / 3, 8);
		expect(distance.predict([[3]])).toEqual(['1']);
		expect(Number(distance.predictProba([[3]]).get([0, 0]))).toBe(1);
		expect(Number(distance.predictProba([[3]]).get([0, 1]))).toBe(0);

		distance.decisionThreshold = 1 / 3;
		distance.decisionThresholdPositiveLabel = '1';
		expect(distance.predict([[1]])).toEqual(['1']);
		const restored = KNeighborsClassifier.fromJSON(
			JSON.parse(JSON.stringify(distance.toJSON()))
		);
		expect(restored.classes_).toEqual(['1', 1]);
		expect(restored.predict([[1]])).toEqual(['1']);
		expect(Number(restored.predictProba([[1]]).get([0, 0]))).toBeCloseTo(1 / 3, 8);
		expect(Number(restored.predictProba([[1]]).get([0, 1]))).toBeCloseTo(2 / 3, 8);
	});
	test('achieves 100% training accuracy with k=1 identity', () => {
		const X = [
			[0, 0],
			[1, 1],
			[10, 10],
			[11, 11]
		];
		const y = ['clusterA', 'clusterA', 'clusterB', 'clusterB'];

		const knn = new KNeighborsClassifier({ nNeighbors: 1 });
		knn.fitInternal(X, y);

		const preds = knn.predict(X);
		expect(preds).toEqual(y);
		expect(knn.score(X, y)).toBe(1.0);
	});

	test('trains on Fisher Iris benchmark with high test accuracy', () => {
		const iris = loadIris();
		const { XTrain, XTest, yTrain, yTest } = trainTestSplit(iris.data, iris.targetLabels, {
			testSize: 0.2,
			randomState: 42
		});

		const knn = new KNeighborsClassifier({ nNeighbors: 5, weights: 'distance' });
		knn.fitInternal(XTrain, yTrain);

		const trainAcc = knn.score(XTrain, yTrain);
		const testAcc = knn.score(XTest, yTest);

		expect(trainAcc).toBeGreaterThan(0.95);
		expect(testAcc).toBeGreaterThan(0.93);
	});

	test('supports various distance metrics', () => {
		const X = [
			[0, 0],
			[2, 2],
			[10, 10]
		];
		const y = ['A', 'A', 'B'];

		for (const metric of ['euclidean', 'manhattan', 'minkowski'] as const) {
			const knn = new KNeighborsClassifier({ nNeighbors: 1, metric, p: 3 });
			knn.fitInternal(X, y);
			expect(knn.predict([[1, 1]])).toEqual(['A']);
			expect(knn.predict([[9, 9]])).toEqual(['B']);
		}
	});

	test('predictProba row sums equal 1.0 across all classes', () => {
		const iris = loadIris();
		const knn = new KNeighborsClassifier({ nNeighbors: 3 });
		knn.fitInternal(iris.data, iris.targetLabels);

		const proba = knn.predictProba(iris.data);
		const nSamples = iris.data.shape[0]!;
		const nClasses = knn.classes_.length;

		expect(proba.shape).toEqual([nSamples, nClasses]);

		for (let i = 0; i < nSamples; i++) {
			let rowSum = 0;
			for (let c = 0; c < nClasses; c++) {
				const p = Number(proba.get([i, c]));
				expect(p).toBeGreaterThanOrEqual(0);
				expect(p).toBeLessThanOrEqual(1);
				rowSum += p;
			}
			expect(rowSum).toBeCloseTo(1.0, 5);
		}
	});

	test('distance weights assign all influence to exact matches', () => {
		const knn = new KNeighborsClassifier({ nNeighbors: 3, weights: 'distance' });
		knn.fitInternal([[0], [0], [1]], ['A', 'B', 'B']);

		const probabilities = knn.predictProba([[0]]);
		expect(Number(probabilities.get([0, 0]))).toBeCloseTo(0.5, 8);
		expect(Number(probabilities.get([0, 1]))).toBeCloseTo(0.5, 8);
	});

	test('retrieves neighbor distances and indices via kneighbors()', () => {
		const X = [
			[0, 0],
			[1, 0],
			[0, 1],
			[10, 10]
		];
		const y = [0, 0, 0, 1];

		const knn = new KNeighborsClassifier({ nNeighbors: 2 });
		knn.fitInternal(X, y);

		const { distances, indices } = knn.kneighbors([[0, 0]]);
		expect(distances.shape).toEqual([1, 2]);
		expect(indices.shape).toEqual([1, 2]);

		// Closest point to [0, 0] is itself (dist = 0, index = 0)
		expect(Number(distances.get([0, 0]))).toBeCloseTo(0, 5);
		expect(Number(indices.get([0, 0]))).toBe(0);
	});

	test('validates constructor parameters', () => {
		expect(() => new KNeighborsClassifier({ nNeighbors: 0 })).toThrow();
		expect(() => new KNeighborsClassifier({ nNeighbors: -2 })).toThrow();
		expect(() => new KNeighborsClassifier({ p: 0.5 })).toThrow();
	});

	test('throws on predicting before fitting, dimension mismatch, and too few samples', () => {
		const knn = new KNeighborsClassifier({ nNeighbors: 3 });
		expect(() => knn.predict([[1, 2]])).toThrow('trained yet');

		// Too few samples (2 samples < 3 neighbors)
		expect(() =>
			knn.fitInternal(
				[
					[1, 2],
					[3, 4]
				],
				['A', 'B']
			)
		).toThrow('nNeighbors <= nSamples');

		knn.fitInternal(
			[
				[1, 2],
				[3, 4],
				[5, 6]
			],
			['A', 'B', 'A']
		);
		expect(() => knn.predict([[1, 2, 3]])).toThrow('features');
	});

	test('serializes to JSON and roundtrips with fromJSON()', () => {
		const iris = loadIris();
		const knn = new KNeighborsClassifier({ nNeighbors: 3, weights: 'distance' });
		knn.fitInternal(iris.data, iris.targetLabels);

		const json = knn.toJSON();
		const restored = KNeighborsClassifier.fromJSON(json);

		const sample = iris.data.slice('0:10');
		const origPreds = knn.predict(sample);
		const restoredPreds = restored.predict(sample);

		expect(restoredPreds).toEqual(origPreds);
	});
});
