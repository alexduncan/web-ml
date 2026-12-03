import { describe, expect, test } from 'bun:test';
import { loadDiabetes, loadIris, trainTestSplit } from './index';

describe('Toy Datasets', () => {
	describe('loadIris', () => {
		test('loads 150 samples with 4 features and 3 classes', () => {
			const iris = loadIris();

			expect(iris.data.ndim).toBe(2);
			expect(iris.data.shape[0]).toBe(150);
			expect(iris.data.shape[1]).toBe(4);

			expect(iris.target.shape[0]).toBe(150);
			expect(iris.targetLabels.length).toBe(150);
			expect(iris.featureNames.length).toBe(4);
			expect(iris.targetNames).toBeDefined();
			expect(iris.targetNames!.length).toBe(3);
			expect(iris.targetNames).toEqual(['setosa', 'versicolor', 'virginica']);

			// Verify first sample: sepal_length: 5.1, sepal_width: 3.5, petal_length: 1.4, petal_width: 0.2, class: setosa
			expect(Number(iris.data.get([0, 0]))).toBeCloseTo(5.1, 5);
			expect(Number(iris.data.get([0, 1]))).toBeCloseTo(3.5, 5);
			expect(Number(iris.data.get([0, 2]))).toBeCloseTo(1.4, 5);
			expect(Number(iris.data.get([0, 3]))).toBeCloseTo(0.2, 5);
			expect(Number(iris.target.get([0]))).toBe(0);
			expect(iris.targetLabels[0]).toBe('setosa');

			// Verify last sample: virginica
			expect(Number(iris.target.get([149]))).toBe(2);
			expect(iris.targetLabels[149]).toBe('virginica');
		});
	});

	describe('loadDiabetes', () => {
		test('loads 442 samples with 10 features and quantitative target', () => {
			const diabetes = loadDiabetes();

			expect(diabetes.data.ndim).toBe(2);
			expect(diabetes.data.shape[0]).toBe(442);
			expect(diabetes.data.shape[1]).toBe(10);

			expect(diabetes.target.shape[0]).toBe(442);
			expect(diabetes.featureNames.length).toBe(10);
			expect(diabetes.featureNames).toEqual([
				'age',
				'sex',
				'bmi',
				'bp',
				's1',
				's2',
				's3',
				's4',
				's5',
				's6'
			]);

			// Verify first sample: age: 59, sex: 2, bmi: 32.1, bp: 101, target: 151
			expect(Number(diabetes.data.get([0, 0]))).toBeCloseTo(59, 5);
			expect(Number(diabetes.data.get([0, 1]))).toBeCloseTo(2, 5);
			expect(Number(diabetes.data.get([0, 2]))).toBeCloseTo(32.1, 5);
			expect(Number(diabetes.target.get([0]))).toBeCloseTo(151, 5);
		});
	});

	describe('trainTestSplit', () => {
		test('splits data deterministically given a randomState', () => {
			const iris = loadIris();
			const split1 = trainTestSplit(iris.data, iris.target, {
				testSize: 0.2,
				randomState: 42
			});
			const split2 = trainTestSplit(iris.data, iris.target, {
				testSize: 0.2,
				randomState: 42
			});

			// Shapes check: 150 total * 0.2 = 30 test samples, 120 train samples
			expect(split1.XTrain.shape[0]).toBe(120);
			expect(split1.XTest.shape[0]).toBe(30);
			expect(split1.yTrain.shape[0]).toBe(120);
			expect(split1.yTest.shape[0]).toBe(30);

			// Determinism check: identical samples with identical randomState
			expect(Number(split1.XTrain.get([0, 0]))).toBe(Number(split2.XTrain.get([0, 0])));
			expect(Number(split1.XTest.get([0, 0]))).toBe(Number(split2.XTest.get([0, 0])));
			expect(Number(split1.yTrain.get([0]))).toBe(Number(split2.yTrain.get([0])));
			expect(Number(split1.yTest.get([0]))).toBe(Number(split2.yTest.get([0])));
		});

		test('splits label arrays correctly', () => {
			const iris = loadIris();
			const { XTrain, XTest, yTrain, yTest } = trainTestSplit(iris.data, iris.targetLabels, {
				testSize: 0.33,
				randomState: 123
			});

			expect(XTrain.shape[0]! + XTest.shape[0]!).toBe(150);
			expect(yTrain.length + yTest.length).toBe(150);
			expect(typeof yTrain[0]).toBe('string');
			expect(['setosa', 'versicolor', 'virginica']).toContain(yTrain[0] as string);
		});
	});
});
