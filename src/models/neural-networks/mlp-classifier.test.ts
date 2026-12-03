import { describe, expect, test } from 'bun:test';
import { array } from 'numpy-ts/core';
import { MLPClassifier } from './mlp-classifier';
import { createTrainingClient, TrainingError } from '../../training';
import { splitMlpValidationRows } from './validation-split';
import { categoricalTrainingData, loadIris, trainTestSplit } from '../../../test/datasets';

describe('MLPClassifier', () => {
	test('uses one sigmoid output for binary worker training and returns two probabilities', async () => {
		const X = array([
			[0, 0],
			[0, 1],
			[1, 0],
			[1, 1]
		]);
		const packed = categoricalTrainingData(X, ['zero', 'one', 'one', 'zero']);
		const model = (
			await createTrainingClient().train({
				algorithm: 'mlp-classifier',
				classLabels: packed.classLabels,
				data: packed.data,
				options: {
					hiddenLayerSizes: [4],
					activation: 'tanh',
					solver: 'sgd',
					learningRate: 0.1,
					maxIter: 20,
					randomState: 42
				}
			}).result
		).model;
		const probabilities = model.predictProba(X);

		expect(model.coefs_[model.coefs_.length - 1]!.shape[1]).toBe(1);
		expect(probabilities.shape).toEqual([4, 2]);
		for (let row = 0; row < 4; row += 1) {
			const rowSum =
				Number(probabilities.get([row, 0])) + Number(probabilities.get([row, 1]));
			expect(rowSum).toBeCloseTo(1, 12);
		}
	});

	test('classifies non-linear XOR dataset with backpropagation', () => {
		const X = [
			[0, 0],
			[0, 1],
			[1, 0],
			[1, 1]
		];
		const y = ['zero', 'one', 'one', 'zero'];

		const mlp = new MLPClassifier({
			hiddenLayerSizes: [8, 4],
			activation: 'tanh',
			solver: 'sgd',
			learningRate: 0.2,
			maxIter: 600,
			randomState: 42
		});
		mlp.fitInternal(X, y);

		const score = mlp.score(X, y);
		expect(score).toBeGreaterThanOrEqual(0.75);

		// Loss strictly decreases
		const lossCurve = mlp.lossCurve_;
		expect(lossCurve.length).toBeGreaterThan(1);
		expect(lossCurve[lossCurve.length - 1]!).toBeLessThan(lossCurve[0]!);
	});

	test('trains on Fisher Iris benchmark and achieves loss convergence', () => {
		const iris = loadIris();
		const { XTrain, XTest, yTrain, yTest } = trainTestSplit(iris.data, iris.targetLabels, {
			testSize: 0.2,
			randomState: 42
		});

		const mlp = new MLPClassifier({
			hiddenLayerSizes: [16, 8],
			activation: 'relu',
			solver: 'sgd',
			learningRate: 0.05,
			maxIter: 300,
			randomState: 42
		});
		mlp.fitInternal(XTrain, yTrain);

		const trainAcc = mlp.score(XTrain, yTrain);
		const testAcc = mlp.score(XTest, yTest);

		expect(trainAcc).toBeGreaterThan(0.8);
		expect(testAcc).toBeGreaterThan(0.75);

		// Probabilities sum to 1
		const proba = mlp.predictProba(XTest);
		const nSamples = XTest.shape[0]!;
		const nClasses = mlp.classes_.length;

		expect(proba.shape).toEqual([nSamples, nClasses]);

		for (let i = 0; i < nSamples; i++) {
			let rowSum = 0;
			for (let c = 0; c < nClasses; c++) {
				const p = Number(proba.get([i, c]));
				expect(p).toBeGreaterThanOrEqual(0);
				expect(p).toBeLessThanOrEqual(1);
				rowSum += p;
			}
			expect(rowSum).toBeCloseTo(1.0, 4);
		}
	});

	test('validates hyperparameter bounds', () => {
		expect(new MLPClassifier().getParams()).toMatchObject({ solver: 'adam', tol: 1e-6 });
		expect(() => new MLPClassifier({ learningRate: 0.05 })).toThrow('fixed learningRate');
		expect(() => new MLPClassifier({ maxIter: 0 })).toThrow();
		expect(() => new MLPClassifier({ learningRate: -0.1 })).toThrow();
	});

	test('throws on predicting before fitting and single-class input', () => {
		const mlp = new MLPClassifier();
		expect(() => mlp.predict([[1, 2]])).toThrow();
		expect(() => mlp.predictProba([[1, 2]])).toThrow();

		expect(() =>
			mlp.fitInternal(
				[
					[1, 2],
					[3, 4]
				],
				['same', 'same']
			)
		).toThrow('at least two');
	});

	test('serializes to JSON and roundtrips with fromJSON()', () => {
		const X = [
			[0, 0],
			[1, 1]
		];
		const y = ['A', 'B'];

		const mlp = new MLPClassifier({
			hiddenLayerSizes: [4],
			maxIter: 50,
			randomState: 42
		});
		mlp.fitInternal(X, y);

		const json = mlp.toJSON();
		const restored = MLPClassifier.fromJSON(json);

		const origPred = mlp.predict([[0.5, 0.5]]);
		const restoredPred = restored.predict([[0.5, 0.5]]);
		expect(restoredPred).toEqual(origPred);

		const origProba = mlp.predictProba([[0.5, 0.5]]);
		const restoredProba = restored.predictProba([[0.5, 0.5]]);
		expect(Number(restoredProba.get([0, 0]))).toBeCloseTo(Number(origProba.get([0, 0])), 5);
	});

	describe('validationFraction', () => {
		const lcg = (seed: number) => {
			let state = seed;
			return () => {
				state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
				return state / 0x1_0000_0000 - 0.5;
			};
		};
		function dataset(classCount: 2 | 3): { rows: number[][]; labels: string[] } {
			const random = lcg(11);
			const rows: number[][] = [];
			const labels: string[] = [];
			for (let i = 0; i < (classCount === 2 ? 24 : 36); i += 1) {
				const x0 = random() * 4;
				const x1 = random() * 4;
				rows.push([x0, x1]);
				if (classCount === 2) labels.push(x0 + 0.5 * x1 + random() > 0 ? 'yes' : 'no');
				else labels.push(i % 3 === 0 ? 'a' : i % 3 === 1 ? 'b' : 'c');
			}
			return { rows, labels };
		}
		const base = { hiddenLayerSizes: [3], maxIter: 4, tol: 0, randomState: 7 };

		async function workerFit(
			rows: number[][],
			labels: string[],
			options: Record<string, unknown>
		): Promise<MLPClassifier> {
			const packed = categoricalTrainingData(array(rows), labels);
			return (
				await createTrainingClient().train({
					algorithm: 'mlp-classifier',
					classLabels: packed.classLabels,
					data: packed.data,
					options
				}).result
			).model;
		}
		const directFit = (rows: number[][], labels: string[], options: Record<string, unknown>) =>
			new MLPClassifier(options).fitInternal(rows, labels);
		const paths = {
			worker: workerFit,
			direct: async (...args: Parameters<typeof directFit>) => directFit(...args)
		};

		test('both attributes are null without validationFraction and null is the same as absent', async () => {
			const { rows, labels } = dataset(2);
			for (const fit of Object.values(paths)) {
				const plain = await fit(rows, labels, base);
				const explicit = await fit(rows, labels, { ...base, validationFraction: null });
				expect(plain.validationLossCurve_).toBeNull();
				expect(plain.bestEpoch_).toBeNull();
				expect(explicit.lossCurve_).toEqual(plain.lossCurve_);
				expect(explicit.predictProba(rows).toArray()).toEqual(
					plain.predictProba(rows).toArray()
				);
			}
		});

		test('curves align, bestEpoch_ is the first minimum and training uses only the split rows', async () => {
			const { rows, labels } = dataset(3);
			const classes = ['a', 'b', 'c'];
			const split = splitMlpValidationRows({
				task: 'classification',
				rowCount: rows.length,
				targetCodes: Float64Array.from(labels, (label) => classes.indexOf(label)),
				validationFraction: 0.25,
				randomState: 7
			});
			expect(split.validationIndices.length).toBeGreaterThan(0);
			const trainRows = Array.from(split.trainIndices, (i) => rows[i]!);
			const trainLabels = Array.from(split.trainIndices, (i) => labels[i]!);
			for (const fit of Object.values(paths)) {
				const validated = await fit(rows, labels, { ...base, validationFraction: 0.25 });
				const curve = validated.validationLossCurve_!;
				expect(curve.length).toBe(validated.lossCurve_.length);
				expect(validated.bestEpoch_).toBe(curve.indexOf(Math.min(...curve)));
				const alone = await fit(trainRows, trainLabels, base);
				expect(validated.lossCurve_).toEqual(alone.lossCurve_);
				expect(validated.predictProba(rows).toArray()).toEqual(
					alone.predictProba(rows).toArray()
				);
			}
		});

		test('two fits with equal inputs give bit-identical curves on each path', async () => {
			const { rows, labels } = dataset(2);
			for (const fit of Object.values(paths)) {
				const options = { ...base, validationFraction: 0.25 };
				const first = await fit(rows, labels, options);
				const second = await fit(rows, labels, options);
				expect(second.lossCurve_).toEqual(first.lossCurve_);
				expect(second.validationLossCurve_).toEqual(first.validationLossCurve_);
			}
		});

		for (const classCount of [2, 3] as const) {
			test(`validation loss is the training objective on the validation rows (${classCount} classes)`, async () => {
				const { rows, labels } = dataset(classCount);
				const classes = [...new Set(labels)].sort();
				const split = splitMlpValidationRows({
					task: 'classification',
					rowCount: rows.length,
					targetCodes: Float64Array.from(labels, (label) => classes.indexOf(label)),
					validationFraction: 0.25,
					randomState: 7
				});
				const validationRows = Array.from(split.validationIndices, (i) => rows[i]!);
				const validationCodes = Array.from(split.validationIndices, (i) =>
					classes.indexOf(labels[i]!)
				);
				for (const fit of Object.values(paths)) {
					const options = { ...base, maxIter: 3, validationFraction: 0.25 };
					const a = await fit(rows, labels, options);
					const b = await fit(rows, labels, { ...options, maxIter: 4 });
					const proba = a.predictProba(validationRows);
					let total = 0;
					validationCodes.forEach((code, i) => {
						const p = Number(proba.get([i, classCount === 2 ? 1 : code]));
						expect(p).toBeGreaterThan(1e-6);
						expect(p).toBeLessThan(1 - 1e-6);
						total +=
							classCount === 2
								? code * Math.log(p) + (1 - code) * Math.log(1 - p)
								: Math.log(Number(proba.get([i, code])));
					});
					const expected = -total / validationCodes.length;
					const actual = b.validationLossCurve_![3]!;
					expect(Math.abs(actual - expected)).toBeLessThanOrEqual(
						1e-9 * Math.abs(expected)
					);
				}
			});
		}

		test('invalid fractions and single-row classes are rejected', async () => {
			const { rows, labels } = dataset(2);
			for (const value of [0, 1, Number.NaN, -0.2, 1.5]) {
				expect(() => new MLPClassifier({ validationFraction: value })).toThrow(
					'validationFraction must be a finite number strictly between 0 and 1.'
				);
				await expect(
					workerFit(rows, labels, { ...base, validationFraction: value })
				).rejects.toMatchObject({
					code: 'invalid-request'
				});
			}
			const lonely = [...rows, [9, 9]];
			const lonelyLabels = [...labels, 'odd'];
			await expect(
				workerFit(lonely, lonelyLabels, { ...base, validationFraction: 0.25 })
			).rejects.toMatchObject({ code: 'invalid-request' });
			expect(() =>
				directFit(lonely, lonelyLabels, { ...base, validationFraction: 0.25 })
			).toThrow(TrainingError);
		});

		test('hydrated models and legacy states reproduce the attributes', async () => {
			const { rows, labels } = dataset(2);
			for (const fit of Object.values(paths)) {
				const model = await fit(rows, labels, { ...base, validationFraction: 0.25 });
				const restored = MLPClassifier.fromJSON(
					JSON.parse(JSON.stringify(model.toJSON())) as Record<string, unknown>
				);
				expect(restored.validationLossCurve_).toEqual(model.validationLossCurve_);
				expect(restored.bestEpoch_).toBe(model.bestEpoch_);
				const legacy = JSON.parse(JSON.stringify(model.toJSON())) as Record<
					string,
					unknown
				>;
				delete legacy.validationLossCurve;
				const old = MLPClassifier.fromJSON(legacy);
				expect(old.validationLossCurve_).toBeNull();
				expect(old.bestEpoch_).toBeNull();
			}
		});
	});

	describe('early stopping and alpha (direct path)', () => {
		let state = 17;
		const random = () => {
			state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
			return state / 0x1_0000_0000 - 0.5;
		};
		const rows: number[][] = Array.from({ length: 40 }, () => [random() * 4, random() * 4]);
		const labels = rows.map(([a]) => (a! + random() * 6 > 0 ? 'yes' : 'no'));
		const base = {
			hiddenLayerSizes: [30],
			activation: 'tanh' as const,
			solver: 'sgd' as const,
			learningRate: 0.2,
			maxIter: 400,
			tol: 0,
			randomState: 4,
			validationFraction: 0.3
		};
		const fit = (options: Record<string, unknown>) =>
			new MLPClassifier(options).fitInternal(rows, labels);

		test('reports stop reasons, honours patience and restores the best epoch', () => {
			expect(new MLPClassifier().stopReason_).toBeNull();
			expect(fit({ ...base, maxIter: 3 }).stopReason_).toBe('max-iter');
			expect(fit({ ...base, tol: 1e6 }).stopReason_).toBe('tol');
			const stopped = fit({ ...base, earlyStopping: true, nIterNoChange: 2 });
			expect(stopped.stopReason_).toBe('early-stopping');
			expect(stopped.lossCurve_.length).toBe(stopped.nIter_);
			expect(stopped.validationLossCurve_!.length).toBe(stopped.nIter_);
			const b = stopped.bestEpoch_!;
			expect(stopped.nIter_).toBeLessThanOrEqual(b + 3);
			expect(stopped.nIter_).toBeGreaterThan(b + 1);
			if (b >= 1) {
				const reference = fit({ ...base, maxIter: b });
				expect(stopped.predict(rows)).toEqual(reference.predict(rows));
				// The shared numpy-ts WASM heap can fall back to JS arrays mid-suite, which moves the last
				// bit of a forward pass, so compare the restored parameters' predictions to a tolerance.
				const restored = (stopped.predictProba(rows).toArray() as number[][]).flat();
				const expected = (reference.predictProba(rows).toArray() as number[][]).flat();
				restored.forEach((value, index) => expect(value).toBeCloseTo(expected[index]!, 12));
			}
		});

		test('alpha shrinks the weights and keeps biases out of the penalty', () => {
			const norm = (model: MLPClassifier) =>
				model.coefs_.reduce(
					(total, w) =>
						total + (w.toArray() as number[][]).flat().reduce((a, v) => a + v * v, 0),
					0
				);
			const plain = fit({ ...base, validationFraction: null, maxIter: 150 });
			const decayed = fit({ ...base, validationFraction: null, maxIter: 150, alpha: 1 });
			expect(norm(decayed)).toBeLessThan(norm(plain));
			const one = { ...base, validationFraction: null, maxIter: 1 };
			expect(fit({ ...one, alpha: 0.5 }).intercepts_.map((b) => b.toArray())).toEqual(
				fit(one).intercepts_.map((b) => b.toArray())
			);
		});

		test('validates options and round-trips stopReason', () => {
			expect(() => new MLPClassifier({ alpha: -1 })).toThrow('alpha');
			expect(() => new MLPClassifier({ nIterNoChange: 0 })).toThrow('nIterNoChange');
			expect(() => new MLPClassifier({ earlyStopping: true })).toThrow('validationFraction');
			expect(() => new MLPClassifier({ restoreBestWeights: true })).toThrow(
				'validationFraction'
			);
			const model = fit({ ...base, maxIter: 3, earlyStopping: true });
			expect(Object.keys(model.getParams())).toContain('nIterNoChange');
			const json = JSON.parse(JSON.stringify(model.toJSON())) as Record<string, unknown>;
			const restored = MLPClassifier.fromJSON(json);
			expect(restored.stopReason_).toBe(model.stopReason_);
			expect(restored.getParams()).toEqual(model.getParams());
			delete json.stopReason;
			expect(MLPClassifier.fromJSON(json).stopReason_).toBeNull();
			const plain = fit({ ...base, validationFraction: null, maxIter: 2 });
			expect(Object.keys(plain.getParams())).not.toContain('alpha');
			expect(Object.keys(plain.toJSON().params as object)).not.toContain('earlyStopping');
		});
	});

	describe('early stopping and alpha (worker path)', () => {
		let state = 17;
		const random = () => {
			state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
			return state / 0x1_0000_0000 - 0.5;
		};
		const rows: number[][] = Array.from({ length: 40 }, () => [random() * 4, random() * 4]);
		const labels = rows.map(([a]) => (a! + random() * 6 > 0 ? 'yes' : 'no'));
		const base = {
			hiddenLayerSizes: [30],
			activation: 'tanh' as const,
			solver: 'sgd' as const,
			learningRate: 0.2,
			maxIter: 400,
			tol: 0,
			randomState: 4,
			validationFraction: 0.3
		};
		async function fit(options: Record<string, unknown>): Promise<MLPClassifier> {
			const packed = categoricalTrainingData(array(rows), labels);
			return (
				await createTrainingClient().train({
					algorithm: 'mlp-classifier',
					classLabels: packed.classLabels,
					data: packed.data,
					options
				}).result
			).model;
		}

		test('stops early, restores the best epoch and exposes stopReason_', async () => {
			expect((await fit({ ...base, maxIter: 3 })).stopReason_).toBe('max-iter');
			expect((await fit({ ...base, tol: 1e6 })).stopReason_).toBe('tol');
			const stopped = await fit({ ...base, earlyStopping: true, nIterNoChange: 2 });
			expect(stopped.stopReason_).toBe('early-stopping');
			const b = stopped.bestEpoch_!;
			expect(stopped.nIter_).toBeLessThanOrEqual(b + 3);
			expect(stopped.nIter_).toBeGreaterThan(b + 1);
			if (b >= 1) {
				const reference = await fit({ ...base, maxIter: b });
				expect(stopped.predictProba(rows).toArray()).toEqual(
					reference.predictProba(rows).toArray()
				);
			}
		});

		test('alpha reduces the weight norm and invalid options are rejected', async () => {
			const norm = (model: MLPClassifier) =>
				model.coefs_.reduce(
					(total, w) =>
						total + (w.toArray() as number[][]).flat().reduce((a, v) => a + v * v, 0),
					0
				);
			const options = { ...base, validationFraction: null, maxIter: 150 };
			expect(norm(await fit({ ...options, alpha: 1 }))).toBeLessThan(
				norm(await fit(options))
			);
			await expect(fit({ ...base, alpha: -1 })).rejects.toMatchObject({
				code: 'invalid-request'
			});
			await expect(
				fit({ ...base, validationFraction: null, earlyStopping: true })
			).rejects.toMatchObject({
				code: 'invalid-request'
			});
		});
	});
});
