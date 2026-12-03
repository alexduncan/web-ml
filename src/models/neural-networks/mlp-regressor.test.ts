import { describe, expect, test } from 'bun:test';
import { array } from 'numpy-ts/core';
import { MLPRegressor } from './mlp-regressor';
import { createTrainingClient } from '../../training';
import { splitMlpValidationRows } from './validation-split';
import { loadDiabetes, numericTrainingData, trainTestSplit } from '../../../test/datasets';

describe('MLPRegressor', () => {
	test('trains asynchronously through the worker client on the Diabetes dataset', async () => {
		const diabetes = loadDiabetes();
		const bmi = array(
			Array.from({ length: diabetes.data.shape[0]! }, (_, row) => [
				Number(diabetes.data.get([row, 2]))
			])
		);
		const scaledTargets = array(
			Array.from(
				{ length: diabetes.target.shape[0]! },
				(_, row) => Number(diabetes.target.get([row])) / 346
			)
		);
		const split = trainTestSplit(bmi, scaledTargets, { testSize: 0.2, randomState: 42 });
		const model = (
			await createTrainingClient().train({
				algorithm: 'mlp-regressor',
				data: numericTrainingData(split.XTrain, split.yTrain),
				options: { hiddenLayerSizes: [4], maxIter: 8, randomState: 42 }
			}).result
		).model;

		expect(model).toBeInstanceOf(MLPRegressor);
		expect(model.lossCurve_.length).toBeGreaterThan(0);
		expect(model.predict(split.XTest).data.every(Number.isFinite)).toBe(true);
	});

	test('worker training reduces loss on a small regression problem', async () => {
		const features = array([[0], [1], [2], [3]]);
		const targets = array([0, 1, 2, 3]);
		const model = (
			await createTrainingClient().train({
				algorithm: 'mlp-regressor',
				data: numericTrainingData(features, targets),
				options: {
					hiddenLayerSizes: [4],
					activation: 'tanh',
					solver: 'sgd',
					learningRate: 0.05,
					maxIter: 100,
					randomState: 42
				}
			}).result
		).model;

		expect(model.lossCurve_.length).toBeGreaterThan(1);
		expect(model.lossCurve_[model.lossCurve_.length - 1]!).toBeLessThan(model.lossCurve_[0]!);
	});

	test('approximates non-linear quadratic curve with backpropagation', () => {
		const X = [[-2], [-1], [0], [1], [2]];
		// Normalized targets: y = x^2 / 4
		const y = [1.0, 0.25, 0.0, 0.25, 1.0];

		const mlp = new MLPRegressor({
			hiddenLayerSizes: [16, 8],
			activation: 'tanh',
			solver: 'sgd',
			learningRate: 0.1,
			maxIter: 500,
			randomState: 42
		});
		mlp.fitInternal(X, y);

		const lossCurve = mlp.lossCurve_;
		expect(lossCurve.length).toBeGreaterThan(1);
		// Loss should decrease
		expect(lossCurve[lossCurve.length - 1]!).toBeLessThan(lossCurve[0]!);

		const score = mlp.score(X, y);
		expect(score).toBeGreaterThan(0.7);
	});

	test('validates hyperparameter bounds', () => {
		expect(new MLPRegressor().getParams()).toMatchObject({ solver: 'adam', tol: 1e-6 });
		expect(() => new MLPRegressor({ learningRate: 0.05 })).toThrow('fixed learningRate');
		expect(() => new MLPRegressor({ maxIter: 0 })).toThrow();
		expect(() => new MLPRegressor({ learningRate: 0 })).toThrow();
		expect(() => new MLPRegressor({ learningRate: -1 })).toThrow();
	});

	test('throws when predicting before fitting', () => {
		const mlp = new MLPRegressor();
		expect(() => mlp.predict([[1, 2]])).toThrow('trained yet');
	});

	test('serializes to JSON and roundtrips with fromJSON()', () => {
		const X = [[1], [2], [3], [4]];
		const y = [2, 4, 6, 8];

		const mlp = new MLPRegressor({
			hiddenLayerSizes: [4],
			maxIter: 50,
			randomState: 42
		});
		mlp.fitInternal(X, y);

		const json = mlp.toJSON();
		const restored = MLPRegressor.fromJSON(json);

		const origPred = mlp.predict([[2.5]]);
		const restoredPred = restored.predict([[2.5]]);

		expect(Number(restoredPred.iget(0))).toBeCloseTo(Number(origPred.iget(0)), 5);
	});

	describe('validationFraction', () => {
		const rows: number[][] = Array.from({ length: 20 }, (_, i) => [i / 10, Math.sin(i)]);
		const targets = rows.map(([a, b]) => 0.5 * a! + 0.2 * b!);
		const base = { hiddenLayerSizes: [3], maxIter: 4, tol: 0, randomState: 5 };

		async function workerFit(
			x: number[][],
			y: number[],
			options: Record<string, unknown>
		): Promise<MLPRegressor> {
			return (
				await createTrainingClient().train({
					algorithm: 'mlp-regressor',
					data: numericTrainingData(array(x), array(y)),
					options
				}).result
			).model;
		}
		const directFit = async (x: number[][], y: number[], options: Record<string, unknown>) =>
			new MLPRegressor(options).fitInternal(x, y);
		const paths = { worker: workerFit, direct: directFit };

		test('both attributes are null without validationFraction', async () => {
			for (const fit of Object.values(paths)) {
				const plain = await fit(rows, targets, base);
				const explicit = await fit(rows, targets, { ...base, validationFraction: null });
				expect(plain.validationLossCurve_).toBeNull();
				expect(plain.bestEpoch_).toBeNull();
				expect(explicit.lossCurve_).toEqual(plain.lossCurve_);
			}
		});

		test('curves align, bestEpoch_ is the first minimum and training uses only the split rows', async () => {
			const split = splitMlpValidationRows({
				task: 'regression',
				rowCount: rows.length,
				validationFraction: 0.25,
				randomState: 5
			});
			expect(split.validationIndices.length).toBe(5);
			const trainRows = Array.from(split.trainIndices, (i) => rows[i]!);
			const trainTargets = Array.from(split.trainIndices, (i) => targets[i]!);
			for (const fit of Object.values(paths)) {
				const validated = await fit(rows, targets, { ...base, validationFraction: 0.25 });
				const curve = validated.validationLossCurve_!;
				expect(curve.length).toBe(validated.lossCurve_.length);
				expect(validated.bestEpoch_).toBe(curve.indexOf(Math.min(...curve)));
				const alone = await fit(trainRows, trainTargets, base);
				expect(validated.lossCurve_).toEqual(alone.lossCurve_);
				expect(validated.predict(rows).toArray()).toEqual(alone.predict(rows).toArray());
			}
		});

		test('two fits with equal inputs give bit-identical curves on each path', async () => {
			for (const fit of Object.values(paths)) {
				const options = { ...base, validationFraction: 0.25 };
				const first = await fit(rows, targets, options);
				const second = await fit(rows, targets, options);
				expect(second.lossCurve_).toEqual(first.lossCurve_);
				expect(second.validationLossCurve_).toEqual(first.validationLossCurve_);
			}
		});

		test('validation loss is the training objective on the validation rows', async () => {
			const split = splitMlpValidationRows({
				task: 'regression',
				rowCount: rows.length,
				validationFraction: 0.25,
				randomState: 5
			});
			const validationRows = Array.from(split.validationIndices, (i) => rows[i]!);
			const validationTargets = Array.from(split.validationIndices, (i) => targets[i]!);
			for (const fit of Object.values(paths)) {
				const options = { ...base, maxIter: 3, validationFraction: 0.25 };
				const a = await fit(rows, targets, options);
				const b = await fit(rows, targets, { ...options, maxIter: 4 });
				const predictions = a.predict(validationRows);
				let total = 0;
				validationTargets.forEach((target, i) => {
					total += (Number(predictions.get([i, 0])) - target) ** 2;
				});
				const expected = total / validationTargets.length;
				expect(Math.abs(b.validationLossCurve_![3]! - expected)).toBeLessThanOrEqual(
					1e-9 * Math.abs(expected)
				);
			}
		});

		test('invalid fractions and infeasible splits are rejected', async () => {
			for (const value of [0, 1, Number.NaN]) {
				expect(() => new MLPRegressor({ validationFraction: value })).toThrow(
					'validationFraction must be a finite number strictly between 0 and 1.'
				);
				await expect(
					workerFit(rows, targets, { ...base, validationFraction: value })
				).rejects.toMatchObject({ code: 'invalid-request' });
			}
			// ceil(0.99 * 2) = 2 leaves no training row.
			const tiny = [[0], [1]];
			await expect(
				workerFit(tiny, [0, 1], { ...base, validationFraction: 0.99 })
			).rejects.toMatchObject({ code: 'invalid-request' });
			await expect(
				directFit(tiny, [0, 1], { ...base, validationFraction: 0.99 })
			).rejects.toThrow('validationFraction');
		});

		test('hydrated models and legacy states reproduce the attributes', async () => {
			for (const fit of Object.values(paths)) {
				const model = await fit(rows, targets, { ...base, validationFraction: 0.25 });
				const restored = MLPRegressor.fromJSON(
					JSON.parse(JSON.stringify(model.toJSON())) as Record<string, unknown>
				);
				expect(restored.validationLossCurve_).toEqual(model.validationLossCurve_);
				expect(restored.bestEpoch_).toBe(model.bestEpoch_);
				const legacy = JSON.parse(JSON.stringify(model.toJSON())) as Record<
					string,
					unknown
				>;
				delete legacy.validationLossCurve;
				expect(MLPRegressor.fromJSON(legacy).validationLossCurve_).toBeNull();
			}
		});
	});

	describe('early stopping, restoration and alpha (direct path)', () => {
		function lcg(seed: number): () => number {
			let state = seed >>> 0;
			return () => {
				state = (1664525 * state + 1013904223) >>> 0;
				return state / 2 ** 32;
			};
		}
		const random = lcg(11);
		const rows: number[][] = Array.from({ length: 30 }, () => [
			random() * 2 - 1,
			random() * 2 - 1,
			random() * 2 - 1
		]);
		const targets = rows.map(([a]) => a! + (random() * 2 - 1) * 1.5);
		const overfit = {
			hiddenLayerSizes: [30],
			activation: 'tanh' as const,
			solver: 'sgd' as const,
			learningRate: 0.1,
			maxIter: 400,
			tol: 0,
			randomState: 3,
			validationFraction: 0.3
		};
		const fit = (options: Record<string, unknown>, x = rows, y = targets) =>
			new MLPRegressor(options).fitInternal(x, y);
		const weightNorm = (model: MLPRegressor) =>
			model.coefs_.reduce((total, w) => {
				let inner = 0;
				for (const value of w.toArray().flat() as number[]) inner += value * value;
				return total + inner;
			}, 0);

		test('stopReason_ is null before fit and reports max-iter, tol and early-stopping', () => {
			expect(new MLPRegressor().stopReason_).toBeNull();
			expect(fit({ ...overfit, validationFraction: null, maxIter: 3 }).stopReason_).toBe(
				'max-iter'
			);
			expect(fit({ ...overfit, validationFraction: null, tol: 1e6 }).stopReason_).toBe('tol');
			const stopped = fit({ ...overfit, earlyStopping: true, nIterNoChange: 2 });
			expect(stopped.stopReason_).toBe('early-stopping');
			expect(stopped.nIter_).toBeLessThan(overfit.maxIter);
		});

		test('early stopping respects the patience bound and curve alignment', () => {
			const model = fit({ ...overfit, earlyStopping: true, nIterNoChange: 2 });
			expect(model.lossCurve_.length).toBe(model.nIter_);
			expect(model.validationLossCurve_!.length).toBe(model.nIter_);
			expect(model.nIter_).toBeLessThanOrEqual(model.bestEpoch_! + 2 + 1);
		});

		test('restoration equals a shorter fit and does not alias live arrays', () => {
			const restored = fit({ ...overfit, earlyStopping: true, nIterNoChange: 2 });
			const b = restored.bestEpoch_!;
			expect(restored.nIter_).toBeGreaterThan(b + 1);
			expect(b).toBeGreaterThanOrEqual(1);
			const reference = fit({
				...overfit,
				maxIter: b,
				validationFraction: 0.3,
				earlyStopping: false,
				restoreBestWeights: false
			});
			expect(restored.predict(rows).toArray()).toEqual(reference.predict(rows).toArray());
			const longer = fit({ ...overfit, earlyStopping: true, nIterNoChange: 4 });
			if (longer.bestEpoch_ === b)
				expect(longer.predict(rows).toArray()).toEqual(restored.predict(rows).toArray());
			const kept = fit({
				...overfit,
				earlyStopping: true,
				nIterNoChange: 2,
				restoreBestWeights: false
			});
			expect(kept.predict(rows).toArray()).not.toEqual(restored.predict(rows).toArray());
		});

		test('restoreBestWeights without earlyStopping restores after max-iter', () => {
			const model = fit({ ...overfit, maxIter: 40, restoreBestWeights: true });
			expect(model.stopReason_).toBe('max-iter');
			const b = model.bestEpoch_!;
			const reference = fit({ ...overfit, maxIter: Math.max(b, 1) });
			if (b >= 1)
				expect(model.predict(rows).toArray()).toEqual(reference.predict(rows).toArray());
			expect(model.nIter_).toBe(40);
		});

		test('non-finite validation losses end early stopping after nIterNoChange and restore nothing', () => {
			const hugeTargets = targets.map((value) => value * 1e200);
			const options = {
				...overfit,
				solver: 'sgd' as const,
				learningRate: 1e-300,
				maxIter: 20
			};
			const stopped = fit(
				{ ...options, earlyStopping: true, nIterNoChange: 3 },
				rows,
				hugeTargets
			);
			const plain = fit(
				{ ...options, earlyStopping: true, nIterNoChange: 3, restoreBestWeights: false },
				rows,
				hugeTargets
			);
			expect(stopped.bestEpoch_).toBeNull();
			expect(stopped.nIter_).toBe(3);
			expect(stopped.stopReason_).toBe('early-stopping');
			expect(stopped.coefs_.map((c) => c.toArray())).toEqual(
				plain.coefs_.map((c) => c.toArray())
			);
			expect(stopped.intercepts_.map((c) => c.toArray())).toEqual(
				plain.intercepts_.map((c) => c.toArray())
			);
		});

		test('explicit zero-valued options are bit-identical to omitting them', () => {
			const base = { ...overfit, maxIter: 30 };
			const plain = fit(base);
			const explicit = fit({
				...base,
				alpha: 0,
				earlyStopping: false,
				restoreBestWeights: false
			});
			expect(explicit.lossCurve_).toEqual(plain.lossCurve_);
			expect(explicit.validationLossCurve_).toEqual(plain.validationLossCurve_);
			expect(explicit.nIter_).toBe(plain.nIter_);
			expect(explicit.coefs_.map((c) => c.toArray())).toEqual(
				plain.coefs_.map((c) => c.toArray())
			);
			expect(Object.keys(explicit.getParams())).toEqual(Object.keys(plain.getParams()));
		});

		test('alpha shrinks the weights', () => {
			const base = { ...overfit, validationFraction: null, maxIter: 200 };
			expect(weightNorm(fit({ ...base, alpha: 1 }))).toBeLessThan(weightNorm(fit(base)));
		});

		test('one-step SGD pins the penalty gradient and the reported penalty', () => {
			const n = rows.length;
			const a = 0.7;
			const eta = 0.05;
			const base = {
				hiddenLayerSizes: [4],
				activation: 'tanh' as const,
				solver: 'sgd' as const,
				learningRate: eta,
				maxIter: 1,
				tol: 0,
				randomState: 9
			};
			const plain = fit(base);
			const decayed = fit({ ...base, alpha: a });
			expect(decayed.intercepts_.map((b) => b.toArray())).toEqual(
				plain.intercepts_.map((b) => b.toArray())
			);
			let squares = 0;
			plain.coefs_.forEach((w, layer) => {
				const before = (w.toArray() as number[][]).flat();
				const after = (decayed.coefs_[layer]!.toArray() as number[][]).flat();
				before.forEach((value, i) => {
					const recovered = ((value - after[i]!) * n) / (eta * a);
					squares += recovered * recovered;
				});
			});
			const expected = (a / (2 * n)) * squares;
			const actual = decayed.lossCurve_[0]! - plain.lossCurve_[0]!;
			expect(Math.abs(actual - expected)).toBeLessThanOrEqual(1e-8 * Math.abs(expected));

			const adamPlain = fit({ ...base, solver: 'adam', learningRate: 0.001 });
			const adamDecayed = fit({ ...base, solver: 'adam', learningRate: 0.001, alpha: a });
			expect(adamDecayed.coefs_.map((c) => c.toArray())).not.toEqual(
				adamPlain.coefs_.map((c) => c.toArray())
			);
			expect(adamDecayed.intercepts_.map((c) => c.toArray())).toEqual(
				adamPlain.intercepts_.map((c) => c.toArray())
			);
		});

		test('constructor validates the new options', () => {
			for (const alpha of [-1, Number.NaN, Number.POSITIVE_INFINITY])
				expect(() => new MLPRegressor({ alpha })).toThrow('alpha');
			for (const nIterNoChange of [0, 1.5])
				expect(() => new MLPRegressor({ nIterNoChange })).toThrow('nIterNoChange');
			expect(() => new MLPRegressor({ earlyStopping: true })).toThrow('validationFraction');
			expect(() => new MLPRegressor({ restoreBestWeights: true })).toThrow(
				'validationFraction'
			);
			expect(() => new MLPRegressor({ earlyStopping: 1 as unknown as boolean })).toThrow(
				'earlyStopping'
			);
			expect(
				() => new MLPRegressor({ restoreBestWeights: 'yes' as unknown as boolean })
			).toThrow('restoreBestWeights');
		});

		test('getParams emits new options conditionally and round-trips', () => {
			const defaults = Object.keys(new MLPRegressor().getParams());
			const cases: [Record<string, unknown>, string[]][] = [
				[{}, []],
				[{ alpha: 0, earlyStopping: false, restoreBestWeights: false }, []],
				[{ alpha: 0.1 }, ['alpha']],
				[
					{ earlyStopping: true, validationFraction: 0.2 },
					['earlyStopping', 'nIterNoChange', 'validationFraction']
				],
				[
					{ earlyStopping: true, restoreBestWeights: false, validationFraction: 0.2 },
					['earlyStopping', 'nIterNoChange', 'restoreBestWeights', 'validationFraction']
				],
				[
					{ restoreBestWeights: true, validationFraction: 0.2 },
					['validationFraction', 'restoreBestWeights']
				],
				[{ nIterNoChange: 5 }, []]
			];
			for (const [options, added] of cases) {
				const params = new MLPRegressor(options).getParams();
				const extra = Object.keys(params).filter((key) => !defaults.includes(key));
				expect(extra.sort()).toEqual([...added].sort());
				const restored = MLPRegressor.fromJSON({ params });
				expect(restored.getParams()).toEqual(params);
			}
		});

		test('stopReason round-trips and legacy states hydrate with null', () => {
			const model = fit({ ...overfit, earlyStopping: true, nIterNoChange: 2 });
			const json = JSON.parse(JSON.stringify(model.toJSON())) as Record<string, unknown>;
			const restored = MLPRegressor.fromJSON(json);
			expect(restored.stopReason_).toBe('early-stopping');
			expect(restored.getParams()).toEqual(model.getParams());
			delete json.stopReason;
			const legacy = MLPRegressor.fromJSON(json);
			expect(legacy.stopReason_).toBeNull();
			expect(legacy.predict(rows).toArray()).toEqual(model.predict(rows).toArray());
		});

		test('restoring fits that differ only in maxIter and share bestEpoch_ = 0 keep the initial parameters', () => {
			// A large SGD step makes the validation loss rise from epoch 0, so bestEpoch_ is 0.
			const diverging = { ...overfit, learningRate: 5, restoreBestWeights: true };
			const initial = fit({ ...diverging, maxIter: 1 });
			const longer = fit({ ...diverging, maxIter: 6 });
			expect(initial.bestEpoch_).toBe(0);
			expect(longer.bestEpoch_).toBe(0);
			expect(longer.coefs_.map((c) => c.toArray())).toEqual(
				initial.coefs_.map((c) => c.toArray())
			);
			expect(longer.predict(rows).toArray()).toEqual(initial.predict(rows).toArray());
			const kept = fit({ ...diverging, maxIter: 6, restoreBestWeights: false });
			expect(kept.predict(rows).toArray()).not.toEqual(longer.predict(rows).toArray());
		});

		test('validationLossCurve_ is the unpenalised data loss while lossCurve_ includes the penalty', () => {
			const options = { ...overfit, maxIter: 1 };
			const plain = fit(options);
			const decayed = fit({ ...options, alpha: 0.7 });
			expect(decayed.validationLossCurve_).toEqual(plain.validationLossCurve_);
			expect(decayed.lossCurve_[0]!).toBeGreaterThan(plain.lossCurve_[0]!);
		});
	});

	describe('early stopping, restoration and alpha (worker path)', () => {
		let state = 11;
		const random = () => {
			state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
			return state / 2 ** 32;
		};
		const rows: number[][] = Array.from({ length: 30 }, () => [
			random() * 2 - 1,
			random() * 2 - 1,
			random() * 2 - 1
		]);
		const targets = rows.map(([a]) => a! + (random() * 2 - 1) * 1.5);
		const overfit = {
			hiddenLayerSizes: [30],
			activation: 'tanh' as const,
			solver: 'sgd' as const,
			learningRate: 0.1,
			maxIter: 400,
			tol: 0,
			randomState: 3,
			validationFraction: 0.3
		};
		const fit = async (
			options: Record<string, unknown>,
			x: number[][] = rows,
			y: number[] = targets
		): Promise<MLPRegressor> =>
			(
				await createTrainingClient().train({
					algorithm: 'mlp-regressor',
					data: numericTrainingData(array(x), array(y)),
					options
				}).result
			).model;
		const weights = (model: MLPRegressor) => model.coefs_.map((w) => w.toArray());

		test('stop reasons, patience bound, restoration equivalence and determinism', async () => {
			expect(
				(await fit({ ...overfit, validationFraction: null, maxIter: 3 })).stopReason_
			).toBe('max-iter');
			expect(
				(await fit({ ...overfit, validationFraction: null, tol: 1e6 })).stopReason_
			).toBe('tol');
			const options = { ...overfit, earlyStopping: true, nIterNoChange: 2 };
			const stopped = await fit(options);
			expect(stopped.stopReason_).toBe('early-stopping');
			const b = stopped.bestEpoch_!;
			expect(stopped.lossCurve_.length).toBe(stopped.nIter_);
			expect(stopped.validationLossCurve_!.length).toBe(stopped.nIter_);
			expect(stopped.nIter_).toBeLessThanOrEqual(b + 3);
			expect(stopped.nIter_).toBeGreaterThan(b + 1);
			expect(b).toBeGreaterThanOrEqual(1);
			const reference = await fit({ ...overfit, maxIter: b });
			expect(stopped.predict(rows).toArray()).toEqual(reference.predict(rows).toArray());
			const again = await fit(options);
			expect(again.lossCurve_).toEqual(stopped.lossCurve_);
			expect(again.validationLossCurve_).toEqual(stopped.validationLossCurve_);
			expect(again.stopReason_).toBe(stopped.stopReason_);
			expect(weights(again)).toEqual(weights(stopped));
			const kept = await fit({ ...options, restoreBestWeights: false });
			expect(weights(kept)).not.toEqual(weights(stopped));
		});

		test('restoreBestWeights without earlyStopping restores after max-iter', async () => {
			const model = await fit({ ...overfit, maxIter: 40, restoreBestWeights: true });
			expect(model.stopReason_).toBe('max-iter');
			expect(model.nIter_).toBe(40);
			const b = model.bestEpoch_!;
			if (b >= 1) {
				const reference = await fit({ ...overfit, maxIter: b });
				expect(weights(model)).toEqual(weights(reference));
			}
		});

		test('restoring fits that differ only in maxIter and share bestEpoch_ = 0 keep the initial parameters', async () => {
			// A large SGD step makes the validation loss rise from epoch 0, so bestEpoch_ is 0.
			const diverging = { ...overfit, learningRate: 5, restoreBestWeights: true };
			const initial = await fit({ ...diverging, maxIter: 1 });
			const longer = await fit({ ...diverging, maxIter: 6 });
			expect(initial.bestEpoch_).toBe(0);
			expect(longer.bestEpoch_).toBe(0);
			expect(weights(longer)).toEqual(weights(initial));
			expect(longer.predict(rows).toArray()).toEqual(initial.predict(rows).toArray());
			const kept = await fit({ ...diverging, maxIter: 6, restoreBestWeights: false });
			expect(weights(kept)).not.toEqual(weights(longer));
		});

		test('validationLossCurve_ is the unpenalised data loss while lossCurve_ includes the penalty', async () => {
			const options = { ...overfit, maxIter: 1 };
			const plain = await fit(options);
			const decayed = await fit({ ...options, alpha: 0.7 });
			expect(decayed.validationLossCurve_).toEqual(plain.validationLossCurve_);
			expect(decayed.lossCurve_[0]!).toBeGreaterThan(plain.lossCurve_[0]!);
		});

		test('alpha shrinks weights and the one-step SGD check pins the penalty', async () => {
			const norm = (model: MLPRegressor) =>
				weights(model).reduce(
					(total, w) => total + (w as number[][]).flat().reduce((a, v) => a + v * v, 0),
					0
				);
			const base = { ...overfit, validationFraction: null, maxIter: 150 };
			expect(norm(await fit({ ...base, alpha: 1 }))).toBeLessThan(norm(await fit(base)));

			const n = rows.length;
			const a = 0.7;
			const eta = 0.05;
			const one = {
				hiddenLayerSizes: [4],
				activation: 'tanh' as const,
				solver: 'sgd' as const,
				learningRate: eta,
				maxIter: 1,
				tol: 0,
				randomState: 9
			};
			const plain = await fit(one);
			const decayed = await fit({ ...one, alpha: a });
			expect(decayed.intercepts_.map((b) => b.toArray())).toEqual(
				plain.intercepts_.map((b) => b.toArray())
			);
			let squares = 0;
			plain.coefs_.forEach((w, layer) => {
				const before = (w.toArray() as number[][]).flat();
				const after = (decayed.coefs_[layer]!.toArray() as number[][]).flat();
				before.forEach((value, i) => {
					const recovered = ((value - after[i]!) * n) / (eta * a);
					squares += recovered * recovered;
				});
			});
			const expected = (a / (2 * n)) * squares;
			const actual = decayed.lossCurve_[0]! - plain.lossCurve_[0]!;
			expect(Math.abs(actual - expected)).toBeLessThanOrEqual(1e-8 * Math.abs(expected));
			const adamPlain = await fit({ ...one, solver: 'adam', learningRate: 0.001 });
			const adamDecayed = await fit({
				...one,
				solver: 'adam',
				learningRate: 0.001,
				alpha: a
			});
			expect(weights(adamDecayed)).not.toEqual(weights(adamPlain));
			expect(adamDecayed.intercepts_.map((b) => b.toArray())).toEqual(
				adamPlain.intercepts_.map((b) => b.toArray())
			);
		});

		test('non-finite training losses fail with numerical-failure for both solvers', async () => {
			const huge = targets.map((value) => value * 1e200);
			for (const solver of ['sgd', 'adam'] as const)
				await expect(
					fit(
						{
							...overfit,
							solver,
							learningRate: solver === 'adam' ? 0.001 : 0.1,
							earlyStopping: true,
							nIterNoChange: 3
						},
						rows,
						huge
					)
				).rejects.toMatchObject({ code: 'numerical-failure' });
		});

		test('invalid option values reject with invalid-request', async () => {
			const invalid: Record<string, unknown>[] = [
				{ alpha: -1 },
				{ alpha: Number.NaN },
				{ alpha: Number.POSITIVE_INFINITY },
				{ nIterNoChange: 0 },
				{ nIterNoChange: 1.5 },
				{ earlyStopping: true },
				{ restoreBestWeights: true },
				{ earlyStopping: 'yes' },
				{ restoreBestWeights: 1 },
				{ unknownOption: 1 }
			];
			for (const extra of invalid)
				await expect(fit({ maxIter: 2, ...extra })).rejects.toMatchObject({
					code: 'invalid-request'
				});
		});

		test('hydrated results expose stopReason_ and progress loss matches the penalised curve', async () => {
			const run = createTrainingClient().train({
				algorithm: 'mlp-regressor',
				data: numericTrainingData(array(rows), array(targets)),
				options: {
					...overfit,
					alpha: 0.5,
					earlyStopping: true,
					nIterNoChange: 2,
					maxIter: 400
				}
			});
			const losses: number[] = [];
			let last: { completed: number; total: number; phase: string } | undefined;
			for await (const event of run.events)
				if (event.type === 'progress') {
					if (event.phase === 'training') {
						last = event;
						const loss = event.metrics?.loss;
						if (loss !== undefined) losses.push(loss);
					}
				}
			const model = (await run.result).model;
			expect(model.stopReason_).toBe('early-stopping');
			expect(model.nIter_).toBeLessThan(400);
			expect(last).toMatchObject({ completed: model.nIter_, total: 400 });
			expect(losses.at(-1)).toBe(model.lossCurve_.at(-1));
			expect(model.validationLossCurve_!.length).toBe(model.lossCurve_.length);
		});
	});
});
