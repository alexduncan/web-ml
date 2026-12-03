import { describe, expect, test } from 'bun:test';
import { createTrainingClient } from '../../src/training/training-client';
import type { TrainingRequest } from '../../src/training/types';
import { classifierCases } from '../sklearn-reference/classifier-cases';
import { extendedCases } from '../sklearn-reference/extended-cases';
import {
	accuracyScore,
	confusionMatrix,
	f1Score,
	logLoss,
	meanAbsoluteError,
	precisionScore,
	r2Score,
	recallScore,
	rocAucScore,
	rootMeanSquaredError
} from '../../src/metrics';

type Tensor = { data: ArrayLike<number>; shape: readonly number[] };
type Model = {
	predict(x: number[][]): Tensor | readonly (number | string)[];
	transform?(x: number[][]): Tensor;
	predictProba?(x: number[][]): Tensor;
	dispose?(): void;
};
const numeric = (value: Tensor | readonly (number | string)[]): (number | string)[] =>
	Array.isArray(value) ? [...value] : Array.from((value as Tensor).data, Number);
function same(a: readonly (number | string)[], b: readonly (number | string)[]) {
	expect(a.length).toBe(b.length);
	for (let i = 0; i < a.length; i++)
		if (typeof a[i] === 'number' && typeof b[i] === 'number')
			expect(Math.abs((a[i] as number) - (b[i] as number))).toBeLessThanOrEqual(1e-12);
		else expect(a[i]).toBe(b[i]);
}

describe('worker-backed catalogue metamorphisms', () => {
	const classifiers = classifierCases.filter(
		(c, i) =>
			classifierCases.findIndex((first) => first.worker.algorithm === c.worker.algorithm) ===
			i
	);
	const others = [...new Map(extendedCases.map((c) => [c.model_id, c])).values()];
	const cases = [
		...classifiers.map((c) => ({
			id: c.worker.algorithm,
			options: c.worker.options,
			x: c.xTrain.map((row) => [...row]),
			y: [...c.yTrain],
			query: c.xPredict.map((row) => [...row]),
			classifier: true
		})),
		...others.map((c) => ({
			id: c.model_id,
			options: c.worker_options,
			x: c.x_train.map((row) => [...row]),
			y: c.y_train ? [...c.y_train] : null,
			query: c.x_predict.map((row) => [...row]),
			classifier: false
		}))
	];
	for (const fixture of cases)
		test(`${fixture.id}: permutation, duplication, ownership and repeat fit`, async () => {
			const source = fixture.x.map((row) => [...row]),
				original = JSON.stringify(source),
				query = fixture.query.map((row) => [...row]),
				originalQuery = JSON.stringify(query);
			const labels = fixture.classifier
				? [...new Set(fixture.y as (number | string)[])].sort((a, b) =>
						String(a).localeCompare(String(b))
					)
				: undefined;
			const fit = async (): Promise<Model> => {
				const features = Float64Array.from(source.flat()),
					targets = fixture.y
						? Float64Array.from(fixture.y as (number | string)[], (v) =>
								labels ? labels.indexOf(v) : Number(v)
							)
						: undefined;
				const request = {
					algorithm: fixture.id,
					options: fixture.options,
					...(labels ? { classLabels: labels } : {}),
					data: {
						sampleCount: source.length,
						featureCount: source[0]!.length,
						targetCount: targets ? 1 : 0,
						batches: (async function* () {
							yield {
								rowCount: source.length,
								features,
								...(targets ? { targets } : {})
							};
						})()
					}
				} as unknown as TrainingRequest;
				const run = createTrainingClient().train(request);
				const [result] = await Promise.all([
					run.result,
					(async () => {
						for await (const _ of run.events) {
						}
					})()
				]);
				expect(features.byteLength).toBe(0);
				if (targets) expect(targets.byteLength).toBe(0);
				if (!('model' in result)) throw new Error('Unexpected tuning result');
				return result.model as unknown as Model;
			};
			const first = await fit(),
				second = await fit();
			try {
				const predict = (model: Model, rows: number[][]) =>
					fixture.id === 'pca'
						? numeric(model.transform!(rows))
						: numeric(model.predict(rows));
				const a = predict(first, query),
					reversed = predict(first, [...query].reverse());
				const width = a.length / query.length;
				for (let i = 0; i < query.length; i++)
					same(
						a.slice(i * width, (i + 1) * width),
						reversed.slice((query.length - i - 1) * width, (query.length - i) * width)
					);
				if (fixture.id !== 'k-means')
					same([...a, ...a], predict(first, [...query, ...query]));
				same(a, predict(second, query));
				if (
					fixture.classifier &&
					first.predictProba &&
					fixture.id !== 'support-vector-classifier'
				) {
					const p = first.predictProba(query),
						v = Array.from(p.data, Number),
						columns = p.shape[1]!;
					expect(v.every((x) => Number.isFinite(x) && x >= 0 && x <= 1)).toBe(true);
					if (fixture.id !== 'logistic-regression' || columns === 2)
						for (let i = 0; i < query.length; i++)
							expect(
								v.slice(i * columns, (i + 1) * columns).reduce((s, x) => s + x, 0)
							).toBeCloseTo(1, 10);
				}
				expect(JSON.stringify(source)).toBe(original);
				expect(JSON.stringify(query)).toBe(originalQuery);
			} finally {
				first.dispose?.();
				second.dispose?.();
			}
		}, 120000);
	test('calibrated SVC probabilities are finite, bounded and normalised', async () => {
		const fixture = classifierCases.find(
			(c) => c.worker.algorithm === 'support-vector-classifier'
		)!;
		const labels = [...new Set(fixture.yTrain)].sort();
		const features = Float64Array.from(fixture.xTrain.flat()),
			targets = Float64Array.from(fixture.yTrain, (y) => labels.indexOf(y));
		const run = createTrainingClient().train({
			algorithm: 'support-vector-classifier',
			options: { kernel: 'linear', C: 1, tol: 1e-4, probability: true },
			classLabels: labels,
			data: {
				sampleCount: fixture.xTrain.length,
				featureCount: fixture.xTrain[0]!.length,
				targetCount: 1,
				batches: (async function* () {
					yield { rowCount: fixture.xTrain.length, features, targets };
				})()
			}
		});
		const { model } = await run.result;
		try {
			const probabilities = model.predictProba(fixture.xPredict),
				columns = probabilities.shape[1]!;
			const values = Array.from(probabilities.data, Number);
			expect(values.every((x) => Number.isFinite(x) && x >= 0 && x <= 1)).toBe(true);
			for (let i = 0; i < fixture.xPredict.length; i++)
				expect(
					values.slice(i * columns, (i + 1) * columns).reduce((a, b) => a + b, 0)
				).toBeCloseTo(1, 10);
		} finally {
			model.dispose();
		}
	});
	test('metric values match independent hand calculations', () => {
		expect(accuracyScore([0, 0, 1, 1], [0, 1, 1, 1])).toBeCloseTo(0.75, 12);
		expect(precisionScore([0, 0, 1, 1], [0, 1, 1, 1])).toBeCloseTo(2 / 3, 12);
		expect(recallScore([0, 0, 1, 1], [0, 1, 1, 1])).toBeCloseTo(1, 12);
		expect(f1Score([0, 0, 1, 1], [0, 1, 1, 1])).toBeCloseTo(0.8, 12);
		expect(logLoss([0, 1], [0.25, 0.75])).toBeCloseTo(-Math.log(0.75), 12);
		expect(rocAucScore([0, 1], new Float64Array([0.25, 0.75]), { labels: [0, 1] })).toBeCloseTo(
			1,
			12
		);
		expect(meanAbsoluteError([1, 2], [2, 4])).toBeCloseTo(1.5, 12);
		expect(rootMeanSquaredError([1, 2], [2, 4])).toBeCloseTo(Math.sqrt(2.5), 12);
		expect(r2Score([1, 2, 3], [1, 2, 3])).toBeCloseTo(1, 12);
		expect(
			Array.from(confusionMatrix([0, 0, 1, 1], [0, 1, 1, 1], { classLabels: [0, 1] }))
		).toEqual([1, 1, 0, 2]);
	});
});
