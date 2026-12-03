import { describe, expect, test } from 'bun:test';
import { featureContributions, type ContributionModel } from './feature-contributions';
import { BernoulliNB } from '../models/bayesian/bernoulli-nb';
import { GaussianNB } from '../models/bayesian/gaussian-nb';
import { MultinomialNB } from '../models/bayesian/multinomial-nb';
import { LogisticRegression } from '../models/linear/logistic-regression';
import { createTrainingClient } from '../training';

function blockSum(values: Float64Array, offset: number, width: number): number {
	let sum = values[offset]!;
	for (let j = 1; j < width; j++) sum += values[offset + j]!;
	return sum;
}

function expectRelativelyClose(actual: number, expected: number, tolerance = 1e-9): void {
	expect(Math.abs(actual - expected)).toBeLessThanOrEqual(
		tolerance * Math.max(1, Math.abs(expected))
	);
}

async function trainLogistic(
	classLabels: string[],
	features: number[],
	targets: number[],
	featureCount: number,
	targetCount: number,
	options: Record<string, unknown>
): Promise<LogisticRegression> {
	const rows = features.length / featureCount;
	return (
		await createTrainingClient().train({
			algorithm: 'logistic-regression',
			classLabels,
			options: { solver: 'sgd', maxIter: 200, learningRate: 0.1, ...options },
			data: {
				sampleCount: rows,
				featureCount,
				targetCount,
				batches: (async function* () {
					yield {
						rowCount: rows,
						features: new Float64Array(features),
						targets: new Float64Array(targets)
					};
				})()
			}
		}).result
	).model;
}

describe('featureContributions', () => {
	const countsX = [
		[3, 0, 1],
		[2, 1, 0],
		[4, 0, 0],
		[0, 3, 2],
		[1, 4, 1],
		[0, 2, 5]
	];
	const labels = ['a', 'a', 'a', 'b', 'b', 'b'];
	const probe = [
		[1, 0, 2],
		[0, 3, 0],
		[2, 2, 2]
	];

	function expectJointDecomposition(
		model: GaussianNB | MultinomialNB | BernoulliNB,
		rows = probe
	): void {
		const result = featureContributions(model, rows);
		const jll = model.predictJointLogProba(rows);
		const K = model.classes_.length;
		const T = rows[0]!.length + 1;
		expect(result.score).toBe('joint-log-likelihood');
		expect(result.rowCount).toBe(rows.length);
		expect(result.featureCount).toBe(T - 1);
		expect(result.columnLabels).toEqual([...model.classes_]);
		expect(result.values.length).toBe(rows.length * K * T);
		const predictions = model.predict(rows);
		const unsupported = model.unsupportedRows(rows);
		for (let i = 0; i < rows.length; i++) {
			let best = 0;
			let maximum = -Infinity;
			for (let c = 0; c < K; c++) {
				const sum = blockSum(result.values, (i * K + c) * T, T);
				expect(sum).toBe(Number(jll.iget(i * K + c)));
				if (sum > maximum) {
					best = c;
					maximum = sum;
				}
			}
			if (unsupported[i] === 0 && model.decisionThreshold === undefined)
				expect(result.columnLabels[best]).toBe(predictions[i]!);
		}
	}

	test('GaussianNB decomposes into prior plus per-column log densities', () => {
		const model = new GaussianNB();
		model.fitInternal(countsX, labels);
		expectJointDecomposition(model);
		const result = featureContributions(model, probe);
		const theta = model.theta_!.toArray() as number[][];
		const variance = model.var_!.toArray() as number[][];
		const prior = model.classPrior_!.toArray() as number[];
		const T = 4;
		for (let c = 0; c < 2; c++) {
			const offset = (1 * 2 + c) * T;
			expect(result.values[offset]!).toBe(Math.log(prior[c]!));
			for (let j = 0; j < 3; j++) {
				const mu = theta[c]![j]!;
				const v = variance[c]![j]!;
				const x = probe[1]![j]!;
				expectRelativelyClose(
					result.values[offset + 1 + j]!,
					-0.5 * Math.log(2 * Math.PI * v) - (x - mu) ** 2 / (2 * v)
				);
			}
		}
	});

	test('MultinomialNB decomposes into log prior plus count-weighted log probabilities', () => {
		const model = new MultinomialNB({ alpha: 1 });
		model.fitInternal(countsX, labels);
		expectJointDecomposition(model);
		const result = featureContributions(model, probe);
		const logPrior = model.classLogPrior_!.toArray() as number[];
		const flp = model.featureLogProb_!.toArray() as number[][];
		for (let c = 0; c < 2; c++) {
			const offset = (0 * 2 + c) * 4;
			expectRelativelyClose(result.values[offset]!, logPrior[c]!);
			for (let j = 0; j < 3; j++) {
				expectRelativelyClose(result.values[offset + 1 + j]!, probe[0]![j]! * flp[c]![j]!);
			}
		}
	});

	test('BernoulliNB uses the stored negative log probability for absent features', () => {
		const model = new BernoulliNB({ alpha: 1 });
		model.fitInternal(countsX, labels);
		expectJointDecomposition(model);
		const result = featureContributions(model, probe);
		const flp = model.featureLogProb_!.toArray() as number[][];
		for (let c = 0; c < 2; c++) {
			const offset = (0 * 2 + c) * 4;
			// Row 0 is [1, 0, 2]: column 1 is absent.
			expectRelativelyClose(result.values[offset + 1]!, flp[c]![0]!);
			expectRelativelyClose(result.values[offset + 2]!, Math.log(1 - Math.exp(flp[c]![1]!)));
			expectRelativelyClose(result.values[offset + 3]!, flp[c]![2]!);
		}
	});

	test('GaussianNB contributions include an exact negative-infinite zero prior', () => {
		const model = new GaussianNB({ classPrior: [1, 0] }).fitInternal(
			[[0], [1], [100], [101]],
			['a', 'a', 'b', 'b']
		);
		const rows = [[100], [NaN]];
		expectJointDecomposition(model, rows);
		expect(featureContributions(model, rows).values[2]).toBe(-Infinity);
		expect(model.unsupportedRows(rows)).toEqual(Uint8Array.of(0, 1));
	});

	test('discrete Naive Bayes contributions retain impossible events at zero smoothing', () => {
		const rows = [
			[1, 0],
			[0, 1],
			[1, 1]
		];
		for (const Model of [BernoulliNB, MultinomialNB]) {
			const model = new Model({ alpha: 0, classPrior: { a: 0.2, b: 0.8 } }).fitInternal(
				rows.slice(0, 2),
				['a', 'b']
			);
			expectJointDecomposition(model, rows);
			expect(model.predictJointLogProba(rows).toArray()).toEqual([
				[Math.log(0.2), -Infinity],
				[-Infinity, Math.log(0.8)],
				[-Infinity, -Infinity]
			]);
			expect(model.unsupportedRows(rows)).toEqual(Uint8Array.of(0, 0, 1));
			expect(model.predict(rows)).toEqual(['a', 'b', 'b']);
		}
	});

	test('binary LogisticRegression labels one column with classes_[1]', async () => {
		const model = new LogisticRegression({
			solver: 'sgd',
			learningRate: 0.1,
			nIterations: 300
		});
		model.fitInternal(
			[
				[0, 0],
				[0, 1],
				[1, 0],
				[1, 1]
			],
			[0, 0, 0, 1]
		);
		const rows = [
			[0.2, 0.7],
			[1, 1]
		];
		const result = featureContributions(model, rows);
		const scores = model.decisionFunction(rows);
		expect(result.score).toBe('decision-function');
		expect(result.columnLabels).toEqual([model.classes_[1]]);
		expect(result.values.length).toBe(2 * 1 * 3);
		for (let i = 0; i < rows.length; i++) {
			expect(blockSum(result.values, i * 3, 3)).toBe(Number(scores.get([i, 0])));
		}
		const coef = model.coef_!.toArray() as number[];
		const intercept = (model.intercept_!.toArray() as number[])[0]!;
		expectRelativelyClose(result.values[0]!, intercept);
		expectRelativelyClose(result.values[1]!, coef[0]! * 0.2);
		expectRelativelyClose(result.values[2]!, coef[1]! * 0.7);
	});

	test('multiclass and multi-label LogisticRegression use one column per class', async () => {
		const multiclass = await trainLogistic(
			['low', 'middle', 'high'],
			[-3, 1, -2, 0.5, -1, -1, 1, 1, 2, 2, 3, 0],
			[0, 0, 1, 1, 2, 2],
			2,
			1,
			{ maxIter: 100 }
		);
		const multiLabel = await trainLogistic(
			['left', 'right'],
			[-2, -1, 1, 2],
			[1, 0, 1, 1, 0, 1, 0, 0],
			1,
			2,
			{ multiLabel: true }
		);
		for (const [model, rows] of [
			[
				multiclass,
				[
					[-3, 1],
					[0, 0],
					[3, 0]
				]
			],
			[multiLabel, [[-2], [0], [2]]]
		] as const) {
			const result = featureContributions(
				model,
				rows.map((row) => [...row])
			);
			const scores = model.decisionFunction(rows.map((row) => [...row]));
			const C = model.classes_.length;
			const T = rows[0]!.length + 1;
			expect(result.columnLabels).toEqual([...model.classes_]);
			expect(result.featureCount).toBe(T - 1);
			for (let i = 0; i < rows.length; i++) {
				for (let c = 0; c < C; c++) {
					expect(blockSum(result.values, (i * C + c) * T, T)).toBe(
						Number(scores.get([i, c]))
					);
				}
			}
		}
	});

	test('rejects unsupported models, unfitted models and wrong column counts', () => {
		expect(() => featureContributions({} as ContributionModel, probe)).toThrow(TypeError);
		expect(() => featureContributions(new GaussianNB(), probe)).toThrow(
			'Model has not been trained yet.'
		);
		const model = new MultinomialNB();
		model.fitInternal(countsX, labels);
		expect(() => featureContributions(model, [[1, 2]])).toThrow(
			'X has 2 features, but MultinomialNB is expecting 3 features.'
		);
	});

	test('an oversized layout throws RangeError before allocating', () => {
		const classCount = 1_000_000;
		const model = LogisticRegression.fromJSON({
			params: { multiLabel: true },
			classes: Array.from({ length: classCount }, (_, index) => index),
			weights: Array.from({ length: classCount }, () => [0]),
			biases: Array.from({ length: classCount }, () => 0)
		});
		const rows = Array.from({ length: 3000 }, () => [1]);
		expect(() => featureContributions(model, rows)).toThrow(RangeError);
	});

	test('multinomial LogisticRegression contributions reproduce decisionFunction bit for bit', async () => {
		const model = await trainLogistic(
			['low', 'middle', 'high'],
			[-3, 1, -2, 0.5, -1, -1, 1, 1, 2, 2, 3, 0],
			[0, 0, 1, 1, 2, 2],
			2,
			1,
			{
				multiClass: 'multinomial',
				solver: 'lbfgs',
				learningRate: undefined,
				penalty: 'l2',
				maxIter: 100
			}
		);
		expect(model.getParams().multiClass).toBe('multinomial');
		const rows = [
			[-3, 1],
			[0, 0],
			[3, 0.25]
		];
		const result = featureContributions(model, rows);
		const scores = model.decisionFunction(rows);
		const T = 3;
		expect(result.columnLabels).toEqual([...model.classes_]);
		for (let i = 0; i < rows.length; i++)
			for (let c = 0; c < 3; c++)
				expect(blockSum(result.values, (i * 3 + c) * T, T)).toBe(
					Number(scores.get([i, c]))
				);
	});
});
